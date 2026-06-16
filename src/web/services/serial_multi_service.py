"""模式一：多股票并行分析 - 每只股票独立配置，并行执行"""

import asyncio
import json
import multiprocessing
from typing import Optional

from web.config import AnalysisConfig
from web.services.task_manager import TaskManager, TaskStatus
from web.services.analysis_service import AnalysisService, _serialize_state
from web.storage.models import ResultRecord


class SerialMultiStockService:
    """
    多股票并行分析服务
    每只股票独立配置日期，并行执行（相当于多个单股票分析同时跑）
    """

    def __init__(self, task_manager: TaskManager):
        self.task_manager = task_manager

    async def run_parallel_analysis(
        self,
        task_id: str,
        ticker_configs: list,
        config: AnalysisConfig,
    ) -> dict:
        """
        并行执行多只股票的分析

        Args:
            task_id: 任务ID
            ticker_configs: list of TickerConfig-like objects (有 ticker, trade_date, start_date, end_date, file)
            config: 分析配置

        Returns:
            汇总结果字典
        """
        config_dict = config.to_dict()
        selected_analysts = config.selected_analysts
        total = len(ticker_configs)

        # 发送初始化进度
        await self.task_manager.emit_progress(task_id, {
            "type": "multi_start",
            "tickers": [tc.ticker for tc in ticker_configs],
            "progress": {"completed": 0, "total": total},
        })
        self.task_manager.update_progress(task_id, {
            "completed": 0,
            "total": total,
            "current_ticker": "全部",
        })

        # 为每只股票创建分析协程
        async def _analyze_one(i, tc):
            """分析单只股票"""
            ticker = tc.ticker
            trade_date = tc.trade_date
            start_date = tc.start_date
            end_date = tc.end_date

            # 如果指定了文件，设置 local_csv_path
            stock_config = config.to_dict()
            if tc.file:
                import os
                data_dir = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                    "test_data"
                )
                csv_path = os.path.join(data_dir, tc.file)
                if os.path.isfile(csv_path):
                    stock_config["local_csv_path"] = csv_path
                    stock_config["use_local_data"] = True
                    stock_config["online_tools"] = False

            # 发送开始事件
            await self.task_manager.emit_progress(task_id, {
                "type": "ticker_start",
                "ticker": ticker,
                "progress": {"completed": i, "total": total},
            })

            # 使用 AnalysisService 执行单股票分析
            service = AnalysisService(self.task_manager)
            try:
                result = await service.run_single_stock(
                    task_id=task_id,
                    ticker=ticker,
                    trade_date=trade_date,
                    config=AnalysisConfig(**{k: v for k, v in stock_config.items()
                                             if k in AnalysisConfig.model_fields}),
                    start_date=start_date,
                    end_date=end_date,
                    save=False,  # 由并行服务统一保存
                )

                # 发送完成事件
                await self.task_manager.emit_progress(task_id, {
                    "type": "ticker_complete",
                    "ticker": ticker,
                    "signal": result.get("signal", "UNKNOWN"),
                    "progress": {"completed": i + 1, "total": total},
                })

                return {"ticker": ticker, "result": result, "error": None}

            except Exception as e:
                await self.task_manager.emit_progress(task_id, {
                    "type": "ticker_error",
                    "ticker": ticker,
                    "error": str(e),
                    "progress": {"completed": i + 1, "total": total},
                })
                return {"ticker": ticker, "result": None, "error": str(e)}

        # 并行执行所有股票分析
        tasks = [_analyze_one(i, tc) for i, tc in enumerate(ticker_configs)]
        outcomes = await asyncio.gather(*tasks)

        # 汇总结果（用列表收集，避免同名 ticker 覆盖）
        result_list = []
        errors = {}
        for outcome in outcomes:
            ticker = outcome["ticker"]
            if outcome["result"]:
                result_list.append({"ticker": ticker, "result": outcome["result"]})
                # 保存单标的結果到数据库
                self.task_manager.result_store.save(ResultRecord(
                    result_id=None,
                    task_id=task_id,
                    ticker=ticker,
                    result_type="single_stock",
                    data=json.dumps(outcome["result"], ensure_ascii=False, default=str),
                ))
            if outcome["error"]:
                errors[ticker] = outcome["error"]

        # 生成汇总
        summary = self._build_summary(task_id, [tc.ticker for tc in ticker_configs],
                                       ticker_configs[0].trade_date, result_list, errors)

        # 保存汇总结果
        self.task_manager.result_store.save(ResultRecord(
            result_id=None,
            task_id=task_id,
            ticker=None,
            result_type="summary",
            data=json.dumps(summary, ensure_ascii=False, default=str),
        ))

        await self.task_manager.emit_progress(task_id, {
            "type": "task_complete",
            "task_id": task_id,
            "summary": {
                "total": total,
                "successful": len(result_list),
                "failed": len(errors),
            },
        })

        return summary

    async def run_serial_analysis(
        self,
        task_id: str,
        tickers: list[str],
        trade_date: str,
        config: AnalysisConfig,
    ) -> dict:
        """
        串行执行多只股票的分析（兼容旧模式）
        """
        from web.services.analysis_service import _run_analysis_subprocess
        config_dict = config.to_dict()
        selected_analysts = config.selected_analysts
        total = len(tickers)
        results = []  # list of {"ticker": str, "result": dict}
        errors = {}

        for i, ticker in enumerate(tickers):
            if self.task_manager.is_cancelled(task_id):
                raise RuntimeError("任务已取消")

            await self.task_manager.emit_progress(task_id, {
                "type": "ticker_start",
                "ticker": ticker,
                "progress": {"completed": i, "total": total},
            })
            self.task_manager.update_progress(task_id, {
                "completed": i,
                "total": total,
                "current_ticker": ticker,
            })

            progress_queue = multiprocessing.Queue()
            cancel_event = multiprocessing.Event()
            self.task_manager._progress_queues[f"{task_id}_{ticker}"] = progress_queue
            self.task_manager._cancel_flags[f"{task_id}_{ticker}"] = cancel_event

            process = multiprocessing.Process(
                target=_run_analysis_subprocess,
                args=(ticker, trade_date, config_dict, selected_analysts,
                      progress_queue, cancel_event),
                daemon=True,
            )
            process.start()

            ticker_result = None
            loop = asyncio.get_event_loop()

            try:
                while True:
                    if self.task_manager.is_cancelled(task_id):
                        process.terminate()
                        raise RuntimeError("任务已取消")

                    try:
                        event = await loop.run_in_executor(
                            None, progress_queue.get, True, 1.0
                        )
                    except Exception:
                        if not process.is_alive():
                            break
                        continue

                    await self.task_manager.emit_progress(task_id, {
                        **event,
                        "progress": {"completed": i, "total": total},
                    })

                    if event["type"] == "done":
                        ticker_result = event["result"]
                        break
                    elif event["type"] == "error":
                        raise RuntimeError(event.get("error", "未知错误"))

            except RuntimeError as e:
                errors[ticker] = str(e)
                await self.task_manager.emit_progress(task_id, {
                    "type": "ticker_error",
                    "ticker": ticker,
                    "error": str(e),
                    "progress": {"completed": i + 1, "total": total},
                })
                if config.fail_fast:
                    raise
                continue
            finally:
                if process.is_alive():
                    process.join(timeout=10)
                    if process.is_alive():
                        process.kill()

            if ticker_result:
                results.append({"ticker": ticker, "result": ticker_result})
                self.task_manager.result_store.save(ResultRecord(
                    result_id=None,
                    task_id=task_id,
                    ticker=ticker,
                    result_type="single_stock",
                    data=json.dumps(ticker_result, ensure_ascii=False, default=str),
                ))
                await self.task_manager.emit_progress(task_id, {
                    "type": "ticker_complete",
                    "ticker": ticker,
                    "signal": ticker_result.get("signal", "UNKNOWN"),
                    "progress": {"completed": i + 1, "total": total},
                })

        summary = self._build_summary(task_id, tickers, trade_date, results, errors, config.deep_think_llm)
        self.task_manager.result_store.save(ResultRecord(
            result_id=None,
            task_id=task_id,
            ticker=None,
            result_type="summary",
            data=json.dumps(summary, ensure_ascii=False, default=str),
        ))
        await self.task_manager.emit_progress(task_id, {
            "type": "task_complete",
            "task_id": task_id,
            "summary": {"total": total, "successful": len(results), "failed": len(errors)},
        })
        return summary

    def _build_summary(
        self,
        task_id: str,
        tickers: list[str],
        trade_date: str,
        results: list,
        errors: dict,
        model_name: str | None = None,
    ) -> dict:
        """构建多股票分析汇总

        Args:
            results: list of {"ticker": str, "result": dict} (支持同名 ticker)
        """
        signal_order = {"BUY": 0, "HOLD": 1, "SELL": 2}
        ranked = sorted(
            results,
            key=lambda x: signal_order.get(x["result"].get("signal", "HOLD"), 1)
        )

        summary_table = []
        for item in ranked:
            ticker = item["ticker"]
            result = item["result"]
            state = result.get("final_state", {})
            summary_table.append({
                "ticker": ticker,
                "signal": result.get("signal", "UNKNOWN"),
                "has_fundamentals": bool(state.get("fundamentals_report")),
                "has_technical": bool(state.get("market_report")),
                "trade_decision": (state.get("final_trade_decision") or "")[:200],
            })

        return {
            "task_id": task_id,
            "trade_date": trade_date,
            "model_name": model_name,
            "total_tickers": len(tickers),
            "successful": len(results),
            "failed": len(errors),
            "errors": errors,
            "summary_table": summary_table,
            "ranking": [item["ticker"] for item in summary_table],
        }
