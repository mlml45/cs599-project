"""模式二：多股票对比分析 + 组合投资服务

执行流程：
阶段一：逐标的运行原生单股票分析（子进程隔离）
阶段二：运行跨股票新增 Agent（进程内纯 LLM 调用）
阶段三：存储并返回完整结果
"""

import asyncio
import json
import multiprocessing
import os
import sys
from typing import Optional

from langchain_openai import ChatOpenAI

from web.config import AnalysisConfig
from web.services.task_manager import TaskManager
from web.services.analysis_service import _run_analysis_subprocess, _serialize_state
from web.multi_stock.cross_stock_analyst import create_cross_stock_analyst
from web.multi_stock.quantitative_comparator import create_quantitative_comparator
from web.multi_stock.debate_coordinator import run_multi_debate
from web.multi_stock.deterministic_weighting import extract_report_score
from web.multi_stock.portfolio_optimizer import create_portfolio_optimizer
from web.multi_stock.portfolio_risk_manager import create_portfolio_risk_manager
from web.storage.models import ResultRecord


class ComparativeService:
    """多股票对比分析 + 组合投资服务"""

    def __init__(self, task_manager: TaskManager):
        self.task_manager = task_manager

    async def run_comparative(
        self,
        task_id: str,
        tickers: list[str],
        trade_date: str,
        config: AnalysisConfig,
    ) -> dict:
        """
        执行模式二完整流程
        """
        # ============ 阶段一：逐标的运行原生单股票分析 ============
        await self.task_manager.emit_progress(task_id, {
            "type": "phase_start", "phase": "single_stock_analysis",
            "message": "阶段一：开始逐标的深度分析",
        })

        single_stock_results = await self._run_all_single_stock(
            task_id, tickers, trade_date, config
        )

        await self.task_manager.emit_progress(task_id, {
            "type": "phase_complete", "phase": "single_stock_analysis",
            "message": f"阶段一完成，成功分析 {len(single_stock_results)}/{len(tickers)} 只标的",
        })

        # ============ 阶段二：运行跨股票新增 Agent ============
        await self.task_manager.emit_progress(task_id, {
            "type": "phase_start", "phase": "cross_stock_analysis",
            "message": "阶段二：开始跨股票对比分析",
        })

        cross_stock_result = await self._run_cross_stock_agents(
            task_id, tickers, trade_date, single_stock_results, config
        )

        await self.task_manager.emit_progress(task_id, {
            "type": "phase_complete", "phase": "cross_stock_analysis",
            "message": "阶段二完成，跨股票分析结束",
        })

        # ============ 阶段三：组装最终结果 ============
        final_result = {
            "task_id": task_id,
            "task_type": "comparative",
            "trade_date": trade_date,
            "tickers": tickers,
            "model_name": config.deep_think_llm,
            "single_stock_results": single_stock_results,
            **cross_stock_result,
        }

        # 保存单标的結果
        for ticker, result in single_stock_results.items():
            self.task_manager.result_store.save(ResultRecord(
                result_id=None, task_id=task_id, ticker=ticker,
                result_type="single_stock",
                data=json.dumps(result, ensure_ascii=False, default=str),
            ))

        # 保存组合方案
        self.task_manager.result_store.save(ResultRecord(
            result_id=None, task_id=task_id, ticker=None,
            result_type="portfolio",
            data=json.dumps(cross_stock_result, ensure_ascii=False, default=str),
        ))

        # 保存汇总
        self.task_manager.result_store.save(ResultRecord(
            result_id=None, task_id=task_id, ticker=None,
            result_type="summary",
            data=json.dumps({
                "tickers": tickers,
                "model_name": config.deep_think_llm,
                "weights": cross_stock_result.get("adjusted_weights",
                           cross_stock_result.get("weights", {})),
                "deterministic_weights": cross_stock_result.get("deterministic_weights", {}),
                "risk_adjusted_weights": cross_stock_result.get("risk_adjusted_weights", {}),
                "ranking": cross_stock_result.get("investment_ranking", "")[:500],
                "successful": len(single_stock_results),
                "total": len(tickers),
            }, ensure_ascii=False, default=str),
        ))

        await self.task_manager.emit_progress(task_id, {
            "type": "task_complete", "task_id": task_id,
        })

        return final_result

    async def _run_all_single_stock(
        self,
        task_id: str,
        tickers: list[str],
        trade_date: str,
        config: AnalysisConfig,
    ) -> dict:
        """逐标的运行原生单股票分析（串行，复用模式一的子进程机制）"""
        config_dict = config.to_dict()
        selected_analysts = config.selected_analysts
        results = {}
        total = len(tickers)

        for i, ticker in enumerate(tickers):
            if self.task_manager.is_cancelled(task_id):
                raise RuntimeError("任务已取消")

            await self.task_manager.emit_progress(task_id, {
                "type": "ticker_start", "ticker": ticker,
                "progress": {"completed": i, "total": total},
            })

            progress_queue = multiprocessing.Queue()
            cancel_event = multiprocessing.Event()

            process = multiprocessing.Process(
                target=_run_analysis_subprocess,
                args=(ticker, trade_date, config_dict, selected_analysts,
                      progress_queue, cancel_event),
                daemon=True,
            )
            process.start()

            # 收集结果
            ticker_result = None
            loop = asyncio.get_event_loop()

            try:
                while True:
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
                await self.task_manager.emit_progress(task_id, {
                    "type": "ticker_error", "ticker": ticker, "error": str(e),
                })
                continue
            finally:
                if process.is_alive():
                    process.join(timeout=10)
                    if process.is_alive():
                        process.kill()

            if ticker_result:
                results[ticker] = ticker_result
                await self.task_manager.emit_progress(task_id, {
                    "type": "ticker_complete", "ticker": ticker,
                    "signal": ticker_result.get("signal", "UNKNOWN"),
                    "progress": {"completed": i + 1, "total": total},
                })

        return results

    async def _run_cross_stock_agents(
        self,
        task_id: str,
        tickers: list[str],
        trade_date: str,
        single_stock_results: dict,
        config: AnalysisConfig,
    ) -> dict:
        """运行跨股票新增 Agent 流水线（进程内，纯 LLM 调用）"""

        # 创建 LLM（在当前进程中使用，不需要子进程隔离）
        llm = self._create_llm(config)

        # 从单股分析结果中提取分析师评分，算平均分
        stock_scores = {}
        for ticker, result in single_stock_results.items():
            final_state = result.get("final_state", {}) or {}
            scores = []
            for field in ("market_report", "news_report", "sentiment_report", "fundamentals_report"):
                report = str(final_state.get(field, "") or "")
                s = extract_report_score(report)
                if s != 5.0 or report.strip():  # 有报告内容才纳入
                    scores.append(s)
            stock_scores[ticker] = round(sum(scores) / len(scores), 1) if scores else 5.0

        # 初始化状态
        state = {
            "tickers": tickers,
            "trade_date": trade_date,
            "single_stock_results": single_stock_results,
            "multi_debate_history": "",
            "stock_scores": stock_scores,
        }

        # 步骤 2a：跨股票行业对标分析师
        await self.task_manager.emit_progress(task_id, {
            "type": "agent_start", "agent": "cross_stock_analyst",
        })
        cross_analyst = create_cross_stock_analyst(llm)
        state.update(cross_analyst(state))
        await self.task_manager.emit_progress(task_id, {
            "type": "agent_complete", "agent": "cross_stock_analyst",
        })

        # 步骤 2b：量化比价评分
        await self.task_manager.emit_progress(task_id, {
            "type": "agent_start", "agent": "quantitative_comparator",
        })
        quant_comparator = create_quantitative_comparator(llm)
        state.update(quant_comparator(state))
        await self.task_manager.emit_progress(task_id, {
            "type": "agent_complete", "agent": "quantitative_comparator",
        })

        # 步骤 2c：多标的多空辩论
        await self.task_manager.emit_progress(task_id, {
            "type": "agent_start", "agent": "debate",
        })
        state = run_multi_debate(
            llm, state,
            max_rounds=config.max_cross_debate_rounds,
        )
        await self.task_manager.emit_progress(task_id, {
            "type": "agent_complete", "agent": "debate",
        })

        # 步骤 2d：组合权重分配
        await self.task_manager.emit_progress(task_id, {
            "type": "agent_start", "agent": "portfolio_optimizer",
        })
        optimizer = create_portfolio_optimizer(llm, {
            "max_single_position_pct": config.max_single_position_pct,
            "min_position_pct": config.min_position_pct,
            "portfolio_risk_tolerance": config.portfolio_risk_tolerance,
        })
        state.update(optimizer(state))
        await self.task_manager.emit_progress(task_id, {
            "type": "agent_complete", "agent": "portfolio_optimizer",
        })

        # 步骤 2e：组合风控
        await self.task_manager.emit_progress(task_id, {
            "type": "agent_start", "agent": "portfolio_risk_manager",
        })
        risk_manager = create_portfolio_risk_manager(llm, {
            "max_single_position_pct": config.max_single_position_pct,
            "min_position_pct": config.min_position_pct,
        })
        state.update(risk_manager(state))
        await self.task_manager.emit_progress(task_id, {
            "type": "agent_complete", "agent": "portfolio_risk_manager",
        })

        # 返回跨股票分析结果
        return {
            "industry_comparison_report": state.get("industry_comparison_report", ""),
            "quantitative_scores": state.get("quantitative_scores", ""),
            "investment_ranking": state.get("investment_ranking", ""),
            "debate_summary": state.get("debate_summary", ""),
            "multi_debate_history": state.get("multi_debate_history", ""),
            "initial_portfolio_weights": state.get("initial_portfolio_weights", ""),
            "deterministic_scorecards": state.get("deterministic_scorecards", {}),
            "deterministic_raw_scores": state.get("deterministic_raw_scores", {}),
            "deterministic_weights": state.get("deterministic_weights", {}),
            "risk_adjusted_weights": state.get("risk_adjusted_weights", {}),
            "weights": state.get("weights", {}),
            "portfolio_risk_report": state.get("portfolio_risk_report", ""),
            "final_portfolio_plan": state.get("final_portfolio_plan", ""),
            "adjusted_weights": state.get("adjusted_weights", {}),
        }

    def _create_llm(self, config: AnalysisConfig):
        provider = config.llm_provider

        if provider in ("openai", "ollama", "openrouter", "zhipu", "deepseek", "qwen", "moonshot", "minimax"):
            return ChatOpenAI(
                model=config.deep_think_llm,
                api_key=config.api_key or config.resolve_api_key() or "dummy",
                base_url=config.backend_url or config.resolve_backend_url(),
                request_timeout=120,
            )
        elif provider == "anthropic":
            try:
                from langchain_anthropic import ChatAnthropic
                return ChatAnthropic(
                    model=config.deep_think_llm,
                    api_key=config.api_key,
                    timeout=120,
                )
            except ImportError:
                return ChatOpenAI(
                    model=config.deep_think_llm,
                    api_key=config.api_key or config.resolve_api_key() or "dummy",
                    base_url=config.backend_url or config.resolve_backend_url(),
                    request_timeout=120,
                )
        elif provider == "google":
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
                return ChatGoogleGenerativeAI(
                    model=config.deep_think_llm,
                    google_api_key=config.api_key,
                )
            except ImportError:
                return ChatOpenAI(
                    model=config.deep_think_llm,
                    api_key=config.api_key or config.resolve_api_key() or "dummy",
                    base_url=config.backend_url or config.resolve_backend_url(),
                    request_timeout=120,
                )
        else:
            return ChatOpenAI(
                model=config.deep_think_llm,
                api_key=config.api_key or config.resolve_api_key() or "dummy",
                base_url=config.backend_url or config.resolve_backend_url(),
                request_timeout=120,
            )
