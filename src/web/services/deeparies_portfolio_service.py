"""DeepAries portfolio task service.

Runs DeepAries as an independent portfolio method line:
data preparation -> training -> inference -> result persistence.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
from dataclasses import dataclass

import pandas as pd

from web.services.deeparies_service import DeepAriesService
from web.services.gat_portfolio import generate_weight_pie_chart
from web.services.task_manager import TaskManager
from web.storage.models import ResultRecord

logger = logging.getLogger(__name__)

TOTAL_CAPITAL = 10_000_000


@dataclass
class DeepAriesTaskConfig:
    train_epochs: int = 1
    use_gpu: bool = True
    model: str = "iTransformer"
    horizons: tuple[int, int, int] = (1, 5, 20)
    seq_len: int = 20
    label_len: int = 5
    force_download: bool = False


class DeepAriesPortfolioService:
    """Independent task wrapper for DeepAries."""

    def __init__(self, task_manager: TaskManager):
        self.task_manager = task_manager
        self.service = DeepAriesService()

    async def run(
        self,
        task_id: str,
        tickers: list[str],
        start_date: str,
        end_date: str,
        trade_date: str,
        config,
    ) -> dict:
        runtime = self._parse_runtime_config(config)
        market_name = self._build_market_name(tickers, start_date, end_date)

        await self.task_manager.emit_progress(task_id, {
            "type": "phase_start",
            "phase": "deeparies_prepare",
            "message": "DeepAries: preparing dataset",
        })
        prep_result = await asyncio.to_thread(
            self.service.prepare_market_data,
            market_name,
            tickers,
            start_date,
            end_date,
            0.1,
            runtime.force_download,
            os.path.join(self.service.paths.project_root, "test_data"),
        )
        split_cfg = self._compute_splits(
            processed_csv=prep_result["processed_csv"],
            seq_len=runtime.seq_len,
            pred_len=max(runtime.horizons),
        )
        await self.task_manager.emit_progress(task_id, {
            "type": "phase_complete",
            "phase": "deeparies_prepare",
            "message": f"Dataset ready: {prep_result['num_tickers']} tickers, {prep_result['num_rows']} rows",
        })

        await self.task_manager.emit_progress(task_id, {
            "type": "phase_start",
            "phase": "deeparies_train",
            "message": f"DeepAries: training {runtime.model} for {runtime.train_epochs} epoch(s)",
        })
        train_result = await asyncio.to_thread(
            self.service.train_model,
            market_name,
            data_type="general",
            model=runtime.model,
            horizons=runtime.horizons,
            seq_len=runtime.seq_len,
            label_len=runtime.label_len,
            train_epochs=runtime.train_epochs,
            valid_year=split_cfg["valid_year"],
            test_year=split_cfg["test_year"],
            num_stocks=len(tickers),
            use_gpu=runtime.use_gpu,
        )
        await self.task_manager.emit_progress(task_id, {
            "type": "phase_complete",
            "phase": "deeparies_train",
            "message": f"Training finished, checkpoint: {train_result['setting']}",
        })

        await self.task_manager.emit_progress(task_id, {
            "type": "phase_start",
            "phase": "deeparies_predict",
            "message": "DeepAries: inferring portfolio weights",
        })
        predict_result = await asyncio.to_thread(
            self.service.predict_portfolio,
            market_name,
            data_type="general",
            model=runtime.model,
            horizons=runtime.horizons,
            seq_len=runtime.seq_len,
            label_len=runtime.label_len,
            valid_year=split_cfg["valid_year"],
            test_year=split_cfg["test_year"],
            num_stocks=len(tickers),
            checkpoint_dir=train_result["setting"],
            use_gpu=runtime.use_gpu,
        )
        await self.task_manager.emit_progress(task_id, {
            "type": "phase_complete",
            "phase": "deeparies_predict",
            "message": f"Inference ready, selected rebalance horizon: {predict_result['selected_horizon_days']} days",
        })

        final_weights = dict(predict_result["weights"])
        ranking = list(predict_result.get("ranking", []))
        weight_scores = {item["ticker"]: float(item.get("score", 0.0)) for item in ranking}
        pie_chart = generate_weight_pie_chart(final_weights, "DeepAries Portfolio")
        summary_report = self._build_summary_report(
            tickers=tickers,
            trade_date=trade_date,
            start_date=start_date,
            end_date=end_date,
            predict_result=predict_result,
            train_result=train_result,
            split_cfg=split_cfg,
        )
        risk_report = self._build_risk_report(predict_result)

        final_result = {
            "task_id": task_id,
            "task_type": "deeparies_portfolio",
            "tickers": tickers,
            "start_date": start_date,
            "end_date": end_date,
            "trade_date": trade_date,
            "target_prediction_date": end_date,
            "model_name": runtime.model,
            "initial_weights": dict(final_weights),
            "final_weights": dict(final_weights),
            "initial_pie": pie_chart,
            "final_pie": pie_chart,
            "summary_report": summary_report,
            "risk_report": risk_report,
            "stock_scores": weight_scores,
            "tech_scores": {item["ticker"]: float(item.get("weight", 0.0)) for item in ranking},
            "stock_reports": {},
            "debate_history": "",
            "debate_summary": "",
            "trading_plans": {},
            "total_capital": TOTAL_CAPITAL,
            "method": "deeparies",
            "method_label": "DeepAries RL dynamic rebalancing",
            "selected_horizon_days": predict_result["selected_horizon_days"],
            "selected_horizon_index": predict_result["selected_horizon_index"],
            "checkpoint_dir": predict_result["checkpoint_dir"],
            "training_market": market_name,
            "backtest_metrics": predict_result["backtest_metrics"],
            "all_rounds": [
                {
                    "round": 1,
                    "weights": dict(final_weights),
                    "pie_chart": pie_chart,
                    "debate_summary": "",
                }
            ],
        }

        self.task_manager.result_store.save(ResultRecord(
            result_id=None,
            task_id=task_id,
            ticker=None,
            result_type="portfolio",
            data=json.dumps(final_result, ensure_ascii=False, default=str),
        ))
        self.task_manager.result_store.save(ResultRecord(
            result_id=None,
            task_id=task_id,
            ticker=None,
            result_type="summary",
            data=json.dumps({
                "tickers": tickers,
                "start_date": start_date,
                "end_date": end_date,
                "model_name": runtime.model,
                "final_weights": final_weights,
                "initial_weights": final_weights,
                "total_capital": TOTAL_CAPITAL,
                "method": "deeparies",
                "method_label": "DeepAries RL dynamic rebalancing",
                "selected_horizon_days": predict_result["selected_horizon_days"],
            }, ensure_ascii=False, default=str),
        ))

        await self.task_manager.emit_progress(task_id, {
            "type": "task_complete",
            "task_id": task_id,
            "message": f"DeepAries completed, rebalance horizon {predict_result['selected_horizon_days']} days",
        })
        return final_result

    @staticmethod
    def _parse_runtime_config(config) -> DeepAriesTaskConfig:
        return DeepAriesTaskConfig(
            train_epochs=int(getattr(config, "deeparies_train_epochs", 1)),
            use_gpu=bool(getattr(config, "deeparies_use_gpu", True)),
            model=str(getattr(config, "deeparies_model", "iTransformer")),
            horizons=tuple(getattr(config, "deeparies_horizons", [1, 5, 20])),
            seq_len=int(getattr(config, "deeparies_seq_len", 20)),
            label_len=int(getattr(config, "deeparies_label_len", 5)),
            force_download=bool(getattr(config, "deeparies_force_download", False)),
        )

    @staticmethod
    def _build_market_name(tickers: list[str], start_date: str, end_date: str) -> str:
        payload = "|".join(sorted(tickers)) + f"|{start_date}|{end_date}"
        digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:10]
        return f"deeparies_{digest}"

    @staticmethod
    def _compute_splits(
        *,
        processed_csv: str,
        seq_len: int,
        pred_len: int,
    ) -> dict[str, str]:
        df = pd.read_csv(processed_csv, usecols=["date"])
        unique_dates = sorted(pd.to_datetime(df["date"]).dt.normalize().drop_duplicates().tolist())
        effective_window = seq_len + pred_len + pred_len
        min_train = effective_window
        min_val = effective_window
        min_test = effective_window
        min_total = min_train + min_val + min_test

        if len(unique_dates) < min_total:
            raise ValueError(
                "DeepAries data window is too short for training/validation/test splits. "
                f"Need at least {min_total} trading days, got {len(unique_dates)}. "
                "Please choose a longer date range."
            )

        total_dates = len(unique_dates)
        remaining = total_dates - min_total
        extra_test = remaining // 6
        extra_val = remaining // 6
        test_len = min_test + extra_test
        val_len = min_val + extra_val

        test_start_idx = total_dates - test_len
        valid_start_idx = test_start_idx - val_len
        valid_ts = pd.Timestamp(unique_dates[valid_start_idx])
        test_ts = pd.Timestamp(unique_dates[test_start_idx])
        return {
            "valid_year": valid_ts.strftime("%Y-%m-%d"),
            "test_year": test_ts.strftime("%Y-%m-%d"),
        }

    @staticmethod
    def _build_summary_report(
        *,
        tickers: list[str],
        trade_date: str,
        start_date: str,
        end_date: str,
        predict_result: dict,
        train_result: dict,
        split_cfg: dict[str, str],
    ) -> str:
        metrics = predict_result["backtest_metrics"]
        lines = [
            "## DeepAries 模型输出摘要",
            f"- 股票池：{', '.join(tickers)}",
            f"- 数据区间：{start_date} 至 {end_date}",
            f"- 决策日期：{trade_date}",
            f"- 选中调仓周期：{predict_result['selected_horizon_days']} 个交易日",
            f"- 训练切分：训练集 < {split_cfg['valid_year']}，验证集 < {split_cfg['test_year']}，测试集 >= {split_cfg['test_year']}",
            f"- 回测期末净值：{metrics['final_portfolio_value']:.4f}",
            f"- 区间收益率：{metrics['total_return'] * 100:.2f}%",
            f"- 年化收益率：{metrics['annualized_return'] * 100:.2f}%",
            f"- 最大回撤：{metrics['max_drawdown'] * 100:.2f}%",
            f"- 模型检查点：{train_result['setting']}",
            "",
            "### 标的排序",
        ]
        for item in predict_result.get("ranking", []):
            lines.append(
                f"- {item['ticker']}：建议权重 {item['weight'] * 100:.2f}%，模型评分 {item['score']:.4f}"
            )
        return "\n".join(lines)

    @staticmethod
    def _build_risk_report(predict_result: dict) -> str:
        metrics = predict_result["backtest_metrics"]
        return "\n".join(
            [
                "## DeepAries 回测风险概览",
                f"- 调仓周期：{predict_result['selected_horizon_days']} 个交易日",
                f"- 回测期末净值：{metrics['final_portfolio_value']:.4f}",
                f"- 区间收益率：{metrics['total_return'] * 100:.2f}%",
                f"- 年化收益率：{metrics['annualized_return'] * 100:.2f}%",
                f"- 最大回撤：{metrics['max_drawdown'] * 100:.2f}%",
            ]
        )
