"""Portfolio optimization service for analyst-based multi-stock workflows."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
from typing import Optional

import numpy as np
from langchain_openai import ChatOpenAI

from web.config import AnalysisConfig
from web.multi_stock.deterministic_weighting import (
    DEFAULT_COMPONENT_WEIGHTS,
    build_temperature_grid,
    extract_report_score,
    temperature_strategy_label,
    temperature_strategy_name,
)
from web.multi_stock.portfolio_analysts import run_portfolio_analysis
from web.multi_stock.portfolio_debate import run_portfolio_debate
from web.multi_stock.portfolio_risk import run_portfolio_risk_check
from web.multi_stock.portfolio_trader import generate_portfolio_trading_plans
from web.services.gat_portfolio import generate_weight_pie_chart, get_stock_names, load_stock_data
from web.services.report_utils import prepend_model_header
from web.services.task_manager import TaskManager
from web.storage.models import ResultRecord

logger = logging.getLogger(__name__)

TOTAL_CAPITAL = 10_000_000
DEFAULT_SOFTMAX_TEMPERATURE = 1.0


class PortfolioOptimizerService:
    """Run analyst-driven portfolio optimization with temperature scanning."""

    def __init__(self, task_manager: TaskManager):
        self.task_manager = task_manager

    async def run_portfolio_optimization(
        self,
        task_id: str,
        tickers: list[str],
        start_date: str,
        end_date: str,
        trade_date: str,
        target_prediction_date: str,
        config: AnalysisConfig,
        data_dir: Optional[str] = None,
    ) -> dict:
        data_dir = data_dir or os.path.join(
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
            "test_data",
        )

        llm = self._create_llm(config)
        model_name = getattr(config, "deep_think_llm", None)

        await self.task_manager.emit_progress(task_id, {
            "type": "phase_start",
            "phase": "data_loading",
            "message": "Stage 0: 加载股票数据并计算技术基础指标...",
        })

        dfs = await asyncio.to_thread(self._load_data, tickers, data_dir, start_date, end_date)
        stock_names = get_stock_names(tickers, data_dir)

        await self.task_manager.emit_progress(task_id, {
            "type": "phase_complete",
            "phase": "data_loading",
            "message": f"数据加载完成，{len(tickers)} 只股票已准备就绪。",
        })

        await self.task_manager.emit_progress(task_id, {
            "type": "phase_start",
            "phase": "analysts",
            "message": f"Stage 1: 为 {len(tickers)} 只股票生成四类分析师报告...",
        })

        stocks_data = self._build_stocks_data(tickers, dfs)

        def _on_analyst_progress(idx, total, ticker, scores):
            avg = sum(scores) / len(scores) if scores else 0
            cn = stock_names.get(ticker, "")
            name = f"{cn}({ticker})" if cn else ticker
            asyncio.create_task(self.task_manager.emit_progress(task_id, {
                "type": "agent_complete",
                "agent": "analyst",
                "message": f"[{idx}/{total}] {name} 分析完成，评分: {avg:.1f}",
            }))

        analysis_result = await asyncio.to_thread(
            run_portfolio_analysis, llm, tickers, stocks_data, stock_names, trade_date,
            on_progress=_on_analyst_progress,
        )

        summary_report = prepend_model_header(analysis_result["summary_report"], model_name)
        stock_reports = {
            ticker: {
                key: prepend_model_header(text, model_name)
                for key, text in reports.items()
            }
            for ticker, reports in analysis_result["stock_reports"].items()
        }
        stock_scores = analysis_result.get("stock_scores", {})
        deterministic_scorecards = self._build_scorecards(stock_reports, stock_scores)
        deterministic_raw_scores = {
            ticker: float(scorecard.get("final_score", stock_scores.get(ticker, 5.0)))
            for ticker, scorecard in deterministic_scorecards.items()
        }

        await self.task_manager.emit_progress(task_id, {
            "type": "phase_start",
            "phase": "temperature_scan",
            "message": "Stage 1.5: 生成三档 temperature 候选组合并跑完整流程...",
        })

        selected_temperature = float(
            getattr(config, "weight_softmax_temperature", DEFAULT_SOFTMAX_TEMPERATURE)
        )
        temperature_candidates = build_temperature_grid(selected_temperature)
        weight_candidates = {
            temperature_strategy_name(temp): self._compute_weights(
                tickers,
                deterministic_raw_scores,
                temperature=temp,
                max_weight=float(getattr(config, "max_single_position_pct", 0.55)),
                min_weight=float(getattr(config, "min_position_pct", 0.02)),
            )
            for temp in temperature_candidates
        }
        candidate_strategy_reports = await asyncio.to_thread(
            self._build_candidate_strategy_reports,
            llm,
            tickers,
            weight_candidates,
            trade_date,
            target_prediction_date,
            summary_report,
            stock_reports,
            stocks_data,
            stock_names,
        )

        selected_strategy = temperature_strategy_name(selected_temperature)
        if selected_strategy not in weight_candidates and weight_candidates:
            selected_strategy = min(
                weight_candidates.keys(),
                key=lambda name: abs(self._parse_temperature_name(name) - selected_temperature),
            )
        selected_params = self._parse_strategy_name(selected_strategy)
        current_weights = dict(weight_candidates.get(selected_strategy, {}))
        initial_pie = generate_weight_pie_chart(current_weights, "Initial Weights", round_num=0)

        logger.info("分析师评分: %s", stock_scores)
        logger.info("温度候选: %s", temperature_candidates)
        logger.info("默认主策略: %s | %s", selected_strategy, selected_params)
        logger.info("初始权重: %s", current_weights)

        await self.task_manager.emit_progress(task_id, {
            "type": "phase_complete",
            "phase": "analysts",
            "message": (
                f"分析师阶段完成 | 评分: {', '.join(f'{t}={s:.1f}' for t, s in stock_scores.items())} | "
                f"主组合权重: {self._fmt_weights(current_weights)}"
            ),
            "data": {
                "weights": current_weights,
                "pie_chart": initial_pie,
                "summary_report": summary_report[:500],
                "stock_scores": stock_scores,
                "deterministic_raw_scores": deterministic_raw_scores,
                "temperature_candidates": temperature_candidates,
                "deterministic_scorecards": deterministic_scorecards,
            },
        })

        await self.task_manager.emit_progress(task_id, {
            "type": "phase_complete",
            "phase": "temperature_scan",
            "message": (
                f"候选组合生成完成 | temperature={selected_params['temperature']:.2f}"
            ),
            "data": {
                "selected_strategy": selected_strategy,
                "selected_params": selected_params,
                "candidate_count": len(candidate_strategy_reports),
            },
        })

        stocks_info = self._build_stocks_info(tickers, dfs, current_weights)

        await self.task_manager.emit_progress(task_id, {
            "type": "agent_start",
            "agent": "debate",
            "message": "多空辩论中...",
        })
        debate_result = await asyncio.to_thread(
            run_portfolio_debate,
            llm,
            tickers,
            current_weights,
            stocks_info,
            None,
        )
        await self.task_manager.emit_progress(task_id, {
            "type": "agent_complete",
            "agent": "debate",
            "message": "辩论完成",
        })

        await self.task_manager.emit_progress(task_id, {
            "type": "agent_start",
            "agent": "trader",
            "message": "交易员生成执行方案...",
        })
        trading_plans = await asyncio.to_thread(
            generate_portfolio_trading_plans,
            llm,
            tickers,
            current_weights,
            trade_date,
            target_prediction_date,
            debate_result["debate_summary"],
            stocks_data,
            None,
            None,
            TOTAL_CAPITAL,
            stock_names,
        )
        await self.task_manager.emit_progress(task_id, {
            "type": "agent_complete",
            "agent": "trader",
            "message": "交易方案完成",
        })

        await self.task_manager.emit_progress(task_id, {
            "type": "agent_start",
            "agent": "risk_management",
            "message": "风控校验中...",
        })
        risk_result = await asyncio.to_thread(
            run_portfolio_risk_check,
            llm,
            tickers,
            current_weights,
            trading_plans,
            None,
            max_weight=0.55,
            min_weight=0.02,
        )
        adjusted_weights = risk_result["adjusted_weights"]
        risk_report = risk_result.get("risk_report", "")
        await self.task_manager.emit_progress(task_id, {
            "type": "agent_complete",
            "agent": "risk_management",
            "message": f"风控完成，最终权重: {self._fmt_weights(adjusted_weights)}",
        })

        final_pie = generate_weight_pie_chart(adjusted_weights, "Final Weights", round_num=1)
        serializable_strategy_reports = {
            name: {
                "name": report.get("name", name),
                "label": report.get("label", name),
                "params": report.get("params", {}),
                "weights": report.get("weights", {}),
                "pie_chart": report.get("pie_chart", ""),
                "summary_report": report.get("summary_report", ""),
                "stock_reports": report.get("stock_reports", {}),
                "signals": report.get("signals", {}),
                "analysis_summary": report.get("analysis_summary", ""),
                "summary": report.get("summary", ""),
                "debate_summary": report.get("debate_summary", ""),
                "debate_history": report.get("debate_history", ""),
                "trading_plans": report.get("trading_plans", {}),
                "risk_report": report.get("risk_report", ""),
                "risk_adjusted_weights": report.get("risk_adjusted_weights", {}),
            }
            for name, report in candidate_strategy_reports.items()
        }

        final_result = {
            "task_id": task_id,
            "task_type": "portfolio_optimization",
            "tickers": tickers,
            "start_date": start_date,
            "end_date": end_date,
            "trade_date": trade_date,
            "target_prediction_date": target_prediction_date,
            "model_name": model_name,
            "initial_weights": dict(current_weights),
            "final_weights": adjusted_weights,
            "summary_report": summary_report,
            "stock_reports": {t: {k: v for k, v in r.items()} for t, r in stock_reports.items()},
            "stock_scores": stock_scores,
            "deterministic_scorecards": deterministic_scorecards,
            "deterministic_raw_scores": deterministic_raw_scores,
            "debate_history": debate_result.get("debate_history", ""),
            "debate_summary": debate_result.get("debate_summary", ""),
            "trading_plans": trading_plans,
            "risk_report": prepend_model_header(risk_report, model_name),
            "initial_pie": initial_pie,
            "final_pie": final_pie,
            "total_capital": TOTAL_CAPITAL,
            "method": "analyst_temperature_scan",
            "method_label": "四类分析师评分 + 三档Temperature扫描 + 辩论/交易员/风控",
            "weight_scan": {
                "selected_strategy": selected_strategy,
                "selected_params": selected_params,
                "selected_weights": current_weights,
                "candidate_count": len(weight_candidates),
                "strategies": weight_candidates,
                "strategy_reports": serializable_strategy_reports,
                "backtest": None,
                "top_ranked": [],
            },
        }

        await self.task_manager.emit_progress(task_id, {
            "type": "task_complete",
            "task_id": task_id,
            "message": f"分析完成，最终权重: {self._fmt_weights(adjusted_weights)}",
        })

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
                "model_name": model_name,
                "final_weights": adjusted_weights,
                "initial_weights": dict(current_weights),
                "total_capital": TOTAL_CAPITAL,
                "method": "analyst_temperature_scan",
                "method_label": "四类分析师评分 + 三档Temperature扫描 + 辩论/交易员/风控",
                "weight_scan": {
                    "selected_strategy": selected_strategy,
                    "selected_params": selected_params,
                    "candidate_count": len(weight_candidates),
                    "top_ranked": [],
                },
            }, ensure_ascii=False, default=str),
        ))

        return final_result

    @staticmethod
    def _load_data(tickers, data_dir, start_date, end_date):
        return load_stock_data(tickers, data_dir, start_date=start_date, end_date=end_date)

    @staticmethod
    def _softmax_weights(scores: dict[str, float], temperature: float) -> dict[str, float]:
        if not scores:
            return {}
        temp = max(float(temperature), 1e-6)
        ordered = list(scores.keys())
        span = max(len(ordered) - 1, 1)
        adjusted = {
            ticker: float(scores.get(ticker, 0.0)) + 0.02 * (len(ordered) - idx - 1) / span
            for idx, ticker in enumerate(ordered)
        }
        values = list(adjusted.values())
        max_score = max(values)
        exps = {
            ticker: math.exp((float(score) - max_score) / temp)
            for ticker, score in adjusted.items()
        }
        total = sum(exps.values())
        if total <= 0:
            equal = 1.0 / max(len(scores), 1)
            return {ticker: equal for ticker in scores}
        return {ticker: value / total for ticker, value in exps.items()}

    @classmethod
    def _compute_weights(
        cls,
        tickers: list[str],
        analyst_scores: dict[str, float],
        temperature: float,
        max_weight: float,
        min_weight: float,
    ) -> dict[str, float]:
        if not tickers:
            return {}

        raw = {
            ticker: float(analyst_scores.get(ticker, 5.0))
            for ticker in tickers
        }
        weights = cls._softmax_weights(raw, temperature)
        return cls._enforce_bounds(weights, tickers, max_weight=max_weight, min_weight=min_weight)

    @staticmethod
    def _enforce_bounds(
        weights: dict[str, float],
        tickers: list[str],
        max_weight: float,
        min_weight: float,
    ) -> dict[str, float]:
        if not tickers:
            return {}

        cleaned = {ticker: max(0.0, float(weights.get(ticker, 0.0))) for ticker in tickers}
        ranked = sorted(tickers, key=lambda name: cleaned[name], reverse=True)
        n = len(tickers)
        if n == 1:
            return {tickers[0]: 1.0}

        floor = min(max(min_weight, 0.0), 0.8 / n)
        if floor * n >= 1.0:
            equal = 1.0 / n
            return {ticker: round(equal, 6) for ticker in tickers}

        active = list(tickers)
        result = {ticker: floor for ticker in tickers}
        extra_mass = 1.0 - floor * n
        score_total = sum(cleaned[ticker] for ticker in tickers)

        while active:
            if extra_mass <= 1e-12:
                break

            if score_total <= 0:
                share = extra_mass / len(active)
                proposed = {ticker: share for ticker in active}
            else:
                proposed = {
                    ticker: extra_mass * cleaned[ticker] / score_total
                    for ticker in active
                }

            overflow = [ticker for ticker in active if floor + proposed[ticker] > max_weight]
            if not overflow:
                for ticker in active:
                    result[ticker] += proposed[ticker]
                break

            for ticker in overflow:
                cap_extra = max_weight - floor
                result[ticker] += cap_extra
                extra_mass -= cap_extra
                score_total -= cleaned[ticker]
                active.remove(ticker)

        if active and extra_mass > 1e-12:
            active_total = sum(cleaned[ticker] for ticker in active)
            if active_total <= 0:
                share = extra_mass / len(active)
                for ticker in active:
                    result[ticker] += share
            else:
                for ticker in active:
                    result[ticker] += extra_mass * cleaned[ticker] / active_total

        total = sum(result.values())
        if total <= 0:
            equal = 1.0 / n
            return {ticker: round(equal, 6) for ticker in tickers}
        result = {ticker: max(0.0, value) / total for ticker, value in result.items()}
        return {ticker: round(result[ticker], 6) for ticker in tickers}

    @classmethod
    def _build_candidate_strategy_reports(
        cls,
        llm,
        tickers: list[str],
        weight_candidates: dict[str, dict[str, float]],
        trade_date: str,
        target_prediction_date: str,
        summary_report: str,
        stock_reports: dict,
        stocks_data: dict,
        stock_names: dict,
    ) -> dict[str, dict]:
        reports: dict[str, dict] = {}
        for name, weights in weight_candidates.items():
            params = cls._parse_strategy_name(name)
            signals = cls._derive_signals_from_weights(tickers, weights)
            analysis_summary = cls._build_strategy_summary(name, params, weights, signals, {})
            stocks_info = cls._build_stocks_info_from_snapshot(tickers, stocks_data, weights)

            debate_result = run_portfolio_debate(
                llm,
                tickers,
                weights,
                stocks_info,
                None,
            )
            trading_plans = generate_portfolio_trading_plans(
                llm,
                tickers,
                weights,
                trade_date,
                target_prediction_date,
                debate_result["debate_summary"],
                stocks_data,
                None,
                None,
                TOTAL_CAPITAL,
                stock_names,
            )
            risk_result = run_portfolio_risk_check(
                llm,
                tickers,
                weights,
                trading_plans,
                None,
                max_weight=0.55,
                min_weight=0.02,
            )
            reports[name] = {
                "name": name,
                "label": temperature_strategy_label(params["temperature"]),
                "params": params,
                "weights": weights,
                "pie_chart": generate_weight_pie_chart(weights, temperature_strategy_label(params["temperature"]), round_num=0),
                "summary_report": summary_report,
                "stock_reports": stock_reports,
                "signals": signals,
                "analysis_summary": analysis_summary,
                "summary": analysis_summary,
                "debate_summary": debate_result.get("debate_summary", ""),
                "debate_history": debate_result.get("debate_history", ""),
                "trading_plans": trading_plans,
                "risk_report": prepend_model_header(
                    risk_result.get("risk_report", ""),
                    getattr(llm, "model_name", None),
                ),
                "risk_adjusted_weights": risk_result.get("adjusted_weights", {}),
            }
        return reports

    @staticmethod
    def _parse_strategy_name(name: str) -> dict[str, float]:
        temperature = 1.0
        try:
            temperature = float(name.split("_", 1)[1])
        except Exception:
            temperature = 1.0
        return {"temperature": temperature}

    @staticmethod
    def _parse_temperature_name(name: str) -> float:
        try:
            return float(name.split("_", 1)[1])
        except Exception:
            return 1.0

    @staticmethod
    def _derive_signals_from_weights(
        tickers: list[str],
        weights: dict[str, float],
    ) -> dict[str, str]:
        levels = {}
        for ticker in tickers:
            w = float(weights.get(ticker, 0))
            if w >= 0.25:
                levels[ticker] = "高权重"
            elif w < 0.05:
                levels[ticker] = "低权重"
            else:
                levels[ticker] = "中权重"
        return levels

    @staticmethod
    def _build_stocks_info_from_snapshot(
        tickers: list[str],
        stocks_data: dict,
        weights: dict[str, float],
    ) -> str:
        lines = []
        for ticker in tickers:
            weight = weights.get(ticker, 0.0)
            stock = stocks_data.get(ticker, {}) or {}
            price = float(stock.get("price", 0.0) or 0.0)
            stock_return = float(stock.get("return", 0.0) or 0.0)
            volatility = float(stock.get("volatility", 0.0) or 0.0)
            lines.append(
                f"- {ticker}: 权重={weight:.2%}, 最新价={price:.2f}, 区间涨幅={stock_return:.2%}, 年化波动={volatility:.2%}"
            )
        return "\n".join(lines)

    @staticmethod
    def _build_strategy_summary(
        name: str,
        params: dict[str, float],
        weights: dict[str, float],
        signals: dict[str, str],
        trading_plans: dict[str, str],
    ) -> str:
        sorted_weights = sorted(weights.items(), key=lambda item: item[1], reverse=True)
        top_lines = [
            f"- {ticker}: {weight:.2%} / {signals.get(ticker, '中权重')}"
            for ticker, weight in sorted_weights[:3]
        ]
        signal_counts = {"高权重": 0, "中权重": 0, "低权重": 0}
        for signal in signals.values():
            signal_counts[signal] = signal_counts.get(signal, 0) + 1

        plan_lines = []
        for ticker, plan in trading_plans.items():
            first_line = next(
                (line.strip() for line in str(plan).splitlines() if line.strip()),
                "暂无执行说明",
            )
            plan_lines.append(f"- {ticker}: {first_line[:120]}")

        return "\n".join([
            f"## {name}",
            "",
            f"- 参数配置: Temperature {params['temperature']:.2f}",
            f"- 权重分布: 高权重 {signal_counts.get('高权重', 0)} / 中权重 {signal_counts.get('中权重', 0)} / 低权重 {signal_counts.get('低权重', 0)}",
            "- 核心持仓:",
            *top_lines,
            "- 权重执行摘要:",
            *plan_lines,
        ])

    @staticmethod
    def _build_stocks_info(tickers: list[str], dfs: dict, weights: dict) -> str:
        lines = []
        for ticker in tickers:
            weight = weights.get(ticker, 0.0)
            df = dfs.get(ticker)
            if df is not None and len(df) > 0:
                close = df["Close"].values
                ret = (close[-1] / close[0] - 1) if close[0] > 0 else 0
                lines.append(
                    f"- {ticker}: 权重={weight:.2%}, 最新价={close[-1]:.2f}, 区间涨幅={ret:.2%}"
                )
            else:
                lines.append(f"- {ticker}: 权重={weight:.2%}")
        return "\n".join(lines)

    @staticmethod
    def _build_stocks_data(tickers: list[str], dfs: dict) -> dict:
        result = {}
        for ticker in tickers:
            df = dfs.get(ticker)
            if df is None or len(df) == 0:
                result[ticker] = {
                    "price": 0,
                    "return": 0,
                    "volatility": 0,
                    "volume": 0,
                    "high": 0,
                    "low": 0,
                    "high_20": 0,
                    "low_20": 0,
                    "ma5": 0,
                    "ma10": 0,
                    "ma20": 0,
                }
                continue

            close = df["Close"].values
            high = df["High"].values
            low = df["Low"].values
            volume = df["Volume"].values.astype(float)
            prev = np.concatenate([[close[0]], close[:-1]])
            ret = (close - prev) / np.where(prev == 0, 1, prev)
            ret[0] = 0

            result[ticker] = {
                "price": float(close[-1]),
                "return": float(close[-1] / close[0] - 1) if close[0] > 0 else 0,
                "volatility": float(np.std(ret) * np.sqrt(252)),
                "volume": float(np.mean(volume[-20:])) if len(volume) else 0.0,
                "high": float(np.max(close)),
                "low": float(np.min(close)),
                "high_20": float(np.max(high[-20:])) if len(high) >= 20 else float(np.max(high)),
                "low_20": float(np.min(low[-20:])) if len(low) >= 20 else float(np.min(low)),
                "ma5": float(np.mean(close[-5:])) if len(close) >= 5 else float(close[-1]),
                "ma10": float(np.mean(close[-10:])) if len(close) >= 10 else float(close[-1]),
                "ma20": float(np.mean(close[-20:])) if len(close) >= 20 else float(close[-1]),
            }
        return result

    @staticmethod
    def _build_scorecards(stock_reports: dict, stock_scores: dict) -> dict:
        scorecards = {}
        for ticker, reports in stock_reports.items():
            component_scores = {
                "market": extract_report_score(str(reports.get("market", ""))),
                "news": extract_report_score(str(reports.get("news", ""))),
                "sentiment": extract_report_score(str(reports.get("sentiment", ""))),
                "fundamentals": extract_report_score(str(reports.get("fundamentals", ""))),
            }
            weighted_analyst_score = sum(
                component_scores[name] * DEFAULT_COMPONENT_WEIGHTS[name]
                for name in DEFAULT_COMPONENT_WEIGHTS
            )
            scorecards[ticker] = {
                "component_scores": component_scores,
                "weighted_analyst_score": round(weighted_analyst_score, 6),
                "final_score": round(float(stock_scores.get(ticker, weighted_analyst_score)), 6),
            }
        return scorecards

    @staticmethod
    def _create_llm(config: AnalysisConfig):
        provider = config.llm_provider
        if provider in ("openai", "ollama", "openrouter", "zhipu", "deepseek", "qwen", "moonshot", "minimax"):
            return ChatOpenAI(
                model=config.deep_think_llm,
                api_key=config.resolve_api_key(),
                base_url=config.resolve_backend_url(),
                request_timeout=120,
            )
        if provider == "anthropic":
            try:
                from langchain_anthropic import ChatAnthropic

                return ChatAnthropic(
                    model=config.deep_think_llm,
                    api_key=config.api_key,
                    timeout=120,
                )
            except ImportError:
                pass
        return ChatOpenAI(
            model=config.deep_think_llm,
            api_key=config.resolve_api_key(),
            base_url=config.resolve_backend_url(),
            request_timeout=120,
        )

    @staticmethod
    def _fmt_weights(weights: dict[str, float]) -> str:
        return ", ".join(
            f"{ticker}: {weight:.2%}"
            for ticker, weight in sorted(weights.items(), key=lambda item: -item[1])
        )
