"""GAT 预训练模型组合投资主服务

独立于方法一（分析师打分），完整流程：
GAT 推理 → 初始权重 → LLM 辩论 → 交易员 → 风控 → 最终权重
"""

import asyncio
import json
import os
import logging
from typing import Optional

import numpy as np

from web.services.gat_predictor import GATPredictorService
from web.services.report_utils import prepend_model_header
from web.multi_stock.gat_debate import run_gat_debate
from web.multi_stock.gat_trader import generate_gat_trading_plans
from web.multi_stock.gat_risk import run_gat_risk_check
from web.services.gat_portfolio import get_stock_names, load_stock_data, generate_weight_pie_chart
from web.storage.models import ResultRecord

logger = logging.getLogger(__name__)

TOTAL_CAPITAL = 10_000_000


class GATPortfolioService:

    def __init__(self, task_manager=None):
        self.task_manager = task_manager
        self.predictor = GATPredictorService()

    def _check_cancelled(self, task_id: str):
        if self.task_manager and self.task_manager.is_cancelled(task_id):
            raise RuntimeError("Task cancelled")

    @staticmethod
    def _supports_temperature(model_name: str) -> bool:
        """
        OpenAI reasoning models do not accept temperature.
        Keep temperature only for chat models that support it.
        """
        name = (model_name or "").lower()
        return not name.startswith(("o1", "o3", "o4"))

    @staticmethod
    def _format_model_header(provider: str, model_name: str) -> str:
        provider_label = {
            "openai": "OpenAI",
            "zhipu": "智谱",
            "deepseek": "DeepSeek",
            "anthropic": "Anthropic",
            "ollama": "Ollama",
            "openrouter": "OpenRouter",
        }.get(provider, provider or "unknown")
        return f"## 分析模型\n- 提供方: {provider_label}\n- 模型名称: {model_name or 'unknown'}\n\n"

    @staticmethod
    def _prepend_model_header(report: str, header: str) -> str:
        report = report or ""
        if report.startswith("## 分析模型"):
            return report
        return f"{header}{report}"

    async def run(
        self,
        task_id: str,
        tickers: list[str],
        start_date: str,
        end_date: str,
        trade_date: str,
        target_prediction_date: str,
        config: dict,
        data_dir: Optional[str] = None,
    ) -> dict:
        data_dir = data_dir or os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "test_data",
        )
        model_name = config.get("deep_think_llm", "glm-4.5")

        llm = await asyncio.to_thread(self._create_llm, config)
        rounds = config.get("max_debate_rounds", 3)
        rounds = min(rounds, 5)
        self._check_cancelled(task_id)

        self._emit(task_id, "stage_start", {"stage": "GAT 推理", "message": "加载预训练模型，推理初始权重..."})

        # Stage 0: 加载 CSV 数据 + 各股概况
        dfs = await asyncio.to_thread(load_stock_data, tickers, data_dir, start_date, end_date)
        stock_names = await asyncio.to_thread(get_stock_names, tickers, data_dir)
        stocks_info = await asyncio.to_thread(self._build_stocks_info, dfs, tickers, stock_names)
        stocks_data = await asyncio.to_thread(self._build_stocks_data, dfs, tickers)
        self._check_cancelled(task_id)

        # Stage 0: GAT 推理
        gat_result = await asyncio.to_thread(self.predictor.predict_initial_weights, tickers, trade_date)
        initial_weights = gat_result["weights"]
        initial_pie = gat_result["pie_chart"]
        gat_rankings = gat_result["rankings"]
        confidence = gat_result["confidence"]
        summary_report = gat_result.get("summary_report", "")
        stock_reports = {
            ticker: {"market": report}
            for ticker, report in (gat_result.get("stock_reports", {}) or {}).items()
        }
        graph_signals = gat_result.get("graph_signals", {})
        feature_signals = gat_result.get("feature_signals", {})
        summary_report = prepend_model_header(summary_report, model_name)
        stock_reports = {
            ticker: {"market": prepend_model_header(report.get("market", ""), model_name)}
            for ticker, report in stock_reports.items()
        }

        self._emit(task_id, "stage_complete", {
            "stage": "GAT 推理",
            "initial_weights": initial_weights,
            "gat_rankings": gat_rankings,
            "confidence": confidence,
            "summary_report": summary_report[:500],
            "message": "Initial weights ready",
        })

        # LLM 迭代优化
        current_weights = dict(initial_weights)
        all_rounds = []
        debate_history = ""
        debate_summary = ""
        trading_plans = {}
        risk_report = ""
        final_pie = initial_pie

        for rnd in range(1, rounds + 1):
            self._check_cancelled(task_id)
            self._emit(task_id, "stage_start", {"stage": f"第 {rnd}/{rounds} 轮迭代", "message": "辩论 → 交易员 → 风控"})

            # 辩论
            self._emit(task_id, "agent_start", {"agent": "gat_debate", "message": f"Round {rnd}: review current weights"})
            debate = await asyncio.to_thread(
                run_gat_debate,
                llm, tickers, current_weights, stocks_info,
                gat_rankings, confidence,
                all_rounds[-1] if all_rounds else None,
            )
            debate_history = debate["debate_history"]
            debate_summary = debate["debate_summary"]
            self._emit(task_id, "agent_complete", {"agent": "gat_debate", "message": debate_summary[:160]})
            self._check_cancelled(task_id)

            # 交易员
            self._emit(task_id, "agent_start", {"agent": "gat_trader", "message": f"Round {rnd}: generate trading plans"})
            trading_plans = await asyncio.to_thread(
                generate_gat_trading_plans,
                llm, tickers, current_weights,
                trade_date, target_prediction_date,
                debate_summary, stocks_data,
                TOTAL_CAPITAL,
                stock_names,
            )
            self._emit(task_id, "agent_complete", {"agent": "gat_trader", "message": f"Generated {len(trading_plans)} plans"})
            self._check_cancelled(task_id)

            # 风控
            self._emit(task_id, "agent_start", {"agent": "gat_risk", "message": f"Round {rnd}: risk review"})
            risk = await asyncio.to_thread(
                run_gat_risk_check,
                llm, tickers, current_weights, trading_plans,
                all_rounds[-1] if all_rounds else None,
            )
            current_weights = risk["adjusted_weights"]
            risk_report = risk["risk_report"]
            self._emit(task_id, "agent_complete", {"agent": "gat_risk", "message": risk_report[:160]})
            self._check_cancelled(task_id)

            final_pie = await asyncio.to_thread(generate_weight_pie_chart, current_weights, f"GAT Round {rnd}")

            round_data = {
                "round": rnd,
                "weights": dict(current_weights),
                "debate_summary": debate_summary,
                "pie_chart": final_pie,
            }
            all_rounds.append(round_data)

            self._emit(task_id, "round_complete", {
                "round": rnd,
                "weights": current_weights,
                "pie_chart": final_pie,
                "message": f"Round {rnd} complete",
            })

        # 最终结果
        result = {
            "task_id": task_id,
            "task_type": "gat_portfolio",
            "tickers": tickers,
            "start_date": start_date,
            "end_date": end_date,
            "trade_date": trade_date,
            "target_prediction_date": target_prediction_date,
            "model_name": model_name,
            "initial_weights": initial_weights,
            "final_weights": current_weights,
            "gat_scores": gat_result["scores"],
            "graph_signals": graph_signals,
            "feature_signals": feature_signals,
            "gat_rankings": gat_rankings,
            "confidence": confidence,
            "risk_warnings": gat_result["risk_warnings"],
            "summary_report": summary_report,
            "stock_reports": stock_reports,
            "stock_scores": gat_result["scores"],
            "tech_scores": graph_signals,
            "graph_edges": gat_result.get("graph_edges", []),
            "debate_history": debate_history,
            "debate_summary": debate_summary,
            "trading_plans": trading_plans,
            "risk_report": risk_report,
            "initial_pie": initial_pie,
            "final_pie": final_pie,
            "all_rounds": all_rounds,
            "total_capital": TOTAL_CAPITAL,
            "method": "GAT_pretrained",
            "method_label": "GAT预训练权重 + LLM辩论 + 风控调整",
            "stock_names": stock_names,
        }

        if self.task_manager:
            await asyncio.to_thread(self.task_manager.result_store.save, ResultRecord(
                result_id=None,
                task_id=task_id,
                ticker=None,
                result_type="portfolio",
                data=json.dumps(result, ensure_ascii=False, default=str),
            ))
            await asyncio.to_thread(self.task_manager.result_store.save, ResultRecord(
                result_id=None,
                task_id=task_id,
                ticker=None,
                result_type="summary",
                data=json.dumps({
                "tickers": tickers,
                "start_date": start_date,
                "end_date": end_date,
                "model_name": model_name,
                "initial_weights": initial_weights,
                "final_weights": current_weights,
                "total_capital": TOTAL_CAPITAL,
                    "method": "GAT_pretrained",
                    "method_label": "GAT预训练权重 + LLM辩论 + 风控调整",
                }, ensure_ascii=False, default=str),
            ))

        self._emit(task_id, "task_complete", {"message": "GAT 组合分析完成"})
        return result

    def _emit(self, task_id: str, event_type: str, data: dict):
        if self.task_manager:
            asyncio.create_task(self.task_manager.emit_progress(task_id, {
                "type": event_type,
                **data,
            }))

    @staticmethod
    def _create_llm(config: dict):
        provider = config.get("llm_provider", "zhipu")
        model_name = config.get("deep_think_llm", "glm-4.5")
        api_key = config.get("api_key", "")
        backend_url = config.get("backend_url", "")

        if provider in {"openai", "zhipu", "deepseek", "qwen", "moonshot", "minimax", "ollama", "openrouter"}:
            from langchain_openai import ChatOpenAI
            provider_key_map = {
                "zhipu": "ZHIPUAI_API_KEY",
                "deepseek": "DEEPSEEK_API_KEY",
                "qwen": "QWEN_API_KEY",
                "moonshot": "MOONSHOT_API_KEY",
                "minimax": "MINIMAX_API_KEY",
            }
            resolved_key = api_key or os.getenv(provider_key_map.get(provider, "OPENAI_API_KEY"), "")
            llm_kwargs = {
                "model": model_name,
                "api_key": resolved_key,
                "base_url": backend_url or None,
                "request_timeout": 120,
            }
            if GATPortfolioService._supports_temperature(model_name):
                llm_kwargs["temperature"] = 0.7
            return ChatOpenAI(**llm_kwargs)
        elif provider == "anthropic":
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(
                model=model_name,
                api_key=api_key or os.getenv("ANTHROPIC_API_KEY", ""),
                temperature=0.7,
                timeout=120,
            )
        else:
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                model=model_name,
                api_key=api_key or os.getenv("OPENAI_API_KEY", ""),
                base_url=backend_url or None,
                temperature=0.7,
                request_timeout=120,
            )

    @staticmethod
    def _build_stocks_info(dfs: dict, tickers: list[str], stock_names: dict) -> str:
        lines = []
        for ticker in tickers:
            df = dfs.get(ticker)
            if df is None or len(df) == 0:
                continue
            cn = stock_names.get(ticker, ticker)
            close = df["Close"].values.astype(float)
            high = df["High"].values.astype(float)
            low = df["Low"].values.astype(float)
            vol = df["Volume"].values.astype(float)
            price = close[-1]
            ret = close[-1] / close[0] - 1 if len(close) > 1 else 0
            vol20 = np.std(np.diff(close[-20:]) / close[-21:-20]) * np.sqrt(252) if len(close) >= 20 else 0
            ma5 = np.mean(close[-5:]) if len(close) >= 5 else price
            ma10 = np.mean(close[-10:]) if len(close) >= 10 else price
            ma20 = np.mean(close[-20:]) if len(close) >= 20 else price
            high_20 = np.max(high[-20:]) if len(high) >= 20 else price
            low_20 = np.min(low[-20:]) if len(low) >= 20 else price
            lines.append(
                f"### {cn}({ticker})\n"
                f"- 当前价: {price:.2f}, 区间涨幅: {ret:.2%}, 年化波动率: {vol20:.2%}\n"
                f"- MA5={ma5:.2f}, MA10={ma10:.2f}, MA20={ma20:.2f}\n"
                f"- 20日最高={high_20:.2f}, 20日最低={low_20:.2f}\n"
                f"- 20日均量: {np.mean(vol[-20:]):,.0f}\n"
            )
        return "\n".join(lines)

    @staticmethod
    def _build_stocks_data(dfs: dict, tickers: list[str]) -> dict:
        result = {}
        for ticker in tickers:
            df = dfs.get(ticker)
            if df is None or len(df) == 0:
                result[ticker] = {
                    "price": 0.0,
                    "return": 0.0,
                    "volatility": 0.0,
                    "high_20": 0.0,
                    "low_20": 0.0,
                    "ma5": 0.0,
                    "ma10": 0.0,
                    "ma20": 0.0,
                }
                continue

            close = df["Close"].values.astype(float)
            high = df["High"].values.astype(float)
            low = df["Low"].values.astype(float)
            prev = close[:-1]
            curr = close[1:]
            if len(prev) > 0:
                ret = (curr - prev) / prev
                volatility = float(ret.std() * np.sqrt(252))
            else:
                volatility = 0.0

            result[ticker] = {
                "price": float(close[-1]),
                "return": float(close[-1] / close[0] - 1) if len(close) > 1 and close[0] else 0.0,
                "volatility": volatility,
                "high_20": float(np.max(high[-20:])) if len(high) >= 20 else float(np.max(high)),
                "low_20": float(np.min(low[-20:])) if len(low) >= 20 else float(np.min(low)),
                "ma5": float(np.mean(close[-5:])) if len(close) >= 5 else float(close[-1]),
                "ma10": float(np.mean(close[-10:])) if len(close) >= 10 else float(close[-1]),
                "ma20": float(np.mean(close[-20:])) if len(close) >= 20 else float(close[-1]),
            }

        return result
