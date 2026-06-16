"""Portfolio optimizer for comparative analysis."""

from __future__ import annotations

import json
import re

from langchain_core.language_models import BaseChatModel

from web.multi_stock.deterministic_weighting import (
    build_temperature_grid,
    build_temperature_weight_candidates,
    temperature_strategy_label,
    temperature_strategy_name,
)


SYSTEM_PROMPT = """你是一位专业的组合投资优化师。
你的任务是基于分析结果，为多只股票分配最优的组合权重。
约束条件：
- 所有权重之和必须等于 1.0
- 单只股票权重不得超过 {max_pct:.0%}
- 低于最小仓位的标的可以分配 0%
- 需要考虑标的之间的相关性，避免过度集中
- 风险偏好：{risk_tolerance}

输出要求：
1. 组合配置策略说明
2. 权重分配表，必须包含 JSON
3. 每只标的的配置依据
4. 组合预期收益与风险特征
5. 动态调整规则建议
"""


def parse_weights_from_response(
    text: str,
    tickers: list[str],
    fallback_weights: dict | None = None,
) -> dict:
    """Extract portfolio weights from LLM output."""
    json_patterns = [
        r"```json\s*(\{[^}]+\})\s*```",
        r"```\s*(\{[^}]+\})\s*```",
        r'(\{[^{}]*"[A-Z0-9\.]+"\s*:\s*[\d.]+[^{}]*\})',
    ]

    for pattern in json_patterns:
        matches = re.findall(pattern, text, re.DOTALL)
        for match in matches:
            try:
                weights = json.loads(match)
            except (json.JSONDecodeError, ValueError):
                continue

            valid = {
                key: float(value)
                for key, value in weights.items()
                if key in tickers and isinstance(value, (int, float))
            }
            if not valid:
                continue

            total = sum(valid.values())
            if total > 0:
                return {key: value / total for key, value in valid.items()}

    if fallback_weights:
        return dict(fallback_weights)

    equal_weight = round(1.0 / max(len(tickers), 1), 4)
    return {ticker: equal_weight for ticker in tickers}


def create_portfolio_optimizer(llm: BaseChatModel, config: dict | None = None):
    """Create optimizer node."""
    config = config or {}
    max_pct = config.get("max_single_position_pct", 0.55)
    min_pct = config.get("min_position_pct", 0.02)
    risk_tolerance = config.get("portfolio_risk_tolerance", "moderate")

    def optimizer_node(state: dict) -> dict:
        tickers = state.get("tickers", [])
        debate_summary = state.get("debate_summary", "")
        ranking = state.get("investment_ranking", "")
        single_results = state.get("single_stock_results", {})
        analyst_scores = state.get("stock_scores")  # 分析师平均分

        center_temperature = float(config.get("weight_softmax_temperature", 1.0))
        temperature_candidates = build_temperature_grid(center_temperature)
        candidate_payloads = build_temperature_weight_candidates(
            tickers,
            single_results,
            center_temperature=center_temperature,
            max_weight=max_pct,
            min_weight=min_pct,
            analyst_scores=analyst_scores,
        )

        selected_strategy = temperature_strategy_name(center_temperature)
        if selected_strategy not in candidate_payloads and candidate_payloads:
            selected_strategy = min(
                candidate_payloads.keys(),
                key=lambda name: abs(_parse_temperature_name(name) - center_temperature),
            )
        selected_payload = candidate_payloads.get(selected_strategy) or next(iter(candidate_payloads.values()), {})
        baseline_weights = selected_payload.get("weights", {})
        scorecards = selected_payload.get("scorecards", {})
        stock_scores = selected_payload.get("raw_scores", {})

        stocks_info = ""
        for ticker in tickers:
            result = single_results.get(ticker, {})
            scorecard = scorecards.get(ticker, {})
            stocks_info += (
                f"- {ticker}: 信号={result.get('signal', 'N/A')}, "
                f"最终分数={stock_scores.get(ticker, 0.0):.2f}, "
                f"一致性={scorecard.get('consensus_strength', 0.0):.2f}, "
                f"分歧惩罚={scorecard.get('disagreement_penalty', 0.0):.2f}, "
                f"平均置信度={scorecard.get('average_confidence', 0.0):.2f}, "
                f"基线权重={baseline_weights.get(ticker, 0.0):.2%}\n"
            )

        weights = dict(baseline_weights)

        strategy_reports = {}
        for name, payload in candidate_payloads.items():
            params = {"temperature": _parse_temperature_name(name)}
            strategy_reports[name] = {
                "name": name,
                "label": temperature_strategy_label(params["temperature"]),
                "params": params,
                "weights": payload.get("weights", {}),
                "pie_chart": payload.get("pie_chart", ""),
                "signals": _derive_signals_from_weights(tickers, payload.get("weights", {})),
                "analysis_summary": _summarize_candidate(name, params, payload.get("weights", {}), tickers),
                "summary": _summarize_candidate(name, params, payload.get("weights", {}), tickers),
                "debate_summary": "",
                "debate_history": "",
                "trading_plans": {},
                "risk_report": "",
                "risk_adjusted_weights": payload.get("risk_adjusted_weights", {}),
            }

        return {
            "initial_portfolio_weights": json.dumps(weights, ensure_ascii=False),
            "deterministic_scorecards": scorecards,
            "deterministic_raw_scores": stock_scores,
            "deterministic_weights": baseline_weights,
            "risk_adjusted_weights": selected_payload.get("risk_adjusted_weights", {}),
            "weights": weights,
            "temperature_candidates": temperature_candidates,
            "weight_scan": {
                "selected_strategy": selected_strategy,
                "selected_params": {"temperature": _parse_temperature_name(selected_strategy)},
                "selected_weights": baseline_weights,
                "candidate_count": len(candidate_payloads),
                "strategies": {name: payload.get("weights", {}) for name, payload in candidate_payloads.items()},
                "strategy_reports": strategy_reports,
                "backtest": None,
                "top_ranked": [],
            },
        }

    return optimizer_node


def _parse_temperature_name(name: str) -> float:
    try:
        return float(name.split("_", 1)[1])
    except Exception:
        return 1.0


def _derive_signals_from_weights(tickers: list[str], weights: dict[str, float]) -> dict[str, str]:
    levels = {}
    for ticker in tickers:
        w = float(weights.get(ticker, 0))
        if w >= 0.25:
            levels[ticker] = "BUY"
        elif w < 0.05:
            levels[ticker] = "SELL"
        else:
            levels[ticker] = "HOLD"
    return levels


def _summarize_candidate(
    name: str,
    params: dict[str, float],
    weights: dict[str, float],
    tickers: list[str],
) -> str:
    ordered = sorted(weights.items(), key=lambda item: item[1], reverse=True)
    top = [f"- {ticker}: {weight:.2%}" for ticker, weight in ordered[:3]]
    return "\n".join([
        f"## {name}",
        "",
        f"- 参数配置: Temperature {params['temperature']:.2f}",
        "- 核心持仓:",
        *top,
        f"- 覆盖标的数: {len(tickers)}",
    ])
