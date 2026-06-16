"""Portfolio-level risk manager for comparative analysis."""

import json

from langchain_core.language_models import BaseChatModel

from web.multi_stock.deterministic_weighting import enforce_weight_bounds
from web.multi_stock.portfolio_optimizer import parse_weights_from_response
from web.services.report_utils import prepend_model_header


SYSTEM_PROMPT = """你是一位专业的组合风险管理师。你的任务是对投资组合方案进行全维度风险校验。

重要原则：
- 优先尊重数值风控基线，不要把强弱差异拉平。
- 只有发现明确风险时，才做小幅调整。
- 如果无充分理由，直接沿用风控基线。

输出要求：
1. 风险审查结果
2. 是否需要调整
3. 调整后的权重 JSON
4. 调整理由"""


def create_portfolio_risk_manager(llm: BaseChatModel, config: dict | None = None):
    """Create portfolio risk manager node."""
    config = config or {}
    max_weight = config.get("max_single_position_pct", 0.55)
    min_weight = config.get("min_position_pct", 0.02)

    def risk_node(state: dict) -> dict:
        tickers = state.get("tickers", [])
        weights = state.get("weights", {})
        initial_plan = state.get("initial_portfolio_weights", "")
        single_results = state.get("single_stock_results", {})
        scorecards = state.get("deterministic_scorecards", {})
        risk_baseline = state.get("risk_adjusted_weights") or state.get("deterministic_weights", weights)

        weights_str = "\n".join(
            f"  {ticker}: 当前={weights.get(ticker, 0):.2%}, 风控基线={risk_baseline.get(ticker, 0):.2%}"
            for ticker in tickers
        ) if tickers else "无权重数据"

        stocks_risk = ""
        for ticker in tickers:
            result = single_results.get(ticker, {})
            final_state = result.get("final_state", {})
            scorecard = scorecards.get(ticker, {})
            stocks_risk += (
                f"\n### {ticker}\n"
                f"信号: {result.get('signal', 'N/A')}\n"
                f"最终分数: {scorecard.get('final_score', 0):.2f}\n"
                f"一致性: {scorecard.get('consensus_strength', 0):.2f}\n"
                f"分歧惩罚: {scorecard.get('disagreement_penalty', 0):.2f}\n"
                f"交易决策摘要: {(final_state.get('final_trade_decision') or 'N/A')[:300]}\n"
            )

        prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            f"## 当前权重与风控基线\n{weights_str}\n\n"
            f"## 初始组合方案\n{initial_plan[:800]}\n\n"
            f"## 风险信息\n{stocks_risk}\n\n"
            f"## 股票池\n{json.dumps(tickers, ensure_ascii=False)}\n\n"
            f"## 风控基线 JSON\n{json.dumps(risk_baseline, ensure_ascii=False)}"
        )

        response = llm.invoke(prompt)
        adjusted_weights = parse_weights_from_response(
            response.content,
            tickers,
            fallback_weights=risk_baseline,
        )

        final_weights = blend_with_risk_baseline(
            tickers,
            adjusted_weights,
            risk_baseline,
            max_weight=max_weight,
            min_weight=min_weight,
        )

        model_name = getattr(llm, "model_name", None) or getattr(llm, "model", None)
        return {
            "portfolio_risk_report": prepend_model_header(response.content, model_name),
            "final_portfolio_plan": prepend_model_header(response.content, model_name),
            "risk_adjusted_weights": risk_baseline,
            "adjusted_weights": final_weights,
        }

    return risk_node


def blend_with_risk_baseline(
    tickers: list[str],
    candidate_weights: dict[str, float],
    baseline_weights: dict[str, float],
    max_delta: float = 0.03,
    max_weight: float = 0.55,
    min_weight: float = 0.02,
) -> dict[str, float]:
    """Limit LLM changes around deterministic risk baseline."""
    blended = {}
    for ticker in tickers:
        base = float(baseline_weights.get(ticker, 0.0))
        candidate = float(candidate_weights.get(ticker, base))
        delta = max(-max_delta, min(max_delta, candidate - base))
        blended[ticker] = base + delta

    return enforce_weight_bounds(
        blended,
        tickers,
        max_weight=max_weight,
        min_weight=min_weight,
    )
