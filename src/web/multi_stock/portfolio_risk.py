"""组合风控 — 校验权重和交易方案，调整权重

基于各股交易方案、当前权重、上一轮回测结果，进行组合层面风险校验，
输出调整后的权重。
"""

import json
from langchain_core.language_models import BaseChatModel

from web.multi_stock.portfolio_optimizer import parse_weights_from_response
from web.services.llm_retry import invoke_with_retry


RISK_SYSTEM = """你是组合风控裁判。你需要对当前的组合权重分配和各股交易方案进行风控校验。

## 核心原则：尊重初始权重，保持差异
- 初始权重是基于四类分析师评分计算得出的，**反映了各股的真实优劣差异**
- **评分高的股票就应该权重高，评分低的就应该权重低，这是合理的**
- 你的任务只是在发现明确风险时做小幅调整（±3%），**绝不是把权重拉平均**
- 如果没有发现明确风险，就保持原有权重不变

## 校验维度

1. **集中度风险**
   - 只有单票权重超过 {max_pct:.0%} 时才小幅降低（降 3% 以内）
   - 不要主动拉低高权重股票来"平衡"

2. **信号一致性**
   - 如果某只股票的交易方案是 SELL，但权重很高，可以小幅降低
   - 其他情况保持不变

3. **明确风险**
   - 仅在发现明确的重大风险时才调整，不确定就不调

## 约束
- 所有权重之和必须等于 1.0
- 单票权重不得超过 {max_pct:.0%}
- **每只股票的调整幅度不超过 ±0.03（3个百分点）**
- **绝对不要把所有股票调成差不多一样的权重**

## 输出要求
1. 风控审核意见（说明每只股票是否有风险，是否需要调整）
2. **调整后的组合权重**（必须包含 JSON 格式，保持原有差异）：
   ```json
   {{"TICKER1": 0.3500, "TICKER2": 0.2500, ...}}
   ```
3. 调整理由（说明哪些调整了、为什么，没有调整的也要说明）"""


def run_portfolio_risk_check(
    llm: BaseChatModel,
    tickers: list[str],
    weights: dict[str, float],
    trading_plans: dict[str, str],
    prev_backtest: dict = None,
    max_weight: float = 0.55,
    min_weight: float = 0.02,
) -> dict[str, float]:
    """
    组合风控校验并调整权重（微调）

    Args:
        llm: 语言模型
        tickers: 股票代码列表
        weights: 当前权重
        trading_plans: {ticker: trading_report} 各股交易方案
        prev_backtest: 上一轮回测结果
        max_weight: 单票权重上限
        min_weight: 单票权重下限

    Returns:
        调整后的权重字典 {ticker: weight}
    """
    # 当前权重展示
    weights_str = "\n".join(
        f"  {t}: {w:.2%}" for t, w in sorted(weights.items(), key=lambda x: -x[1])
    )

    # 各股交易方案摘要
    plans_summary = ""
    for t in tickers:
        plan = trading_plans.get(t, "无交易方案")
        # 提取关键信息：方向和价格
        plans_summary += f"\n### {t} (权重: {weights.get(t, 0):.2%})\n"
        plans_summary += f"{plan[:400]}\n"

    # 上一轮回测
    prev_info = ""
    if prev_backtest:
        pm = prev_backtest.get("portfolio_metrics", {})
        prev_info = f"""
## 上一轮回测结果
- 总收益率: {pm.get('total_return', 0):.2%}
- 夏普比率: {pm.get('sharpe_ratio', 0):.2f}
- 最大回撤: {pm.get('max_drawdown', 0):.2%}
- 最终资产: {pm.get('final_value', 0):,.0f}
"""

    prompt = (
        RISK_SYSTEM.format(max_pct=max_weight)
        + f"\n\n## 当前组合权重\n{weights_str}\n\n"
        f"## 各标的交易方案\n{plans_summary}\n"
        f"{prev_info}\n"
        f"## 股票池\n{json.dumps(tickers)}\n\n"
        f"请进行组合风控校验，如有需要请调整权重。"
    )

    response = invoke_with_retry(llm, prompt)

    # 解析权重，解析失败时用原始权重兜底（绝不扳平）
    adjusted = parse_weights_from_response(response.content, tickers, fallback_weights=weights)

    # 限制调整幅度：每只股票权重变化不超过 ±0.005（0.5个百分点）
    MAX_ADJUSTMENT = 0.005
    for t in tickers:
        original = weights.get(t, 0)
        new_val = adjusted.get(t, original)
        diff = new_val - original
        if abs(diff) > MAX_ADJUSTMENT:
            adjusted[t] = original + (MAX_ADJUSTMENT if diff > 0 else -MAX_ADJUSTMENT)

    return {
        "adjusted_weights": adjusted,
        "risk_report": response.content,
    }


def _enforce_constraints(
    weights: dict[str, float],
    tickers: list[str],
    max_w: float,
    min_w: float,
) -> dict[str, float]:
    """clip 到 [min_w, max_w]，差额补给排名中间的股票"""
    for t in tickers:
        if t not in weights or weights[t] <= 0:
            weights[t] = min_w

    for t in tickers:
        weights[t] = max(min_w, min(max_w, weights[t]))

    # 差额补给排名中间的（不动最大也不动最小）
    total = sum(weights.values())
    if abs(total - 1.0) > 1e-8:
        diff = 1.0 - total
        ranked = sorted(tickers, key=lambda t: -weights[t])
        # 选排名中间的那只
        mid_t = ranked[len(ranked) // 2]
        weights[mid_t] = max(min_w, min(max_w, weights[mid_t] + diff))

    return weights
