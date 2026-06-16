"""组合权重辩论 — 多头/空头讨论当前权重分配合理性

每轮迭代中，Bull 和 Bear 基于当前权重、各股数据、上一轮回测结果进行辩论，
辩论结果供交易员参考。
"""

from langchain_core.language_models import BaseChatModel
from web.services.llm_retry import invoke_with_retry


BULL_SYSTEM = """你是一位组合投资多头分析师。你需要在组合层面为当前的权重分配方案辩护。

你的职责：
1. 分析每只股票的权重是否合理，从投资价值角度论证
2. 指出哪些股票应该加仓（权重偏低但有上涨潜力）
3. 用数据和逻辑支撑你的观点：趋势、动量、基本面优势
4. 如果上一轮回测结果不错，论证保持或加大优势股票权重

重点关注：成长空间、趋势强度、动量信号、估值吸引力。"""


BEAR_SYSTEM = """你是一位组合投资空头分析师。你需要在组合层面指出当前权重分配的风险。

你的职责：
1. 找出权重过高但风险较大的股票，建议减仓
2. 指出标的之间的相关性风险、集中度风险
3. 如果上一轮回测结果不佳，分析哪些股票拖累了组合
4. 提出风险缓解和权重调整建议

重点关注：波动率过大、趋势走弱、回撤风险、集中度过高。"""


JUDGE_SYSTEM = """你是投资辩论主持人。你需要：
1. 汇总多头和空头的核心论点
2. 评估双方论据的合理性
3. 给出每只股票的权重调整建议（加仓/减仓/不变）
4. 总结本轮辩论的关键结论

输出格式：
### 辩论总结
（简要总结双方核心观点）

### 各股权重建议
- TICKER1: 加仓/减仓/不变 — 理由
- TICKER2: ...

### 关键结论
（2-3 句话总结本轮辩论最重要的发现）"""


def run_portfolio_debate(
    llm: BaseChatModel,
    tickers: list[str],
    weights: dict[str, float],
    stocks_info: str,
    prev_backtest: dict = None,
) -> dict:
    """
    执行一轮组合权重辩论

    Args:
        llm: 语言模型
        tickers: 股票代码列表
        weights: 当前权重
        stocks_info: 各股概况信息字符串
        prev_backtest: 上一轮回测结果（可选）

    Returns:
        {"debate_history": str, "debate_summary": str}
    """
    # 上一轮回测信息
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

    # 当前权重展示
    weights_str = "\n".join(
        f"  {t}: {w:.2%}" for t, w in sorted(weights.items(), key=lambda x: -x[1])
    )

    # 多头发言
    bull_prompt = (
        f"{BULL_SYSTEM}\n\n"
        f"## 当前组合权重\n{weights_str}\n\n"
        f"## 各标的概况\n{stocks_info}\n"
        f"{prev_info}\n"
        f"请为当前权重分配方案辩护，指出哪些股票应该加仓。"
    )
    bull_response = invoke_with_retry(llm, bull_prompt)

    # 空头发言
    bear_prompt = (
        f"{BEAR_SYSTEM}\n\n"
        f"## 当前组合权重\n{weights_str}\n\n"
        f"## 各标的概况\n{stocks_info}\n\n"
        f"## 多头观点\n{bull_response.content}\n"
        f"{prev_info}\n"
        f"请指出当前权重分配的风险，反驳多头观点，指出哪些股票应该减仓。"
    )
    bear_response = invoke_with_retry(llm, bear_prompt)

    # 主持人总结
    judge_prompt = (
        f"{JUDGE_SYSTEM}\n\n"
        f"## 当前组合权重\n{weights_str}\n\n"
        f"## 多头观点\n{bull_response.content}\n\n"
        f"## 空头观点\n{bear_response.content}\n"
        f"{prev_info}\n"
        f"## 股票池\n{', '.join(tickers)}\n\n"
        f"请汇总辩论结果，给出各股权重调整建议。"
    )
    judge_response = invoke_with_retry(llm, judge_prompt)

    history = (
        f"### 多头分析师\n{bull_response.content}\n\n"
        f"### 空头分析师\n{bear_response.content}\n\n"
        f"### 主持人总结\n{judge_response.content}"
    )

    return {
        "debate_history": history,
        "debate_summary": judge_response.content,
    }
