"""GAT 方法辩论 Agent — 基于模型预测权重进行多空辩论

独立于方法一，针对 GAT 模型预测的权重进行讨论。
"""

from langchain_core.language_models import BaseChatModel
from web.services.llm_retry import invoke_with_retry

BULL_SYSTEM = """你是一位量化投资多头分析师。当前组合权重由 GAT（图注意力网络）预训练模型预测得出。
模型通过大量历史数据训练，学习了股票间的相关性和收益排名规律。

你的职责：
1. 论证模型预测权重的合理性，从量化角度解释为什么某些股票权重更高
2. 分析高权重股票的动量、趋势、技术指标优势
3. 指出模型可能捕捉到但传统分析容易忽略的模式
4. 如果上一轮回测验证了模型预测，强化信心

重点关注：动量信号、趋势强度、量价配合、模型预测置信度。"""

BEAR_SYSTEM = """你是一位量化投资空头分析师。当前组合权重由 GAT 预训练模型预测，但模型有其局限性。

你的职责：
1. 指出模型预测的潜在盲区（黑天鹅事件、政策变化、行业拐点等）
2. 质疑权重过高的股票是否面临短期风险
3. 分析股票间的相关性风险和集中度问题
4. 提出权重调整建议，降低高波动或高风险标的权重

重点关注：模型局限、短期逆风、相关性风险、集中度过高。"""

JUDGE_SYSTEM = """你是投资辩论主持人，需要评估 GAT 模型预测权重的合理性。

你需要：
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
（2-3 句话总结）"""


def run_gat_debate(
    llm: BaseChatModel,
    tickers: list[str],
    weights: dict[str, float],
    stocks_info: str,
    gat_rankings: list[dict],
    confidence: float,
    prev_backtest: dict = None,
) -> dict:
    prev_info = ""
    if prev_backtest:
        pm = prev_backtest.get("portfolio_metrics", {})
        prev_info = f"""
## 上一轮回测结果
- 总收益率: {pm.get('total_return', 0):.2%}
- 夏普比率: {pm.get('sharpe_ratio', 0):.2f}
- 最大回撤: {pm.get('max_drawdown', 0):.2%}
"""

    weights_str = "\n".join(
        f"  {t}: {w:.2%}" for t, w in sorted(weights.items(), key=lambda x: -x[1])
    )
    rankings_str = "\n".join(
        f"  {r['rank']}. {r['ticker']}: 得分={r['score']}, 权重={r['weight']:.2%}"
        for r in gat_rankings
    )

    bull_response = invoke_with_retry(
        llm,
        f"{BULL_SYSTEM}\n\n"
        f"## 模型预测权重（置信度: {confidence:.2%}）\n{weights_str}\n\n"
        f"## 模型排名\n{rankings_str}\n\n"
        f"## 各标的概况\n{stocks_info}\n"
        f"{prev_info}\n"
        f"请为模型预测的权重方案辩护。"
    )

    bear_response = invoke_with_retry(
        llm,
        f"{BEAR_SYSTEM}\n\n"
        f"## 模型预测权重（置信度: {confidence:.2%}）\n{weights_str}\n\n"
        f"## 模型排名\n{rankings_str}\n\n"
        f"## 各标的概况\n{stocks_info}\n\n"
        f"## 多头观点\n{bull_response.content}\n"
        f"{prev_info}\n"
        f"请指出模型预测的风险，反驳多头观点。"
    )

    judge_response = invoke_with_retry(
        llm,
        f"{JUDGE_SYSTEM}\n\n"
        f"## 模型预测权重\n{weights_str}\n\n"
        f"## 模型排名\n{rankings_str}\n\n"
        f"## 多头观点\n{bull_response.content}\n\n"
        f"## 空头观点\n{bear_response.content}\n"
        f"{prev_info}\n"
        f"## 股票池\n{', '.join(tickers)}\n\n"
        f"请汇总辩论结果，给出各股权重调整建议。"
    )

    history = (
        f"### 多头分析师\n{bull_response.content}\n\n"
        f"### 空头分析师\n{bear_response.content}\n\n"
        f"### 主持人总结\n{judge_response.content}"
    )

    return {
        "debate_history": history,
        "debate_summary": judge_response.content,
    }
