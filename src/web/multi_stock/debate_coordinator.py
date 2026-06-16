"""多标的多空辩论协调器 - 全局维度的多空辩论"""

from langchain_core.language_models import BaseChatModel


BULL_SYSTEM = """你是一位多标的投资多头分析师。你需要在全局维度为投资组合辩护买入逻辑。

你的职责：
1. 对所有标的进行投资价值排序，给出看好的理由
2. 找出最具投资价值的标的和其核心驱动力
3. 反驳空头的风险论点，用数据和逻辑支撑多头观点
4. 提出组合配置的初步建议

请聚焦于：成长空间、竞争优势、催化剂事件、估值吸引力。"""

BEAR_SYSTEM = """你是一位多标的投资空头分析师。你需要在全局维度指出投资组合的风险。

你的职责：
1. 对所有标的进行风险优先级排序，指出最大的风险点
2. 反驳多头的乐观论点，揭示潜在的风险和不确定性
3. 指出标的之间的关联风险、行业系统性风险
4. 提出风险缓解建议

请聚焦于：估值泡沫、竞争恶化、政策风险、下行空间。"""

JUDGE_SYSTEM = """你是一位投资辩论主持人。你需要：
1. 汇总多头和空头的核心论点
2. 评估双方论据的合理性
3. 给出标的投资价值排序建议
4. 提出权重分配的初步建议（必须为 JSON 格式: {"TICKER": weight}）
5. 总权重必须等于 1.0"""


def create_multi_stock_bull(llm: BaseChatModel):
    """创建多头分析师节点"""
    def bull_node(state: dict) -> dict:
        history = state.get("multi_debate_history", "")
        ranking = state.get("investment_ranking", "")
        single_results = state.get("single_stock_results", {})
        tickers = state.get("tickers", [])

        stocks_summary = ""
        for t in tickers:
            r = single_results.get(t, {})
            stocks_summary += f"- {t}: 信号={r.get('signal', 'N/A')}, "
            stocks_summary += f"决策={(r.get('final_state', {}).get('final_trade_decision') or 'N/A')[:200]}\n"

        prompt = (
            f"{BULL_SYSTEM}\n\n"
            f"## 当前辩论历史\n{history or '(首轮辩论)'}\n\n"
            f"## 投资排名参考\n{ranking[:500]}\n\n"
            f"## 各标的概况\n{stocks_summary}\n\n"
            f"请提出你的多头论点和投资价值排序。"
        )
        response = llm.invoke(prompt)
        new_history = history + f"\n\n### 多头分析师\n{response.content}"
        return {"multi_debate_history": new_history}

    return bull_node


def create_multi_stock_bear(llm: BaseChatModel):
    """创建空头分析师节点"""
    def bear_node(state: dict) -> dict:
        history = state.get("multi_debate_history", "")
        ranking = state.get("investment_ranking", "")
        single_results = state.get("single_stock_results", {})
        tickers = state.get("tickers", [])

        stocks_summary = ""
        for t in tickers:
            r = single_results.get(t, {})
            stocks_summary += f"- {t}: 信号={r.get('signal', 'N/A')}\n"

        prompt = (
            f"{BEAR_SYSTEM}\n\n"
            f"## 当前辩论历史\n{history}\n\n"
            f"## 投资排名参考\n{ranking[:500]}\n\n"
            f"## 各标的概况\n{stocks_summary}\n\n"
            f"请提出你的空头论点和风险优先级排序，反驳多头观点。"
        )
        response = llm.invoke(prompt)
        new_history = history + f"\n\n### 空头分析师\n{response.content}"
        return {"multi_debate_history": new_history}

    return bear_node


def create_debate_judge(llm: BaseChatModel):
    """创建辩论主持人节点"""
    def judge_node(state: dict) -> dict:
        history = state.get("multi_debate_history", "")
        tickers = state.get("tickers", [])

        prompt = (
            f"{JUDGE_SYSTEM}\n\n"
            f"## 辩论记录\n{history}\n\n"
            f"## 股票池\n{', '.join(tickers)}\n\n"
            f"请汇总辩论结果，给出：\n"
            f"1. 标的投资价值排序\n"
            f"2. 权重分配初步建议（JSON格式）\n"
            f"3. 关键结论"
        )
        response = llm.invoke(prompt)
        return {"debate_summary": response.content}

    return judge_node


def run_multi_debate(
    llm: BaseChatModel,
    state: dict,
    max_rounds: int = 1,
) -> dict:
    """
    执行多标的多空辩论

    Args:
        llm: 语言模型
        state: 当前状态
        max_rounds: 辩论轮次

    Returns:
        更新后的状态
    """
    bull = create_multi_stock_bull(llm)
    bear = create_multi_stock_bear(llm)
    judge = create_debate_judge(llm)

    for round_num in range(max_rounds):
        # 多头发言
        update = bull(state)
        state.update(update)
        # 空头发言
        update = bear(state)
        state.update(update)

    # 主持人总结
    update = judge(state)
    state.update(update)

    return state
