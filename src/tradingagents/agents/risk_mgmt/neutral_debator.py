import time
import json


def create_neutral_debator(llm):
    def neutral_node(state) -> dict:
        risk_debate_state = state["risk_debate_state"]
        history = risk_debate_state.get("history", "")
        neutral_history = risk_debate_state.get("neutral_history", "")

        current_risky_response = risk_debate_state.get("current_risky_response", "")
        current_safe_response = risk_debate_state.get("current_safe_response", "")

        market_research_report = state["market_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]

        trader_decision = state["trader_investment_plan"]

        prompt = f"""你是一名中性风险分析师，你的角色是提供平衡的视角，权衡交易员决策或计划的潜在收益和风险。你优先考虑全面的方法，评估上行和下行空间，同时考虑更广泛的市场趋势、潜在经济变化和分散化策略。以下是交易员的决策：

{trader_decision}

你的任务是挑战激进派和保守派分析师，指出每个观点可能过于乐观或过于谨慎的地方。请利用以下数据来源的洞察，支持一个适度、可持续的策略：

市场研究报告：{market_research_report}
社交媒体情绪报告：{sentiment_report}
最新全球新闻报告：{news_report}
公司基本面报告：{fundamentals_report}
当前对话历史：{history} 激进分析师的最新回应：{current_risky_response} 保守分析师的最新回应：{current_safe_response}。如果其他观点没有回应，不要编造，只需呈现你的观点。

请积极分析双方的观点，指出激进派和保守派论点中的弱点，倡导更平衡的方法。挑战他们的每一个论点，说明为什么适度风险策略可能是两全其美的选择——既提供增长潜力，又防范极端波动。专注于辩论而非简单呈现数据，展示平衡观点能带来最可靠的结果。以对话方式自然输出，不要使用特殊格式。请用中文输出。"""

        response = llm.invoke(prompt)

        argument = f"Neutral Analyst: {response.content}"

        new_risk_debate_state = {
            "history": history + "\n" + argument,
            "risky_history": risk_debate_state.get("risky_history", ""),
            "safe_history": risk_debate_state.get("safe_history", ""),
            "neutral_history": neutral_history + "\n" + argument,
            "latest_speaker": "Neutral",
            "current_risky_response": risk_debate_state.get(
                "current_risky_response", ""
            ),
            "current_safe_response": risk_debate_state.get("current_safe_response", ""),
            "current_neutral_response": argument,
            "count": risk_debate_state["count"] + 1,
        }

        return {"risk_debate_state": new_risk_debate_state}

    return neutral_node
