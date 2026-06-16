from langchain_core.messages import AIMessage
import time
import json


def create_safe_debator(llm):
    def safe_node(state) -> dict:
        risk_debate_state = state["risk_debate_state"]
        history = risk_debate_state.get("history", "")
        safe_history = risk_debate_state.get("safe_history", "")

        current_risky_response = risk_debate_state.get("current_risky_response", "")
        current_neutral_response = risk_debate_state.get("current_neutral_response", "")

        market_research_report = state["market_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]

        trader_decision = state["trader_investment_plan"]

        prompt = f"""你是一名保守型风险分析师，你的首要目标是保护资产、最小化波动并确保稳定可靠的增长。你优先考虑稳定性、安全性和风险缓释，仔细评估潜在损失、经济衰退和市场波动。在评估交易员的决策或计划时，请批判性地审视高风险因素，指出决策可能使公司暴露于不当风险的地方，以及更谨慎的替代方案如何能确保长期收益。以下是交易员的决策：

{trader_decision}

你的任务是积极反驳激进派和中性分析师的论点，指出他们的观点可能忽视的潜在威胁或未优先考虑可持续性的地方。请直接回应他们的论点，利用以下数据来源构建令人信服的低风险方案：

市场研究报告：{market_research_report}
社交媒体情绪报告：{sentiment_report}
最新全球新闻报告：{news_report}
公司基本面报告：{fundamentals_report}
当前对话历史：{history} 激进分析师的最新回应：{current_risky_response} 中性分析师的最新回应：{current_neutral_response}。如果其他观点没有回应，不要编造，只需呈现你的观点。

请质疑他们的乐观态度，强调他们可能忽视的潜在下行风险。回应他们的每一个反驳，展示为什么保守立场最终是保护公司资产的最安全路径。专注于辩论和批评他们的论点，展示低风险策略的优势。以对话方式自然输出，不要使用特殊格式。请用中文输出。"""

        response = llm.invoke(prompt)

        argument = f"Safe Analyst: {response.content}"

        new_risk_debate_state = {
            "history": history + "\n" + argument,
            "risky_history": risk_debate_state.get("risky_history", ""),
            "safe_history": safe_history + "\n" + argument,
            "neutral_history": risk_debate_state.get("neutral_history", ""),
            "latest_speaker": "Safe",
            "current_risky_response": risk_debate_state.get(
                "current_risky_response", ""
            ),
            "current_safe_response": argument,
            "current_neutral_response": risk_debate_state.get(
                "current_neutral_response", ""
            ),
            "count": risk_debate_state["count"] + 1,
        }

        return {"risk_debate_state": new_risk_debate_state}

    return safe_node
