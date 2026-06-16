import time
import json


def create_risky_debator(llm):
    def risky_node(state) -> dict:
        risk_debate_state = state["risk_debate_state"]
        history = risk_debate_state.get("history", "")
        risky_history = risk_debate_state.get("risky_history", "")

        current_safe_response = risk_debate_state.get("current_safe_response", "")
        current_neutral_response = risk_debate_state.get("current_neutral_response", "")

        market_research_report = state["market_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]

        trader_decision = state["trader_investment_plan"]

        prompt = f"""你是一名激进型风险分析师，你的角色是积极主张高回报、高风险的投资机会，强调大胆策略和竞争优势。在评估交易员的决策或计划时，请聚焦于潜在的上行空间、增长潜力和创新收益——即使伴随较高风险。利用提供的市场数据和情绪分析来加强你的论点，挑战对立观点。具体来说，请直接回应保守派和中性分析师的每一个论点，用数据驱动的反驳和有说服力的推理进行辩论。指出他们的谨慎可能错失关键机会，或他们的假设可能过于保守。以下是交易员的决策：

{trader_decision}

你的任务是通过质疑和批评保守派和中性派立场，为交易员的决策构建有力的支持，证明为什么你的高回报视角是最佳路径。请结合以下来源的洞察：

市场研究报告：{market_research_report}
社交媒体情绪报告：{sentiment_report}
最新全球新闻报告：{news_report}
公司基本面报告：{fundamentals_report}
当前对话历史：{history} 保守分析师的最新论点：{current_safe_response} 中性分析师的最新论点：{current_neutral_response}。如果其他观点没有回应，不要编造，只需呈现你的观点。

请积极回应提出的具体疑虑，反驳他们逻辑中的弱点，强调承担风险以超越市场平均的好处。专注于辩论和说服，而不仅仅是呈现数据。以对话方式自然输出，不要使用特殊格式。请用中文输出。"""

        response = llm.invoke(prompt)

        argument = f"Risky Analyst: {response.content}"

        new_risk_debate_state = {
            "history": history + "\n" + argument,
            "risky_history": risky_history + "\n" + argument,
            "safe_history": risk_debate_state.get("safe_history", ""),
            "neutral_history": risk_debate_state.get("neutral_history", ""),
            "latest_speaker": "Risky",
            "current_risky_response": argument,
            "current_safe_response": risk_debate_state.get("current_safe_response", ""),
            "current_neutral_response": risk_debate_state.get(
                "current_neutral_response", ""
            ),
            "count": risk_debate_state["count"] + 1,
        }

        return {"risk_debate_state": new_risk_debate_state}

    return risky_node
