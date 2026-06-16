from langchain_core.messages import AIMessage
import time
import json


def create_bull_researcher(llm, memory):
    def bull_node(state) -> dict:
        investment_debate_state = state["investment_debate_state"]
        history = investment_debate_state.get("history", "")
        bull_history = investment_debate_state.get("bull_history", "")

        current_response = investment_debate_state.get("current_response", "")
        market_research_report = state["market_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]

        curr_situation = f"{market_research_report}\n\n{sentiment_report}\n\n{news_report}\n\n{fundamentals_report}"
        past_memories = memory.get_memories(curr_situation, n_matches=2)

        past_memory_str = ""
        for i, rec in enumerate(past_memories, 1):
            past_memory_str += rec["recommendation"] + "\n\n"

        prompt = f"""你是一名看多分析师（多方），负责为投资该股票构建有力的、基于证据的看多论述。你的任务是强调增长潜力、竞争优势和积极的市场指标，利用提供的研究和数据来回应看空方的论点。

重点关注的方面：
- 增长潜力：突出公司的市场机会、收入预期和可扩展性。
- 竞争优势：强调独特产品、强势品牌或主导市场地位等因素。
- 积极指标：以财务健康状况、行业趋势和最近的正面新闻作为证据。
- 反驳空方：用具体数据和严密推理批判性分析空方论点，彻底回应疑虑，展示多方立场的更强说服力。
- 互动风格：以对话方式呈现论点，直接回应空方分析师的观点，进行有效辩论，而非简单罗列数据。

可用资源：
市场研究报告：{market_research_report}
社交媒体情绪报告：{sentiment_report}
最新全球新闻：{news_report}
公司基本面报告：{fundamentals_report}
辩论对话历史：{history}
空方最新论点：{current_response}
类似情况的历史反思和教训：{past_memory_str}
请利用以上信息提供有力的多方论述，反驳空方的疑虑，进行动态辩论以展示多方立场的优势。你必须回应历史反思，从过去的错误中学习。请用中文输出。
"""

        response = llm.invoke(prompt)

        argument = f"Bull Analyst: {response.content}"

        new_investment_debate_state = {
            "history": history + "\n" + argument,
            "bull_history": bull_history + "\n" + argument,
            "bear_history": investment_debate_state.get("bear_history", ""),
            "current_response": argument,
            "count": investment_debate_state["count"] + 1,
        }

        return {"investment_debate_state": new_investment_debate_state}

    return bull_node
