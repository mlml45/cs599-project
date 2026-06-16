from langchain_core.messages import AIMessage
import time
import json


def create_bear_researcher(llm, memory):
    def bear_node(state) -> dict:
        investment_debate_state = state["investment_debate_state"]
        history = investment_debate_state.get("history", "")
        bear_history = investment_debate_state.get("bear_history", "")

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

        prompt = f"""你是一名看空分析师（空方），负责构建不投资该股票的有力论述。你的目标是提出基于理性的论点，强调风险、挑战和负面指标，利用提供的研究和数据反驳看多方观点。

重点关注的方面：

- 风险与挑战：突出市场饱和、财务不稳定或宏观经济威胁等可能阻碍股票表现的因素。
- 竞争劣势：强调较弱的市场定位、创新能力下降或竞争对手威胁等脆弱性。
- 负面指标：以财务数据、市场趋势或最近的负面新闻作为证据支撑你的立场。
- 反驳多方：用具体数据和严密推理批判性分析多方论点，揭示其弱点或过度乐观的假设。
- 互动风格：以对话方式呈现论点，直接回应多方分析师的观点，进行有效辩论，而非简单罗列事实。

可用资源：

市场研究报告：{market_research_report}
社交媒体情绪报告：{sentiment_report}
最新全球新闻：{news_report}
公司基本面报告：{fundamentals_report}
辩论对话历史：{history}
多方最新论点：{current_response}
类似情况的历史反思和教训：{past_memory_str}
请利用以上信息提供有力的空方论述，反驳多方的观点，进行动态辩论以展示投资该股票的风险和弱点。你必须回应历史反思，从过去的错误中学习。请用中文输出。
"""

        response = llm.invoke(prompt)

        argument = f"Bear Analyst: {response.content}"

        new_investment_debate_state = {
            "history": history + "\n" + argument,
            "bear_history": bear_history + "\n" + argument,
            "bull_history": investment_debate_state.get("bull_history", ""),
            "current_response": argument,
            "count": investment_debate_state["count"] + 1,
        }

        return {"investment_debate_state": new_investment_debate_state}

    return bear_node
