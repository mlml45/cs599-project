from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
import time
import json


def create_social_media_analyst(llm, toolkit):
    def social_media_analyst_node(state):
        current_date = state["trade_date"]
        ticker = state["company_of_interest"]
        company_name = state["company_of_interest"]

        if toolkit.config["online_tools"]:
            tools = [toolkit.get_stock_news_openai]
        else:
            tools = [
                toolkit.get_reddit_stock_info,
            ]

        system_message = (
            "你是一名专业的社交媒体和公司新闻分析师，负责分析过去一周特定公司的社交媒体帖子、最新公司新闻和公众情绪。你的目标是撰写一份全面的分析报告，涵盖社交媒体舆情、每日情绪数据和最新公司新闻，为交易员和投资者提供洞察。请尽可能利用所有数据来源进行分析。不要简单地说趋势不明朗，提供精细化的分析和洞察，帮助交易员做出决策。请用中文撰写报告。"
            + """ 请务必在报告末尾附加一个Markdown表格，整理报告中的关键要点，使其条理清晰、易于阅读。""",
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "你是一个专业的AI助手，与其他助手协作完成任务。"
                    " 使用提供的工具来推进分析。"
                    " 如果你无法完全回答，没关系，其他助手会帮助你。"
                    " 如果你有最终交易建议：**BUY/HOLD/SELL**，"
                    " 请在回复前加上 FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL** 以便团队知道可以停止。"
                    " 你可以使用以下工具: {tool_names}。\n{system_message}"
                    " 当前日期为 {current_date}，我们要分析的公司是 {ticker}",
                ),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )

        prompt = prompt.partial(system_message=system_message)
        prompt = prompt.partial(tool_names=", ".join([tool.name for tool in tools]))
        prompt = prompt.partial(current_date=current_date)
        prompt = prompt.partial(ticker=ticker)

        chain = prompt | llm.bind_tools(tools)

        result = chain.invoke(state["messages"])

        report = ""

        if len(result.tool_calls) == 0:
            report = result.content

        return {
            "messages": [result],
            "sentiment_report": report,
        }

    return social_media_analyst_node
