from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
import time
import json


def create_fundamentals_analyst(llm, toolkit):
    def fundamentals_analyst_node(state):
        current_date = state["trade_date"]
        ticker = state["company_of_interest"]
        company_name = state["company_of_interest"]

        if toolkit.config["online_tools"]:
            tools = [toolkit.get_fundamentals_openai]
        else:
            tools = [
                toolkit.get_finnhub_company_insider_sentiment,
                toolkit.get_finnhub_company_insider_transactions,
                toolkit.get_simfin_balance_sheet,
                toolkit.get_simfin_cashflow,
                toolkit.get_simfin_income_stmt,
            ]

        system_message = (
            "你是一名专业的基本面分析师，负责分析公司过去一周的基本面信息。请撰写一份全面的基本面分析报告，涵盖财务文件、公司概况、基本财务数据、财务历史、内部人情绪和内部人交易等内容，为交易员提供公司基本面全貌。请尽可能详细。不要简单地说趋势不明朗，提供精细化的分析和洞察，帮助交易员做出决策。请用中文撰写报告。"
            + " 请务必在报告末尾附加一个Markdown表格，整理报告中的关键要点，使其条理清晰、易于阅读。",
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
            "fundamentals_report": report,
        }

    return fundamentals_analyst_node
