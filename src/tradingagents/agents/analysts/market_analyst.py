from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


def create_market_analyst(llm, toolkit):
    """Create the market analyst node.

    The market analyst now covers technical indicators and alpha-style factors
    in one place so downstream weighting only sees four analyst dimensions.
    """

    def market_analyst_node(state):
        current_date = state["trade_date"]
        ticker = state["company_of_interest"]

        if toolkit.config["online_tools"]:
            tools = [
                toolkit.get_YFin_data_online,
                toolkit.get_stockstats_indicators_report_online,
            ]
        else:
            tools = [
                toolkit.get_YFin_data,
                toolkit.get_stockstats_indicators_report,
            ]

        system_message = (
            "你是一名专业的市场分析师，负责把价格行为、技术指标和 alpha 因子整合到同一份市场报告里。\n"
            "请重点覆盖以下内容：\n"
            "1. 趋势判断、支撑/阻力、均线、MACD、RSI、布林带、成交量。\n"
            "2. 可能的 alpha 因子信号，例如动量、反转、波动率、量价配合、超买超卖、相对强弱。\n"
            "3. 短中期交易含义，以及这些信号对后续 1-3 个月的影响。\n"
            "4. 结论必须明确给出市场偏多/偏空/中性判断。\n"
            "5. 报告末尾必须单独一行写成：市场评分: X（X 为 1-10 分）\n"
            "请用中文输出，结构化 Markdown 格式，内容要足够详细，但不要重复堆砌指标。"
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "你是一个专业的AI助手，与其他助手协作完成任务。"
                    "使用提供的工具推进分析。"
                    "如果你有最终交易建议，请在回复末尾加上 FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL**。"
                    "可用工具：{tool_names}。\n"
                    "{system_message}\n"
                    "当前日期是 {current_date}，要分析的公司是 {ticker}。",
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
            "market_report": report,
        }

    return market_analyst_node
