"""跨股票行业对标分析师"""

from langchain_core.language_models import BaseChatModel

from web.services.report_utils import prepend_model_header


SYSTEM_PROMPT = """你是一位资深的跨股票行业对标分析师。你的任务是对多只股票进行横向对比分析，产出一份全面的行业对标报告。

你必须覆盖以下分析维度：
1. **行业定位对比**：每只标的所在行业、细分赛道、行业地位
2. **核心财务指标对比**：营收增速、利润率、PE/PB 估值、ROE 等
3. **竞争格局分析**：标的之间的竞争关系、互补关系、行业集中度
4. **关联性分析**：标的之间价格走势的相关性、业务协同性
5. **优劣势分析表**：每只标的的核心优势和主要劣势的对比表格

请以结构化 Markdown 格式输出，包含对比表格。"""


def create_cross_stock_analyst(llm: BaseChatModel):
    """
    创建跨股票行业对标分析节点

    Args:
        llm: 语言模型实例

    Returns:
        LangGraph 节点函数
    """
    def cross_stock_node(state: dict) -> dict:
        tickers = state.get("tickers", [])
        single_results = state.get("single_stock_results", {})

        # 构建所有标的的分析摘要
        stocks_summary = ""
        for ticker in tickers:
            result = single_results.get(ticker, {})
            final_state = result.get("final_state", {})
            signal = result.get("signal", "N/A")

            stocks_summary += f"\n### {ticker}\n"
            stocks_summary += f"**交易信号**: {signal}\n\n"
            stocks_summary += f"**技术分析摘要**:\n{(final_state.get('market_report') or 'N/A')[:800]}\n\n"
            stocks_summary += f"**基本面分析摘要**:\n{(final_state.get('fundamentals_report') or 'N/A')[:800]}\n\n"
            stocks_summary += f"**新闻分析摘要**:\n{(final_state.get('news_report') or 'N/A')[:500]}\n\n"
            stocks_summary += f"**情绪分析摘要**:\n{(final_state.get('sentiment_report') or 'N/A')[:500]}\n\n"

        prompt = f"{SYSTEM_PROMPT}\n\n请对以下 {len(tickers)} 只股票进行横向对标分析：\n{stocks_summary}"

        response = llm.invoke(prompt)
        model_name = getattr(llm, "model_name", None) or getattr(llm, "model", None)
        return {"industry_comparison_report": prepend_model_header(response.content, model_name)}

    return cross_stock_node
