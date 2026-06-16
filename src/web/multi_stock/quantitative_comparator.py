"""量化比价评分分析师"""

from langchain_core.language_models import BaseChatModel

from web.services.report_utils import prepend_model_header


SYSTEM_PROMPT = """你是一位专业的量化比价分析师。你的任务是基于多只股票的分析报告和行业对标结果，构建量化评分体系，对所有标的进行投资性价比评分和优先级排序。

评分维度（每项 1-10 分）：
1. **成长潜力**：营收增速、市场扩张空间、技术创新能力
2. **价值吸引力**：估值水平（PE/PB/PS）、安全边际
3. **技术动量**：价格趋势、技术指标信号强度
4. **基本面质量**：盈利能力、财务健康度、现金流
5. **风险调整收益**：综合评分 = 加权总分 - 风险折价

输出要求：
1. 每只标的的五维评分表（Markdown 表格）
2. 综合评分排名（从高到低）
3. 投资优先级划分（强烈推荐 / 推荐 / 中性 / 谨慎 / 回避）
4. 简要评分理由（每只标的 2-3 句话）"""


def create_quantitative_comparator(llm: BaseChatModel):
    """
    创建量化比价评分节点

    Args:
        llm: 语言模型实例

    Returns:
        LangGraph 节点函数
    """
    def quant_node(state: dict) -> dict:
        tickers = state.get("tickers", [])
        industry_report = state.get("industry_comparison_report", "N/A")
        single_results = state.get("single_stock_results", {})

        # 构建评分输入
        stocks_data = ""
        for ticker in tickers:
            result = single_results.get(ticker, {})
            final_state = result.get("final_state", {})
            signal = result.get("signal", "N/A")

            stocks_data += f"\n### {ticker} (信号: {signal})\n"
            stocks_data += f"技术报告: {(final_state.get('market_report') or 'N/A')[:500]}\n"
            stocks_data += f"基本面: {(final_state.get('fundamentals_report') or 'N/A')[:500]}\n"
            stocks_data += f"交易决策: {(final_state.get('final_trade_decision') or 'N/A')[:300]}\n"

        prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            f"## 行业对标报告\n{industry_report}\n\n"
            f"## 各标的详细数据\n{stocks_data}\n\n"
            f"请对以上 {len(tickers)} 只标的进行量化评分和优先级排序。"
        )

        response = llm.invoke(prompt)
        model_name = getattr(llm, "model_name", None) or getattr(llm, "model", None)
        return {
            "quantitative_scores": prepend_model_header(response.content, model_name),
            "investment_ranking": prepend_model_header(response.content, model_name),
        }

    return quant_node
