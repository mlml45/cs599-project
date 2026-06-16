"""组合分析师 — 对每只股票运行 4 个分析师，生成组合总分析报告

4 个分析师：市场技术、新闻舆情、情绪面、基本面
每只股票独立分析，最终汇总成一份组合总报告，供后续辩论/交易员/风控使用。
"""

from langchain_core.language_models import BaseChatModel
from tradingagents.agents.utils.technical_snapshot import compute_technical_snapshot
from web.services.llm_retry import invoke_with_retry
from web.services.report_utils import prepend_model_header


# ─────────────── 市场/技术分析师 ───────────────

MARKET_ANALYST_SYSTEM = """你是一位专业的市场技术分析师。请根据以下股票的价格数据，进行技术面分析。

## 分析维度
1. **趋势判断**：当前处于上涨/下跌/震荡趋势，趋势强度如何
2. **支撑与阻力**：关键支撑位和阻力位的价格
3. **技术指标信号**：均线、RSI、MACD 等指标的信号
4. **成交量分析**：量价配合情况
5. **短期走势预判**：未来 1-3 个月的可能走势

## 输出要求
- 用中文输出
- 结构化 Markdown 格式
- 给出技术面结论：看多/看空/中性
- **最后一行必须单独写成：技术面评分: X** （X是1-10的数字，1分最差10分最好，要有区分度）"""


# ─────────────── 新闻分析师 ───────────────

NEWS_ANALYST_SYSTEM = """你是一位专业的新闻分析师。请根据以下股票的信息，分析近期可能影响股价的新闻事件。

## 分析维度
1. **行业动态**：该股票所在行业最近的重大事件和政策变化
2. **公司新闻**：该公司近期的重大公告、业绩预告、重大事项
3. **宏观环境**：影响该股票的宏观经济因素
4. **利好/利空因素**：列出主要利好和利空因素
5. **新闻面影响评估**：新闻面整体偏多/偏空/中性

## 输出要求
- 用中文输出
- 结构化 Markdown 格式
- 给出新闻面结论：偏多/偏空/中性
- **最后一行必须单独写成：新闻面评分: X** （X是1-10的数字，要有区分度）"""


# ─────────────── 情绪分析师 ───────────────

SENTIMENT_ANALYST_SYSTEM = """你是一位专业的市场情绪分析师。请根据以下股票的信息，分析市场对该股票的情绪状态。

## 分析维度
1. **投资者情绪**：散户和机构投资者的情绪倾向
2. **资金流向**：主力资金、北向资金的进出情况
3. **市场热度**：该股票的关注度和讨论热度
4. **恐慌/贪婪指数**：当前市场情绪偏向
5. **情绪趋势**：情绪是转好/转差/持平

## 输出要求
- 用中文输出
- 结构化 Markdown 格式
- 给出情绪面结论：乐观/悲观/中性
- **最后一行必须单独写成：情绪面评分: X** （X是1-10的数字，要有区分度）"""


# ─────────────── 基本面分析师 ───────────────

FUNDAMENTALS_ANALYST_SYSTEM = """你是一位专业的基本面分析师。请根据以下股票的数据，进行基本面分析。

## 分析维度
1. **估值水平**：PE、PB 等估值指标是否合理
2. **盈利能力**：ROE、净利率、营收增速等
3. **财务健康**：资产负债率、现金流、偿债能力
4. **行业地位**：在行业中的竞争力和市场份额
5. **成长性**：未来 1-3 年的成长预期

## 输出要求
- 用中文输出
- 结构化 Markdown 格式
- 给出基本面结论：优秀/一般/较差
- **最后一行必须单独写成：基本面评分: X** （X是1-10的数字，要有区分度）"""


# ─────────────── 汇总分析师 ───────────────

SUMMARY_ANALYST_SYSTEM = """你是一位投资总监。你需要汇总所有分析师对多只股票的分析报告，生成一份组合总分析报告。

## 输出要求

### 1. 各股综合评分表
用 Markdown 表格列出每只股票的评分（使用给定的评分数值，不要自行修改）：

| 股票 | 技术面 | 新闻面 | 情绪面 | 基本面 | 综合评分 |
|------|--------|--------|--------|--------|----------|

### 2. 各股关键发现
对每只股票，用 2-3 句话总结最重要的发现。

### 3. 组合层面观察
- 哪些股票相互关联，同涨同跌风险如何
- 行业集中度如何
- 整体风险偏好是否匹配

### 4. 权重思路
基于分析结果，解释为什么某些股票应当高配、标配或低配。"""


def run_portfolio_analysis(
    llm: BaseChatModel,
    tickers: list[str],
    stocks_data: dict,
    stock_names: dict = None,
    trade_date: str = None,
    on_progress=None,
) -> dict:
    """
    对每只股票运行 4 个分析师，汇总成组合总分析报告

    Args:
        llm: 语言模型
        tickers: 股票代码列表
        stocks_data: {ticker: {"price": float, ...}}
        stock_names: {ticker: 中文名} 可选
        trade_date: 交易日期，用于计算技术快照

    Returns:
        {
            "stock_reports": {ticker: {"market": str, "news": str, "sentiment": str, "fundamentals": str}},
            "summary_report": str,
        }
    """
    stock_names = stock_names or {}
    stock_reports = {}
    stock_raw_scores = {}  # {ticker: [score1, score2, ...]} 每个分析师一个分

    # 构建横向对比表，让每个分析师看到所有股票的数据，便于相对打分
    peer_compare = "## 股票池横向对比\n"
    peer_compare += "| 股票 | 价格 | 区间涨幅 | 波动率 | 日均成交量 |\n"
    peer_compare += "|------|------|----------|--------|------------|\n"
    for t in tickers:
        sd_t = stocks_data.get(t, {})
        cn = stock_names.get(t, "")
        dn = f"{cn}({t})" if cn else t
        peer_compare += (
            f"| {dn} | {sd_t.get('price', 0):.2f} | "
            f"{sd_t.get('return', 0):.2%} | "
            f"{sd_t.get('volatility', 0):.2%} | "
            f"{sd_t.get('volume', 0):,.0f} |\n"
        )
    peer_compare += "\n请参考横向对比数据，给出相对评分（表现好的给高分，差的给低分，拉开差距）。\n\n"

    for ticker in tickers:
        sd = stocks_data.get(ticker, {})
        price = sd.get("price", 0)
        ret = sd.get("return", 0)
        vol = sd.get("volatility", 0)
        volume = sd.get("volume", 0)
        high = sd.get("high", 0)
        low = sd.get("low", 0)
        cn_name = stock_names.get(ticker, "")
        display_name = f"{cn_name}({ticker})" if cn_name else ticker

        stock_context = (
            f"## {display_name} 数据\n"
            f"- 当前价格: {price:.2f}\n"
            f"- 区间涨幅: {ret:.2%}\n"
            f"- 区间最高: {high:.2f}\n"
            f"- 区间最低: {low:.2f}\n"
            f"- 年化波动率: {vol:.2%}\n"
            f"- 平均日成交量: {volume:,.0f}\n"
        )

        # Inject technical snapshot for market analyst
        if trade_date:
            tech_snapshot = compute_technical_snapshot(ticker, trade_date)
            if tech_snapshot:
                stock_context += f"\n{tech_snapshot}\n"

        # 市场技术分析
        market_report = invoke_with_retry(
            llm,
            f"{MARKET_ANALYST_SYSTEM}\n\n{peer_compare}{stock_context}\n请进行技术面分析。"
        ).content

        # 新闻分析
        news_report = invoke_with_retry(
            llm,
            f"{NEWS_ANALYST_SYSTEM}\n\n{peer_compare}{stock_context}\n请进行新闻面分析。"
        ).content

        # 情绪分析
        sentiment_report = invoke_with_retry(
            llm,
            f"{SENTIMENT_ANALYST_SYSTEM}\n\n{peer_compare}{stock_context}\n请进行情绪面分析。"
        ).content

        # 基本面分析
        fundamentals_report = invoke_with_retry(
            llm,
            f"{FUNDAMENTALS_ANALYST_SYSTEM}\n\n{peer_compare}{stock_context}\n请进行基本面分析。"
        ).content

        stock_reports[ticker] = {
            "market": market_report,
            "news": news_report,
            "sentiment": sentiment_report,
            "fundamentals": fundamentals_report,
        }

        # 从每个分析师报告中提取评分
        import re
        scores_found = []
        for report in [market_report, news_report, sentiment_report, fundamentals_report]:
            score = None
            m = re.search(r'评\s*分\s*[:：]\s*(\d+\.?\d*)', report)
            if m:
                v = float(m.group(1))
                if 1 <= v <= 10:
                    score = v
            if score is None:
                nums = re.findall(r'(\d+\.?\d*)\s*分', report)
                valid = [float(n) for n in nums if 1 <= float(n) <= 10]
                if valid:
                    score = valid[-1]
            if score is not None:
                scores_found.append(score)

        if scores_found:
            stock_raw_scores[ticker] = scores_found
            import logging
            avg = sum(scores_found) / len(scores_found)
            logging.getLogger(__name__).info(
                f"[Analyst] {ticker} 各分析师评分: {scores_found}, 平均: {avg:.1f}"
            )

        if on_progress:
            idx = tickers.index(ticker) + 1
            on_progress(idx, len(tickers), ticker, scores_found)

    # ─── 最终评分：直接取4个分析师评分的平均值 ───
    import logging
    final_scores = {}
    for t in tickers:
        raw_list = stock_raw_scores.get(t, [])
        if raw_list:
            final_scores[t] = round(sum(raw_list) / len(raw_list), 1)
        else:
            final_scores[t] = 5.0

    logging.getLogger(__name__).info(f"[Analyst] 最终评分(分析师平均): {final_scores}")

    # 汇总组合总报告
    all_reports_text = ""
    for ticker in tickers:
        cn_name = stock_names.get(ticker, "")
        display_name = f"{cn_name}({ticker})" if cn_name else ticker
        sr = stock_reports[ticker]
        avg_score = final_scores.get(ticker, 5.0)
        all_reports_text += f"\n## {display_name}\n"
        all_reports_text += f"### 技术分析\n{sr['market'][:500]}\n\n"
        all_reports_text += f"### 新闻分析\n{sr['news'][:500]}\n\n"
        all_reports_text += f"### 情绪分析\n{sr['sentiment'][:500]}\n\n"
        all_reports_text += f"### 基本面分析\n{sr['fundamentals'][:500]}\n\n"
        all_reports_text += f"### 综合评分\n{avg_score}\n\n"

    display_tickers = []
    for t in tickers:
        cn = stock_names.get(t, "")
        display_tickers.append(f"{cn}({t})" if cn else t)

    summary_prompt = (
        f"{SUMMARY_ANALYST_SYSTEM}\n\n"
        f"## 股票池\n{', '.join(display_tickers)}\n\n"
        f"## 各股综合评分（已由4位分析师独立打分取平均，无需重新评分）\n"
    )
    for t in tickers:
        cn = stock_names.get(t, "")
        dn = f"{cn}({t})" if cn else t
        summary_prompt += f"- {dn}: {final_scores.get(t, 5.0)}\n"
    summary_prompt += (
        f"\n重要：综合评分表不要输出 BUY/HOLD/SELL/AVOID 之类的离散建议标签，"
        f"只保留评分、权重理解和比较分析。评分必须使用上面给定的数值，不要自行修改。\n\n"
        f"## 各股分析报告\n{all_reports_text}\n\n"
        f"请生成组合总分析报告。"
    )
    summary_response = invoke_with_retry(llm, summary_prompt)
    summary_text = summary_response.content
    model_name = getattr(llm, "model_name", None) or getattr(llm, "model", None)
    for ticker in list(stock_reports.keys()):
        for report_key, report_text in list(stock_reports[ticker].items()):
            stock_reports[ticker][report_key] = prepend_model_header(report_text, model_name)
    summary_text = prepend_model_header(summary_text, model_name)

    logging.getLogger(__name__).info(f"[Analyst] 汇总报告前800字: {summary_text[:800]}")

    return {
        "stock_reports": stock_reports,
        "summary_report": summary_text,
        "stock_scores": final_scores,
    }


