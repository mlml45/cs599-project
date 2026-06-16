"""PDF 报告导出"""

import json
import os
import tempfile
from datetime import datetime
from html import escape as html_escape

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak,
    )
    from reportlab.lib import colors
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    REPORTLAB_AVAILABLE = True
except Exception:
    A4 = None
    ParagraphStyle = None
    SimpleDocTemplate = None
    Paragraph = None
    Spacer = None
    Table = None
    TableStyle = None
    PageBreak = None
    colors = None
    pdfmetrics = None
    TTFont = None
    REPORTLAB_AVAILABLE = False

from web.export.fallback_exporter import (
    build_backtest_sections,
    build_task_sections,
    export_pdf_via_browser,
)


def _register_chinese_font():
    """注册中文字体，使用系统 SimHei TTF（嵌入字体数据，确保中文正常显示）"""
    for name, path in [
        ("SimHei", "C:/Windows/Fonts/simhei.ttf"),
        ("Microsoft YaHei", "C:/Windows/Fonts/msyh.ttc"),
        ("SimSun", "C:/Windows/Fonts/simsun.ttc"),
    ]:
        if os.path.exists(path):
            try:
                pdfmetrics.registerFont(TTFont(name, path))
                return name
            except Exception:
                continue
    return None


def _register_chinese_fonts():
    """注册 Windows 中文字体"""

    font_candidates = [
        ("SimHei", "C:/Windows/Fonts/simhei.ttf"),
        ("Microsoft YaHei", "C:/Windows/Fonts/msyh.ttc"),
        ("SimSun", "C:/Windows/Fonts/simsun.ttc"),
    ]
    for name, path in font_candidates:
        if os.path.exists(path):
            try:
                pdfmetrics.registerFont(TTFont(name, path))
                return name
            except Exception:
                continue
    return None


def _strip_markdown(text: str) -> str:
    """清理 Markdown 格式符号"""
    if not text:
        return ""
    import re
    # 去掉表格分隔线 (|---|---|)
    text = re.sub(r'\|[-:\s]+\|', '', text)
    # 去掉 # 标题标记
    text = re.sub(r'^#{1,6}\s*', '', text, flags=re.MULTILINE)
    # 去掉 **加粗** 和 *斜体*
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    text = re.sub(r'\*(.+?)\*', r'\1', text)
    # 去掉行首的 | 表格竖线（保留内容）
    text = re.sub(r'^\s*\|', '', text, flags=re.MULTILINE)
    text = re.sub(r'\|\s*$', '', text, flags=re.MULTILINE)
    # 去掉 > 引用标记
    text = re.sub(r'^>\s*', '', text, flags=re.MULTILINE)
    # 去掉 ``` 代码块标记
    text = re.sub(r'```\w*\n?', '', text)
    # 去掉行内 ` 代码标记
    text = re.sub(r'`(.+?)`', r'\1', text)
    # 去掉 --- 分隔线
    text = re.sub(r'^-{3,}$', '', text, flags=re.MULTILINE)
    return text


def _safe_text(text: str) -> str:
    """安全转义文本用于 reportlab Paragraph（XML 格式）"""
    if not text:
        return ""
    text = _strip_markdown(str(text))
    # 先转义 XML 特殊字符
    text = html_escape(text)
    # 保留换行为 <br/>
    text = text.replace("\n", "<br/>")
    return text


def export_pdf(task, results) -> str:
    """
    将分析结果导出为 PDF

    Args:
        task: TaskRecord 任务记录
        results: list[ResultRecord] 结果列表

    Returns:
        PDF 文件路径
    """
    if not REPORTLAB_AVAILABLE:
        title, meta_lines, sections = build_task_sections(task, results)
        return export_pdf_via_browser(title, meta_lines, sections, f"report_{task.task_id}")

    # 注册中文字体
    chinese_font = _register_chinese_fonts()

    output_dir = tempfile.mkdtemp()
    output_path = os.path.join(output_dir, f"report_{task.task_id}.pdf")

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=20 * mm,
        leftMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
    )

    styles = getSampleStyleSheet()

    # 如果有中文字体，设置到所有样式中
    font_name = chinese_font or "Helvetica"

    styles.add(ParagraphStyle(
        name="CustomTitle",
        parent=styles["Title"],
        fontName=font_name,
        fontSize=20,
        spaceAfter=30,
    ))
    styles.add(ParagraphStyle(
        name="SectionHeader",
        parent=styles["Heading1"],
        fontName=font_name,
        fontSize=14,
        spaceBefore=20,
        spaceAfter=10,
        textColor=colors.HexColor("#1a5276"),
    ))
    styles.add(ParagraphStyle(
        name="SubHeader",
        parent=styles["Heading2"],
        fontName=font_name,
        fontSize=12,
        spaceBefore=15,
        spaceAfter=8,
        textColor=colors.HexColor("#2c3e50"),
    ))
    styles.add(ParagraphStyle(
        name="BodyText2",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=10,
        leading=14,
        spaceAfter=6,
    ))
    # 表格单元格样式
    styles.add(ParagraphStyle(
        name="CellText",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=9,
        leading=12,
    ))
    styles.add(ParagraphStyle(
        name="CellHeader",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=9,
        leading=12,
        textColor=colors.white,
    ))

    story = []

    # 标题
    mode_names = {
        "single_stock": "单股票分析报告",
        "serial_multi": "多股票串行分析报告",
        "comparative": "多股票对比组合分析报告",
    }
    title = mode_names.get(task.task_type, "分析报告")
    story.append(Paragraph(f"TradingAgents {title}", styles["CustomTitle"]))
    story.append(
        Paragraph(f"任务ID: {task.task_id} | 分析日期: {task.trade_date}", styles["BodyText2"])
    )
    story.append(
        Paragraph(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles["BodyText2"])
    )
    story.append(Spacer(1, 10))

    for result in results:
        try:
            data = json.loads(result.data) if result.data else {}
        except (json.JSONDecodeError, TypeError):
            data = {}

        if result.result_type == "single_stock":
            _add_single_stock_section(story, result.ticker, data, styles)
        elif result.result_type == "summary":
            _add_summary_section(story, data, styles)
        elif result.result_type == "portfolio":
            _add_portfolio_section(story, data, styles)

    doc.build(story)
    return output_path


def _add_single_stock_section(story, ticker, data, styles):
    """添加单标的分析段落"""
    story.append(Paragraph(f"标的分析: {ticker}", styles["SectionHeader"]))

    final_state = data.get("final_state", {})
    signal = data.get("signal", "N/A")

    story.append(Paragraph(f"<b>交易信号: {signal}</b>", styles["BodyText2"]))
    story.append(Spacer(1, 5))

    # 分析师报告段落
    report_sections = [
        ("市场技术分析报告", "market_report"),
        ("基本面分析报告", "fundamentals_report"),
        ("新闻分析报告", "news_report"),
        ("社交媒体舆情报告", "sentiment_report"),
    ]

    for section_name, key in report_sections:
        content = final_state.get(key, "")
        if content:
            story.append(Paragraph(section_name, styles["SubHeader"]))
            text = _safe_text(content[:3000])
            story.append(Paragraph(text, styles["BodyText2"]))
            story.append(Spacer(1, 5))

    # 投资辩论
    debate_state = final_state.get("investment_debate_state", {})
    if debate_state:
        story.append(Paragraph("投资辩论", styles["SubHeader"]))
        if debate_state.get("bull_history"):
            story.append(Paragraph("看多方观点:", styles["BodyText2"]))
            text = _safe_text(debate_state["bull_history"][:2000])
            story.append(Paragraph(text, styles["BodyText2"]))
        if debate_state.get("bear_history"):
            story.append(Paragraph("看空方观点:", styles["BodyText2"]))
            text = _safe_text(debate_state["bear_history"][:2000])
            story.append(Paragraph(text, styles["BodyText2"]))
        if debate_state.get("judge_decision"):
            story.append(Paragraph("裁判决策:", styles["BodyText2"]))
            text = _safe_text(debate_state["judge_decision"][:2000])
            story.append(Paragraph(text, styles["BodyText2"]))
        story.append(Spacer(1, 5))

    # 投资计划和交易决策
    for label, key in [
        ("投资计划", "investment_plan"),
        ("交易员建议", "trader_investment_plan"),
    ]:
        content = final_state.get(key, "")
        if content:
            story.append(Paragraph(label, styles["SubHeader"]))
            text = _safe_text(content[:2000])
            story.append(Paragraph(text, styles["BodyText2"]))
            story.append(Spacer(1, 5))

    # 风险辩论
    risk_state = final_state.get("risk_debate_state", {})
    if risk_state:
        story.append(Paragraph("风险评估", styles["SubHeader"]))
        for label, key in [
            ("激进观点", "risky_history"),
            ("保守观点", "safe_history"),
            ("中性观点", "neutral_history"),
        ]:
            content = risk_state.get(key, "")
            if content:
                story.append(Paragraph(f"{label}:", styles["BodyText2"]))
                text = _safe_text(content[:1500])
                story.append(Paragraph(text, styles["BodyText2"]))
        if risk_state.get("judge_decision"):
            story.append(Paragraph("风控裁判决策:", styles["BodyText2"]))
            text = _safe_text(risk_state["judge_decision"][:2000])
            story.append(Paragraph(text, styles["BodyText2"]))
        story.append(Spacer(1, 5))

    # 最终交易决策
    decision = final_state.get("final_trade_decision", "")
    if decision:
        story.append(Paragraph("最终交易决策", styles["SubHeader"]))
        text = _safe_text(decision[:3000])
        story.append(Paragraph(text, styles["BodyText2"]))

    story.append(PageBreak())


def _add_summary_section(story, data, styles):
    """添加汇总段落"""
    story.append(Paragraph("多股票分析汇总", styles["SectionHeader"]))

    summary_table = data.get("summary_table", [])
    if summary_table:
        table_data = [[
            Paragraph(_safe_text("标的"), styles["CellHeader"]),
            Paragraph(_safe_text("信号"), styles["CellHeader"]),
            Paragraph(_safe_text("交易决策"), styles["CellHeader"]),
        ]]
        for item in summary_table:
            table_data.append([
                Paragraph(_safe_text(item.get("ticker", "")), styles["CellText"]),
                Paragraph(_safe_text(item.get("signal", "")), styles["CellText"]),
                Paragraph(_safe_text((item.get("trade_decision") or "")[:100]), styles["CellText"]),
            ])
        table = Table(table_data)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
        ]))
        story.append(table)


def _add_portfolio_section(story, data, styles):
    """添加组合方案段落"""
    story.append(Paragraph("投资组合方案", styles["SectionHeader"]))

    # 用预注册的中文字体样式创建表格单元格
    def _pcell(text):
        return Paragraph(_safe_text(str(text)), styles["CellText"])

    def _phcell(text):
        return Paragraph(_safe_text(str(text)), styles["CellHeader"])

    weights = data.get("weights") or data.get("adjusted_weights") or data.get("final_weights", {})
    if weights:
        story.append(Paragraph("组合权重分配", styles["SubHeader"]))
        table_data = [[_phcell("标的"), _phcell("权重")]]
        for ticker, weight in weights.items():
            table_data.append([_pcell(ticker), _pcell(f"{float(weight):.1%}")])
        table = Table(table_data)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a5276")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ]))
        story.append(table)

    # 分析师评分（含小分）
    stock_scores = data.get("stock_scores", {})
    scorecards = data.get("deterministic_scorecards", {})
    if stock_scores or scorecards:
        story.append(Paragraph("分析师综合评分", styles["SubHeader"]))
        table_data = [[_phcell("标的"), _phcell("技术面"), _phcell("新闻面"), _phcell("情绪面"), _phcell("基本面"), _phcell("综合")]]
        for ticker, score in stock_scores.items():
            sc = scorecards.get(ticker, {}).get("component_scores", {})
            table_data.append([
                _pcell(ticker),
                _pcell(f"{sc.get('market', 0):.1f}"),
                _pcell(f"{sc.get('news', 0):.1f}"),
                _pcell(f"{sc.get('sentiment', 0):.1f}"),
                _pcell(f"{sc.get('fundamentals', 0):.1f}"),
                _pcell(f"{float(score):.1f}"),
            ])
        table = Table(table_data)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ]))
        story.append(table)

    # 各股分析师报告
    stock_reports = data.get("stock_reports", {})
    if stock_reports:
        story.append(Paragraph("各股分析报告", styles["SubHeader"]))
        report_keys = [
            ("market", "技术面分析"),
            ("news", "新闻面分析"),
            ("sentiment", "情绪面分析"),
            ("fundamentals", "基本面分析"),
        ]
        for ticker, reports in stock_reports.items():
            story.append(Paragraph(f"── {ticker} ──", styles["BodyText2"]))
            for key, label in report_keys:
                content = reports.get(key, "") if isinstance(reports, dict) else ""
                if content:
                    story.append(Paragraph(label, styles["SubHeader"]))
                    text = _safe_text(content[:2000])
                    story.append(Paragraph(text, styles["BodyText2"]))
                    story.append(Spacer(1, 3))

    # 汇总报告
    summary_report = data.get("summary_report", "")
    if summary_report:
        story.append(Paragraph("组合总分析报告", styles["SubHeader"]))
        text = _safe_text(summary_report[:5000])
        story.append(Paragraph(text, styles["BodyText2"]))
        story.append(Spacer(1, 5))

    # 辩论摘要
    debate_summary = data.get("debate_summary", "")
    if debate_summary:
        story.append(Paragraph("辩论摘要", styles["SubHeader"]))
        text = _safe_text(debate_summary[:3000])
        story.append(Paragraph(text, styles["BodyText2"]))
        story.append(Spacer(1, 5))

    # 交易方案
    trading_plans = data.get("trading_plans", {})
    if trading_plans:
        story.append(Paragraph("交易方案", styles["SubHeader"]))
        for ticker, plan_text in trading_plans.items():
            if plan_text:
                story.append(Paragraph(f"── {ticker} ──", styles["BodyText2"]))
                text = _safe_text(str(plan_text)[:2000])
                story.append(Paragraph(text, styles["BodyText2"]))
                story.append(Spacer(1, 3))

    # 风控报告
    risk_report = data.get("risk_report", "")
    if risk_report:
        story.append(Paragraph("风控报告", styles["SubHeader"]))
        text = _safe_text(risk_report[:3000])
        story.append(Paragraph(text, styles["BodyText2"]))
        story.append(Spacer(1, 5))

    # 兼容旧格式
    for report_key, report_name in [
        ("industry_comparison_report", "行业对标报告"),
        ("quantitative_scores", "量化评分报告"),
        ("portfolio_risk_report", "组合风险报告"),
        ("final_portfolio_plan", "最终组合方案"),
    ]:
        content = data.get(report_key, "")
        if content:
            story.append(Paragraph(report_name, styles["SubHeader"]))
            text = _safe_text(content[:3000])
            story.append(Paragraph(text, styles["BodyText2"]))
            story.append(Spacer(1, 5))

    story.append(PageBreak())


def _build_backtest_styles(font_name):
    """构建回测报告 PDF 所需的样式集合"""
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="BTTitle",
        parent=styles["Title"],
        fontName=font_name,
        fontSize=20,
        spaceAfter=30,
    ))
    styles.add(ParagraphStyle(
        name="BTSectionHeader",
        parent=styles["Heading1"],
        fontName=font_name,
        fontSize=14,
        spaceBefore=20,
        spaceAfter=10,
        textColor=colors.HexColor("#1a5276"),
    ))
    styles.add(ParagraphStyle(
        name="BTBodyText",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=10,
        leading=14,
        spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="BTCellText",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=9,
        leading=12,
    ))
    styles.add(ParagraphStyle(
        name="BTCellHeader",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=9,
        leading=12,
        textColor=colors.white,
    ))
    return styles


# 回测报告表格通用样式
_BT_TABLE_STYLE = (
    TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8f9fa")]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ])
    if REPORTLAB_AVAILABLE
    else None
)


def _fmt_pct(val):
    """格式化百分比值"""
    if val is None:
        return "N/A"
    v = float(val)
    return f"{'+' if v >= 0 else ''}{v:.2f}%"


def _fmt_float(val):
    """格式化浮点数"""
    if val is None:
        return "N/A"
    return f"{float(val):,.2f}"


def _cell(text, styles):
    """创建一个带中文字体的表格单元格 Paragraph"""
    return Paragraph(_safe_text(str(text)), styles["BTCellText"])


def _header_cell(text, styles):
    """创建一个表头单元格 Paragraph（白色文字）"""
    return Paragraph(_safe_text(str(text)), styles["BTCellHeader"])


def _add_kv_table(story, rows, styles, col_widths=None):
    """添加键值对表格（项目 | 详情），所有单元格使用 Paragraph"""
    data = [[_header_cell("项目", styles), _header_cell("详情", styles)]]
    for key, val in rows:
        data.append([_cell(key, styles), _cell(val, styles)])
    t = Table(data, colWidths=col_widths)
    t.setStyle(_BT_TABLE_STYLE)
    story.append(t)
    story.append(Spacer(1, 8))


def export_backtest_pdf(record: dict) -> str:
    """
    将单条回测历史记录导出为 PDF。

    Args:
        record: 数据库 backtest_results 行（dict），字段包括
                ticker, report, metrics (dict), trades (list), backtest_at 等。

    Returns:
        PDF 文件路径
    """
    if not REPORTLAB_AVAILABLE:
        title, meta_lines, sections = build_backtest_sections(record)
        safe_ticker = (record.get("ticker") or "backtest").replace("/", "_")
        return export_pdf_via_browser(title, meta_lines, sections, f"backtest_{safe_ticker}")

    chinese_font = _register_chinese_fonts()
    font_name = chinese_font or "Helvetica"
    styles = _build_backtest_styles(font_name)

    output_dir = tempfile.mkdtemp()
    safe_ticker = (record.get("ticker") or "backtest").replace("/", "_")
    output_path = os.path.join(output_dir, f"backtest_{safe_ticker}.pdf")

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=20 * mm,
        leftMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
    )

    story = []

    # ---- 标题 ----
    story.append(Paragraph("TradingAgents 回测分析报告", styles["BTTitle"]))
    meta_line = f"标的: {record.get('ticker', 'N/A')}"
    if record.get("backtest_at"):
        bt_at = str(record["backtest_at"]).replace("T", " ")[:19]
        meta_line += f"  |  回测时间: {bt_at}"
    meta_line += f"  |  生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    story.append(Paragraph(_safe_text(meta_line), styles["BTBodyText"]))
    story.append(Spacer(1, 10))

    metrics = record.get("metrics", {}) or {}
    trades = record.get("trades", []) or []

    # ---- 基本信息 ----
    story.append(Paragraph("基本信息", styles["BTSectionHeader"]))
    base_rows = [
        ("标的", str(record.get("ticker", "N/A"))),
        ("模型", record.get("model") or record.get("provider") or "N/A"),
        ("起始价", f"${_fmt_float(metrics.get('start_price'))}"),
        ("结束价", f"${_fmt_float(metrics.get('end_price'))}"),
        ("交易天数", str(metrics.get("trading_days", "N/A"))),
    ]
    _add_kv_table(story, base_rows, styles, col_widths=[160, 320])

    # ---- 资金概况 ----
    initial_cash = metrics.get("initial_cash", 100000)
    final_assets = metrics.get("final_assets", 0)
    if not final_assets:
        tr = metrics.get("total_return", 0) or 0
        final_assets = initial_cash * (1 + tr / 100)
    pnl_amount = final_assets - initial_cash

    story.append(Paragraph("资金概况", styles["BTSectionHeader"]))
    capital_rows = [
        ("初始资金", f"${initial_cash:,.2f}"),
        ("最终总资产", f"${final_assets:,.2f}"),
        ("总盈亏金额", f"{'+' if pnl_amount >= 0 else ''}{pnl_amount:,.2f}"),
    ]
    _add_kv_table(story, capital_rows, styles, col_widths=[160, 320])

    # ---- 回测指标 ----
    story.append(Paragraph("回测指标", styles["BTSectionHeader"]))
    metric_rows = [
        ("总收益率", _fmt_pct(metrics.get("total_return"))),
        ("年化收益率", _fmt_pct(metrics.get("annualized_return"))),
        ("最大回撤", _fmt_pct(metrics.get("max_drawdown"))),
        ("夏普比率", _fmt_float(metrics.get("sharpe_ratio"))),
        ("胜率", _fmt_pct(metrics.get("win_rate"))),
        ("盈亏比", _fmt_float(metrics.get("profit_factor"))),
        ("总交易次数", str(metrics.get("total_trades", "N/A"))),
        ("平均交易盈亏", f"${_fmt_float(metrics.get('avg_trade_pnl'))}"),
        ("平均盈利交易", f"${_fmt_float(metrics.get('avg_winning_trade'))}"),
        ("平均亏损交易", f"${_fmt_float(metrics.get('avg_losing_trade'))}"),
        ("最大连胜次数", str(metrics.get("max_consecutive_wins", "N/A"))),
        ("最大连亏次数", str(metrics.get("max_consecutive_losses", "N/A"))),
        ("卡尔玛比率", _fmt_float(metrics.get("calmar_ratio"))),
        ("索提诺比率", _fmt_float(metrics.get("sortino_ratio"))),
    ]
    _add_kv_table(story, metric_rows, styles, col_widths=[160, 320])

    # ---- 交易明细 ----
    if trades:
        story.append(PageBreak())
        story.append(Paragraph("交易明细", styles["BTSectionHeader"]))
        reason_map = {"take_profit": "止盈", "stop_loss": "止损", "expired": "到期平仓"}
        trade_data = [[
            _header_cell("#", styles),
            _header_cell("入场日期", styles),
            _header_cell("入场价", styles),
            _header_cell("出场日期", styles),
            _header_cell("出场价", styles),
            _header_cell("盈亏", styles),
            _header_cell("出场原因", styles),
        ]]
        for i, t in enumerate(trades, 1):
            reason_raw = t.get("exit_reason", "")
            reason = reason_map.get(reason_raw, reason_raw)
            pnl = t.get("pnl", 0) or t.get("pnlcomm", 0)
            trade_data.append([
                _cell(str(i), styles),
                _cell(str(t.get("entry_date", "")), styles),
                _cell(f"${_fmt_float(t.get('entry_price'))}", styles),
                _cell(str(t.get("exit_date", "")), styles),
                _cell(f"${_fmt_float(t.get('exit_price'))}", styles),
                _cell(f"{'+' if (pnl or 0) >= 0 else ''}{_fmt_float(pnl)}", styles),
                _cell(reason, styles),
            ])
        trade_table = Table(trade_data, colWidths=[25, 70, 65, 70, 65, 70, 70])
        trade_table.setStyle(_BT_TABLE_STYLE)
        story.append(trade_table)

    # ---- 原始报告文本 ----
    report_text = record.get("report", "")
    if report_text:
        story.append(PageBreak())
        story.append(Paragraph("完整分析报告", styles["BTSectionHeader"]))
        # Markdown 报告转纯文本后输出
        clean = report_text.replace("##", "").replace("###", "")
        # 按段落分割，每段不超过 3000 字符
        paragraphs = clean.split("\n\n")
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            # 去掉表格分隔线
            if para.replace("|", "").replace("-", "").replace(" ", "").strip() == "":
                continue
            text = _safe_text(para[:3000])
            story.append(Paragraph(text, styles["BTBodyText"]))
            story.append(Spacer(1, 4))

    doc.build(story)
    return output_path
