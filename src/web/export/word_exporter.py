"""Word (docx) 报告导出"""

import json
import os
import tempfile
from datetime import datetime

try:
    from docx import Document
    from docx.shared import Pt, Inches, Cm, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    DOCX_AVAILABLE = True
except Exception:
    Document = None
    Pt = Inches = Cm = RGBColor = None
    WD_ALIGN_PARAGRAPH = None
    WD_TABLE_ALIGNMENT = None
    DOCX_AVAILABLE = False

from web.export.fallback_exporter import build_task_sections, export_docx_simple


def _set_run_font(run, size=10, bold=False, color=None):
    """设置 run 的字体属性"""
    run.font.size = Pt(size)
    run.bold = bold
    run.font.name = "Microsoft YaHei"
    # 设置中文字体
    from docx.oxml.ns import qn
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    if color:
        run.font.color.rgb = RGBColor(*color)


def _add_heading(doc, text, level=1):
    """添加标题段落"""
    para = doc.add_heading(text, level=level)
    for run in para.runs:
        run.font.name = "Microsoft YaHei"
        from docx.oxml.ns import qn
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    return para


def _add_paragraph(doc, text, bold=False, size=10):
    """添加正文段落"""
    if not text:
        return doc.add_paragraph()
    para = doc.add_paragraph()
    run = para.add_run(str(text))
    _set_run_font(run, size=size, bold=bold)
    para.paragraph_format.space_after = Pt(6)
    para.paragraph_format.line_spacing = 1.3
    return para


def _add_section_title(doc, text):
    """添加小节标题"""
    para = doc.add_paragraph()
    run = para.add_run(text)
    _set_run_font(run, size=12, bold=True, color=(26, 82, 118))
    para.paragraph_format.space_before = Pt(12)
    para.paragraph_format.space_after = Pt(4)
    return para


def _add_content(doc, text, max_chars=5000):
    """添加长文本内容，自动分段"""
    if not text:
        return
    content = _strip_markdown(str(text)[:max_chars])
    # 按换行分段
    paragraphs = content.split("\n")
    for p_text in paragraphs:
        p_text = p_text.strip()
        if p_text:
            para = doc.add_paragraph()
            run = para.add_run(p_text)
            _set_run_font(run, size=10)
            para.paragraph_format.space_after = Pt(2)
            para.paragraph_format.line_spacing = 1.2


def _strip_markdown(text: str) -> str:
    """清理 Markdown 格式符号"""
    if not text:
        return ""
    import re
    text = re.sub(r'\|[-:\s]+\|', '', text)
    text = re.sub(r'^#{1,6}\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    text = re.sub(r'\*(.+?)\*', r'\1', text)
    text = re.sub(r'^\s*\|', '', text, flags=re.MULTILINE)
    text = re.sub(r'\|\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^>\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'```\w*\n?', '', text)
    text = re.sub(r'`(.+?)`', r'\1', text)
    text = re.sub(r'^-{3,}$', '', text, flags=re.MULTILINE)
    return text


def export_word(task, results) -> str:
    """
    将分析结果导出为 Word 文档

    Args:
        task: TaskRecord 任务记录
        results: list[ResultRecord] 结果列表

    Returns:
        docx 文件路径
    """
    if not DOCX_AVAILABLE:
        title, meta_lines, sections = build_task_sections(task, results)
        return export_docx_simple(title, meta_lines, sections, f"report_{task.task_id}")

    doc = Document()

    # 设置默认字体
    style = doc.styles["Normal"]
    font = style.font
    font.name = "Microsoft YaHei"
    font.size = Pt(10)
    from docx.oxml.ns import qn
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")

    # 页面边距
    for section in doc.sections:
        section.top_margin = Cm(2)
        section.bottom_margin = Cm(2)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)

    # 标题
    mode_names = {
        "single_stock": "单股票分析报告",
        "serial_multi": "多股票串行分析报告",
        "comparative": "多股票对比组合分析报告",
    }
    title = mode_names.get(task.task_type, "分析报告")
    heading = doc.add_heading(f"TradingAgents {title}", level=0)
    heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in heading.runs:
        run.font.name = "Microsoft YaHei"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")

    # 基本信息
    info_para = doc.add_paragraph()
    info_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = info_para.add_run(
        f"任务ID: {task.task_id}  |  分析日期: {task.trade_date}  |  "
        f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )
    _set_run_font(run, size=9, color=(100, 100, 100))

    doc.add_paragraph()  # 空行

    for result in results:
        try:
            data = json.loads(result.data) if result.data else {}
        except (json.JSONDecodeError, TypeError):
            data = {}

        if result.result_type == "single_stock":
            _add_single_stock_section(doc, result.ticker, data)
        elif result.result_type == "summary":
            _add_summary_section(doc, data)
        elif result.result_type == "portfolio":
            _add_portfolio_section(doc, data)

    # 保存
    output_dir = tempfile.mkdtemp()
    output_path = os.path.join(output_dir, f"report_{task.task_id}.docx")
    doc.save(output_path)
    return output_path


def _add_single_stock_section(doc, ticker, data):
    """添加单标的分析内容"""
    _add_heading(doc, f"标的分析: {ticker}", level=1)

    final_state = data.get("final_state", {})
    signal = data.get("signal", "N/A")

    # 交易信号
    para = doc.add_paragraph()
    run = para.add_run(f"交易信号: ")
    _set_run_font(run, size=11, bold=True)

    signal_colors = {
        "BUY": (0, 153, 68),
        "buy": (0, 153, 68),
        "SELL": (204, 0, 0),
        "sell": (204, 0, 0),
    }
    run2 = para.add_run(signal)
    signal_color = signal_colors.get(signal, (0, 0, 0))
    _set_run_font(run2, size=14, bold=True, color=signal_color)

    doc.add_paragraph()

    # 分析师报告
    report_sections = [
        ("市场技术分析报告", "market_report"),
        ("社交媒体舆情报告", "sentiment_report"),
        ("新闻分析报告", "news_report"),
        ("基本面分析报告", "fundamentals_report"),
    ]

    for section_name, key in report_sections:
        content = final_state.get(key, "")
        if content:
            _add_section_title(doc, section_name)
            _add_content(doc, content)

    # 投资辩论
    debate_state = final_state.get("investment_debate_state", {})
    if debate_state:
        _add_section_title(doc, "投资辩论")
        if debate_state.get("bull_history"):
            _add_paragraph(doc, "看多方观点:", bold=True, size=10)
            _add_content(doc, debate_state["bull_history"], 3000)
        if debate_state.get("bear_history"):
            _add_paragraph(doc, "看空方观点:", bold=True, size=10)
            _add_content(doc, debate_state["bear_history"], 3000)
        if debate_state.get("judge_decision"):
            _add_paragraph(doc, "裁判决策:", bold=True, size=10)
            _add_content(doc, debate_state["judge_decision"], 3000)

    # 投资计划
    for label, key in [
        ("投资计划", "investment_plan"),
        ("交易员建议", "trader_investment_plan"),
    ]:
        content = final_state.get(key, "")
        if content:
            _add_section_title(doc, label)
            _add_content(doc, content)

    # 风险辩论
    risk_state = final_state.get("risk_debate_state", {})
    if risk_state:
        _add_section_title(doc, "风险评估")
        for label, key in [
            ("激进观点", "risky_history"),
            ("保守观点", "safe_history"),
            ("中性观点", "neutral_history"),
        ]:
            content = risk_state.get(key, "")
            if content:
                _add_paragraph(doc, f"{label}:", bold=True, size=10)
                _add_content(doc, content, 3000)
        if risk_state.get("judge_decision"):
            _add_paragraph(doc, "风控裁判决策:", bold=True, size=10)
            _add_content(doc, risk_state["judge_decision"], 3000)

    # 最终交易决策
    decision = final_state.get("final_trade_decision", "")
    if decision:
        _add_section_title(doc, "最终交易决策")
        _add_content(doc, decision)

    # 分页
    doc.add_page_break()


def _add_summary_section(doc, data):
    """添加汇总内容"""
    _add_heading(doc, "多股票分析汇总", level=1)

    summary_table = data.get("summary_table", [])
    if summary_table:
        table = doc.add_table(rows=1, cols=3)
        table.style = "Light Grid Accent 1"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER

        # 表头
        hdr_cells = table.rows[0].cells
        for i, text in enumerate(["标的", "信号", "交易决策"]):
            hdr_cells[i].text = text
            for para in hdr_cells[i].paragraphs:
                for run in para.runs:
                    _set_run_font(run, size=10, bold=True)

        for item in summary_table:
            row_cells = table.add_row().cells
            row_cells[0].text = item.get("ticker", "")
            row_cells[1].text = item.get("signal", "")
            row_cells[2].text = str(item.get("trade_decision", ""))[:100]
            for cell in row_cells:
                for para in cell.paragraphs:
                    for run in para.runs:
                        _set_run_font(run, size=9)


def _add_portfolio_section(doc, data):
    """添加组合方案内容"""
    _add_heading(doc, "投资组合方案", level=1)

    weights = data.get("weights") or data.get("adjusted_weights") or data.get("final_weights", {})
    if weights:
        _add_section_title(doc, "组合权重分配")
        table = doc.add_table(rows=1, cols=2)
        table.style = "Light Grid Accent 1"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER

        hdr_cells = table.rows[0].cells
        hdr_cells[0].text = "标的"
        hdr_cells[1].text = "权重"
        for cell in hdr_cells:
            for para in cell.paragraphs:
                for run in para.runs:
                    _set_run_font(run, size=10, bold=True)

        for ticker, weight in weights.items():
            row_cells = table.add_row().cells
            row_cells[0].text = ticker
            row_cells[1].text = f"{float(weight):.1%}"
            for cell in row_cells:
                for para in cell.paragraphs:
                    for run in para.runs:
                        _set_run_font(run, size=9)

    # 分析师评分（含小分）
    stock_scores = data.get("stock_scores", {})
    scorecards = data.get("deterministic_scorecards", {})
    if stock_scores or scorecards:
        _add_section_title(doc, "分析师综合评分")
        table = doc.add_table(rows=1, cols=6)
        table.style = "Light Grid Accent 1"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        hdr_cells = table.rows[0].cells
        for i, text in enumerate(["标的", "技术面", "新闻面", "情绪面", "基本面", "综合"]):
            hdr_cells[i].text = text
            for para in hdr_cells[i].paragraphs:
                for run in para.runs:
                    _set_run_font(run, size=10, bold=True)
        for ticker, score in stock_scores.items():
            sc = scorecards.get(ticker, {}).get("component_scores", {})
            row_cells = table.add_row().cells
            row_cells[0].text = ticker
            row_cells[1].text = f"{sc.get('market', 0):.1f}"
            row_cells[2].text = f"{sc.get('news', 0):.1f}"
            row_cells[3].text = f"{sc.get('sentiment', 0):.1f}"
            row_cells[4].text = f"{sc.get('fundamentals', 0):.1f}"
            row_cells[5].text = f"{float(score):.1f}"
            for cell in row_cells:
                for para in cell.paragraphs:
                    for run in para.runs:
                        _set_run_font(run, size=9)

    # 各股分析师报告
    stock_reports = data.get("stock_reports", {})
    if stock_reports:
        _add_section_title(doc, "各股分析报告")
        report_keys = [
            ("market", "技术面分析"),
            ("news", "新闻面分析"),
            ("sentiment", "情绪面分析"),
            ("fundamentals", "基本面分析"),
        ]
        for ticker, reports in stock_reports.items():
            _add_paragraph(doc, f"── {ticker} ──", bold=True, size=10)
            for key, label in report_keys:
                content = reports.get(key, "") if isinstance(reports, dict) else ""
                if content:
                    _add_paragraph(doc, label, bold=True, size=10)
                    _add_content(doc, content, 2000)

    # 汇总报告
    summary_report = data.get("summary_report", "")
    if summary_report:
        _add_section_title(doc, "组合总分析报告")
        _add_content(doc, summary_report, 5000)

    # 辩论摘要
    debate_summary = data.get("debate_summary", "")
    if debate_summary:
        _add_section_title(doc, "辩论摘要")
        _add_content(doc, debate_summary, 3000)

    # 交易方案
    trading_plans = data.get("trading_plans", {})
    if trading_plans:
        _add_section_title(doc, "交易方案")
        for ticker, plan_text in trading_plans.items():
            if plan_text:
                _add_paragraph(doc, f"── {ticker} ──", bold=True, size=10)
                _add_content(doc, str(plan_text), 2000)

    # 风控报告
    risk_report = data.get("risk_report", "")
    if risk_report:
        _add_section_title(doc, "风控报告")
        _add_content(doc, risk_report, 3000)

    # 兼容旧格式
    for report_key, report_name in [
        ("industry_comparison_report", "行业对标报告"),
        ("quantitative_scores", "量化评分报告"),
        ("portfolio_risk_report", "组合风险报告"),
        ("final_portfolio_plan", "最终组合方案"),
    ]:
        content = data.get(report_key, "")
        if content:
            _add_section_title(doc, report_name)
            _add_content(doc, content)

    doc.add_page_break()
