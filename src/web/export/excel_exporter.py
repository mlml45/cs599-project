"""Excel 报告导出"""

import json
import os
import tempfile
from datetime import datetime


def export_excel(task, results) -> str:
    """
    将分析结果导出为 Excel

    Args:
        task: TaskRecord 任务记录
        results: list[ResultRecord] 结果列表

    Returns:
        Excel 文件路径
    """
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
    except ImportError:
        raise ImportError("请安装 openpyxl: pip install openpyxl")

    output_dir = tempfile.mkdtemp()
    output_path = os.path.join(output_dir, f"report_{task.task_id}.xlsx")

    wb = Workbook()

    # 样式定义
    header_font = Font(bold=True, size=12, color="FFFFFF")
    header_fill = PatternFill(start_color="2C3E50", end_color="2C3E50", fill_type="solid")
    section_font = Font(bold=True, size=11, color="1A5276")
    wrap_alignment = Alignment(wrap_text=True, vertical="top")
    thin_border = Border(
        left=Side(style="thin"),
        right=Side(style="thin"),
        top=Side(style="thin"),
        bottom=Side(style="thin"),
    )

    # Sheet 1: 概览
    ws_overview = wb.active
    ws_overview.title = "概览"
    ws_overview.column_dimensions["A"].width = 20
    ws_overview.column_dimensions["B"].width = 50

    overview_data = [
        ("任务ID", task.task_id),
        ("任务类型", task.task_type),
        ("分析日期", task.trade_date),
        ("状态", task.status),
        ("创建时间", task.created_at or ""),
    ]
    for row_idx, (key, value) in enumerate(overview_data, 1):
        cell_a = ws_overview.cell(row=row_idx, column=1, value=key)
        cell_a.font = Font(bold=True)
        cell_a.border = thin_border
        cell_b = ws_overview.cell(row=row_idx, column=2, value=str(value))
        cell_b.border = thin_border

    # Sheet 2: 汇总（如果有）
    summary_result = None
    for r in results:
        if r.result_type == "summary":
            summary_result = r
            break

    if summary_result:
        try:
            data = json.loads(summary_result.data)
        except (json.JSONDecodeError, TypeError):
            data = {}

        ws_summary = wb.create_sheet("汇总")
        summary_table = data.get("summary_table", [])

        if summary_table:
            headers = list(summary_table[0].keys())
            for col_idx, header in enumerate(headers, 1):
                cell = ws_summary.cell(row=1, column=col_idx, value=header)
                cell.font = header_font
                cell.fill = header_fill
                cell.border = thin_border

            for row_idx, item in enumerate(summary_table, 2):
                for col_idx, header in enumerate(headers, 1):
                    value = str(item.get(header, ""))[:500]
                    cell = ws_summary.cell(row=row_idx, column=col_idx, value=value)
                    cell.alignment = wrap_alignment
                    cell.border = thin_border

            for col_idx in range(1, len(headers) + 1):
                ws_summary.column_dimensions[
                    ws_summary.cell(row=1, column=col_idx).column_letter
                ].width = 20

    # Sheet 3+: 每个标的详细分析
    for result in results:
        if result.result_type != "single_stock" or not result.ticker:
            continue

        try:
            data = json.loads(result.data)
        except (json.JSONDecodeError, TypeError):
            data = {}

        final_state = data.get("final_state", {})
        signal = data.get("signal", "N/A")

        # 工作表名限制31字符
        sheet_name = result.ticker[:31]
        ws = wb.create_sheet(sheet_name)

        # 标头
        ws.cell(row=1, column=1, value=f"标的: {result.ticker}").font = Font(bold=True, size=14)
        ws.cell(row=2, column=1, value=f"交易信号: {signal}").font = Font(bold=True, size=12)

        row = 4
        report_sections = [
            ("技术分析报告", "market_report"),
            ("基本面分析报告", "fundamentals_report"),
            ("新闻分析报告", "news_report"),
            ("情绪分析报告", "sentiment_report"),
            ("投资计划", "investment_plan"),
            ("交易员建议", "trader_investment_plan"),
            ("最终交易决策", "final_trade_decision"),
        ]

        ws.column_dimensions["A"].width = 20
        ws.column_dimensions["B"].width = 80

        for section_name, key in report_sections:
            content = final_state.get(key, "")
            if content:
                cell = ws.cell(row=row, column=1, value=section_name)
                cell.font = section_font
                cell = ws.cell(row=row, column=2, value=content[:5000])
                cell.alignment = wrap_alignment
                row += 1

    # Sheet: 组合方案（模式二）
    for result in results:
        if result.result_type != "portfolio":
            continue

        try:
            data = json.loads(result.data)
        except (json.JSONDecodeError, TypeError):
            data = {}

        ws_portfolio = wb.create_sheet("组合方案")

        # 权重
        weights = data.get("weights") or data.get("adjusted_weights", {})
        if weights:
            ws_portfolio.cell(row=1, column=1, value="标的").font = header_font
            ws_portfolio.cell(row=1, column=1).fill = header_fill
            ws_portfolio.cell(row=1, column=2, value="权重").font = header_font
            ws_portfolio.cell(row=1, column=2).fill = header_fill

            for row_idx, (ticker, weight) in enumerate(weights.items(), 2):
                ws_portfolio.cell(row=row_idx, column=1, value=ticker)
                ws_portfolio.cell(row=row_idx, column=2, value=f"{weight:.1%}")

        # 报告
        row = len(weights) + 4
        for report_key, report_name in [
            ("industry_comparison_report", "行业对标报告"),
            ("quantitative_scores", "量化评分"),
            ("debate_summary", "辩论总结"),
            ("portfolio_risk_report", "组合风险报告"),
            ("final_portfolio_plan", "最终组合方案"),
        ]:
            content = data.get(report_key, "")
            if content:
                ws_portfolio.cell(row=row, column=1, value=report_name).font = section_font
                ws_portfolio.cell(row=row + 1, column=1, value=content[:5000]).alignment = wrap_alignment
                row += 3

        ws_portfolio.column_dimensions["A"].width = 20
        ws_portfolio.column_dimensions["B"].width = 80

    wb.save(output_path)
    return output_path
