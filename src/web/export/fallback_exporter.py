"""Fallback exporters that avoid optional third-party dependencies."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import zipfile
from datetime import datetime
from html import escape as html_escape
from pathlib import Path
from typing import Iterable
from xml.sax.saxutils import escape as xml_escape


def _make_output_dir() -> Path:
    root = Path(__file__).resolve().parents[2]
    output_dir = root / "web" / "storage" / "exports_tmp"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _task_type_label(task_type: str) -> str:
    return {
        "single_stock": "单股票分析报告",
        "serial_multi": "多股票分析报告",
        "comparative": "多股票对比分析报告",
        "portfolio": "分析师组合投资报告",
        "gat_portfolio": "GAT 组合投资报告",
    }.get(task_type, "分析报告")


def _load_json(value):
    if isinstance(value, (dict, list)):
        return value
    if not value:
        return {}
    try:
        return json.loads(value)
    except Exception:
        return value


def _short_text(value, limit: int = 12000) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, indent=2)
        except Exception:
            text = str(value)
    return text[:limit]


def _format_nested(value, indent: int = 0) -> list[str]:
    prefix = "  " * indent
    if value is None:
        return []
    if isinstance(value, dict):
        lines: list[str] = []
        for key, nested in value.items():
            if isinstance(nested, (dict, list)):
                lines.append(f"{prefix}{key}:")
                lines.extend(_format_nested(nested, indent + 1))
            else:
                lines.append(f"{prefix}{key}: {_short_text(nested, 4000)}")
        return lines
    if isinstance(value, list):
        lines = []
        for item in value:
            if isinstance(item, (dict, list)):
                lines.append(f"{prefix}-")
                lines.extend(_format_nested(item, indent + 1))
            else:
                lines.append(f"{prefix}- {_short_text(item, 4000)}")
        return lines
    return [f"{prefix}{_short_text(value, 4000)}"]


def _result_title(result_type: str, ticker: str | None) -> str:
    ticker_part = f" - {ticker}" if ticker else ""
    return {
        "single_stock": f"单标的结果{ticker_part}",
        "summary": "汇总结果",
        "portfolio": "组合结果",
    }.get(result_type, f"{result_type}{ticker_part}")


def build_task_sections(task, results) -> tuple[str, list[str], list[tuple[str, str]]]:
    title = f"TradingAgents {_task_type_label(task.task_type)}"
    tickers = []
    try:
        tickers = json.loads(task.tickers or "[]")
    except Exception:
        tickers = []

    meta_lines = [
        f"任务ID：{task.task_id}",
        f"任务类型：{task.task_type}",
        f"分析日期：{task.trade_date or '-'}",
        f"标的列表：{', '.join(tickers) if tickers else '-'}",
        f"导出时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    ]

    sections: list[tuple[str, str]] = []
    for result in results:
        data = _load_json(result.data)
        lines = _format_nested(data)
        if not lines and isinstance(data, str):
            lines = [data]
        sections.append((_result_title(result.result_type, result.ticker), "\n".join(lines)))
    return title, meta_lines, sections


def build_backtest_sections(record: dict) -> tuple[str, list[str], list[tuple[str, str]]]:
    metrics = record.get("metrics", {}) or {}
    title = f"TradingAgents 回测分析报告 - {record.get('ticker') or 'N/A'}"
    meta_lines = [
        f"标的：{record.get('ticker') or 'N/A'}",
        f"模型：{record.get('model') or record.get('provider') or 'N/A'}",
        f"回测时间：{str(record.get('backtest_at') or '-')[:19]}",
        f"导出时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    ]
    sections = [
        (
            "核心指标",
            "\n".join(
                [
                    f"起始价格：{metrics.get('start_price', 'N/A')}",
                    f"结束价格：{metrics.get('end_price', 'N/A')}",
                    f"交易天数：{metrics.get('trading_days', 'N/A')}",
                    f"总收益：{metrics.get('total_return', 'N/A')}",
                    f"最终资产：{metrics.get('final_assets', 'N/A')}",
                    f"Sharpe：{metrics.get('sharpe_ratio', 'N/A')}",
                    f"最大回撤：{metrics.get('max_drawdown', 'N/A')}",
                ]
            ),
        ),
        ("回测报告正文", _short_text(record.get("report", "（无报告内容）"), 50000)),
    ]

    trades = record.get("trades", []) or []
    if trades:
        trade_lines = []
        for trade in trades[:200]:
            if isinstance(trade, dict):
                trade_lines.append(", ".join(f"{k}={v}" for k, v in trade.items()))
            else:
                trade_lines.append(str(trade))
        sections.append(("交易记录", "\n".join(trade_lines)))

    return title, meta_lines, sections


def _browser_candidates() -> list[str]:
    candidates = [
        os.environ.get("EDGE_PATH"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    return [path for path in candidates if path and os.path.exists(path)]


def _build_html(title: str, meta_lines: Iterable[str], sections: Iterable[tuple[str, str]]) -> str:
    meta_html = "".join(f"<div class='meta-line'>{html_escape(line)}</div>" for line in meta_lines)
    sections_html = []
    for heading, content in sections:
        safe_content = html_escape(content).replace("\n", "<br/>")
        sections_html.append(
            f"<section><h2>{html_escape(heading)}</h2><div class='content'>{safe_content}</div></section>"
        )
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>{html_escape(title)}</title>
  <style>
    body {{
      font-family: "Microsoft YaHei", "PingFang SC", sans-serif;
      margin: 28px 36px;
      color: #222;
      font-size: 12px;
      line-height: 1.65;
    }}
    h1 {{ font-size: 24px; margin-bottom: 10px; }}
    h2 {{
      font-size: 16px;
      margin: 20px 0 8px;
      color: #1a5276;
      border-bottom: 1px solid #d7dde5;
      padding-bottom: 4px;
    }}
    .meta {{
      margin-bottom: 18px;
      padding: 10px 12px;
      background: #f6f8fa;
      border: 1px solid #dde4eb;
      border-radius: 6px;
    }}
    .meta-line {{ margin: 2px 0; }}
    .content {{
      white-space: normal;
      word-break: break-word;
      background: #fff;
    }}
    section {{ margin-bottom: 14px; page-break-inside: avoid; }}
  </style>
</head>
<body>
  <h1>{html_escape(title)}</h1>
  <div class="meta">{meta_html}</div>
  {''.join(sections_html)}
</body>
</html>"""


def export_pdf_via_browser(title: str, meta_lines: list[str], sections: list[tuple[str, str]], output_stem: str) -> str:
    browser = next(iter(_browser_candidates()), None)
    if not browser:
        raise RuntimeError("未找到可用的 Edge/Chrome 浏览器，无法生成 PDF")

    output_dir = _make_output_dir()
    html_path = output_dir / f"{output_stem}.html"
    pdf_path = output_dir / f"{output_stem}.pdf"
    profile_dir = output_dir / f"{output_stem}_edge_profile"
    profile_dir.mkdir(parents=True, exist_ok=True)
    html_path.write_text(_build_html(title, meta_lines, sections), encoding="utf-8")

    cmd = [
        browser,
        "--headless",
        "--disable-gpu",
        f"--user-data-dir={profile_dir}",
        "--no-first-run",
        "--disable-crash-reporter",
        "--no-default-browser-check",
        f"--print-to-pdf={pdf_path}",
        "--no-pdf-header-footer",
        html_path.resolve().as_uri(),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    if proc.returncode != 0:
        stderr = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"浏览器 PDF 导出失败: {stderr[:500]}")
    if not pdf_path.exists() or pdf_path.stat().st_size == 0:
        raise RuntimeError("浏览器未生成有效 PDF 文件")
    return str(pdf_path)


def _docx_escape(text: str) -> str:
    return xml_escape(text).replace("\r", "")


def _paragraph_xml(text: str, bold: bool = False, size_half_points: int = 21) -> str:
    runs = []
    for line in str(text).split("\n") or [""]:
        safe = _docx_escape(line) or " "
        props = f"<w:rPr><w:rFonts w:ascii=\"Microsoft YaHei\" w:hAnsi=\"Microsoft YaHei\" w:eastAsia=\"Microsoft YaHei\"/><w:sz w:val=\"{size_half_points}\"/><w:szCs w:val=\"{size_half_points}\"/>{'<w:b/>' if bold else ''}</w:rPr>"
        runs.append(f"<w:r>{props}<w:t xml:space=\"preserve\">{safe}</w:t></w:r>")
    return f"<w:p>{''.join(runs)}</w:p>"


def export_docx_simple(title: str, meta_lines: list[str], sections: list[tuple[str, str]], output_stem: str) -> str:
    output_dir = _make_output_dir()
    output_path = output_dir / f"{output_stem}.docx"

    body_parts = [
        _paragraph_xml(title, bold=True, size_half_points=32),
    ]
    for line in meta_lines:
        body_parts.append(_paragraph_xml(line, size_half_points=20))
    body_parts.append(_paragraph_xml("", size_half_points=20))
    for heading, content in sections:
        body_parts.append(_paragraph_xml(heading, bold=True, size_half_points=26))
        for chunk in str(content).split("\n"):
            body_parts.append(_paragraph_xml(chunk, size_half_points=20))
        body_parts.append(_paragraph_xml("", size_half_points=20))

    document_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:wpc="http://schemas.microsoft.com/office/word/2010/wordprocessingCanvas"
 xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"
 xmlns:o="urn:schemas-microsoft-com:office:office"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
 xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"
 xmlns:v="urn:schemas-microsoft-com:vml"
 xmlns:wp14="http://schemas.microsoft.com/office/word/2010/wordprocessingDrawing"
 xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
 xmlns:w10="urn:schemas-microsoft-com:office:word"
 xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
 xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml"
 xmlns:wpg="http://schemas.microsoft.com/office/word/2010/wordprocessingGroup"
 xmlns:wpi="http://schemas.microsoft.com/office/word/2010/wordprocessingInk"
 xmlns:wne="http://schemas.microsoft.com/office/word/2006/wordml"
 xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape"
 mc:Ignorable="w14 wp14">
  <w:body>
    {''.join(body_parts)}
    <w:sectPr>
      <w:pgSz w:w="11906" w:h="16838"/>
      <w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1800" w:header="708" w:footer="708" w:gutter="0"/>
    </w:sectPr>
  </w:body>
</w:document>"""

    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>"""

    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>"""

    doc_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"></Relationships>"""

    now_iso = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    core_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
 xmlns:dc="http://purl.org/dc/elements/1.1/"
 xmlns:dcterms="http://purl.org/dc/terms/"
 xmlns:dcmitype="http://purl.org/dc/dcmitype/"
 xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:title>{_docx_escape(title)}</dc:title>
  <dc:creator>TradingAgents</dc:creator>
  <cp:lastModifiedBy>TradingAgents</cp:lastModifiedBy>
  <dcterms:created xsi:type="dcterms:W3CDTF">{now_iso}</dcterms:created>
  <dcterms:modified xsi:type="dcterms:W3CDTF">{now_iso}</dcterms:modified>
</cp:coreProperties>"""

    app_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"
 xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
  <Application>TradingAgents</Application>
</Properties>"""

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", document_xml)
        zf.writestr("word/_rels/document.xml.rels", doc_rels)
        zf.writestr("docProps/core.xml", core_xml)
        zf.writestr("docProps/app.xml", app_xml)

    return str(output_path)
