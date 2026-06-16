"""Result query API routes."""

import json
from datetime import datetime
from typing import Optional
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from web.services.task_manager import TaskManager

router = APIRouter()

task_manager: TaskManager = None


def set_task_manager(tm: TaskManager):
    global task_manager
    task_manager = tm


def _depth_label(depth: int) -> str:
    if depth >= 5:
        return "深度（6个月）"
    if depth >= 3:
        return "中度（3个月）"
    return "浅度（1个月）"


@router.get("/{task_id}")
async def get_result(task_id: str):
    task = task_manager.task_store.get(task_id)
    if task is None:
        raise HTTPException(404, f"任务不存在: {task_id}")

    results = task_manager.result_store.get_by_task(task_id)
    if not results:
        raise HTTPException(404, "结果尚未生成")

    depth = 1
    task_config = {}
    try:
        task_config = json.loads(task.config) if task.config else {}
        depth = int(task_config.get("analysis_depth", task_config.get("max_debate_rounds", 1)))
    except Exception:
        depth = 1

    return {
        "task_id": task_id,
        "task_type": task.task_type,
        "status": task.status,
        "trade_date": task.trade_date,
        "start_date": task_config.get("start_date"),
        "end_date": task_config.get("end_date") or task.trade_date,
        "depth": depth,
        "depth_label": _depth_label(depth),
        "created_at": task.created_at,
        "completed_at": task.completed_at,
        "results": [
            {
                "ticker": record.ticker,
                "result_type": record.result_type,
                "data": json.loads(record.data) if record.data else {},
            }
            for record in results
        ],
    }


@router.get("/{task_id}/summary")
async def get_summary(task_id: str):
    summary = task_manager.result_store.get_summary(task_id)
    if summary is None:
        raise HTTPException(404, "汇总结果不存在")
    return {
        "task_id": task_id,
        "data": json.loads(summary.data) if summary.data else {},
    }


@router.get("/{task_id}/ticker/{ticker}")
async def get_ticker_result(task_id: str, ticker: str):
    result = task_manager.result_store.get_by_task_and_ticker(task_id, ticker.upper())
    if result is None:
        raise HTTPException(404, f"标的结果不存在: {ticker}")
    return {
        "task_id": task_id,
        "ticker": ticker.upper(),
        "data": json.loads(result.data) if result.data else {},
    }


@router.get("/{task_id}/portfolio")
async def get_portfolio(task_id: str):
    portfolio = task_manager.result_store.get_portfolio(task_id)
    if portfolio is None:
        raise HTTPException(404, "组合方案不存在")
    return {
        "task_id": task_id,
        "data": json.loads(portfolio.data) if portfolio.data else {},
    }


@router.get("/{task_id}/export")
async def export_result(
    task_id: str,
    format: str = Query(default="pdf", enum=["pdf", "excel", "word"]),
):
    task = task_manager.task_store.get(task_id)
    if task is None:
        raise HTTPException(404, f"任务不存在: {task_id}")

    results = task_manager.result_store.get_by_task(task_id)
    if not results:
        raise HTTPException(404, "结果尚未生成")

    try:
        if format == "pdf":
            from web.export.pdf_exporter import export_pdf

            output_path = export_pdf(task, results)
            media_type = "application/pdf"
            suffix = ".pdf"
        elif format == "excel":
            from web.export.excel_exporter import export_excel

            output_path = export_excel(task, results)
            media_type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            suffix = ".xlsx"
        elif format == "word":
            from web.export.word_exporter import export_word

            output_path = export_word(task, results)
            media_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            suffix = ".docx"
        else:
            raise HTTPException(400, f"不支持的格式: {format}")

        def iterfile():
            with open(output_path, "rb") as file:
                yield from file

        now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        tickers_str = ""
        try:
            tickers_list = json.loads(task.tickers or "[]")
            tickers_str = "_".join(tickers_list) if tickers_list else task_id
        except Exception:
            tickers_str = task_id
        filename = f"{tickers_str}-{task.trade_date}-{now_str}{suffix}"
        encoded_filename = quote(filename)
        return StreamingResponse(
            iterfile(),
            media_type=media_type,
            headers={
                "Content-Disposition": f"attachment; filename*=UTF-8''{encoded_filename}",
            },
        )
    except ImportError as exc:
        raise HTTPException(500, f"导出模块未安装: {exc}")
    except Exception as exc:
        raise HTTPException(500, f"导出失败: {exc}")
