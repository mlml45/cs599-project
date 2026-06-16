"""回测分析 API 路由 - 直接解析结构化交易方案进行回测（异步任务模式）"""

import asyncio
import json
import uuid
import time
import os
from datetime import datetime
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from typing import Optional
from urllib.parse import quote
from pydantic import BaseModel

from web.services.task_manager import TaskManager
from web.services.backtest_agent_service import run_backtest_agent
from web.services.analysis_service import AnalysisService
from web.services.portfolio_weight_backtest import (
    BacktestConfig,
    build_compare_payload,
    build_task_payload,
    compare_weight_strategies,
)
from web.storage.database import get_connection

router = APIRouter()

task_manager: TaskManager = None

_backtest_jobs: dict = {}


class PortfolioCompareRequest(BaseModel):
    task_ids: list[str]
    initial_capital: float = 10_000_000
    commission_rate: float = 0.0003
    slippage_rate: float = 0.0005
    stamp_tax_rate: float = 0.001
    backtest_end_date: Optional[str] = None


def set_task_manager(tm: TaskManager):
    global task_manager
    task_manager = tm


def _load_portfolio_result(task_id: str) -> tuple:
    task = task_manager.task_store.get(task_id)
    if task is None:
        raise HTTPException(404, f"任务不存在: {task_id}")

    if task.task_type not in ("portfolio", "gat_portfolio", "deeparies_portfolio"):
        raise HTTPException(400, f"任务 {task_id} 不是组合任务，无法做权重回测")

    record = task_manager.result_store.get_portfolio(task_id)
    if record is None:
        raise HTTPException(404, f"任务 {task_id} 尚无组合结果，请重新运行或确认结果已保存")

    try:
        data = json.loads(record.data) if record.data else {}
    except Exception as exc:
        raise HTTPException(500, f"任务 {task_id} 结果解析失败: {exc}") from exc

    return task, data


def _build_compare_response(
    task_ids: list[str],
    cfg: BacktestConfig,
    backtest_end_date: Optional[str] = None,
) -> dict:
    payloads = []
    for task_id in task_ids:
        task, data = _load_portfolio_result(task_id)
        payloads.append(build_task_payload(task, data))

    compare_payload = build_compare_payload(payloads)
    result = compare_weight_strategies(
        tickers=compare_payload["tickers"],
        strategies=compare_payload["strategies"],
        trade_date=compare_payload["trade_date"],
        target_date=backtest_end_date or compare_payload["target_date"],
        config=cfg,
        benchmark_name="equal_weight",
        strategy_rules=compare_payload.get("strategy_rules"),
    )
    result["task_ids"] = task_ids
    result["strategy_sources"] = compare_payload["strategy_sources"]
    result["analysis_start_date"] = compare_payload["analysis_start_date"]
    result["analysis_end_date"] = compare_payload["analysis_end_date"]
    result["analysis_depth"] = compare_payload["analysis_depth"]
    result["horizon_months"] = compare_payload["horizon_months"]
    result["horizon_label"] = compare_payload["horizon_label"]
    result["report_method"] = compare_payload["report_method"]
    result["report_method_label"] = compare_payload["report_method_label"]
    result["compared_method_labels"] = compare_payload["compared_method_labels"]
    return result


def _save_backtest_result(task_id: str, ticker: str, result: dict):
    """保存回测结果到数据库"""
    try:
        csv_path = AnalysisService._find_local_csv(ticker)
        csv_file = os.path.basename(csv_path) if csv_path else ""
        metrics = result.get("metrics", {})
        metrics["start_price"] = result.get("start_price", 0)
        metrics["end_price"] = result.get("end_price", 0)
        metrics["trading_days"] = result.get("trading_days", 0)
        conn = get_connection()
        conn.execute(
            """INSERT INTO backtest_results (task_id, ticker, csv_file, provider, model, can_backtest, metrics, trades, report, generated_code)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                task_id,
                ticker,
                csv_file,
                "",
                "",
                1 if result.get("can_backtest") else 0,
                json.dumps(metrics, ensure_ascii=False),
                json.dumps(result.get("trades", []), ensure_ascii=False),
                result.get("report", ""),
                "",
            ),
        )
        conn.commit()
        conn.close()
    except Exception:
        pass


async def _run_backtest_background(job_id: str, **kwargs):
    """后台执行回测任务"""
    try:
        result = await asyncio.to_thread(run_backtest_agent, **kwargs)
        _backtest_jobs[job_id]["status"] = "completed"
        _backtest_jobs[job_id]["result"] = result
        _save_backtest_result(
            task_id=_backtest_jobs[job_id].get("task_id", ""),
            ticker=kwargs.get("ticker", ""),
            result=result,
        )
    except Exception as e:
        _backtest_jobs[job_id]["status"] = "failed"
        _backtest_jobs[job_id]["error"] = str(e)


@router.post("/{task_id}/ticker/{ticker}")
async def start_backtest(
    task_id: str,
    ticker: str,
):
    """启动回测任务，直接解析结构化方案模拟交易"""
    # 1. 获取分析结果（兼容大小写）
    result = task_manager.result_store.get_by_task_and_ticker(task_id, ticker)
    if result is None:
        result = task_manager.result_store.get_by_task_and_ticker(task_id, ticker.upper())
    if result is None:
        result = task_manager.result_store.get_by_task_and_ticker(task_id, ticker.lower())
    if result is None:
        raise HTTPException(404, f"标的结果不存在: {ticker}")

    actual_ticker = result.ticker or ticker

    data = json.loads(result.data) if result.data else {}
    signal = data.get("signal", "")
    trade_date = data.get("trade_date", "")
    target_prediction_date = data.get("target_prediction_date", "")
    if not target_prediction_date:
        target_prediction_date = data.get("final_state", {}).get("target_prediction_date", "")

    if not signal or not trade_date or not target_prediction_date:
        raise HTTPException(400, "该报告缺少必要字段 (signal/trade_date/target_prediction_date)，无法回测")

    # 2. 创建后台任务
    job_id = uuid.uuid4().hex[:12]
    _backtest_jobs[job_id] = {
        "status": "running",
        "result": None,
        "error": None,
        "created_at": time.time(),
        "task_id": task_id,
        "ticker": actual_ticker,
    }

    # 3. 启动后台协程（不需要 LLM，直接解析交易方案模拟）
    asyncio.create_task(_run_backtest_background(
        job_id,
        ticker=actual_ticker,
        signal=signal,
        trade_date=trade_date,
        target_prediction_date=target_prediction_date,
        analysis_data=data,
    ))

    return {"job_id": job_id, "status": "running"}


@router.get("/job/{job_id}")
async def get_backtest_job(job_id: str):
    """查询回测任务状态和结果"""
    job = _backtest_jobs.get(job_id)
    if not job:
        raise HTTPException(404, f"回测任务不存在: {job_id}")

    response = {
        "job_id": job_id,
        "status": job["status"],
    }

    if job["status"] == "completed" and job["result"]:
        response.update(job["result"])
    elif job["status"] == "failed":
        response["error"] = job["error"]

    return response


@router.get("/history/{task_id}")
async def get_backtest_history(task_id: str):
    """获取某个任务的所有回测历史"""
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM backtest_results WHERE task_id = ? ORDER BY backtest_at DESC",
            (task_id,),
        ).fetchall()
        results = []
        for r in rows:
            d = dict(r)
            d["metrics"] = json.loads(d.get("metrics", "{}"))
            d["trades"] = json.loads(d.get("trades", "[]"))
            results.append(d)
        return results
    finally:
        conn.close()


@router.get("/history")
async def get_all_backtest_history(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    """获取所有回测历史"""
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM backtest_results ORDER BY backtest_at DESC LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
        results = []
        for r in rows:
            d = dict(r)
            d["metrics"] = json.loads(d.get("metrics", "{}"))
            d["trades"] = json.loads(d.get("trades", "[]"))
            results.append(d)
        return results
    finally:
        conn.close()


@router.get("/history/count")
async def get_all_backtest_history_count():
    """获取所有回测历史总数"""
    conn = get_connection()
    try:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM backtest_results").fetchone()
        return {"total": row["cnt"] if row else 0}
    finally:
        conn.close()


@router.get("/history/{backtest_id}/export-pdf")
async def export_backtest_history_pdf(backtest_id: int):
    """将单条回测历史记录导出为 PDF"""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM backtest_results WHERE backtest_id = ?",
            (backtest_id,),
        ).fetchone()
    finally:
        conn.close()

    if row is None:
        raise HTTPException(404, f"回测记录不存在: {backtest_id}")

    record = dict(row)
    record["metrics"] = json.loads(record.get("metrics", "{}"))
    record["trades"] = json.loads(record.get("trades", "[]"))

    try:
        from web.export.pdf_exporter import export_backtest_pdf
        output_path = export_backtest_pdf(record)
    except ImportError as e:
        raise HTTPException(500, f"PDF 导出模块未安装: {str(e)}")
    except Exception as e:
        raise HTTPException(500, f"PDF 导出失败: {str(e)}")

    with open(output_path, "rb") as f:
        pdf_bytes = f.read()

    now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    ticker = record.get("ticker", "backtest")
    filename = f"backtest_{ticker}_{now_str}.pdf"
    encoded_filename = quote(filename)

    from fastapi.responses import Response
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{encoded_filename}",
        },
    )


@router.get("/portfolio/{task_id}")
async def run_portfolio_weight_backtest(
    task_id: str,
    target_date: Optional[str] = Query(default=None, description="override backtest end date"),
):
    """对单个组合任务做真实持有期收益评估（含等权基线）"""
    cfg = BacktestConfig()
    try:
        return _build_compare_response([task_id], cfg, backtest_end_date=target_date)
    except ValueError as exc:
        return {
            "can_backtest": False,
            "task_ids": [task_id],
            "message": "还无法进行组合真实收益评估",
            "reason": str(exc),
        }


@router.post("/portfolio/compare")
async def compare_portfolio_weight_backtest(request: PortfolioCompareRequest):
    """比较多个组合任务的真实持有期收益表现"""
    task_ids = [task_id.strip() for task_id in request.task_ids if task_id and task_id.strip()]
    if not task_ids:
        raise HTTPException(400, "至少需要一个 task_id")
    if len(task_ids) > 4:
        raise HTTPException(400, "一次最多比较 4 个任务")

    cfg = BacktestConfig(
        initial_capital=request.initial_capital,
        commission_rate=request.commission_rate,
        slippage_rate=request.slippage_rate,
        stamp_tax_rate=request.stamp_tax_rate,
    )

    try:
        return _build_compare_response(task_ids, cfg, backtest_end_date=request.backtest_end_date)
    except ValueError as exc:
        return {
            "can_backtest": False,
            "task_ids": task_ids,
            "message": "还无法进行组合真实收益评估",
            "reason": str(exc),
        }
