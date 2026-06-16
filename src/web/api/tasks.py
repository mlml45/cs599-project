"""Task management API routes."""

import asyncio
import json
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from web.config import AnalysisConfig
from web.services.analysis_service import AnalysisService
from web.services.comparative_service import ComparativeService
from web.services.portfolio_optimizer_service import PortfolioOptimizerService
from web.services.serial_multi_service import SerialMultiStockService
from web.services.task_manager import TaskManager, TaskStatus, TaskType

router = APIRouter()

task_manager: TaskManager | None = None


def _depth_to_prediction_months(depth: int) -> int:
    if depth >= 5:
        return 6
    if depth >= 3:
        return 3
    return 1


class TickerConfig(BaseModel):
    ticker: str
    trade_date: str
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    file: Optional[str] = None


class CreateTaskRequest(BaseModel):
    mode: str
    tickers: list[str] = Field(default_factory=list)
    trade_date: str
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    config: dict = Field(default_factory=dict)
    ticker_configs: Optional[list[TickerConfig]] = None
    target_prediction_date: Optional[str] = None


class TaskResponse(BaseModel):
    task_id: str
    task_type: str
    status: str
    trade_date: str
    tickers: Optional[list[str]] = None
    progress: dict = Field(default_factory=dict)
    error_message: Optional[str] = None
    created_at: Optional[str] = None
    completed_at: Optional[str] = None


def set_task_manager(tm: TaskManager):
    global task_manager
    task_manager = tm


@router.post("", response_model=TaskResponse)
async def create_task(request: CreateTaskRequest):
    if task_manager is None:
        raise HTTPException(500, "Task manager is not initialized")

    mode_map = {
        "single_stock": TaskType.SINGLE_STOCK,
        "serial_multi": TaskType.SERIAL_MULTI,
        "comparative": TaskType.COMPARATIVE,
        "portfolio": TaskType.PORTFOLIO,
        "gat_portfolio": TaskType.GAT_PORTFOLIO,
        "deeparies_portfolio": TaskType.DEEPARIES_PORTFOLIO,
    }
    task_type = mode_map.get(request.mode)
    if task_type is None:
        raise HTTPException(400, f"Unsupported mode: {request.mode}")

    config_data = dict(request.config or {})
    if request.start_date:
        config_data["start_date"] = request.start_date
    if request.end_date or request.trade_date:
        config_data["end_date"] = request.end_date or request.trade_date
    config = AnalysisConfig(**config_data) if config_data else AnalysisConfig()

    ticker_configs = request.ticker_configs
    if ticker_configs:
        tickers = [item.ticker for item in ticker_configs]
        trade_date = ticker_configs[0].trade_date
    else:
        tickers = request.tickers
        trade_date = request.trade_date
        ticker_configs = None

    if task_type == TaskType.SINGLE_STOCK:
        if len(tickers) != 1:
            raise HTTPException(400, "Single-stock mode requires exactly one ticker")
    elif task_type in (
        TaskType.SERIAL_MULTI,
        TaskType.COMPARATIVE,
        TaskType.PORTFOLIO,
        TaskType.GAT_PORTFOLIO,
        TaskType.DEEPARIES_PORTFOLIO,
    ):
        if len(tickers) < 2:
            raise HTTPException(400, "Multi-stock mode requires at least two tickers")

    task_id = await task_manager.create_task(
        task_type=task_type,
        config=config,
        trade_date=trade_date,
        tickers=tickers,
    )

    end_date = request.end_date or trade_date
    start_date = request.start_date
    target_prediction_date = request.target_prediction_date
    asyncio.create_task(
        _execute_task(
            task_id,
            task_type,
            tickers,
            trade_date,
            config,
            start_date,
            end_date,
            ticker_configs,
            target_prediction_date,
        )
    )

    task = await task_manager.get_task(task_id)
    return TaskResponse(
        task_id=task.task_id,
        task_type=task.task_type,
        status=task.status,
        trade_date=task.trade_date,
        tickers=json.loads(task.tickers) if task.tickers else None,
        progress=json.loads(task.progress) if task.progress else {},
        error_message=task.error_message,
        created_at=task.created_at,
        completed_at=task.completed_at,
    )


@router.get("", response_model=list[TaskResponse])
async def list_tasks(
    task_type: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = Query(default=50, le=200),
    offset: int = Query(default=0, ge=0),
):
    if task_manager is None:
        raise HTTPException(500, "Task manager is not initialized")

    tasks = await task_manager.list_tasks(task_type, status, limit, offset)
    return [
        TaskResponse(
            task_id=task.task_id,
            task_type=task.task_type,
            status=task.status,
            trade_date=task.trade_date,
            tickers=json.loads(task.tickers) if task.tickers else None,
            progress=json.loads(task.progress) if task.progress else {},
            error_message=task.error_message,
            created_at=task.created_at,
            completed_at=task.completed_at,
        )
        for task in tasks
    ]


@router.get("/count")
async def count_tasks(
    task_type: Optional[str] = None,
    status: Optional[str] = None,
):
    if task_manager is None:
        raise HTTPException(500, "Task manager is not initialized")

    total = await task_manager.count_tasks(task_type, status)
    return {"total": total}


@router.get("/{task_id}", response_model=TaskResponse)
async def get_task(task_id: str):
    if task_manager is None:
        raise HTTPException(500, "Task manager is not initialized")

    task = await task_manager.get_task(task_id)
    if task is None:
        raise HTTPException(404, f"Task not found: {task_id}")
    return TaskResponse(
        task_id=task.task_id,
        task_type=task.task_type,
        status=task.status,
        trade_date=task.trade_date,
        tickers=json.loads(task.tickers) if task.tickers else None,
        progress=json.loads(task.progress) if task.progress else {},
        error_message=task.error_message,
        created_at=task.created_at,
        completed_at=task.completed_at,
    )


@router.post("/{task_id}/cancel")
async def cancel_task(task_id: str):
    if task_manager is None:
        raise HTTPException(500, "Task manager is not initialized")

    task = await task_manager.get_task(task_id)
    if task is None:
        raise HTTPException(404, f"Task not found: {task_id}")
    if task.status not in (TaskStatus.PENDING.value, TaskStatus.RUNNING.value):
        raise HTTPException(400, f"Task cannot be cancelled from status: {task.status}")

    await task_manager.cancel_task(task_id)
    return {"message": "Task cancelled", "task_id": task_id}


async def _execute_task(
    task_id: str,
    task_type: TaskType,
    tickers: list[str],
    trade_date: str,
    config: AnalysisConfig,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    ticker_configs: Optional[list[TickerConfig]] = None,
    target_prediction_date: Optional[str] = None,
):
    assert task_manager is not None

    try:
        if task_type == TaskType.SINGLE_STOCK:
            service = AnalysisService(task_manager)
            analysis_task = await task_manager.start_task(
                task_id,
                service.run_single_stock(
                    task_id,
                    tickers[0],
                    trade_date,
                    config,
                    start_date=start_date,
                    end_date=end_date,
                ),
            )
            await analysis_task

        elif task_type == TaskType.SERIAL_MULTI:
            service = SerialMultiStockService(task_manager)
            if ticker_configs:
                analysis_task = await task_manager.start_task(
                    task_id, service.run_parallel_analysis(task_id, ticker_configs, config)
                )
            else:
                analysis_task = await task_manager.start_task(
                    task_id, service.run_serial_analysis(task_id, tickers, trade_date, config)
                )
            await analysis_task

        elif task_type == TaskType.COMPARATIVE:
            service = ComparativeService(task_manager)
            analysis_task = await task_manager.start_task(
                task_id, service.run_comparative(task_id, tickers, trade_date, config)
            )
            await analysis_task

        elif task_type == TaskType.PORTFOLIO:
            service = PortfolioOptimizerService(task_manager)
            if not target_prediction_date:
                months = _depth_to_prediction_months(config.max_debate_rounds)
                from datetime import datetime

                from dateutil.relativedelta import relativedelta

                trade_dt = datetime.strptime(trade_date, "%Y-%m-%d")
                target_prediction_date = (
                    trade_dt + relativedelta(months=months)
                ).strftime("%Y-%m-%d")
            analysis_task = await task_manager.start_task(
                task_id,
                service.run_portfolio_optimization(
                    task_id,
                    tickers,
                    start_date or trade_date,
                    end_date or trade_date,
                    trade_date,
                    target_prediction_date,
                    config,
                ),
            )
            await analysis_task

        elif task_type == TaskType.GAT_PORTFOLIO:
            from web.services.gat_portfolio_service import GATPortfolioService

            service = GATPortfolioService(task_manager)
            if not target_prediction_date:
                depth = getattr(config, "analysis_depth", None) or config.max_debate_rounds
                months = _depth_to_prediction_months(int(depth))
                from datetime import datetime

                from dateutil.relativedelta import relativedelta

                trade_dt = datetime.strptime(trade_date, "%Y-%m-%d")
                target_prediction_date = (
                    trade_dt + relativedelta(months=months)
                ).strftime("%Y-%m-%d")
            analysis_task = await task_manager.start_task(
                task_id,
                service.run(
                    task_id,
                    tickers,
                    start_date or trade_date,
                    end_date or trade_date,
                    trade_date,
                    target_prediction_date,
                    config.model_dump() if hasattr(config, "model_dump") else vars(config),
                ),
            )
            await analysis_task

        elif task_type == TaskType.DEEPARIES_PORTFOLIO:
            from web.services.deeparies_portfolio_service import DeepAriesPortfolioService

            service = DeepAriesPortfolioService(task_manager)
            analysis_task = await task_manager.start_task(
                task_id,
                service.run(
                    task_id,
                    tickers,
                    start_date or trade_date,
                    end_date or trade_date,
                    trade_date,
                    config,
                ),
            )
            await analysis_task

        task = await task_manager.get_task(task_id)
        if task and task.status != TaskStatus.CANCELLED.value:
            task_manager.task_store.update_status(task_id, TaskStatus.COMPLETED.value)

    except Exception as exc:
        task = await task_manager.get_task(task_id)
        if task and task.status == TaskStatus.CANCELLED.value:
            await task_manager.emit_progress(
                task_id,
                {"type": "task_complete", "task_id": task_id, "message": "Task cancelled"},
            )
            return

        task_manager.task_store.update_status(
            task_id, TaskStatus.FAILED.value, error_message=str(exc)
        )
        await task_manager.emit_progress(
            task_id,
            {"type": "task_error", "task_id": task_id, "error": str(exc)},
        )
