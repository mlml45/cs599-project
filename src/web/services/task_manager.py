"""Task lifecycle management for the web app."""

import asyncio
import json
import multiprocessing
import uuid
from enum import Enum
from typing import Callable, Optional

from web.config import AnalysisConfig
from web.storage.models import TaskRecord
from web.storage.result_store import ResultStore
from web.storage.task_store import TaskStore


class TaskStatus(str, Enum):
    """Task lifecycle status."""

    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskType(str, Enum):
    """Supported task types."""

    SINGLE_STOCK = "single_stock"
    SERIAL_MULTI = "serial_multi"
    COMPARATIVE = "comparative"
    PORTFOLIO = "portfolio"
    GAT_PORTFOLIO = "gat_portfolio"
    DEEPARIES_PORTFOLIO = "deeparies_portfolio"


class TaskManager:
    """Persist tasks and relay progress events to observers."""

    MAX_CONCURRENT = 3

    def __init__(self):
        self._task_store = TaskStore()
        self._result_store = ResultStore()
        self._active_processes: dict[str, multiprocessing.Process] = {}
        self._progress_queues: dict[str, multiprocessing.Queue] = {}
        self._cancel_flags: dict[str, multiprocessing.Event] = {}
        self._lock = asyncio.Lock()
        self._progress_callbacks: dict[str, list[Callable]] = {}
        self._polling_tasks: dict[str, asyncio.Task] = {}
        self._event_history: dict[str, list[dict]] = {}

    @property
    def task_store(self) -> TaskStore:
        return self._task_store

    @property
    def result_store(self) -> ResultStore:
        return self._result_store

    def generate_task_id(self) -> str:
        return uuid.uuid4().hex[:12]

    async def create_task(
        self,
        task_type: TaskType,
        config: AnalysisConfig,
        trade_date: str,
        tickers: list[str] | None = None,
    ) -> str:
        task_id = self.generate_task_id()
        task = TaskRecord(
            task_id=task_id,
            task_type=task_type.value,
            status=TaskStatus.PENDING.value,
            config=config.model_dump_json(),
            tickers=json.dumps(tickers) if tickers else None,
            trade_date=trade_date,
            progress=json.dumps({"completed": 0, "total": len(tickers) if tickers else 1}),
        )
        await asyncio.to_thread(self._task_store.create, task)
        return task_id

    async def start_task(self, task_id: str, coro):
        async with self._lock:
            if len(self._active_processes) >= self.MAX_CONCURRENT:
                raise RuntimeError(f"Max concurrent tasks reached: {self.MAX_CONCURRENT}")

        self._task_store.update_status(task_id, TaskStatus.RUNNING.value)
        task = asyncio.create_task(coro)
        task.add_done_callback(lambda t: self._on_task_done(task_id, t))
        return task

    def _on_task_done(self, task_id: str, task: asyncio.Task):
        if task_id in self._active_processes:
            del self._active_processes[task_id]
        if task_id in self._progress_queues:
            del self._progress_queues[task_id]
        if task_id in self._cancel_flags:
            del self._cancel_flags[task_id]

    async def cancel_task(self, task_id: str):
        self._task_store.update_status(task_id, TaskStatus.CANCELLED.value)

        if task_id in self._cancel_flags:
            self._cancel_flags[task_id].set()

        if task_id in self._active_processes:
            proc = self._active_processes[task_id]
            proc.terminate()
            try:
                proc.join(timeout=5)
            except Exception:
                proc.kill()

    def is_cancelled(self, task_id: str) -> bool:
        if task_id in self._cancel_flags:
            return self._cancel_flags[task_id].is_set()
        task = self._task_store.get(task_id)
        return task is not None and task.status == TaskStatus.CANCELLED.value

    def update_progress(self, task_id: str, progress: dict):
        self._task_store.update_progress(task_id, progress)

    async def get_task(self, task_id: str) -> Optional[TaskRecord]:
        return await asyncio.to_thread(self._task_store.get, task_id)

    async def list_tasks(
        self,
        task_type: str | None = None,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[TaskRecord]:
        return await asyncio.to_thread(
            self._task_store.list_tasks, task_type, status, limit, offset
        )

    async def count_tasks(
        self,
        task_type: str | None = None,
        status: str | None = None,
    ) -> int:
        return await asyncio.to_thread(self._task_store.count, task_type, status)

    async def get_stats(self) -> dict:
        return await asyncio.to_thread(self._task_store.get_recent_stats)

    def create_progress_queue(self, task_id: str) -> multiprocessing.Queue:
        queue = multiprocessing.Queue()
        self._progress_queues[task_id] = queue
        self._cancel_flags[task_id] = multiprocessing.Event()
        return queue

    def get_cancel_flag(self, task_id: str) -> Optional[multiprocessing.Event]:
        return self._cancel_flags.get(task_id)

    def register_process(self, task_id: str, process: multiprocessing.Process):
        self._active_processes[task_id] = process

    def terminate_process(self, task_id: str):
        if task_id in self._active_processes:
            self._active_processes[task_id].terminate()

    def add_progress_callback(self, task_id: str, callback: Callable):
        if task_id not in self._progress_callbacks:
            self._progress_callbacks[task_id] = []
        self._progress_callbacks[task_id].append(callback)

    def remove_progress_callback(self, task_id: str, callback: Callable):
        if task_id in self._progress_callbacks:
            self._progress_callbacks[task_id] = [
                cb for cb in self._progress_callbacks[task_id] if cb != callback
            ]

    async def emit_progress(self, task_id: str, event: dict):
        if task_id not in self._event_history:
            self._event_history[task_id] = []
        self._event_history[task_id].append(event)
        if len(self._event_history[task_id]) > 200:
            self._event_history[task_id] = self._event_history[task_id][-200:]

        if task_id in self._progress_callbacks:
            for callback in self._progress_callbacks[task_id]:
                try:
                    if asyncio.iscoroutinefunction(callback):
                        await callback(event)
                    else:
                        callback(event)
                except Exception:
                    pass

    def get_event_history(self, task_id: str) -> list[dict]:
        return self._event_history.get(task_id, [])
