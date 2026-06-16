"""任务记录 CRUD"""

import json
from typing import Optional
from .database import get_connection
from .models import TaskRecord


class TaskStore:
    """任务记录存储"""

    def create(self, task: TaskRecord) -> str:
        """创建任务记录，返回 task_id"""
        conn = get_connection()
        try:
            conn.execute(
                """INSERT INTO tasks (task_id, task_type, status, config, tickers,
                   trade_date, progress, error_message)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (task.task_id, task.task_type, task.status, task.config,
                 task.tickers, task.trade_date, task.progress, task.error_message)
            )
            conn.commit()
            return task.task_id
        finally:
            conn.close()

    def get(self, task_id: str) -> Optional[TaskRecord]:
        """根据 task_id 获取任务"""
        conn = get_connection()
        try:
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            if row is None:
                return None
            return TaskRecord.from_row(dict(row))
        finally:
            conn.close()

    def update_status(self, task_id: str, status: str, error_message: str = None):
        """更新任务状态"""
        conn = get_connection()
        try:
            if status == "running":
                conn.execute(
                    "UPDATE tasks SET status = ?, started_at = CURRENT_TIMESTAMP WHERE task_id = ?",
                    (status, task_id)
                )
            elif status in ("completed", "failed", "cancelled"):
                conn.execute(
                    "UPDATE tasks SET status = ?, completed_at = CURRENT_TIMESTAMP, error_message = ? WHERE task_id = ?",
                    (status, error_message, task_id)
                )
            else:
                conn.execute(
                    "UPDATE tasks SET status = ? WHERE task_id = ?",
                    (status, task_id)
                )
            conn.commit()
        finally:
            conn.close()

    def update_progress(self, task_id: str, progress: dict):
        """更新任务进度"""
        conn = get_connection()
        try:
            conn.execute(
                "UPDATE tasks SET progress = ? WHERE task_id = ?",
                (json.dumps(progress, ensure_ascii=False), task_id)
            )
            conn.commit()
        finally:
            conn.close()

    def list_tasks(
        self,
        task_type: str = None,
        status: str = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[TaskRecord]:
        """列出任务，支持筛选和分页"""
        conn = get_connection()
        try:
            conditions = []
            params = []
            if task_type:
                conditions.append("task_type = ?")
                params.append(task_type)
            if status:
                conditions.append("status = ?")
                params.append(status)

            where = " AND ".join(conditions) if conditions else "1=1"
            params.extend([limit, offset])

            rows = conn.execute(
                f"SELECT * FROM tasks WHERE {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                params
            ).fetchall()
            return [TaskRecord.from_row(dict(r)) for r in rows]
        finally:
            conn.close()

    def count(self, task_type: str = None, status: str = None) -> int:
        """统计任务数量"""
        conn = get_connection()
        try:
            conditions = []
            params = []
            if task_type:
                conditions.append("task_type = ?")
                params.append(task_type)
            if status:
                conditions.append("status = ?")
                params.append(status)
            where = " AND ".join(conditions) if conditions else "1=1"
            row = conn.execute(f"SELECT COUNT(*) as cnt FROM tasks WHERE {where}", params).fetchone()
            return row["cnt"]
        finally:
            conn.close()

    def get_recent_stats(self) -> dict:
        """获取最近统计（用于仪表盘）"""
        conn = get_connection()
        try:
            total = conn.execute("SELECT COUNT(*) as cnt FROM tasks").fetchone()["cnt"]
            running = conn.execute("SELECT COUNT(*) as cnt FROM tasks WHERE status = 'running'").fetchone()["cnt"]
            completed = conn.execute("SELECT COUNT(*) as cnt FROM tasks WHERE status = 'completed'").fetchone()["cnt"]
            failed = conn.execute("SELECT COUNT(*) as cnt FROM tasks WHERE status = 'failed'").fetchone()["cnt"]
            today = conn.execute(
                "SELECT COUNT(*) as cnt FROM tasks WHERE DATE(created_at) = DATE('now')"
            ).fetchone()["cnt"]
            return {
                "total": total,
                "running": running,
                "completed": completed,
                "failed": failed,
                "today": today,
            }
        finally:
            conn.close()
