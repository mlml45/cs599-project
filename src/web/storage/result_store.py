
"""分析结果 CRUD"""

import json
from typing import Optional
from .database import get_connection
from .models import ResultRecord


class ResultStore:
    """分析结果存储"""

    def save(self, result: ResultRecord) -> int:
        """保存分析结果，返回 result_id"""
        conn = get_connection()
        try:
            cursor = conn.execute(
                """INSERT INTO results (task_id, ticker, result_type, data)
                   VALUES (?, ?, ?, ?)""",
                (result.task_id, result.ticker, result.result_type, result.data)
            )
            conn.commit()
            return cursor.lastrowid
        finally:
            conn.close()

    def get_by_task(self, task_id: str) -> list[ResultRecord]:
        """获取某任务的所有结果"""
        conn = get_connection()
        try:
            rows = conn.execute(
                "SELECT * FROM results WHERE task_id = ? ORDER BY result_id",
                (task_id,)
            ).fetchall()
            return [ResultRecord.from_row(dict(r)) for r in rows]
        finally:
            conn.close()

    def get_by_task_and_ticker(self, task_id: str, ticker: str) -> Optional[ResultRecord]:
        """获取某任务某标的的结果"""
        conn = get_connection()
        try:
            row = conn.execute(
                "SELECT * FROM results WHERE task_id = ? AND ticker = ?",
                (task_id, ticker)
            ).fetchone()
            return ResultRecord.from_row(dict(row)) if row else None
        finally:
            conn.close()

    def get_summary(self, task_id: str) -> Optional[ResultRecord]:
        """获取汇总结果"""
        conn = get_connection()
        try:
            row = conn.execute(
                "SELECT * FROM results WHERE task_id = ? AND result_type = 'summary'",
                (task_id,)
            ).fetchone()
            return ResultRecord.from_row(dict(row)) if row else None
        finally:
            conn.close()

    def get_portfolio(self, task_id: str) -> Optional[ResultRecord]:
        """获取组合方案结果"""
        conn = get_connection()
        try:
            row = conn.execute(
                "SELECT * FROM results WHERE task_id = ? AND result_type = 'portfolio'",
                (task_id,)
            ).fetchone()
            return ResultRecord.from_row(dict(row)) if row else None
        finally:
            conn.close()

    def delete_by_task(self, task_id: str):
        """删除某任务的所有结果"""
        conn = get_connection()
        try:
            conn.execute("DELETE FROM results WHERE task_id = ?", (task_id,))
            conn.commit()
        finally:
            conn.close()
