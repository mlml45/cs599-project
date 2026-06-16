"""SQLite 数据库连接管理"""

import os
import sqlite3
from pathlib import Path

_DB_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "storage")
_DB_PATH = os.path.join(_DB_DIR, "tradingagents.db")


def get_db_path() -> str:
    """获取数据库文件路径"""
    os.makedirs(_DB_DIR, exist_ok=True)
    return _DB_PATH


def get_connection() -> sqlite3.Connection:
    """获取数据库连接"""
    conn = sqlite3.connect(get_db_path())
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_database():
    """初始化数据库，创建所有表"""
    conn = get_connection()
    cursor = conn.cursor()

    cursor.executescript("""
        CREATE TABLE IF NOT EXISTS tasks (
            task_id        TEXT PRIMARY KEY,
            task_type      TEXT NOT NULL,
            status         TEXT NOT NULL DEFAULT 'pending',
            config         TEXT NOT NULL,
            tickers        TEXT,
            trade_date     TEXT NOT NULL,
            progress       TEXT DEFAULT '{}',
            error_message  TEXT,
            created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            started_at     TIMESTAMP,
            completed_at   TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS results (
            result_id      INTEGER PRIMARY KEY AUTOINCREMENT,
            task_id        TEXT NOT NULL REFERENCES tasks(task_id),
            ticker         TEXT,
            result_type    TEXT NOT NULL,
            data           TEXT NOT NULL,
            created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS config_templates (
            template_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            name           TEXT NOT NULL UNIQUE,
            description    TEXT,
            config         TEXT NOT NULL,
            created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status);
        CREATE INDEX IF NOT EXISTS idx_tasks_type ON tasks(task_type);
        CREATE INDEX IF NOT EXISTS idx_results_task_id ON results(task_id);
        CREATE INDEX IF NOT EXISTS idx_results_ticker ON results(ticker);

        CREATE TABLE IF NOT EXISTS backtest_results (
            backtest_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            task_id        TEXT NOT NULL,
            ticker         TEXT NOT NULL,
            csv_file       TEXT,
            provider       TEXT DEFAULT '',
            model          TEXT DEFAULT '',
            can_backtest   INTEGER DEFAULT 0,
            metrics        TEXT DEFAULT '{}',
            trades         TEXT DEFAULT '[]',
            report         TEXT DEFAULT '',
            generated_code TEXT DEFAULT '',
            backtest_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE INDEX IF NOT EXISTS idx_backtest_task ON backtest_results(task_id);
    """)

    conn.commit()
    conn.close()
