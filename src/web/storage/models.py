"""数据库模型定义 - 数据行转字典的工具函数"""

from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional, Any


@dataclass
class TaskRecord:
    """任务记录"""
    task_id: str
    task_type: str  # single_stock / serial_multi / comparative
    status: str = "pending"  # pending/running/paused/completed/failed/cancelled
    config: str = "{}"  # JSON
    tickers: Optional[str] = None  # JSON array
    trade_date: str = ""
    progress: str = "{}"  # JSON
    error_message: Optional[str] = None
    created_at: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_row(cls, row: dict) -> "TaskRecord":
        return cls(**{k: row[k] for k in cls.__dataclass_fields__ if k in row})


@dataclass
class ResultRecord:
    """分析结果记录"""
    result_id: Optional[int]
    task_id: str
    ticker: Optional[str]
    result_type: str  # single_stock / summary / portfolio
    data: str = "{}"  # JSON
    created_at: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_row(cls, row: dict) -> "ResultRecord":
        return cls(**{k: row[k] for k in cls.__dataclass_fields__ if k in row})


@dataclass
class ConfigTemplate:
    """配置模板"""
    template_id: Optional[int]
    name: str
    description: str = ""
    config: str = "{}"  # JSON
    created_at: Optional[str] = None
    updated_at: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_row(cls, row: dict) -> "ConfigTemplate":
        return cls(**{k: row[k] for k in cls.__dataclass_fields__ if k in row})
