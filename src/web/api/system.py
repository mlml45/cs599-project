"""系统管理 + 本地数据 API 路由"""

import asyncio
import os
import shutil
from fastapi import APIRouter, UploadFile, File, Query

from web.services.task_manager import TaskManager
from web.services.analysis_service import AnalysisService

router = APIRouter()

task_manager: TaskManager = None

_TEST_DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    "test_data"
)


def set_task_manager(tm: TaskManager):
    global task_manager
    task_manager = tm


@router.get("/health")
async def health_check():
    """健康检查"""
    return {"status": "ok", "service": "TradingAgents Web"}


@router.get("/stats")
async def get_stats():
    """仪表盘统计"""
    stats = await task_manager.get_stats()
    return stats


# ============= 本地数据文件管理 =============

@router.get("/local-data")
async def list_local_data():
    """列出 test_data/ 中所有可用的 CSV 文件及日期范围"""
    return await asyncio.to_thread(AnalysisService.list_available_local_data)


@router.get("/local-data/{ticker}")
async def get_local_data_info(ticker: str):
    """获取指定股票的本地数据信息和可用日期列表"""
    return await asyncio.to_thread(AnalysisService.get_local_data_info, ticker.upper())


@router.get("/local-data-file/{file_id}/dates")
async def get_file_dates(file_id: str):
    """根据文件名获取该 CSV 的所有可用日期"""
    def _read_file_dates():
        import pandas as pd
        from web.services.analysis_service import AnalysisService

        filepath = os.path.join(_TEST_DATA_DIR, file_id)
        if not os.path.isfile(filepath):
            return {"available": False, "error": "文件不存在"}

        try:
            df = pd.read_csv(filepath)
            date_col = None
            for col in df.columns:
                if col.lower() in ('date', 'datetime', 'timestamp'):
                    date_col = col
                    break
            if date_col is None:
                return {"available": False, "error": "CSV 中找不到日期列"}

            dates = pd.to_datetime(df[date_col]).sort_values()
            available = dates.dt.strftime('%Y-%m-%d').tolist()
            market_type, ticker, _ = AnalysisService._detect_market_type(file_id)
            return {
                "available": True,
                "file": file_id,
                "file_path": filepath,
                "total_rows": len(df),
                "columns": list(df.columns),
                "market_type": market_type,
                "ticker": ticker,
                "date_range": {
                    "start": available[0],
                    "end": available[-1],
                },
                "available_dates": available,
            }
        except Exception as e:
            return {"available": False, "error": str(e)}

    return await asyncio.to_thread(_read_file_dates)


@router.post("/local-data/upload")
async def upload_csv(file: UploadFile = File(...)):
    """上传 CSV 文件到 test_data/ 目录"""
    if not file.filename.lower().endswith('.csv'):
        return {"error": "只支持 CSV 文件"}

    filepath = os.path.join(_TEST_DATA_DIR, file.filename)
    with open(filepath, "wb") as f:
        content = await file.read()
        f.write(content)

    # 返回上传后的文件信息
    return await get_file_dates(file.filename)
