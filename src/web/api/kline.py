"""K-line (candlestick) data API - tushare daily data"""

import math
import json
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse
from typing import Optional
import tushare as ts
import pandas as pd
import os

router = APIRouter()

TUSHARE_TOKEN = os.getenv("TUSHARE_TOKEN", "")
ts.set_token(TUSHARE_TOKEN)

PRESET_STOCKS = {
    "平安银行": "000001.SZ",
    "万科A": "000002.SZ",
    "贵州茅台": "600519.SH",
    "招商银行": "600036.SH",
    "中国平安": "601318.SH",
    "宁德时代": "300750.SZ",
    "比亚迪": "002594.SZ",
    "隆基绿能": "601012.SH",
    "中国中免": "601888.SH",
    "中芯国际": "688981.SH",
    "工商银行": "601398.SH",
    "中远海控": "601919.SH",
    "紫金矿业": "601899.SH",
}


@router.get("/daily")
async def get_daily_kline(
    ts_code: str = Query(..., description="Stock code e.g. 000001.SZ"),
    start_date: Optional[str] = Query(None, description="YYYYMMDD"),
    end_date: Optional[str] = Query(None, description="YYYYMMDD"),
):
    """Fetch daily K-line data from tushare"""
    try:
        pro = ts.pro_api()
        df = pro.daily(ts_code=ts_code, start_date=start_date, end_date=end_date)
        if df is None or df.empty:
            raise HTTPException(status_code=404, detail=f"No data for {ts_code}")
        df = df.sort_values("trade_date").reset_index(drop=True)

        # Calculate MAs
        for p in [5, 10, 20, 60]:
            df[f"ma{p}"] = df["close"].rolling(p).mean()

        # Calculate MACD
        ema12 = df["close"].ewm(span=12, adjust=False).mean()
        ema26 = df["close"].ewm(span=26, adjust=False).mean()
        df["dif"] = ema12 - ema26
        df["dea"] = df["dif"].ewm(span=9, adjust=False).mean()
        df["macd_hist"] = 2 * (df["dif"] - df["dea"])

        # NaN -> None for JSON serialization
        result = json.loads(
            df.to_json(orient="records", date_format="iso"),
        )
        # Replace NaN/Inf with None
        def clean(v):
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                return None
            return v
        for row in result:
            for k in list(row.keys()):
                row[k] = clean(row[k])
        return JSONResponse({"ts_code": ts_code, "count": len(result), "data": result})
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/presets")
async def get_preset_stocks():
    """Return preset stock list"""
    return PRESET_STOCKS
