"""Compute a structured technical snapshot from local CSV for trader prompt injection."""

import os
from typing import Optional

import numpy as np
import pandas as pd


def compute_technical_snapshot(ticker: str, trade_date: str, lookback: int = 60) -> Optional[str]:
    """Return a formatted technical snapshot string, or None if data unavailable."""
    csv_path = _find_csv(ticker)
    if not csv_path:
        return None

    df = _load_csv(csv_path)
    if df is None:
        return None

    td = pd.Timestamp(trade_date)
    mask = df["Date"] <= td
    subset = df.loc[mask].tail(lookback + 50)
    if len(subset) < 20:
        return None

    close = subset["Close"].values.astype(float)
    high = subset["High"].values.astype(float)
    low = subset["Low"].values.astype(float)
    volume = subset["Volume"].values.astype(float)
    dates = subset["Date"].values

    current_price = float(close[-1])
    current_date_str = str(dates[-1])[:10]

    # --- Moving averages ---
    ma5 = _sma(close, 5)
    ma10 = _sma(close, 10)
    ma20 = _sma(close, 20)
    ma60 = _sma(close, 60)

    # --- ATR (14-day) ---
    atr14 = _atr(high, low, close, 14)

    # --- RSI (14-day) ---
    rsi14 = _rsi(close, 14)

    # --- Bollinger Bands (20, 2) ---
    bb_upper, bb_mid, bb_lower = _bollinger(close, 20, 2)

    # --- Recent highs/lows ---
    n20 = min(20, len(close) - 1)
    high_20 = float(np.max(high[-n20:]))
    low_20 = float(np.min(low[-n20:]))

    n10 = min(10, len(close) - 1)
    high_10 = float(np.max(high[-n10:]))
    low_10 = float(np.min(low[-n10:]))

    # --- Volume ---
    vol_current = float(volume[-1])
    vol_ma20 = float(np.mean(volume[-n20:]))

    # --- MACD (12, 26, 9) ---
    macd_line, signal_line, hist = _macd(close, 12, 26, 9)

    # --- Price change ---
    if len(close) >= 2:
        chg_1d = (close[-1] - close[-2]) / close[-2] * 100
    else:
        chg_1d = 0.0
    if len(close) >= 5:
        chg_5d = (close[-1] - close[-5]) / close[-5] * 100
    else:
        chg_5d = 0.0
    if n20 > 0 and len(close) >= n20:
        chg_20d = (close[-1] - close[-n20]) / close[-n20] * 100
    else:
        chg_20d = 0.0

    # --- Support/resistance heuristic ---
    support = _find_support(low, close, window=min(20, len(close) - 1))
    resistance = _find_resistance(high, close, window=min(20, len(close) - 1))

    # --- ATR-based suggested TP/SL bands ---
    if atr14 > 0:
        tp_atr_1_5 = round(current_price + 1.5 * atr14, 2)
        tp_atr_2 = round(current_price + 2.0 * atr14, 2)
        sl_atr_1 = round(current_price - 1.0 * atr14, 2)
        sl_atr_1_5 = round(current_price - 1.5 * atr14, 2)
    else:
        tp_atr_1_5 = tp_atr_2 = sl_atr_1 = sl_atr_1_5 = 0.0

    # Short-side ATR bands
    if atr14 > 0:
        short_tp_1_5 = round(current_price - 1.5 * atr14, 2)
        short_tp_2 = round(current_price - 2.0 * atr14, 2)
        short_sl_1 = round(current_price + 1.0 * atr14, 2)
        short_sl_1_5 = round(current_price + 1.5 * atr14, 2)
    else:
        short_tp_1_5 = short_tp_2 = short_sl_1 = short_sl_1_5 = 0.0

    lines = [
        f"## 技术快照（{current_date_str} 收盘，系统自动计算）",
        f"",
        f"**价格**: {round(current_price, 2)}  |  日涨跌: {round(chg_1d, 2)}%  |  5日: {round(chg_5d, 2)}%  |  20日: {round(chg_20d, 2)}%",
        f"",
        f"**均线**: MA5={_f(ma5)}  MA10={_f(ma10)}  MA20={_f(ma20)}  MA60={_f(ma60)}",
        f"**ATR(14)**: {_f(atr14)}",
        f"**RSI(14)**: {_f(rsi14)}",
        f"**布林带(20,2)**: 上轨={_f(bb_upper)}  中轨={_f(bb_mid)}  下轨={_f(bb_lower)}",
        f"**MACD**: DIF={_f(macd_line)}  DEA={_f(signal_line)}  柱={_f(hist)}",
        f"",
        f"**近10日**: 最高={round(high_10, 2)}  最低={round(low_10, 2)}",
        f"**近20日**: 最高={round(high_20, 2)}  最低={round(low_20, 2)}",
        f"**成交量**: 当日={_vol(vol_current)}  20日均量={_vol(vol_ma20)}  量比={round(vol_current / max(vol_ma20, 1), 2)}",
        f"",
        f"**支撑/阻力参考**: 支撑≈{round(support, 2)}  阻力≈{round(resistance, 2)}",
        f"**ATR参考位** (看多): 止盈1.5ATR={tp_atr_1_5} 2ATR={tp_atr_2} | 止损1ATR={sl_atr_1} 1.5ATR={sl_atr_1_5}",
        f"**ATR参考位** (看空): 止盈1.5ATR={short_tp_1_5} 2ATR={short_tp_2} | 止损1ATR={short_sl_1} 1.5ATR={short_sl_1_5}",
    ]

    return "\n".join(lines)


# ---------- helpers ----------

def _find_csv(ticker: str) -> Optional[str]:
    data_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))),
        "test_data"
    )
    if not os.path.isdir(data_dir):
        return None

    ticker_lower = ticker.lower()
    code_only = None
    if "." in ticker_lower:
        left, right = ticker_lower.split(".", 1)
        if left.isdigit() and right in ("sh", "sz"):
            code_only = left

    candidates = [
        f"{ticker.upper()}.csv",
        f"{ticker_lower}.csv",
        f"{ticker}.csv",
    ]
    if code_only:
        candidates += [
            f"*_{code_only}.csv",
            f"*_{ticker_lower}.csv",
        ]

    import glob
    for pattern in candidates:
        if "*" in pattern:
            matches = glob.glob(os.path.join(data_dir, pattern))
            if matches:
                return matches[0]
        else:
            full = os.path.join(data_dir, pattern)
            if os.path.isfile(full):
                return full
    return None


def _load_csv(path: str) -> Optional[pd.DataFrame]:
    try:
        df = pd.read_csv(path)
    except Exception:
        return None

    date_col = None
    for col in df.columns:
        if col.lower() in ("date", "datetime", "timestamp"):
            date_col = col
            break
    if date_col is None:
        return None

    close_col = None
    for col in df.columns:
        if col.lower() in ("close", "adj close", "adj_close"):
            close_col = col
            break

    df["Date"] = pd.to_datetime(df[date_col])
    for col_name, default in [("Open", "Open"), ("High", "High"), ("Low", "Low"),
                               ("Close", close_col or "Close"), ("Volume", "Volume")]:
        actual = default
        if col_name == "Close" and close_col:
            actual = close_col
        if actual in df.columns:
            df[col_name] = pd.to_numeric(df[actual], errors="coerce")

    df = df.dropna(subset=["Date", "Close"]).sort_values("Date").reset_index(drop=True)
    return df


def _sma(arr: np.ndarray, period: int) -> float:
    if len(arr) < period:
        return float(arr[-1]) if len(arr) > 0 else 0.0
    return float(np.mean(arr[-period:]))


def _atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> float:
    if len(close) < 2:
        return 0.0
    tr = np.maximum(
        high[1:] - low[1:],
        np.maximum(
            np.abs(high[1:] - close[:-1]),
            np.abs(low[1:] - close[:-1]),
        ),
    )
    if len(tr) < period:
        return float(np.mean(tr)) if len(tr) > 0 else 0.0
    return float(np.mean(tr[-period:]))


def _rsi(close: np.ndarray, period: int = 14) -> float:
    if len(close) < period + 1:
        return 50.0
    deltas = np.diff(close[-(period + 1):])
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = float(np.mean(gains))
    avg_loss = float(np.mean(losses))
    if avg_loss < 1e-12:
        return 100.0
    rs = avg_gain / avg_loss
    return float(100.0 - 100.0 / (1.0 + rs))


def _bollinger(close: np.ndarray, period: int = 20, num_std: float = 2.0):
    if len(close) < period:
        mid = float(close[-1]) if len(close) > 0 else 0.0
        return mid, mid, mid
    window = close[-period:]
    mid = float(np.mean(window))
    std = float(np.std(window, ddof=0))
    return mid + num_std * std, mid, mid - num_std * std


def _macd(close: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = _ema(close, fast)
    ema_slow = _ema(close, slow)
    macd_val = ema_fast - ema_slow
    if len(close) < slow + signal:
        return macd_val, macd_val, 0.0
    macd_series = np.array([
        _ema(close[:i + 1], fast) - _ema(close[:i + 1], slow)
        for i in range(slow - 1, len(close))
    ])
    if len(macd_series) < signal:
        return macd_val, macd_val, 0.0
    sig = _ema(macd_series, signal)
    return macd_val, sig, macd_val - sig


def _ema(arr: np.ndarray, period: int) -> float:
    if len(arr) == 0:
        return 0.0
    if len(arr) < period:
        return float(arr[-1])
    alpha = 2.0 / (period + 1)
    ema_val = float(arr[0])
    for val in arr[1:]:
        ema_val = alpha * float(val) + (1 - alpha) * ema_val
    return ema_val


def _find_support(low: np.ndarray, close: np.ndarray, window: int = 20) -> float:
    """Find nearest meaningful support BELOW current price."""
    current = float(close[-1])
    if len(low) < window:
        return float(np.min(low)) if len(low) > 0 else 0.0
    recent_low = low[-window:]
    pivots = []
    for i in range(1, len(recent_low) - 1):
        if recent_low[i] < recent_low[i - 1] and recent_low[i] < recent_low[i + 1]:
            pivots.append(float(recent_low[i]))
    below = [p for p in pivots if p < current]
    if below:
        return max(below)
    return float(np.min(recent_low))


def _find_resistance(high: np.ndarray, close: np.ndarray, window: int = 20) -> float:
    """Find nearest meaningful resistance ABOVE current price."""
    current = float(close[-1])
    if len(high) < window:
        return float(np.max(high)) if len(high) > 0 else 0.0
    recent_high = high[-window:]
    pivots = []
    for i in range(1, len(recent_high) - 1):
        if recent_high[i] > recent_high[i - 1] and recent_high[i] > recent_high[i + 1]:
            pivots.append(float(recent_high[i]))
    above = [p for p in pivots if p > current]
    if above:
        return min(above)
    return float(np.max(recent_high))


def _f(val) -> str:
    if val is None:
        return "N/A"
    try:
        return f"{float(val):.2f}"
    except (TypeError, ValueError):
        return "N/A"


def _vol(val) -> str:
    try:
        v = float(val)
        if v >= 1e8:
            return f"{v / 1e8:.2f}亿"
        if v >= 1e4:
            return f"{v / 1e4:.1f}万"
        return f"{v:.0f}"
    except (TypeError, ValueError):
        return "N/A"
