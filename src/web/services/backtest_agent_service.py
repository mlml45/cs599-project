"""单股直接回测服务 - 解析结构化交易方案，直接模拟交易，无需生成代码"""

import json
import math
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd

from web.services.analysis_service import AnalysisService
from web.services.report_utils import prepend_model_header

INITIAL_CASH = 100000.0
COMMISSION_RATE = 0.001  # 单边手续费 0.1%
SLIPPAGE_RATE = 0.0005
STAMP_TAX_RATE = 0.001  # A股印花税（卖出）


# ---------- OHLC 数据加载 ----------

def _load_ohlc_data(ticker: str, trade_date: str, target_prediction_date: str) -> dict:
    """加载 [trade_date+1, target_prediction_date] 区间的 OHLC 数据"""
    csv_path = AnalysisService._find_local_csv(ticker)
    if not csv_path:
        return {"available": False, "reason": f"找不到 {ticker} 的CSV数据文件"}

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        return {"available": False, "reason": f"读取CSV失败: {e}"}

    date_col = _find_col(df, ['Date', 'date', 'DATE', 'datetime', 'Datetime', 'timestamp'])
    if not date_col:
        return {"available": False, "reason": "CSV中找不到日期列"}

    open_col = _find_col(df, ['Open', 'open'])
    high_col = _find_col(df, ['High', 'high'])
    low_col = _find_col(df, ['Low', 'low'])
    close_col = _find_col(df, ['Close', 'close', 'Adj Close', 'adj close'])

    if not all([open_col, high_col, low_col, close_col]):
        return {"available": False, "reason": "CSV中找不到 OHLC 列"}

    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)

    td = pd.Timestamp(trade_date)
    tpd = pd.Timestamp(target_prediction_date)
    # 取 trade_date 之后到 target_date 的数据
    mask = (df[date_col] > td) & (df[date_col] <= tpd)
    period_df = df.loc[mask].copy()

    data_end = df[date_col].max()
    if len(period_df) < 2:
        return {
            "available": False,
            "reason": f"价格数据不足（数据截止: {data_end.strftime('%Y-%m-%d')}，需要 {trade_date} 之后的数据）",
        }

    actual_end = period_df[date_col].max()
    if actual_end < tpd - pd.Timedelta(days=5):
        return {
            "available": False,
            "reason": f"目标日期 {target_prediction_date} 的价格数据尚未达到（数据截止: {actual_end.strftime('%Y-%m-%d')}）",
        }

    return {
        "available": True,
        "start_price": round(float(period_df[close_col].iloc[0]), 2),
        "end_price": round(float(period_df[close_col].iloc[-1]), 2),
        "trading_days": len(period_df),
        "rows": [
            {
                "date": str(row[date_col].strftime('%Y-%m-%d')),
                "open": float(row[open_col]),
                "high": float(row[high_col]),
                "low": float(row[low_col]),
                "close": float(row[close_col]),
            }
            for _, row in period_df.iterrows()
        ],
    }


def _find_col(df: pd.DataFrame, candidates: list) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


# ---------- 交易方案解析 ----------

def _parse_trading_plan(trading_text: str) -> dict:
    """从交易方案文本中提取结构化 JSON"""
    if not trading_text:
        return {}

    # 尝试提取 ```json ... ``` 代码块
    matches = re.findall(r"```json\s*([\s\S]*?)\s*```", trading_text, flags=re.IGNORECASE)
    if not matches:
        # 尝试匹配裸 JSON
        match = re.search(r"\{[^{}]*\"action\"\s*:\s*\"[^\"]+\"[^{}]*\}", trading_text)
        if match:
            matches = [match.group(0)]

    for candidate in reversed(matches):
        try:
            data = json.loads(candidate.strip())
            if data.get("action") or data.get("entry_rule"):
                return data
        except (json.JSONDecodeError, TypeError):
            continue

    return {}


# ---------- 交易模拟 ----------

def _simulate_trade(ohlc_data: dict, plan: dict, signal: str) -> dict:
    """直接模拟交易，支持多轮：止盈/止损后用同比例 TP/SL 重新入场"""
    rows = ohlc_data["rows"]
    if not rows:
        return _no_trade_result("无价格数据")

    action = (plan.get("action") or signal).upper()
    if action not in ("BUY", "SELL"):
        action = "BUY"

    entry_rule = plan.get("entry_rule", {}) or {}
    entry_operator = str(entry_rule.get("operator", "market")).lower()
    entry_price_target = _safe_float(entry_rule.get("price"))
    take_profit = _safe_float(plan.get("take_profit_price"))
    stop_loss = _safe_float(plan.get("stop_loss_price"))
    expiry_date = plan.get("expiry_date") or plan.get("valid_until_date")
    position_pct = int(plan.get("position_pct", 30) or 30)

    if position_pct <= 0 or action == "HOLD":
        return _no_trade_result(f"HOLD / 仓位为0，未交易")

    # 自动修正 TP/SL：LLM 可能写反
    if take_profit and stop_loss:
        if action == "BUY":
            # BUY: TP 应高于入场，SL 应低于入场
            if take_profit < stop_loss:
                take_profit, stop_loss = stop_loss, take_profit
        elif action == "SELL":
            # SELL: TP 应低于入场，SL 应高于入场
            if take_profit > stop_loss:
                take_profit, stop_loss = stop_loss, take_profit

    # 计算 TP/SL 相对入场价的偏移比例（用于后续重新入场）
    tp_offset = None
    sl_offset = None
    if entry_price_target and entry_price_target > 0:
        if take_profit:
            tp_offset = (take_profit - entry_price_target) / entry_price_target
        if stop_loss:
            sl_offset = (stop_loss - entry_price_target) / entry_price_target

    allocated = INITIAL_CASH * position_pct / 100.0
    remaining_cash = INITIAL_CASH - allocated
    entry_cost_rate = COMMISSION_RATE + SLIPPAGE_RATE
    exit_cost_rate = COMMISSION_RATE + SLIPPAGE_RATE + STAMP_TAX_RATE

    trades = []
    cash = allocated  # 这部分资金用于交易
    first_entry_done = False
    position_open = False  # 当前是否持仓

    idx = 0
    while idx < len(rows):
        row = rows[idx]
        d = row["date"]
        o = row["open"]
        h = row["high"]
        l = row["low"]
        c = row["close"]

        # 过期检查
        if expiry_date and d >= expiry_date:
            break

        # --- 入场 ---
        if not first_entry_done:
            # 首次入场：用原始 entry_price_target
            fill = _resolve_entry(entry_operator, entry_price_target, o, h, l)
            if fill is None or fill <= 0:
                idx += 1
                continue
            cur_tp = take_profit
            cur_sl = stop_loss
        else:
            # 重新入场：次日开盘直接入场，用同比例 TP/SL
            fill = o
            if tp_offset is not None:
                cur_tp = round(fill * (1 + tp_offset), 2)
            else:
                cur_tp = take_profit
            if sl_offset is not None:
                cur_sl = round(fill * (1 + sl_offset), 2)
            else:
                cur_sl = stop_loss

        entry_fill = fill
        entry_date = d
        entry_commission = cash * entry_cost_rate
        shares = (cash - entry_commission) / fill
        first_entry_done = True
        position_open = True

        # 入场当天检查出场
        exit_fill, exit_reason = _check_exit(action, cur_tp, cur_sl, o, h, l, c)
        if exit_fill is not None:
            # 当天就出场
            exit_commission = shares * exit_fill * exit_cost_rate
            if action == "BUY":
                net_pnl = shares * (exit_fill - entry_fill) - exit_commission
                cash = shares * exit_fill - exit_commission
            else:
                net_pnl = shares * (entry_fill - exit_fill) - exit_commission
                cash = cash - entry_commission + shares * (entry_fill - exit_fill) - exit_commission
            trades.append(_make_trade(entry_date, entry_fill, shares, d, exit_fill, net_pnl, exit_reason, remaining_cash + cash))
            position_open = False
            idx += 1
            continue

        # 持仓，逐日检查出场
        idx += 1
        while idx < len(rows):
            r2 = rows[idx]
            d2 = r2["date"]
            o2 = r2["open"]
            h2 = r2["high"]
            l2 = r2["low"]
            c2 = r2["close"]

            # 过期平仓
            if expiry_date and d2 >= expiry_date:
                exit_commission = shares * c2 * exit_cost_rate
                if action == "BUY":
                    net_pnl = shares * (c2 - entry_fill) - exit_commission
                    cash = shares * c2 - exit_commission
                else:
                    net_pnl = shares * (entry_fill - c2) - exit_commission
                    cash = cash - entry_commission + shares * (entry_fill - c2) - exit_commission
                trades.append(_make_trade(entry_date, entry_fill, shares, d2, c2, net_pnl, "expired", remaining_cash + cash))
                position_open = False
                return _build_multi_trade_result(trades, remaining_cash, rows, action, position_pct, entry_fill, take_profit, stop_loss, expiry_date)

            exit_fill, exit_reason = _check_exit(action, cur_tp, cur_sl, o2, h2, l2, c2)
            if exit_fill is not None:
                exit_commission = shares * exit_fill * exit_cost_rate
                if action == "BUY":
                    net_pnl = shares * (exit_fill - entry_fill) - exit_commission
                    cash = shares * exit_fill - exit_commission
                else:
                    net_pnl = shares * (entry_fill - exit_fill) - exit_commission
                    cash = cash - entry_commission + shares * (entry_fill - exit_fill) - exit_commission
                trades.append(_make_trade(entry_date, entry_fill, shares, d2, exit_fill, net_pnl, exit_reason, remaining_cash + cash))
                position_open = False
                idx += 1
                break  # 回到外层 while，下一天重新入场
            idx += 1

    # 如果最后还持仓中，按最后一天收盘平仓
    if position_open:
        last = rows[-1]
        exit_commission = shares * last["close"] * exit_cost_rate
        if action == "BUY":
            net_pnl = shares * (last["close"] - entry_fill) - exit_commission
            cash = shares * last["close"] - exit_commission
        else:
            net_pnl = shares * (entry_fill - last["close"]) - exit_commission
            cash = cash - entry_commission + shares * (entry_fill - last["close"]) - exit_commission
        trades.append(_make_trade(entry_date, entry_fill, shares, last["date"], last["close"], net_pnl, "end_of_period", remaining_cash + cash))

    if not trades:
        return _no_trade_result("入场条件未触发")

    return _build_multi_trade_result(trades, remaining_cash, rows, action, position_pct, entry_price_target, take_profit, stop_loss, expiry_date)


def _check_exit(action: str, tp: float | None, sl: float | None, o: float, h: float, l: float, c: float) -> tuple:
    """检查是否触发止盈/止损。BUY: 涨到TP止盈，跌到SL止损。SELL: 跌到TP止盈，涨到SL止损。"""
    if action == "BUY":
        if sl and o <= sl:
            return sl, "stop_loss"
        if tp and o >= tp:
            return tp, "take_profit"
        if sl and l <= sl:
            return sl, "stop_loss"
        if tp and h >= tp:
            return tp, "take_profit"
    else:  # SELL
        if sl and o >= sl:
            return sl, "stop_loss"
        if tp and o <= tp:
            return tp, "take_profit"
        if sl and h >= sl:
            return sl, "stop_loss"
        if tp and l <= tp:
            return tp, "take_profit"
    return None, None


def _make_trade(entry_date, entry_price, shares, exit_date, exit_price, net_pnl, exit_reason, total_assets) -> dict:
    return {
        "entry_date": entry_date,
        "entry_price": round(entry_price, 2),
        "position_size": round(shares, 2),
        "exit_date": exit_date,
        "exit_price": round(exit_price, 2),
        "pnlcomm": round(net_pnl, 2),
        "exit_reason": exit_reason,
        "total_assets": round(total_assets, 2),
    }


def _build_daily_nav(trades: list, remaining_cash: float, rows: list, position_pct: int, action: str) -> list[float]:
    """根据逐日 OHLC 和交易记录，重建每日总净值序列"""
    allocated = INITIAL_CASH * position_pct / 100.0
    nav = []
    shares = 0.0
    entry_fill = 0.0
    entry_commission_paid = 0.0
    trading_cash = allocated
    in_position = False
    trade_idx = 0

    for r in rows:
        d = r["date"]
        c = r["close"]

        # 检查今天是否有入场
        if trade_idx < len(trades) and d == trades[trade_idx]["entry_date"] and not in_position:
            t = trades[trade_idx]
            entry_fill = t["entry_price"]
            cost_rate = COMMISSION_RATE + SLIPPAGE_RATE
            entry_commission_paid = trading_cash * cost_rate
            shares = (trading_cash - entry_commission_paid) / entry_fill
            in_position = True

        # 检查今天是否有出场
        if trade_idx < len(trades) and d == trades[trade_idx]["exit_date"] and in_position:
            t = trades[trade_idx]
            exit_fill = t["exit_price"]
            exit_cost_rate = COMMISSION_RATE + SLIPPAGE_RATE + STAMP_TAX_RATE
            exit_commission = shares * exit_fill * exit_cost_rate
            if action == "BUY":
                trading_cash = shares * exit_fill - exit_commission
            else:
                trading_cash = (trading_cash - entry_commission_paid) + shares * (entry_fill - exit_fill) - exit_commission
            shares = 0.0
            in_position = False
            trade_idx += 1

        # 当日净值
        if in_position:
            if action == "BUY":
                total = remaining_cash + shares * c
            else:
                total = remaining_cash + (trading_cash - entry_commission_paid) + shares * (entry_fill - c)
        else:
            total = remaining_cash + trading_cash
        nav.append(total)

    return nav


def _build_multi_trade_result(trades: list, remaining_cash: float, rows: list, action: str, position_pct: int, entry_price_target: float | None, take_profit: float | None, stop_loss: float | None, expiry_date: str | None) -> dict:
    """从多笔交易汇总 metrics"""
    final_assets = trades[-1]["total_assets"]
    total_return_pct = (final_assets - INITIAL_CASH) / INITIAL_CASH * 100

    total_days = _count_days(rows, rows[0]["date"], rows[-1]["date"])
    annualized = _annualize(total_return_pct / 100, total_days)

    winning = [t for t in trades if t["pnlcomm"] > 0]
    losing = [t for t in trades if t["pnlcomm"] < 0]
    gross_win = sum(t["pnlcomm"] for t in winning)
    gross_loss = abs(sum(t["pnlcomm"] for t in losing))

    # 逐日净值计算最大回撤、Sharpe、Sortino
    daily_nav = _build_daily_nav(trades, remaining_cash, rows, position_pct, action)

    max_dd = 0.0
    sharpe = 0.0
    sortino = 0.0

    if len(daily_nav) > 1:
        # 最大回撤（基于逐日净值）
        peak = daily_nav[0]
        for v in daily_nav:
            if v > peak:
                peak = v
            dd = (peak - v) / peak * 100 if peak > 0 else 0
            if dd > max_dd:
                max_dd = dd

        # 日收益率序列
        daily_returns = []
        for i in range(1, len(daily_nav)):
            if daily_nav[i - 1] > 0:
                daily_returns.append((daily_nav[i] - daily_nav[i - 1]) / daily_nav[i - 1])

        if len(daily_returns) > 1:
            import statistics as _st
            avg_ret = _st.mean(daily_returns)
            std_ret = _st.stdev(daily_returns)
            # Sharpe: (年化超额收益) / (年化波动率)
            rf_annual = 0.02  # 无风险利率 2%
            sharpe = (avg_ret * 252 - rf_annual) / (std_ret * (252 ** 0.5)) if std_ret > 0 else 0

            # Sortino: 只用下行波动率
            neg_returns = [r for r in daily_returns if r < 0]
            downside_std = _st.stdev(neg_returns) if len(neg_returns) > 1 else (neg_returns[0] if neg_returns else std_ret)
            sortino = (avg_ret * 252 - rf_annual) / (downside_std * (252 ** 0.5)) if downside_std > 0 else 0

    # 连胜连负
    max_consec_wins = 0
    max_consec_losses = 0
    cw = cl = 0
    for t in trades:
        if t["pnlcomm"] > 0:
            cw += 1; cl = 0
            max_consec_wins = max(max_consec_wins, cw)
        elif t["pnlcomm"] < 0:
            cl += 1; cw = 0
            max_consec_losses = max(max_consec_losses, cl)
        else:
            cw = cl = 0

    metrics = {
        "total_return": round(total_return_pct, 2),
        "annualized_return": round(annualized * 100, 2),
        "max_drawdown": round(max_dd, 2),
        "sharpe_ratio": round(sharpe, 2),
        "win_rate": round(len(winning) / len(trades) * 100, 1) if trades else 0.0,
        "profit_factor": round(gross_win / gross_loss, 2) if gross_loss > 0 else (float('inf') if gross_win > 0 else 0.0),
        "total_trades": len(trades),
        "avg_trade_pnl": round(sum(t["pnlcomm"] for t in trades) / len(trades), 2) if trades else 0.0,
        "avg_winning_trade": round(gross_win / len(winning), 2) if winning else 0.0,
        "avg_losing_trade": round(-gross_loss / len(losing), 2) if losing else 0.0,
        "max_consecutive_wins": max_consec_wins,
        "max_consecutive_losses": max_consec_losses,
        "calmar_ratio": round(annualized / max(max_dd / 100, 0.001), 2),
        "sortino_ratio": round(sortino, 2),
        "final_assets": round(final_assets, 2),
    }

    return {
        "success": True,
        "metrics": metrics,
        "trades": trades,
        "params": {
            "direction": action,
            "entry_price": round(entry_price_target, 2) if entry_price_target else None,
            "take_profit_price": take_profit,
            "stop_loss_price": stop_loss,
            "position_pct": position_pct,
            "valid_until_date": expiry_date,
        },
    }


def _no_trade_result(reason: str) -> dict:
    return {
        "success": True,
        "metrics": {
            "total_return": 0.0,
            "annualized_return": 0.0,
            "max_drawdown": 0.0,
            "sharpe_ratio": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "total_trades": 0,
            "avg_trade_pnl": 0.0,
            "avg_winning_trade": 0.0,
            "avg_losing_trade": 0.0,
            "max_consecutive_wins": 0,
            "max_consecutive_losses": 0,
            "calmar_ratio": 0.0,
            "sortino_ratio": 0.0,
            "final_assets": INITIAL_CASH,
        },
        "trades": [],
        "params": {},
        "no_trade_reason": reason,
    }


def _resolve_entry(operator: str, target_price: float | None, open_p: float, high_p: float, low_p: float) -> float | None:
    """判断入场条件是否触发，返回成交价或 None"""
    if target_price is None or operator == "market":
        return open_p
    if operator == "breakout":
        if open_p >= target_price:
            return open_p
        if high_p >= target_price:
            return target_price
        return None
    if operator == "breakdown":
        if open_p <= target_price:
            return open_p
        if low_p <= target_price:
            return target_price
        return None
    return open_p


def _safe_float(val) -> float | None:
    try:
        v = float(val)
        return v if not math.isnan(v) else None
    except (TypeError, ValueError):
        return None


def _count_days(rows: list, start_date: str, end_date: str) -> int:
    count = 0
    counting = False
    for r in rows:
        if r["date"] == start_date:
            counting = True
        if counting:
            count += 1
        if r["date"] == end_date:
            break
    return max(count, 1)


def _annualize(ret: float, days: int) -> float:
    if days <= 0:
        return 0.0
    return (1 + ret) ** (252 / days) - 1


# ---------- 报告格式化 ----------

def _format_backtest_report(
    ticker: str,
    trade_date: str,
    target_date: str,
    signal: str,
    trading_report: str,
    metrics: dict,
    trades: list,
    price_info: dict,
    bt_params: dict = None,
    model_name: str | None = None,
) -> str:
    m = metrics
    total_return = m.get('total_return', 0) or 0
    final_assets = m.get('final_assets', INITIAL_CASH * (1 + total_return / 100))
    pnl_amount = final_assets - INITIAL_CASH
    p = bt_params or {}

    signal_display = _signal_display(signal)

    _reason_map = {'take_profit': '止盈', 'stop_loss': '止损', 'expired': '到期平仓', 'end_of_period': '到期平仓'}
    exit_info = "未交易"
    if trades:
        last = trades[-1]
        reason_raw = last.get('exit_reason', '')
        reason = _reason_map.get(reason_raw, reason_raw)
        exit_date = last.get('exit_date', '')
        if reason:
            exit_info = f"{reason}（{exit_date}）"
        elif exit_date:
            exit_info = f"平仓（{exit_date}）"

    report = f"""
## 回测分析报告

### 基本信息

| 项目 | 详情 |
|------|------|
| 标的 | **{ticker}** |
| 方向/信号 | **{signal_display}** |
| 回测区间 | {trade_date} -> {target_date} |
| 交易天数 | {price_info.get('trading_days', 'N/A')} 天 |
| 起始价 | {price_info.get('start_price', 'N/A')} |
| 结束价 | {price_info.get('end_price', 'N/A')} |
| 操作方向 | {p.get('direction', signal)} |
| 入场触发价 | {_fmt_float(p.get('entry_price'))} |
| 止盈目标价 | {_fmt_float(p.get('take_profit_price'))} |
| 止损价 | {_fmt_float(p.get('stop_loss_price'))} |
| 仓位比例 | {p.get('position_pct', 'N/A')}% |
| 有效期至 | {p.get('valid_until_date', 'N/A')} |
| 出场方式 | {exit_info} |

### 资金概况

| 项目 | 金额 |
|------|------|
| 初始资金 | ¥{INITIAL_CASH:,.2f} |
| 最终总资产 | ¥{final_assets:,.2f} |
| 总盈亏金额 | ¥{'+' if pnl_amount >= 0 else ''}{pnl_amount:,.2f} |

### 回测指标

| 指标 | 数值 |
|------|------|
| 总收益率 | {_fmt_pct(m.get('total_return'))} |
| 年化收益率 | {_fmt_pct(m.get('annualized_return'))} |
| 最大回撤 | {_fmt_pct(m.get('max_drawdown'))} |
| 夏普比率 | {_fmt_float(m.get('sharpe_ratio'))} |
| 胜率 | {_fmt_pct(m.get('win_rate'))} |
| 盈亏比 | {_fmt_float(m.get('profit_factor'))} |
| 总交易次数 | {m.get('total_trades', 'N/A')} |
| 平均交易盈亏 | ¥{_fmt_float(m.get('avg_trade_pnl'))} |
| 卡尔玛比率 | {_fmt_float(m.get('calmar_ratio'))} |
| 索提诺比率 | {_fmt_float(m.get('sortino_ratio'))} |
"""

    if trades:
        report += """
### 交易明细

| 入场日期 | 入场价格 | 仓位(股) | 出场日期 | 出场价格 | 盈亏(含手续费) | 出场原因 | 剩余总资产 |
|----------|----------|----------|----------|----------|----------------|----------|------------|
"""
        for t in trades:
            pnlcomm = t.get('pnlcomm', 0) or 0
            pnlcomm_sign = '+' if pnlcomm >= 0 else ''
            total_assets = t.get('total_assets', 0) or 0
            reason_display = _reason_map.get(t.get('exit_reason', ''), t.get('exit_reason', ''))
            report += (
                f"| {t.get('entry_date', '')} | ¥{_fmt_float(t.get('entry_price'))} | "
                f"{t.get('position_size', '')} | {t.get('exit_date', '')} | "
                f"¥{_fmt_float(t.get('exit_price'))} | {pnlcomm_sign}¥{_fmt_float(t.get('pnlcomm'))} | "
                f"{reason_display} | ¥{total_assets:,.2f} |\n"
            )

    return prepend_model_header(report, model_name)


def _fmt_pct(val) -> str:
    if val is None or val == 'N/A':
        return 'N/A'
    try:
        return f"{float(val):.2f}%"
    except (ValueError, TypeError):
        return str(val)


def _fmt_float(val) -> str:
    if val is None or val == 'N/A':
        return 'N/A'
    try:
        return f"{float(val):.2f}"
    except (ValueError, TypeError):
        return str(val)


def _signal_display(signal: str) -> str:
    s = str(signal).upper().strip()
    display_map = {
        "BUY": "买入做多 (BUY)",
        "SELL": "卖出做空 (SELL)",
        "HOLD": "持有观望 (HOLD)",
    }
    return display_map.get(s, signal)


# ---------- 主函数 ----------

def run_backtest_agent(
    ticker: str,
    signal: str,
    trade_date: str,
    target_prediction_date: str,
    analysis_data: dict,
    **kwargs,
) -> dict:
    """解析结构化交易方案，直接模拟回测（无需 LLM）"""

    # 1. 加载 OHLC 价格数据
    price_info = _load_ohlc_data(ticker, trade_date, target_prediction_date)
    if not price_info.get("available"):
        return {
            "can_backtest": False,
            "ticker": ticker,
            "trade_date": trade_date,
            "target_prediction_date": target_prediction_date,
            "message": "还无法进行回测分析",
            "reason": price_info.get("reason", "价格数据不足"),
        }

    # 2. 提取结构化交易方案
    final_state = analysis_data.get("final_state", {})
    trading_report = final_state.get("final_trade_decision", "")
    if not trading_report:
        trading_report = final_state.get("trader_investment_plan", "")

    model_name = final_state.get("model_name") or analysis_data.get("model") or analysis_data.get("model_name") or kwargs.get("model", "")

    plan = _parse_trading_plan(trading_report)
    if not plan:
        return {
            "can_backtest": False,
            "ticker": ticker,
            "message": "无法从交易方案中提取结构化参数",
        }

    # 3. 直接模拟交易
    sim_result = _simulate_trade(price_info, plan, signal)

    if not sim_result.get("success"):
        return {
            "can_backtest": False,
            "ticker": ticker,
            "message": f"回测模拟失败: {sim_result.get('error', '未知错误')}",
        }

    # 4. 格式化报告
    report = _format_backtest_report(
        ticker=ticker,
        trade_date=trade_date,
        target_date=target_prediction_date,
        signal=signal,
        trading_report=trading_report,
        metrics=sim_result.get("metrics", {}),
        trades=sim_result.get("trades", []),
        price_info={"start_price": price_info["start_price"], "end_price": price_info["end_price"], "trading_days": price_info["trading_days"]},
        bt_params=sim_result.get("params", {}),
        model_name=model_name,
    )

    # 5. 返回结果
    return {
        "can_backtest": True,
        "ticker": ticker,
        "model_name": model_name,
        "signal": signal,
        "trade_date": trade_date,
        "target_prediction_date": target_prediction_date,
        "start_price": price_info["start_price"],
        "end_price": price_info["end_price"],
        "trading_days": price_info["trading_days"],
        "metrics": sim_result.get("metrics", {}),
        "trades": sim_result.get("trades", []),
        "report": report,
    }
