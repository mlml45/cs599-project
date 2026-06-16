"""Portfolio weight backtest service.

This module backtests portfolio weights directly from price series so
analyst-score portfolios and GAT portfolios can be evaluated fairly
under the same execution and cost assumptions.
"""

import base64
import io
import json
import logging
import math
import re
from dataclasses import dataclass
from typing import Optional
from dateutil.relativedelta import relativedelta

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from web.multi_stock.portfolio_trader import _build_weight_levels
from web.services.analysis_service import AnalysisService

matplotlib.use("Agg")

logger = logging.getLogger(__name__)

RISK_FREE_RATE = 0.045
TRADING_DAYS_PER_YEAR = 252


@dataclass
class BacktestConfig:
    initial_capital: float = 10_000_000
    commission_rate: float = 0.0003
    slippage_rate: float = 0.0005
    stamp_tax_rate: float = 0.001


@dataclass
class TradeRule:
    direction: str = "中权重"
    entry_mode: str = "open"
    entry_operator: str = "market"
    entry_price: Optional[float] = None
    take_profit_price: Optional[float] = None
    stop_loss_price: Optional[float] = None
    expiry_date: Optional[str] = None


def _depth_to_horizon_months(depth: int) -> int:
    if depth >= 5:
        return 6
    if depth >= 3:
        return 3
    return 1


def _horizon_label(months: int) -> str:
    return f"{months}个月"


def _compute_target_date_from_depth(trade_date: str, depth: int) -> str:
    months = _depth_to_horizon_months(depth)
    return (pd.Timestamp(trade_date) + relativedelta(months=months)).strftime("%Y-%m-%d")


def _default_method_info(task_type: str) -> tuple[str, str]:
    if task_type == "gat_portfolio":
        return "GAT_pretrained", "GAT预训练权重 + LLM辩论 + 风控调整"
    if task_type == "deeparies_portfolio":
        return "deeparies", "DeepAries RL dynamic rebalancing"
    return "analyst_temperature_scan", "四类分析师评分 + 三档Temperature扫描 + LLM辩论 + 风控调整"


def compare_weight_strategies(
    tickers: list[str],
    strategies: dict[str, dict[str, float]],
    trade_date: str,
    target_date: str,
    config: Optional[BacktestConfig] = None,
    benchmark_name: str = "equal_weight",
    strategy_rules: Optional[dict[str, dict[str, TradeRule]]] = None,
) -> dict:
    config = config or BacktestConfig()
    price_panel = load_common_price_panel(tickers, trade_date, target_date)

    strategy_results = {}
    for name, weights in strategies.items():
        rules = (strategy_rules or {}).get(name, {})
        strategy_results[name] = run_single_strategy_backtest(price_panel, tickers, weights, config, rules)

    if benchmark_name not in strategy_results:
        benchmark_name = next(iter(strategy_results.keys()))

    benchmark_daily = np.array(strategy_results[benchmark_name]["daily_returns"], dtype=np.float64)
    benchmark_total = strategy_results[benchmark_name]["metrics"]["total_return"]
    for name, result in strategy_results.items():
        metrics = result["metrics"]
        if name == benchmark_name:
            metrics["excess_total_return_vs_benchmark"] = 0.0
            metrics["information_ratio_vs_benchmark"] = 0.0
            continue

        daily = np.array(result["daily_returns"], dtype=np.float64)
        common = min(len(daily), len(benchmark_daily))
        if common <= 1:
            ir = 0.0
        else:
            active = daily[:common] - benchmark_daily[:common]
            te = np.std(active, ddof=1)
            ir = float((np.mean(active) * TRADING_DAYS_PER_YEAR) / (te * np.sqrt(TRADING_DAYS_PER_YEAR))) if te > 1e-12 else 0.0
        metrics["excess_total_return_vs_benchmark"] = float(metrics["total_return"] - benchmark_total)
        metrics["information_ratio_vs_benchmark"] = ir

    ranking = sorted(
        (
            {
                "strategy": name,
                "total_return": result["metrics"]["total_return"],
                "sharpe_ratio": result["metrics"]["sharpe_ratio"],
                "max_drawdown": result["metrics"]["max_drawdown"],
            }
            for name, result in strategy_results.items()
        ),
        key=lambda item: (item["total_return"], item["sharpe_ratio"]),
        reverse=True,
    )

    return {
        "can_backtest": True,
        "evaluation_type": "event_driven_ohlc_backtest",
        "trade_date": trade_date,
        "analysis_date": trade_date,
        "target_date": target_date,
        "entry_date": price_panel["Date"].iloc[0].strftime("%Y-%m-%d"),
        "holding_start_date": price_panel["Date"].iloc[0].strftime("%Y-%m-%d"),
        "exit_date": price_panel["Date"].iloc[-1].strftime("%Y-%m-%d"),
        "holding_end_date": price_panel["Date"].iloc[-1].strftime("%Y-%m-%d"),
        "trading_days": int(len(price_panel)),
        "benchmark_name": benchmark_name,
        "strategies": strategy_results,
        "ranking": ranking,
        "nav_chart": generate_nav_compare_chart(price_panel["Date"], strategy_results, benchmark_name),
        "drawdown_chart": generate_drawdown_compare_chart(price_panel["Date"], strategy_results),
        "excess_nav_chart": generate_excess_nav_chart(price_panel["Date"], strategy_results, benchmark_name),
    }


def load_common_price_panel(tickers: list[str], trade_date: str, target_date: str) -> pd.DataFrame:
    panel = None
    td = pd.Timestamp(trade_date)
    tpd = pd.Timestamp(target_date)

    for ticker in tickers:
        df = _load_single_ticker_prices(ticker)
        filtered = df[(df["Date"] > td) & (df["Date"] <= tpd)].copy()
        if filtered.empty:
            latest = df["Date"].max().strftime("%Y-%m-%d")
            earliest_after = df.loc[df["Date"] > td, "Date"]
            if earliest_after.empty:
                raise ValueError(
                    f"{ticker} price data ends at {latest} and does not cover dates after {trade_date}"
                )
            raise ValueError(
                f"{ticker} does not have enough price data in the target interval; latest available date: {latest}"
            )
        filtered = filtered[["Date", "Open", "High", "Low", "Close"]].rename(
            columns={
                "Open": f"{ticker}_Open",
                "High": f"{ticker}_High",
                "Low": f"{ticker}_Low",
                "Close": f"{ticker}_Close",
            }
        )
        panel = filtered if panel is None else panel.merge(filtered, on="Date", how="inner")

    if panel is None or len(panel) < 2:
        raise ValueError("Common backtest window has fewer than 2 trading days; check the CSV data and target dates")

    panel = panel.sort_values("Date").reset_index(drop=True)
    return panel


def run_single_strategy_backtest(
    price_panel: pd.DataFrame,
    tickers: list[str],
    weights: dict[str, float],
    config: BacktestConfig,
    trade_rules: Optional[dict[str, TradeRule]] = None,
) -> dict:
    normalized = normalize_weights(tickers, weights)
    trade_rules = trade_rules or {}
    dates = price_panel["Date"].tolist()
    trade_states = []
    entry_buy_rate = config.commission_rate + config.slippage_rate
    exit_sell_rate = config.commission_rate + config.slippage_rate + config.stamp_tax_rate

    for ticker in tickers:
        rule = trade_rules.get(ticker) or TradeRule()
        trade_states.append(
            initialize_trade_state(
                price_panel,
                ticker,
                normalized.get(ticker, 0.0),
                rule,
                config.initial_capital,
                entry_buy_rate,
            )
        )

    daily_nav = []
    for idx, _ in enumerate(dates):
        day_nav = 0.0
        for state in trade_states:
            process_trade_day(price_panel, idx, state, entry_buy_rate, exit_sell_rate)
            day_nav += mark_to_market(price_panel, idx, state)
        daily_nav.append(day_nav)

    if dates:
        final_idx = len(dates) - 1
        final_date = price_panel.iloc[final_idx]["Date"].strftime("%Y-%m-%d")
        for state in trade_states:
            if state["active"]:
                final_close = float(price_panel.iloc[final_idx][f"{state['ticker']}_Close"])
                close_trade(state, final_date, final_close, "end_of_test", exit_sell_rate)
        daily_nav[-1] = sum(mark_to_market(price_panel, final_idx, state) for state in trade_states)

    nav = np.array(daily_nav, dtype=np.float64)
    nav_with_initial = np.concatenate([[config.initial_capital], nav])
    daily_returns = np.diff(nav_with_initial) / np.where(nav_with_initial[:-1] == 0, 1, nav_with_initial[:-1])
    metrics = compute_nav_metrics(nav, daily_returns, config.initial_capital)

    entry_cost_total = float(sum(state.get("cum_entry_cost", state["entry_cost"]) for state in trade_states))
    exit_cost_total = float(sum(state.get("cum_exit_cost", state["exit_cost"]) for state in trade_states))
    turnover_notional = float(sum(state["initial_notional"] for state in trade_states if state["entered"]))
    metrics.update({
        "entry_cost": entry_cost_total,
        "exit_cost": exit_cost_total,
        "total_cost": float(entry_cost_total + exit_cost_total),
        "cost_drag": float((entry_cost_total + exit_cost_total) / config.initial_capital),
        "gross_notional_turnover": float(2.0 * turnover_notional / config.initial_capital) if config.initial_capital > 0 else 0.0,
        "portfolio_turnover": float(turnover_notional / config.initial_capital) if config.initial_capital > 0 else 0.0,
    })

    contributions = {}
    for state in trade_states:
        ticker = state["ticker"]
        original_alloc = state.get("original_allocated_capital", state["allocated_capital"])
        final_value = final_position_value(price_panel, state)
        pnl = final_value - original_alloc
        contributions[ticker] = {
            "weight": float(normalized.get(ticker, 0.0)),
            "total_return": float(pnl / max(original_alloc, 1e-12)) if original_alloc > 0 else 0.0,
            "pnl": float(pnl),
            "contribution_to_capital": float(pnl / config.initial_capital) if config.initial_capital > 0 else 0.0,
            "entered": bool(state["trades"]) or state["entered"],
            "exit_reason": state["exit_reason"],
            "entry_date": state["entry_date"],
            "exit_date": state["exit_date"],
            "trades": state["trades"],
            "total_trades": len(state["trades"]),
        }

    return {
        "weights": normalized,
        "daily_nav": [float(x) for x in nav.tolist()],
        "daily_returns": [float(x) for x in daily_returns.tolist()],
        "metrics": metrics,
        "contributions": contributions,
    }


def initialize_trade_state(
    price_panel: pd.DataFrame,
    ticker: str,
    weight: float,
    rule: TradeRule,
    initial_capital: float,
    entry_buy_rate: float,
) -> dict:
    open_col = f"{ticker}_Open"
    first_open = float(price_panel.iloc[0][open_col])
    allocated_capital = initial_capital * max(weight, 0.0)
    direction = (rule.direction or "中权重").upper()
    entry_mode = (rule.entry_mode or "market_open").lower()
    entry_operator = (rule.entry_operator or "market").lower()
    enters_on_open = entry_mode in {"open", "market_open"} or entry_operator == "market" or rule.entry_price is None

    should_trade = allocated_capital > 0
    should_enter_now = should_trade and enters_on_open
    shares = 0.0
    entry_cost = 0.0
    initial_notional = allocated_capital if allocated_capital > 0 else 0.0
    cash = allocated_capital if allocated_capital > 0 and not should_enter_now else 0.0
    if should_enter_now and first_open > 0:
        shares = allocated_capital / (first_open * (1.0 + entry_buy_rate))
        initial_notional = shares * first_open
        entry_cost = initial_notional * entry_buy_rate
        cash = 0.0

    # Auto-correct TP/SL: BUY direction, TP should be above SL
    tp = rule.take_profit_price
    sl = rule.stop_loss_price
    if tp and sl and tp < sl:
        tp, sl = sl, tp

    # Compute TP/SL offset ratios for re-entry
    tp_offset = None
    sl_offset = None
    entry_ref = rule.entry_price
    if entry_ref and entry_ref > 0:
        if tp:
            tp_offset = (tp - entry_ref) / entry_ref
        if sl:
            sl_offset = (sl - entry_ref) / entry_ref

    return {
        "ticker": ticker,
        "weight": weight,
        "allocated_capital": allocated_capital,
        "original_allocated_capital": allocated_capital,
        "direction": direction,
        "entered": should_enter_now,
        "active": should_enter_now,
        "pending_entry": bool(should_trade and not should_enter_now),
        "entry_date": price_panel.iloc[0]["Date"].strftime("%Y-%m-%d") if should_enter_now else None,
        "exit_date": None,
        "entry_price": first_open if should_enter_now else None,
        "exit_price": None,
        "shares": shares,
        "cash": cash,
        "initial_notional": initial_notional,
        "entry_cost": entry_cost,
        "exit_cost": 0.0,
        "cum_entry_cost": entry_cost,
        "cum_exit_cost": 0.0,
        "entry_mode": entry_mode,
        "entry_operator": entry_operator,
        "target_entry_price": rule.entry_price,
        "take_profit_price": tp,
        "stop_loss_price": sl,
        "expiry_date": pd.Timestamp(rule.expiry_date).strftime("%Y-%m-%d") if rule.expiry_date else None,
        "exit_reason": "no_trade" if not should_trade else None,
        "tp_offset": tp_offset,
        "sl_offset": sl_offset,
        "trades": [],
        "need_recalc_tp_sl": False,
    }


def process_trade_day(
    price_panel: pd.DataFrame,
    idx: int,
    state: dict,
    entry_buy_rate: float,
    exit_sell_rate: float,
) -> None:
    if state.get("pending_entry"):
        process_trade_entry(price_panel, idx, state, entry_buy_rate)
        if state.get("pending_entry"):
            expiry_date = state["expiry_date"]
            current_date = price_panel.iloc[idx]["Date"].strftime("%Y-%m-%d")
            if expiry_date is not None and current_date >= expiry_date:
                state["pending_entry"] = False
                state["exit_reason"] = "entry_expired"
            return

    if not state["active"]:
        return

    ticker = state["ticker"]
    row = price_panel.iloc[idx]
    current_date = row["Date"].strftime("%Y-%m-%d")
    open_price = float(row[f"{ticker}_Open"])
    high_price = float(row[f"{ticker}_High"])
    low_price = float(row[f"{ticker}_Low"])
    close_price = float(row[f"{ticker}_Close"])

    stop_price = state["stop_loss_price"]
    take_price = state["take_profit_price"]
    expiry_date = state["expiry_date"]

    # BUY/long exit checks: SL when price drops, TP when price rises
    if stop_price is not None:
        if open_price <= stop_price:
            close_trade(state, current_date, open_price, "stop_loss", exit_sell_rate)
            _setup_reentry(state)
            return
    if take_price is not None:
        if open_price >= take_price:
            close_trade(state, current_date, open_price, "take_profit", exit_sell_rate)
            _setup_reentry(state)
            return

    if stop_price is not None and take_price is not None and low_price <= stop_price and high_price >= take_price:
        close_trade(state, current_date, stop_price, "stop_loss", exit_sell_rate)
        _setup_reentry(state)
        return
    if stop_price is not None and low_price <= stop_price:
        close_trade(state, current_date, stop_price, "stop_loss", exit_sell_rate)
        _setup_reentry(state)
        return
    if take_price is not None and high_price >= take_price:
        close_trade(state, current_date, take_price, "take_profit", exit_sell_rate)
        _setup_reentry(state)
        return

    if expiry_date is not None and current_date >= expiry_date:
        close_trade(state, current_date, close_price, "expired", exit_sell_rate)
        # No re-entry after expiry


def process_trade_entry(
    price_panel: pd.DataFrame,
    idx: int,
    state: dict,
    entry_buy_rate: float,
) -> None:
    ticker = state["ticker"]
    row = price_panel.iloc[idx]
    current_date = row["Date"].strftime("%Y-%m-%d")
    open_price = float(row[f"{ticker}_Open"])
    high_price = float(row[f"{ticker}_High"])
    low_price = float(row[f"{ticker}_Low"])
    entry_price = state.get("target_entry_price")
    operator = (state.get("entry_operator") or "market").lower()

    fill_price = _resolve_entry_fill_price(operator, entry_price, open_price, high_price, low_price)
    if fill_price is None or fill_price <= 0:
        return

    allocated_capital = float(state["allocated_capital"])
    shares = allocated_capital / (fill_price * (1.0 + entry_buy_rate))
    initial_notional = shares * fill_price
    entry_cost = initial_notional * entry_buy_rate

    state["shares"] = shares
    state["cash"] = 0.0
    state["initial_notional"] = initial_notional
    state["entry_cost"] = entry_cost
    state["cum_entry_cost"] = state.get("cum_entry_cost", 0.0) + entry_cost
    state["entered"] = True
    state["active"] = True
    state["pending_entry"] = False
    state["entry_date"] = current_date
    state["entry_price"] = fill_price
    state["exit_date"] = None
    state["exit_price"] = None
    state["exit_reason"] = None

    if state.get("need_recalc_tp_sl"):
        # Re-entry: recalculate TP/SL from offset ratios
        tp_offset = state.get("tp_offset")
        sl_offset = state.get("sl_offset")
        if tp_offset is not None:
            state["take_profit_price"] = round(fill_price * (1 + tp_offset), 2)
        if sl_offset is not None:
            state["stop_loss_price"] = round(fill_price * (1 + sl_offset), 2)
        state["need_recalc_tp_sl"] = False
    else:
        # First entry: compute offsets from fill price if not already done
        if state.get("tp_offset") is None and state.get("take_profit_price") is not None:
            state["tp_offset"] = (state["take_profit_price"] - fill_price) / fill_price
        if state.get("sl_offset") is None and state.get("stop_loss_price") is not None:
            state["sl_offset"] = (state["stop_loss_price"] - fill_price) / fill_price


def _resolve_entry_fill_price(
    operator: str,
    entry_price: Optional[float],
    open_price: float,
    high_price: float,
    low_price: float,
) -> Optional[float]:
    if entry_price is None:
        return open_price

    operator = (operator or "market").lower()
    if operator == "market":
        return open_price
    if operator == "breakout":
        if open_price >= entry_price:
            return open_price
        if high_price >= entry_price:
            return entry_price
        return None
    if operator == "breakdown":
        if open_price <= entry_price:
            return open_price
        if low_price <= entry_price:
            return entry_price
        return None
    return open_price


def _setup_reentry(state: dict) -> None:
    """After TP/SL exit, prepare state for re-entry on next trading day."""
    if state["cash"] <= 0:
        return
    state["pending_entry"] = True
    state["active"] = False
    state["entered"] = False
    state["allocated_capital"] = state["cash"]
    state["entry_operator"] = "market"
    state["target_entry_price"] = None
    state["need_recalc_tp_sl"] = True


def close_trade(
    state: dict,
    exit_date: str,
    exit_price: float,
    exit_reason: str,
    exit_sell_rate: float,
) -> None:
    if not state["active"]:
        return
    gross_proceeds = state["shares"] * exit_price
    exit_cost = gross_proceeds * exit_sell_rate
    state["exit_cost"] = exit_cost
    state["cum_exit_cost"] = state.get("cum_exit_cost", 0.0) + exit_cost
    state["cash"] = gross_proceeds - exit_cost
    state["active"] = False
    state["exit_date"] = exit_date
    state["exit_price"] = exit_price
    state["exit_reason"] = exit_reason

    # Record trade for multi-round tracking
    entry_price = state["entry_price"]
    shares = state["shares"]
    pnl = shares * (exit_price - entry_price) - state["entry_cost"] - exit_cost
    state["trades"].append({
        "entry_date": state["entry_date"],
        "entry_price": round(entry_price, 2),
        "shares": round(shares, 2),
        "exit_date": exit_date,
        "exit_price": round(exit_price, 2),
        "exit_reason": exit_reason,
        "pnl": round(pnl, 2),
    })


def mark_to_market(price_panel: pd.DataFrame, idx: int, state: dict) -> float:
    if not state["entered"]:
        return state["cash"]
    if not state["active"]:
        return state["cash"]
    close_price = float(price_panel.iloc[idx][f"{state['ticker']}_Close"])
    return state["cash"] + state["shares"] * close_price


def final_position_value(price_panel: pd.DataFrame, state: dict) -> float:
    if not state["entered"]:
        return state["cash"]
    if not state["active"]:
        return state["cash"] + state["exit_cost"]
    close_price = float(price_panel.iloc[-1][f"{state['ticker']}_Close"])
    return state["shares"] * close_price


def compute_nav_metrics(nav: np.ndarray, daily_returns: np.ndarray, initial_capital: float) -> dict:
    final_value = float(nav[-1])
    total_return = final_value / initial_capital - 1 if initial_capital > 0 else 0.0

    periods = len(daily_returns)
    if periods > 0 and initial_capital > 0 and final_value > 0:
        annual_return = float((final_value / initial_capital) ** (TRADING_DAYS_PER_YEAR / periods) - 1)
    else:
        annual_return = float(total_return)

    volatility = float(np.std(daily_returns, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(daily_returns) > 1 else 0.0
    if len(daily_returns) > 1:
        avg_ret = float(np.mean(daily_returns))
        std_ret = float(np.std(daily_returns, ddof=1))
        risk_free_daily = float((1.0 + RISK_FREE_RATE) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0)
        excess = daily_returns - risk_free_daily
        excess_mean = float(np.mean(excess))
        sharpe = float((excess_mean * TRADING_DAYS_PER_YEAR) / (std_ret * np.sqrt(TRADING_DAYS_PER_YEAR))) if std_ret > 1e-12 else 0.0
        downside = daily_returns[daily_returns < 0]
        downside_std = float(np.std(downside, ddof=1)) if len(downside) > 1 else 0.0
        sortino = float((excess_mean * TRADING_DAYS_PER_YEAR) / (downside_std * np.sqrt(TRADING_DAYS_PER_YEAR))) if downside_std > 1e-12 else 0.0
    else:
        sharpe = 0.0
        sortino = 0.0

    nav_with_initial = np.concatenate([[initial_capital], nav]) if len(nav) else np.array([initial_capital], dtype=np.float64)
    peaks = np.maximum.accumulate(nav_with_initial)
    drawdowns = (nav_with_initial - peaks) / np.where(peaks == 0, 1, peaks)
    max_drawdown = float(drawdowns.min()) if len(drawdowns) else 0.0
    calmar = float(annual_return / abs(max_drawdown)) if abs(max_drawdown) > 1e-12 else 0.0

    return {
        "initial_capital": float(initial_capital),
        "final_value": final_value,
        "total_return": float(total_return),
        "annual_return": annual_return,
        "volatility": volatility,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_drawdown,
        "calmar_ratio": calmar,
    }


def normalize_weights(tickers: list[str], weights: dict[str, float]) -> dict[str, float]:
    arr = np.array([max(float(weights.get(ticker, 0.0)), 0.0) for ticker in tickers], dtype=np.float64)
    if arr.sum() <= 0:
        arr = np.ones(len(tickers), dtype=np.float64) / max(len(tickers), 1)
    else:
        arr = arr / arr.sum()
    return {ticker: float(arr[idx]) for idx, ticker in enumerate(tickers)}


def build_compare_payload(task_payloads: list[dict]) -> dict:
    if not task_payloads:
        raise ValueError("At least one task result is required")

    base = task_payloads[0]
    tickers = sorted(base["tickers"])
    trade_date = base["trade_date"]
    target_date = base["target_prediction_date"]
    analysis_depth = int(base.get("analysis_depth", 1))
    horizon_months = int(base.get("horizon_months", _depth_to_horizon_months(analysis_depth)))

    for payload in task_payloads[1:]:
        if sorted(payload["tickers"]) != tickers:
            raise ValueError("任务的股票池不一致，无法公平比较")
        if payload["trade_date"] != trade_date or payload["target_prediction_date"] != target_date:
            raise ValueError("任务的分析日期或预测目标日期不一致，无法公平比较")
        payload_months = int(payload.get("horizon_months", _depth_to_horizon_months(int(payload.get("analysis_depth", 1)))))
        if payload_months != horizon_months:
            raise ValueError("任务的分析深度或持有周期不一致，无法公平比较")

    strategies = {"equal_weight": {ticker: 1.0 / len(tickers) for ticker in tickers}}
    strategy_rules = {"equal_weight": {}}
    strategy_sources = {
        "equal_weight": {
            "task_id": None,
            "task_type": "baseline",
            "method": "equal_weight",
            "method_label": "等权基线",
            "analysis_start_date": None,
            "analysis_end_date": None,
        }
    }

    for payload in task_payloads:
        prefix = payload["prefix"]
        task_id = payload["task_id"]
        task_type = payload["task_type"]
        if payload.get("initial_weights"):
            name = _unique_name(strategies, f"{prefix}_initial")
            strategies[name] = payload["initial_weights"]
            strategy_rules[name] = payload.get("trade_rules", {})
            strategy_sources[name] = {
                "task_id": task_id,
                "task_type": task_type,
                "method": payload["method"],
                "method_label": payload["method_label"],
                "analysis_start_date": payload["start_date"],
                "analysis_end_date": payload["end_date"],
            }
        if payload.get("final_weights"):
            name = _unique_name(strategies, f"{prefix}_final")
            strategies[name] = payload["final_weights"]
            strategy_rules[name] = payload.get("trade_rules", {})
            strategy_sources[name] = {
                "task_id": task_id,
                "task_type": task_type,
                "method": payload["method"],
                "method_label": payload["method_label"],
                "analysis_start_date": payload["start_date"],
                "analysis_end_date": payload["end_date"],
            }
        for extra in payload.get("extra_strategies", []):
            strategy_name = _unique_name(strategies, extra.get("name") or f"{prefix}_combo")
            # Backtest the final executable allocation if risk adjustment exists.
            strategies[strategy_name] = extra.get("risk_adjusted_weights") or extra.get("weights", {})
            strategy_rules[strategy_name] = extra.get("trade_rules", {})
            strategy_sources[strategy_name] = {
                "task_id": task_id,
                "task_type": task_type,
                "method": payload["method"],
                "method_label": extra.get("method_label") or payload["method_label"],
                "analysis_start_date": payload["start_date"],
                "analysis_end_date": payload["end_date"],
                "params": extra.get("params", {}),
                "group": extra.get("group", "combo"),
            }

    compared_method_labels = list(dict.fromkeys(
        payload["method_label"] for payload in task_payloads if payload.get("method_label")
    ))

    return {
        "tickers": tickers,
        "trade_date": trade_date,
        "target_date": target_date,
        "analysis_start_date": base["start_date"],
        "analysis_end_date": base["end_date"],
        "analysis_depth": analysis_depth,
        "horizon_months": horizon_months,
        "horizon_label": _horizon_label(horizon_months),
        "report_method": base["method"],
        "report_method_label": base["method_label"],
        "compared_method_labels": compared_method_labels,
        "strategies": strategies,
        "strategy_rules": strategy_rules,
        "strategy_sources": strategy_sources,
    }


def build_task_payload(task, portfolio_data: dict) -> dict:
    task_type = task.task_type
    if task_type == "portfolio":
        prefix = "analyst"
    elif task_type == "gat_portfolio":
        prefix = "gat"
    elif task_type == "deeparies_portfolio":
        prefix = "deeparies"
    else:
        raise ValueError(f"Task type {task_type} does not support portfolio weight backtesting")

    tickers = portfolio_data.get("tickers")
    if not tickers:
        raise ValueError(f"Task {task.task_id} is missing tickers")

    trade_date = portfolio_data.get("trade_date") or task.trade_date
    if not trade_date:
        raise ValueError(f"Task {task.task_id} is missing required backtest dates")

    method, method_label = _default_method_info(task_type)
    method = portfolio_data.get("method") or method
    method_label = portfolio_data.get("method_label") or method_label
    model_name = portfolio_data.get("model_name")

    analysis_depth = 1
    try:
        task_config = json.loads(task.config) if task.config else {}
        if task_type == "gat_portfolio":
            analysis_depth = int(task_config.get("analysis_depth", task_config.get("max_debate_rounds", 1)))
        else:
            analysis_depth = int(task_config.get("max_debate_rounds", 1))
    except Exception:
        analysis_depth = 1

    target_prediction_date = _compute_target_date_from_depth(trade_date, analysis_depth)
    weight_scan = portfolio_data.get("weight_scan", {}) or {}
    selected_strategy_name = weight_scan.get("selected_strategy")
    selected_strategy_report = (weight_scan.get("strategy_reports", {}) or {}).get(selected_strategy_name, {}) if selected_strategy_name else {}

    if task_type == "portfolio":
        portfolio_trade_plans = portfolio_data.get("trading_plans", {}) or {}
        portfolio_signals = selected_strategy_report.get("signals", {}) or {}
        if (not portfolio_signals) and portfolio_data.get("final_weights"):
            portfolio_signals = {
                ticker: {
                    "HIGH_WEIGHT": "高权重",
                    "MEDIUM_WEIGHT": "中权重",
                    "LOW_WEIGHT": "低权重",
                }.get(level, "中权重")
                for ticker, level in _build_weight_levels(portfolio_data.get("final_weights", {})).items()
            }
        trade_rules = build_trade_rules_from_portfolio_plans(
            portfolio_trade_plans,
            portfolio_signals,
            tickers,
            target_prediction_date,
        )
    else:
        trade_rules = build_trade_rules(
            portfolio_data.get("single_stock_results", {}),
            tickers,
            target_prediction_date,
        )

    extra_strategies = []
    for name, combo in (weight_scan.get("strategy_reports", {}) or {}).items():
        weights = combo.get("weights", {}) or {}
        trading_plans = combo.get("trading_plans", {}) or {}
        signals = combo.get("signals", {}) or {}
        if (not signals) and weights:
            levels = _build_weight_levels(weights)
            signals = {
                ticker: {
                    "HIGH_WEIGHT": "高权重",
                    "MEDIUM_WEIGHT": "中权重",
                    "LOW_WEIGHT": "低权重",
                }.get(levels.get(ticker), "中权重")
                for ticker in tickers
            }
        extra_strategies.append({
            "name": name,
            "weights": weights,
            "trade_rules": build_trade_rules_from_portfolio_plans(
                trading_plans,
                signals,
                tickers,
                target_prediction_date,
            ),
            "params": combo.get("params", {}),
            "group": "weight_scan",
            "method_label": combo.get("label") or method_label,
        })

    include_main_weight_lines = not bool(weight_scan.get("strategy_reports"))

    return {
        "task_id": task.task_id,
        "task_type": task_type,
        "prefix": prefix,
        "tickers": tickers,
        "start_date": portfolio_data.get("start_date"),
        "end_date": portfolio_data.get("end_date") or trade_date,
        "trade_date": trade_date,
        "target_prediction_date": target_prediction_date,
        "analysis_depth": analysis_depth,
        "horizon_months": _depth_to_horizon_months(analysis_depth),
        "method": method,
        "method_label": method_label,
        "model_name": model_name,
        "initial_weights": portfolio_data.get("initial_weights", {}) if include_main_weight_lines else {},
        "final_weights": portfolio_data.get("final_weights", {}) if include_main_weight_lines else {},
        "trade_rules": trade_rules,
        "extra_strategies": extra_strategies,
    }


def generate_nav_compare_chart(dates: pd.Series, strategy_results: dict[str, dict], benchmark_name: str) -> str:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for name, result in strategy_results.items():
        nav = np.array(result["daily_nav"], dtype=np.float64)
        initial_capital = float(result.get("metrics", {}).get("initial_capital", 0.0) or 0.0)
        normalized = ((nav / initial_capital) - 1.0) * 100.0 if len(nav) and initial_capital > 0 else nav
        linewidth = 2.8 if name == benchmark_name else 2.0
        alpha = 1.0 if name == benchmark_name else 0.9
        ax.plot(dates, normalized, label=name, linewidth=linewidth, alpha=alpha, marker="o", markersize=2.5)

    ax.set_title("Portfolio Cumulative Return Backtest")
    ax.set_ylabel("Cumulative Return (%)")
    ax.axhline(0.0, color="gray", linewidth=1.0, alpha=0.6)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=9)
    fig.autofmt_xdate()
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def generate_drawdown_compare_chart(dates: pd.Series, strategy_results: dict[str, dict]) -> str:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for name, result in strategy_results.items():
        nav = np.array(result["daily_nav"], dtype=np.float64)
        initial_capital = float(result.get("metrics", {}).get("initial_capital", 0.0) or 0.0)
        nav_with_initial = np.concatenate([[initial_capital], nav]) if len(nav) else np.array([initial_capital], dtype=np.float64)
        peaks = np.maximum.accumulate(nav_with_initial)
        drawdowns = (nav_with_initial - peaks) / np.where(peaks == 0, 1, peaks)
        series = drawdowns[1:] if len(drawdowns) > 1 else drawdowns
        ax.plot(dates, series * 100.0, label=name, linewidth=2.0, alpha=0.9, marker="o", markersize=2.5)

    ax.set_title("Portfolio Drawdown")
    ax.set_ylabel("Drawdown (%)")
    ax.axhline(0.0, color="gray", linewidth=1.0, alpha=0.6)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=9)
    fig.autofmt_xdate()
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def generate_excess_nav_chart(dates: pd.Series, strategy_results: dict[str, dict], benchmark_name: str) -> str:
    benchmark = strategy_results.get(benchmark_name, {})
    benchmark_nav = np.array(benchmark.get("daily_nav", []), dtype=np.float64)
    benchmark_initial = float(benchmark.get("metrics", {}).get("initial_capital", 0.0) or 0.0)
    benchmark_ratio = benchmark_nav / benchmark_initial if len(benchmark_nav) and benchmark_initial > 0 else benchmark_nav

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for name, result in strategy_results.items():
        nav = np.array(result["daily_nav"], dtype=np.float64)
        initial_capital = float(result.get("metrics", {}).get("initial_capital", 0.0) or 0.0)
        nav_ratio = nav / initial_capital if len(nav) and initial_capital > 0 else nav
        if name == benchmark_name:
            excess = np.zeros_like(nav_ratio)
            linewidth = 2.8
            alpha = 1.0
        else:
            common = min(len(nav_ratio), len(benchmark_ratio))
            excess = np.zeros_like(nav_ratio)
            if common > 0:
                excess[:common] = (nav_ratio[:common] - benchmark_ratio[:common]) * 100.0
                if len(nav_ratio) > common:
                    excess[common:] = excess[common - 1]
            linewidth = 2.0
            alpha = 0.9
        if name == benchmark_name:
            excess = np.zeros_like(nav_ratio)
        ax.plot(dates, excess, label=name, linewidth=linewidth, alpha=alpha, marker="o", markersize=2.5)

    ax.set_title("Excess NAV vs Benchmark")
    ax.set_ylabel("Excess Return (%)")
    ax.axhline(0.0, color="gray", linewidth=1.0, alpha=0.6)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=9)
    fig.autofmt_xdate()
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def build_trade_rules(
    single_stock_results: dict,
    tickers: list[str],
    target_prediction_date: str,
) -> dict[str, TradeRule]:
    rules = {}
    for ticker in tickers:
        result = single_stock_results.get(ticker, {}) or {}
        final_state = result.get("final_state", {}) or {}
        signal = str(result.get("signal", "中权重")).upper()
        trading_text = "\n".join(
            str(part or "")
            for part in [
                final_state.get("trader_investment_plan", ""),
                final_state.get("final_trade_decision", ""),
            ]
        )
        rules[ticker] = extract_trade_rule(signal, trading_text, target_prediction_date)
    return rules


def build_trade_rules_from_portfolio_plans(
    trading_plans: dict[str, str],
    signals: dict[str, str],
    tickers: list[str],
    target_prediction_date: str,
) -> dict[str, TradeRule]:
    rules: dict[str, TradeRule] = {}
    for ticker in tickers:
        trading_text = str(trading_plans.get(ticker, "") or "")
        signal = str(signals.get(ticker, "中权重") or "中权重")
        rules[ticker] = extract_trade_rule(signal, trading_text, target_prediction_date)
    return rules


def extract_trade_rule(signal: str, trading_text: str, target_prediction_date: str) -> TradeRule:
    json_payload = _extract_trade_json(trading_text)
    if json_payload:
        entry_rule = json_payload.get("entry_rule", {}) or {}
        if isinstance(entry_rule, dict):
            entry_mode = str(entry_rule.get("type", "market_open")).lower()
            entry_operator = str(entry_rule.get("operator", "market")).lower()
            entry_price = _safe_float(entry_rule.get("price"))
        else:
            entry_mode = "market_open"
            entry_operator = "market"
            entry_price = _safe_float(json_payload.get("entry_price"))

        direction = _resolve_direction(json_payload, signal)
        return TradeRule(
            direction=direction,
            entry_mode=entry_mode,
            entry_operator=entry_operator,
            entry_price=entry_price,
            take_profit_price=_safe_float(json_payload.get("take_profit_price")),
            stop_loss_price=_safe_float(json_payload.get("stop_loss_price")),
            expiry_date=str(json_payload.get("expiry_date") or target_prediction_date),
        )

    entry_price = _extract_first_price(trading_text, [
        r"entry price[^0-9]*(\d+(?:\.\d+)?)",
    ])
    take_profit_price = _extract_first_price(trading_text, [
        r"take profit[^0-9]*(\d+(?:\.\d+)?)",
        r"target price[^0-9]*(\d+(?:\.\d+)?)",
    ])
    stop_loss_price = _extract_first_price(trading_text, [
        r"stop loss[^0-9]*(\d+(?:\.\d+)?)",
    ])
    expiry_date = _extract_expiry_date(trading_text, target_prediction_date)
    return TradeRule(
        direction=signal,
        entry_mode="market_open",
        entry_operator="market",
        entry_price=None,
        take_profit_price=take_profit_price,
        stop_loss_price=stop_loss_price,
        expiry_date=expiry_date,
    )


def _resolve_direction(json_payload: dict, fallback_signal: str) -> str:
    """Resolve direction from new format (bullish/bearish/neutral) or legacy (BUY/SELL/HOLD)."""
    direction = str(json_payload.get("direction", "")).lower()
    direction_map = {
        "bullish": "看多",
        "bearish": "看空",
        "neutral": "中性",
    }
    if direction in direction_map:
        return direction_map[direction]

    action = str(json_payload.get("action", "")).upper()
    action_map = {"BUY": "看多", "SELL": "看空", "HOLD": "中性"}
    if action in action_map:
        return action_map[action]

    weight_level = str(json_payload.get("weight_level", ""))
    if weight_level:
        return weight_level

    return fallback_signal


def _extract_expiry_date(text: str, default_date: str) -> str:
    if not text:
        return default_date

    patterns = [
        r"决策有效期[^\n]*?(20\d{2}-\d{2}-\d{2})",
        r"有效期[^\n]*?(20\d{2}-\d{2}-\d{2})",
        r"至\s*(20\d{2}-\d{2}-\d{2})\s*收盘",
        r"至\s*(20\d{2}-\d{2}-\d{2})",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1)

    dates = re.findall(r"(20\d{2}-\d{2}-\d{2})", text)
    if dates:
        return dates[-1]
    return default_date


def _extract_first_price(text: str, patterns: list[str]) -> Optional[float]:
    if not text:
        return None
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            try:
                return float(match.group(1))
            except (ValueError, TypeError):
                continue
    return None


def _extract_trade_json(text: str) -> Optional[dict]:
    if not text:
        return None
    fenced = re.search(r"```json\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE)
    candidates = []
    if fenced:
        candidates.append(fenced.group(1).strip())
    else:
        candidates.append(text.strip())

    for candidate in candidates:
        parsed = _parse_json_object(candidate)
        if isinstance(parsed, dict) and "entry_rule" in parsed and (
            "weight_level" in parsed or "action" in parsed or "direction" in parsed
        ):
            return parsed
    return None


def _parse_json_object(text: str) -> Optional[dict]:
    if not text:
        return None
    text = text.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass

    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start:idx + 1]
                try:
                    return json.loads(candidate)
                except Exception:
                    return None
    return None


def _safe_float(value) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _extract_first_date(text: str) -> Optional[str]:
    if not text:
        return None
    match = re.search(r"(20\d{2}-\d{2}-\d{2})", text)
    if match:
        return match.group(1)
    return None


def _load_single_ticker_prices(ticker: str) -> pd.DataFrame:
    csv_path = AnalysisService._find_local_csv(ticker)
    if not csv_path:
        raise ValueError(f"Local CSV data not found for {ticker}")

    df = pd.read_csv(csv_path)
    date_col = _find_col(df, ["Date", "date", "DATE", "Datetime", "datetime", "timestamp"])
    open_col = _find_col(df, ["Open", "open"])
    high_col = _find_col(df, ["High", "high"])
    low_col = _find_col(df, ["Low", "low"])
    close_col = _find_col(df, ["Close", "close", "Adj Close", "adj close", "adj_close"])
    if not date_col or not open_col or not high_col or not low_col or not close_col:
        raise ValueError(f"{ticker} CSV is missing OHLC date/price columns")

    prices = df[[date_col, open_col, high_col, low_col, close_col]].copy()
    prices.columns = ["Date", "Open", "High", "Low", "Close"]
    prices["Date"] = pd.to_datetime(prices["Date"])
    for col in ["Open", "High", "Low", "Close"]:
        prices[col] = pd.to_numeric(prices[col], errors="coerce")
    prices = prices.dropna().sort_values("Date").reset_index(drop=True)
    if prices.empty:
        raise ValueError(f"{ticker} CSV has no usable price data")
    return prices


def _find_col(df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
    for column in candidates:
        if column in df.columns:
            return column
    return None


def _unique_name(existing: dict, base: str) -> str:
    if base not in existing:
        return base
    suffix = 2
    while f"{base}_{suffix}" in existing:
        suffix += 1
    return f"{base}_{suffix}"
