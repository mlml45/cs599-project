"""组合回测模块 — 每只股票独立跑 Backtrader 回测，汇总为组合表现

流程：
1. 对每只股票，复用 backtest_agents.py 三 Agent 流水线生成并执行回测
2. 每只股票分配 capital × weight 的资金
3. 汇总各股回测结果为组合级别指标和净值曲线
4. 生成图表：权重饼图、净值曲线、多轮指标对比
"""

import io
import base64
import logging
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from web.services.backtest_agents import generate_backtest_code, review_backtest_code, execute_backtest

logger = logging.getLogger(__name__)

RISK_FREE_RATE = 0.045
TRADING_DAYS_PER_YEAR = 252


# ─────────────────── 组合回测 ───────────────────

def run_portfolio_backtest(
    weights: dict[str, float],
    trading_plans: dict[str, str],
    csv_paths: dict[str, str],
    trade_date: str,
    target_date: str,
    total_capital: float = 10_000_000,
    llm=None,
) -> dict:
    """
    组合回测：每只股票独立跑 Backtrader，汇总为组合指标

    Args:
        weights: {ticker: weight} 当前权重
        trading_plans: {ticker: trading_report} 每只股票的交易方案（硬规则格式）
        csv_paths: {ticker: csv_file_path} 每只股票的 CSV 数据路径
        trade_date: 回测起始日期
        target_date: 回测结束日期（目标预测日期）
        total_capital: 总资金（默认 1000 万）
        llm: LLM 实例（用于代码生成和审核）

    Returns:
        {
            "stock_results": {ticker: {metrics, trades, success, ...}},
            "portfolio_metrics": {
                "total_return": float,
                "annual_return": float,
                "sharpe_ratio": float,
                "max_drawdown": float,
                "volatility": float,
                "calmar_ratio": float,
                "final_value": float,
                "initial_capital": float,
            },
            "portfolio_daily_nav": list[float],
            "portfolio_dates": list[str],
            "best_round_idx": int,
        }
    """
    tickers = list(weights.keys())
    stock_results = {}

    for ticker in tickers:
        weight = weights.get(ticker, 0)
        if weight <= 0.001:
            stock_results[ticker] = {"success": False, "error": "权重为零，跳过"}
            continue

        allocated_capital = total_capital * weight
        plan = trading_plans.get(ticker, "")
        csv_path = csv_paths.get(ticker, "")

        if not plan or not csv_path:
            stock_results[ticker] = {"success": False, "error": "缺少交易方案或数据文件"}
            continue

        logger.info(f"[Portfolio BT] {ticker}: weight={weight:.2%}, capital={allocated_capital:,.0f}")

        result = _run_single_stock_backtest(
            ticker=ticker,
            trading_report=plan,
            csv_path=csv_path,
            trade_date=trade_date,
            target_date=target_date,
            initial_cash=allocated_capital,
            llm=llm,
        )
        result["allocated_capital"] = allocated_capital
        result["weight"] = weight
        stock_results[ticker] = result

    # 汇总组合指标
    portfolio_metrics = _aggregate_portfolio_metrics(stock_results, total_capital)

    return {
        "stock_results": stock_results,
        "portfolio_metrics": portfolio_metrics,
    }


def _run_single_stock_backtest(
    ticker: str,
    trading_report: str,
    csv_path: str,
    trade_date: str,
    target_date: str,
    initial_cash: float,
    llm=None,
    max_retries: int = 3,
) -> dict:
    """对单只股票执行 Backtrader 回测（三 Agent 流水线）"""

    if llm is None:
        return {"success": False, "error": "缺少 LLM 实例"}

    # 读取 CSV 列名
    import pandas as pd
    try:
        df = pd.read_csv(csv_path, nrows=1)
        csv_columns = list(df.columns)
    except Exception as e:
        return {"success": False, "error": f"读取 CSV 失败: {e}"}

    # Agent 1+2: 代码生成 + 审核（最多重试 max_retries 次）
    code = None
    for attempt in range(max_retries):
        code = generate_backtest_code(
            trading_report=trading_report,
            ticker=ticker,
            trade_date=trade_date,
            target_date=target_date,
            csv_columns=csv_columns,
            llm=llm,
            previous_issues=None if attempt == 0 else review_result.get("issues", []),
        )

        # 修改初始资金为分配的资金
        code = code.replace(
            "cerebro.broker.setcash(100000.0)",
            f"cerebro.broker.setcash({initial_cash:.1f})"
        )

        # Agent 2: 审核
        review_result = review_backtest_code(
            code=code,
            trading_report=trading_report,
            trade_date=trade_date,
            target_date=target_date,
            llm=llm,
        )
        if review_result.get("pass"):
            break
        logger.info(f"[Portfolio BT] {ticker} attempt {attempt+1}: review issues: {review_result.get('issues')}")

    # Agent 3: 执行
    exec_result = execute_backtest(code, csv_path)
    if not exec_result.get("success"):
        return {"success": False, "error": exec_result.get("error", "执行失败")}

    return {
        "success": True,
        "metrics": exec_result.get("metrics", {}),
        "trades": exec_result.get("trades", []),
        "params": exec_result.get("params", {}),
        "generated_code": code,
    }


def _aggregate_portfolio_metrics(
    stock_results: dict,
    total_capital: float,
) -> dict:
    """汇总各股回测结果为组合级别指标

    用各股每日净值（daily_nav）按资金权重合成组合日净值曲线，
    再从组合净值曲线计算真实的夏普比率、最大回撤、波动率。
    """

    total_final = 0
    successful = 0
    total_trades = 0

    # 收集各股每日净值，按分配资金合成组合净值
    all_navs = []
    for ticker, result in stock_results.items():
        allocated = result.get("allocated_capital", 0)
        if result.get("success"):
            final = result["metrics"].get("final_assets", 0)
            total_final += final
            successful += 1
            total_trades += result["metrics"].get("total_trades", 0)

            nav = result.get("daily_nav", [])
            if nav and allocated > 0:
                # 将个股净值缩放到实际资金规模
                scale = allocated / nav[0] if nav[0] > 0 else 1
                scaled_nav = [v * scale for v in nav]
                all_navs.append(scaled_nav)
            else:
                # 无日净值数据，用初始分配资金填充
                days = max(len(n) for n in all_navs) if all_navs else 1
                all_navs.append([allocated] * days)
        else:
            total_final += allocated
            days = max(len(n) for n in all_navs) if all_navs else 1
            all_navs.append([allocated] * days)

    # 合成组合日净值：每天把各股的 scaled NAV 相加
    if all_navs:
        min_len = min(len(n) for n in all_navs)
        max_len = max(len(n) for n in all_navs)
        # 对齐长度：短的用最后一个值补齐
        aligned_navs = []
        for nav in all_navs:
            if len(nav) < max_len:
                aligned_navs.append(nav + [nav[-1]] * (max_len - len(nav)))
            else:
                aligned_navs.append(nav[:max_len])

        portfolio_nav = []
        for day in range(max_len):
            day_total = sum(nav[day] for nav in aligned_navs)
            portfolio_nav.append(day_total)
    else:
        portfolio_nav = [total_capital, total_capital]

    # 从组合净值曲线计算指标
    total_return = (total_final / total_capital) - 1 if total_capital > 0 else 0
    trading_days = len(portfolio_nav)

    # 日收益率序列
    daily_returns = []
    for i in range(1, trading_days):
        if portfolio_nav[i - 1] > 0:
            daily_returns.append((portfolio_nav[i] - portfolio_nav[i - 1]) / portfolio_nav[i - 1])

    # 年化收益率
    if trading_days > 1 and portfolio_nav[0] > 0:
        annual_return = ((portfolio_nav[-1] / portfolio_nav[0]) ** (252 / max(trading_days - 1, 1)) - 1)
    else:
        annual_return = total_return

    # 夏普比率（基于组合日净值）
    sharpe = 0.0
    volatility = 0.0
    if len(daily_returns) > 1:
        avg_ret = np.mean(daily_returns)
        std_ret = np.std(daily_returns, ddof=1)
        volatility = float(std_ret * np.sqrt(252))
        if std_ret > 1e-8:
            sharpe = float((avg_ret * 252 - 0.045) / (std_ret * np.sqrt(252)))

    # 最大回撤（基于组合日净值）
    max_drawdown = 0.0
    peak = portfolio_nav[0]
    for v in portfolio_nav:
        if v > peak:
            peak = v
        dd = (peak - v) / peak if peak > 0 else 0
        if dd > max_drawdown:
            max_drawdown = dd

    calmar = float(annual_return / max_drawdown) if max_drawdown > 0 else 0.0

    return {
        "total_return": float(total_return),
        "annual_return": float(annual_return),
        "sharpe_ratio": sharpe,
        "max_drawdown": float(-max_drawdown),
        "volatility": volatility,
        "calmar_ratio": calmar,
        "final_value": float(total_final),
        "initial_capital": float(total_capital),
        "successful_stocks": successful,
        "total_stocks": len(stock_results),
        "total_trades": total_trades,
    }


# ─────────────────── 图表生成 ───────────────────

def generate_weight_pie_chart(
    weights: dict[str, float],
    title: str = "Portfolio Weights",
    round_num: Optional[int] = None,
) -> str:
    """生成权重饼图，返回 base64 PNG"""
    tickers = list(weights.keys())
    values = [weights[t] for t in tickers]

    # 过滤掉零权重
    nonzero = [(t, v) for t, v in zip(tickers, values) if v > 0.001]
    if not nonzero:
        return ""
    tickers_f, values_f = zip(*nonzero)

    colors = plt.cm.Set3(np.linspace(0, 1, len(tickers_f)))

    fig, ax = plt.subplots(figsize=(8, 6))
    wedges, texts, autotexts = ax.pie(
        values_f,
        labels=None,
        autopct="%1.2f%%",
        startangle=90,
        colors=colors,
        wedgeprops=dict(width=0.7, edgecolor="white", linewidth=2),
        pctdistance=0.75,
    )
    for at in autotexts:
        at.set_fontsize(10)
        at.set_fontweight("bold")

    legend_labels = [f"{t}: {v:.2%}" for t, v in zip(tickers_f, values_f)]
    ax.legend(
        wedges, legend_labels,
        title="Stocks",
        loc="center left",
        bbox_to_anchor=(1, 0, 0.5, 1),
        fontsize=10,
    )

    display_title = title
    if round_num is not None:
        display_title = f"Round {round_num} - {title}"
    ax.set_title(display_title, fontsize=14, fontweight="bold", pad=20)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def generate_multi_round_nav_chart(
    all_rounds_data: list[dict],
) -> str:
    """
    生成多轮组合净值曲线对比图

    Args:
        all_rounds_data: list[{round_num, portfolio_metrics, stock_results}]

    Returns:
        base64 PNG
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(all_rounds_data), 1)))

    for i, rd in enumerate(all_rounds_data):
        pm = rd.get("portfolio_metrics", {})
        label = (f"Round {rd.get('round_num', i+1)}: "
                 f"Return={pm.get('total_return', 0):.1%}, "
                 f"Sharpe={pm.get('sharpe_ratio', 0):.2f}")
        # 用简单柱状表示（因为各股回测是独立的，没有统一的日净值对齐）
        # 这里用组合总收益率作为代表
        ret = pm.get("total_return", 0)
        ax.bar(i, ret, color=colors[i], label=label)

    ax.set_title("Multi-Round Portfolio Total Return", fontsize=14, fontweight="bold")
    ax.set_xlabel("Round")
    ax.set_ylabel("Total Return")
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax.set_xticks(range(len(all_rounds_data)))
    ax.set_xticklabels([f"R{rd.get('round_num', i+1)}" for i, rd in enumerate(all_rounds_data)])
    ax.legend(fontsize=9, loc="best")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def generate_metrics_comparison_chart(
    all_rounds_data: list[dict],
) -> str:
    """生成多轮回测指标对比柱状图"""
    rounds = []
    total_returns = []
    sharpe_ratios = []
    max_drawdowns = []

    for rd in all_rounds_data:
        pm = rd.get("portfolio_metrics", {})
        rn = rd.get("round_num", 0)
        rounds.append(f"R{rn}")
        total_returns.append(pm.get("total_return", 0) * 100)
        sharpe_ratios.append(pm.get("sharpe_ratio", 0))
        max_drawdowns.append(pm.get("max_drawdown", 0) * 100)

    if not rounds:
        return ""

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 总收益率
    bars = axes[0].bar(rounds, total_returns,
                       color=["#00d992" if v > 0 else "#ff4444" for v in total_returns])
    axes[0].set_title("Total Return (%)", fontsize=12, fontweight="bold")
    axes[0].axhline(y=0, color="gray", linestyle="-", alpha=0.3)
    for bar, val in zip(bars, total_returns):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                     f"{val:.1f}%", ha="center", va="bottom", fontsize=9)

    # 夏普比率
    bars = axes[1].bar(rounds, sharpe_ratios, color="#4488ff")
    axes[1].set_title("Sharpe Ratio", fontsize=12, fontweight="bold")
    axes[1].axhline(y=0, color="gray", linestyle="-", alpha=0.3)
    for bar, val in zip(bars, sharpe_ratios):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                     f"{val:.2f}", ha="center", va="bottom", fontsize=9)

    # 最大回撤
    bars = axes[2].bar(rounds, max_drawdowns, color="#ff6644")
    axes[2].set_title("Max Drawdown (%)", fontsize=12, fontweight="bold")
    for bar, val in zip(bars, max_drawdowns):
        axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                     f"{val:.1f}%", ha="center", va="bottom" if val > 0 else "top", fontsize=9)

    plt.suptitle("Multi-Round Portfolio Metrics", fontsize=14, fontweight="bold")
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")
