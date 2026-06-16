"""GAT trader: convert fixed portfolio weights into execution plans."""

import json
import re
from datetime import datetime

from langchain_core.language_models import BaseChatModel

from tradingagents.agents.utils.technical_snapshot import compute_technical_snapshot
from web.services.llm_retry import invoke_with_retry


HIGH_WEIGHT = "HIGH_WEIGHT"
MEDIUM_WEIGHT = "MEDIUM_WEIGHT"
LOW_WEIGHT = "LOW_WEIGHT"

WEIGHT_LEVEL_LABELS = {
    HIGH_WEIGHT: "高权重",
    MEDIUM_WEIGHT: "中权重",
    LOW_WEIGHT: "低权重",
}

WEIGHT_LEVEL_TO_DIRECTION = {
    HIGH_WEIGHT: "bullish",
    MEDIUM_WEIGHT: "neutral",
    LOW_WEIGHT: "bearish",
}

TRADER_SYSTEM = """你是一位专业组合交易员。当前组合权重来自 GAT 预训练模型，你的任务是把既定目标权重翻译成具体执行计划。
硬性要求：
1. 只能使用我提供的 trade_date 和 target_date。
2. 只能输出一个 JSON 对象，不要输出 Markdown 或额外解释。
3. 我会提供固定的 weight_level，你不能修改。
4. 所有仓位均为做多，take_profit_price > entry_price，stop_loss_price < entry_price。
5. entry_price、take_profit_price、stop_loss_price 都必须是数字，且要满足价格约束。
6. take_profit_price 和 stop_loss_price 必须基于技术快照中的 ATR参考位、支撑/阻力或布林带等具体数值，
   并在 tp_justification / sl_justification 中引用具体指标值。
7. atr_value 填技术快照中的 ATR(14) 值。

输出 JSON：
{
  "entry_price": 12.34,
  "entry_rule": "一句话说明调仓触发条件",
  "take_profit_price": 13.10,
  "tp_justification": "基于XX指标",
  "stop_loss_price": 11.80,
  "sl_justification": "基于XX指标",
  "atr_value": 0.0,
  "rationale": "50字内原因"
}
"""


def _extract_json_object(text: str) -> dict:
    if not text:
        return {}

    text = text.strip()
    code_block = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if code_block:
        text = code_block.group(1)
    else:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            text = match.group(0)

    try:
        return json.loads(text)
    except Exception:
        return {}


def _compute_validity_months(trade_date: str, target_date: str) -> int:
    start = datetime.strptime(trade_date, "%Y-%m-%d")
    end = datetime.strptime(target_date, "%Y-%m-%d")
    months = (end.year - start.year) * 12 + (end.month - start.month)
    return max(months, 1)


def _build_weight_levels(weights: dict[str, float]) -> dict[str, str]:
    """按权重绝对值定性：>=25% 高权重，<5% 低权重，其余中权重。"""
    levels: dict[str, str] = {}
    for ticker, weight in weights.items():
        w = float(weight)
        if w >= 0.25:
            levels[ticker] = HIGH_WEIGHT
        elif w < 0.05:
            levels[ticker] = LOW_WEIGHT
        else:
            levels[ticker] = MEDIUM_WEIGHT
    return levels


def _to_float(value, default=None):
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def _clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


def _parse_atr_from_snapshot(snapshot: str) -> float:
    if not snapshot:
        return 0.0
    m = re.search(r"\*\*ATR\(14\)\*\*:\s*([\d.]+)", snapshot)
    if m:
        try:
            return float(m.group(1))
        except (ValueError, TypeError):
            pass
    return 0.0


def _sanitize_plan(
    raw: dict,
    price: float,
    entry_low: float,
    entry_high: float,
    high_20: float,
    low_20: float,
    target_weight_level: str,
    atr_value: float = 0.0,
) -> dict:
    weight_level = target_weight_level if target_weight_level in {HIGH_WEIGHT, MEDIUM_WEIGHT, LOW_WEIGHT} else MEDIUM_WEIGHT
    entry_price = _clamp(_to_float(raw.get("entry_price"), price), entry_low, entry_high)
    rationale = (
        str(raw.get("rationale", "")).strip()
        or "基于 GAT 权重、技术指标和波动结构生成。"
    )
    entry_rule = str(raw.get("entry_rule", "")).strip() or "按目标权重执行调仓。"
    tp_justification = str(raw.get("tp_justification", "")).strip()
    sl_justification = str(raw.get("sl_justification", "")).strip()

    if atr_value > 0:
        if weight_level == HIGH_WEIGHT:
            tp_min = entry_price + max(2.0 * atr_value, entry_price * 0.05)
            sl_max = entry_price - max(1.5 * atr_value, entry_price * 0.03)
        elif weight_level == LOW_WEIGHT:
            tp_min = entry_price + max(1.0 * atr_value, entry_price * 0.02)
            sl_max = entry_price - max(1.0 * atr_value, entry_price * 0.015)
        else:
            tp_min = entry_price + max(1.5 * atr_value, entry_price * 0.04)
            sl_max = entry_price - max(1.0 * atr_value, entry_price * 0.02)
    else:
        if weight_level == HIGH_WEIGHT:
            tp_min = entry_price * 1.08
            sl_max = entry_price * 0.95
        elif weight_level == LOW_WEIGHT:
            tp_min = entry_price * 1.04
            sl_max = entry_price * 0.98
        else:
            tp_min = entry_price * 1.06
            sl_max = entry_price * 0.96

    take_profit = max(_to_float(raw.get("take_profit_price"), tp_min), tp_min, entry_price + 0.01)
    stop_loss = min(_to_float(raw.get("stop_loss_price"), sl_max), sl_max, entry_price - 0.01)

    if high_20 > entry_price:
        take_profit = min(take_profit, high_20)
    if low_20 < entry_price:
        stop_loss = max(stop_loss, low_20)

    return {
        "weight_level": weight_level,
        "entry_rule": entry_rule,
        "entry_price": round(entry_price, 2),
        "take_profit_price": round(take_profit, 2),
        "stop_loss_price": round(stop_loss, 2),
        "rationale": rationale,
        "atr_value": atr_value,
        "tp_justification": tp_justification,
        "sl_justification": sl_justification,
    }


def _render_plan(
    ticker: str,
    display_name: str,
    weight_level: str,
    plan: dict,
    trade_date: str,
    target_date: str,
    validity_months: int,
    position_pct: float,
    allocated: float,
) -> str:
    level_label = WEIGHT_LEVEL_LABELS.get(weight_level, WEIGHT_LEVEL_LABELS[MEDIUM_WEIGHT])

    rebalance_rule = (
        f"{trade_date} 后首个交易日按{level_label}层级执行持仓配置，"
        f"目标仓位 {position_pct:.2f}%（约 {allocated:,.0f} 元）。"
    )
    take_profit_rule = (
        f"若价格上行至 {plan['take_profit_price']:.2f} 元，可考虑阶段性锁定部分浮盈，"
        f"维持当前层级的核心持仓。"
    )
    stop_loss_rule = (
        f"若价格回撤至 {plan['stop_loss_price']:.2f} 元，降低到下一档权重层级并重新评估。"
    )

    direction_map = {HIGH_WEIGHT: "bullish", MEDIUM_WEIGHT: "neutral", LOW_WEIGHT: "bearish"}
    json_block = json.dumps({
        "direction": direction_map.get(weight_level, "neutral"),
        "target_weight": round(position_pct / 100, 4),
        "weight_level": level_label,
        "entry_rule": {"type": "market_open", "operator": "market", "price": plan["entry_price"]},
        "take_profit_price": plan["take_profit_price"],
        "stop_loss_price": plan["stop_loss_price"],
        "expiry_date": target_date,
        "atr_value": plan.get("atr_value", 0),
        "tp_justification": plan.get("tp_justification", ""),
        "sl_justification": plan.get("sl_justification", ""),
        "rationale": plan["rationale"],
    }, ensure_ascii=False)

    return (
        f"---\n"
        f"【决策标的】{ticker}（{display_name}）\n"
        f"【决策生成时间】{trade_date}（仅使用 {trade_date} 及之前数据）\n"
        f"【市场】A 股\n"
        f"【目标仓位】{position_pct:.2f}%（约 {allocated:,.0f} 元）\n"
        f"【权重层级】{level_label}\n"
        f"【调仓规则】{rebalance_rule}\n"
        f"【止盈规则】{take_profit_rule}\n"
        f"【止损规则】{stop_loss_rule}\n"
        f"【决策有效期】{validity_months}个月，至 {target_date} 收盘自动失效\n"
        f"【执行依据】{plan['rationale']}\n"
        f"---\n"
        f"FINAL PORTFOLIO WEIGHT: **{level_label} / {position_pct:.2f}%**\n"
        f"```json\n{json_block}\n```"
    )


def generate_gat_trading_plans(
    llm: BaseChatModel,
    tickers: list[str],
    weights: dict[str, float],
    trade_date: str,
    target_date: str,
    debate_summary: str,
    stocks_data: dict,
    total_capital: float = 10_000_000,
    stock_names: dict = None,
) -> dict[str, str]:
    stock_names = stock_names or {}
    plans: dict[str, str] = {}
    validity_months = _compute_validity_months(trade_date, target_date)
    target_levels = _build_weight_levels(weights)
    weights_str = ", ".join(f"{ticker}: {weights.get(ticker, 0):.2%}" for ticker in tickers)

    for ticker in tickers:
        weight = float(weights.get(ticker, 0))
        allocated = total_capital * weight
        display_name = stock_names.get(ticker, ticker)
        stock = stocks_data.get(ticker, {})
        price = float(stock.get("price", 0))
        stock_return = float(stock.get("return", 0))
        volatility = float(stock.get("volatility", 0))
        high_20 = float(stock.get("high_20", price * 1.05))
        low_20 = float(stock.get("low_20", price * 0.95))
        ma5 = float(stock.get("ma5", price))
        ma10 = float(stock.get("ma10", price))
        ma20 = float(stock.get("ma20", price))

        # Technical snapshot
        tech_snapshot = compute_technical_snapshot(ticker, trade_date)
        atr_value = _parse_atr_from_snapshot(tech_snapshot) if tech_snapshot else 0.0

        if tech_snapshot:
            snapshot_section = f"\n{tech_snapshot}\n"
        else:
            snapshot_section = (
                f"\n当前价 {price:.2f}，区间涨幅 {stock_return:.2%}，年化波动率 {volatility:.2%}，"
                f"MA5={ma5:.2f}，MA10={ma10:.2f}，MA20={ma20:.2f}，20日最高 {high_20:.2f}，20日最低 {low_20:.2f}。\n"
                f"（无法计算技术快照，请基于以上数据给出方案）\n"
            )

        entry_low = price * 0.98
        entry_high = price * 1.02
        weight_level = target_levels.get(ticker, MEDIUM_WEIGHT)

        prompt = (
            f"{TRADER_SYSTEM}\n\n"
            f"trade_date={trade_date}\n"
            f"target_date={target_date}\n"
            f"weight_level={WEIGHT_LEVEL_LABELS[weight_level]}\n"
            f"position_pct={weight * 100:.2f}\n"
            f"ticker={ticker}\n"
            f"display_name={display_name}\n"
            f"GAT 组合背景：股票池 {', '.join(tickers)}；当前权重 {weights_str}；总资金 {total_capital:,.0f} 元。\n"
            f"该股票目标资金 {allocated:,.0f} 元。\n"
            f"{snapshot_section}"
            f"价格约束：entry_price 必须在 {entry_low:.2f}~{entry_high:.2f} 之间。\n"
            f"辩论摘要：{debate_summary[:500]}\n"
            f"只输出 JSON。"
        )

        response = invoke_with_retry(llm, prompt)
        raw_plan = _extract_json_object(getattr(response, "content", ""))
        sanitized = _sanitize_plan(
            raw_plan,
            price=price,
            entry_low=entry_low,
            entry_high=entry_high,
            high_20=high_20,
            low_20=low_20,
            target_weight_level=weight_level,
            atr_value=atr_value,
        )
        plans[ticker] = _render_plan(
            ticker=ticker,
            display_name=display_name,
            weight_level=weight_level,
            plan=sanitized,
            trade_date=trade_date,
            target_date=target_date,
            validity_months=validity_months,
            position_pct=weight * 100,
            allocated=allocated,
        )

    return plans
