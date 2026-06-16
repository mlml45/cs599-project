import functools

from tradingagents.agents.utils.technical_snapshot import compute_technical_snapshot


def create_trader(llm, memory):
    def trader_node(state, name):
        company_name = state["company_of_interest"]
        investment_plan = state["investment_plan"]
        market_research_report = state["market_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]
        trade_date = state.get("trade_date", "")
        target_date = state.get("target_prediction_date", "")
        depth = state.get("analysis_depth", 1)
        current_price = state.get("current_price", "")
        market_type = state.get("market_type", "US")

        curr_situation = f"{market_research_report}\n\n{sentiment_report}\n\n{news_report}\n\n{fundamentals_report}"
        past_memories = memory.get_memories(curr_situation, n_matches=2)

        if past_memories:
            past_memory_str = "\n\n".join(rec["recommendation"] for rec in past_memories)
        else:
            past_memory_str = "No past memories found."

        depth_label = {1: "浅度", 3: "中度", 5: "深度"}.get(depth, f"{depth}轮")
        price_info = f"\n- 当前股价（{trade_date} 收盘价）：{current_price}" if current_price else ""
        currency = "人民币元" if market_type == "A_STOCK" else "美元"

        # --- Compute structured technical snapshot ---
        tech_snapshot = compute_technical_snapshot(company_name, trade_date)
        snapshot_section = ""
        if tech_snapshot:
            snapshot_section = f"\n\n{tech_snapshot}\n"
        else:
            snapshot_section = f"\n当前股价: {current_price}\n（无法计算技术快照，请基于报告中的数据给出方案）\n"

        if depth >= 5:
            validity_months = 12
        elif depth >= 3:
            validity_months = 6
        else:
            validity_months = 3

        system_prompt = f"""
你是一位专业交易员。请基于研究经理给出的投资计划和技术快照，输出可执行、可回测的交易方案。

当前任务：
- 标的：{company_name}
- 市场：{market_type}
- 分析日期：{trade_date}
- 目标日期：{target_date}
- 分析深度：{depth_label}
{price_info}

{snapshot_section}

要求：
1. 先给出简短交易理由（2-3句话，基于技术快照中的具体数值）。
2. 给出明确操作方向：BUY（买入做多）/ SELL（卖出做空）/ HOLD（持有观望）。
3. 给出仓位比例（0~100%）。BUY 信号强 70~100%，一般 40~60%。SELL 信号强 30~50%，一般 10~25%。HOLD 可以 0。
4. 给出入场价、止盈价、止损价。价格必须引用技术快照中的具体数据（如"接近MA20 69.80"、"支撑位66.12下方"、"ATR参考位"等）。
5. HOLD 时也要给出观察用的入场/止盈/止损参考位。
6. A 股价格保留两位小数，避免明显不合理的目标价。
7. 输出末尾必须附带唯一一个 JSON 代码块，字段必须完整且数值可解析。

JSON 格式必须严格如下：
```json
{{
  "action": "BUY",
  "position_pct": 30,
  "market_type": "{market_type}",
  "trade_date": "{trade_date}",
  "expiry_date": "{target_date}",
  "entry_rule": {{
    "type": "market_open",
    "operator": "breakout",
    "price": 0.0
  }},
  "take_profit_price": 0.0,
  "tp_justification": "基于技术快照中的XX指标",
  "stop_loss_price": 0.0,
  "sl_justification": "基于技术快照中的XX指标",
  "atr_value": 0.0,
  "notes": "一句话说明"
}}
```

字段说明：
- action 只能是 BUY / SELL / HOLD
- position_pct 为 0~100 的整数
- entry_rule.type 只能是 market_open / limit
- entry_rule.operator 只能是 breakout / breakdown / market
- tp_justification / sl_justification 必须引用技术快照中的具体数值（如"MA20=69.80"、"支撑位66.12"、"ATR 1.5倍=69.49"等）
- atr_value 填技术快照中的 ATR(14) 值

价格约束：
- BUY 时：take_profit_price > entry_rule.price > stop_loss_price
- SELL 时：take_profit_price < entry_rule.price < stop_loss_price
- HOLD 时：position_pct 应较低，给出合理的观察区间
- 所有价格必须与技术快照中的均线/支撑阻力/ATR参考位有逻辑关系

参考历史经验：
{past_memory_str}
"""

        user_prompt = f"""
基于以下投资计划生成交易方案：

{investment_plan}
"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        result = llm.invoke(messages)

        return {
            "messages": [result],
            "trader_investment_plan": result.content,
            "sender": name,
        }

    return functools.partial(trader_node, name="Trader")
