from tradingagents.agents.utils.technical_snapshot import compute_technical_snapshot


def create_risk_manager(llm, memory):
    def risk_manager_node(state) -> dict:
        company_name = state["company_of_interest"]
        history = state["risk_debate_state"]["history"]
        risk_debate_state = state["risk_debate_state"]
        market_research_report = state["market_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]
        sentiment_report = state["sentiment_report"]
        trade_date = state.get("trade_date", "")
        target_date = state.get("target_prediction_date", "")
        depth = state.get("analysis_depth", 1)
        current_price = state.get("current_price", "")
        market_type = state.get("market_type", "US")

        curr_situation = f"{market_research_report}\n\n{sentiment_report}\n\n{news_report}\n\n{fundamentals_report}"
        past_memories = memory.get_memories(curr_situation, n_matches=2)
        past_memory_str = "\n\n".join(rec["recommendation"] for rec in past_memories) if past_memories else "No past memories found."

        depth_label = {1: "浅度", 3: "中度", 5: "深度"}.get(depth, f"{depth}轮")
        price_info = f"\n- 当前股价（{trade_date} 收盘价）：{current_price}" if current_price else ""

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

        prompt = f"""
你是风险裁决者。综合激进、保守、中性三位风险分析师的辩论，形成最终可执行交易决策。

当前任务：
- 标的：{company_name}
- 市场：{market_type}
- 分析日期：{trade_date}
- 目标日期：{target_date}
- 分析深度：{depth_label}
{price_info}
- 决策有效期：{validity_months}个月，至 {target_date}

{snapshot_section}

要求：
1. 必须输出最终操作方向：BUY（买入做多）/ SELL（卖出做空）/ HOLD（持有观望）。
2. 必须输出仓位比例（0~100%）。BUY 信号强 70~100%，一般 40~60%。SELL 信号强 30~50%，一般 10~25%。HOLD 可以 0。
3. 必须输出结构化价格字段，且价格必须引用技术快照中的具体数值。
4. 不要因为不确定性就给 HOLD。如果你有方向性判断，就给 BUY 或 SELL 并配上合理仓位。
5. 如果三位分析师的意见分歧很大，可以给较低的仓位比例（如 30%~40%），而不是直接 HOLD。
6. 输出末尾必须附带唯一一个 JSON 代码块，字段完整且可被程序直接解析。

请严格输出以下 JSON 结构：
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
  "risk_summary": "一句话说明"
}}
```

约束：
- action 只能是 BUY / SELL / HOLD
- position_pct 为 0~100 的整数
- entry_rule.type 只能是 market_open / limit
- entry_rule.operator 只能是 breakout / breakdown / market
- 所有价格必须是数字，且引用技术快照中的均线/支撑阻力/ATR参考位
- tp_justification / sl_justification 必须包含具体的技术指标数值
- BUY 时：take_profit_price > entry_rule.price > stop_loss_price
- SELL 时：take_profit_price < entry_rule.price < stop_loss_price
- HOLD 时：给出合理的观察区间，仓位应较低但不必为 0

风险辩论记录：
{history}

历史经验：
{past_memory_str}

最后一行仍然保留：
FINAL TRANSACTION PROPOSAL: **BUY/SELL/HOLD**
"""

        response = llm.invoke(prompt)

        new_risk_debate_state = {
            "judge_decision": response.content,
            "history": risk_debate_state["history"],
            "risky_history": risk_debate_state["risky_history"],
            "safe_history": risk_debate_state["safe_history"],
            "neutral_history": risk_debate_state["neutral_history"],
            "latest_speaker": "Judge",
            "current_risky_response": risk_debate_state["current_risky_response"],
            "current_safe_response": risk_debate_state["current_safe_response"],
            "current_neutral_response": risk_debate_state["current_neutral_response"],
            "count": risk_debate_state["count"],
        }

        return {
            "risk_debate_state": new_risk_debate_state,
            "final_trade_decision": response.content,
        }

    return risk_manager_node
