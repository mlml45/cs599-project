# 单股分析流程

## 数据输入

| 数据类型 | 来源 | 状态 |
|---------|------|------|
| 行情数据（OHLCV） | 本地 CSV（`test_data/{ticker}.csv`） | 已接入 |
| 技术指标（MA/ATR/RSI/MACD/布林带/支撑阻力） | numpy 从 CSV 计算 | 已接入 |
| 新闻数据 | — | 未接入，由大模型分析 |
| 基本面数据 | — | 未接入，由大模型分析 |
| 社交媒体数据 | — | 未接入，由大模型分析 |

## 流程

```
用户输入: ticker + trade_date + analysis_depth
  ↓
Phase 1: 四分析师（快速模型 + 工具循环）
  Market → Social → News → Fundamentals
  每个分析师可调用工具获取数据，完成后清空对话历史，报告通过独立字段传递
  ↓
Phase 2: 多空辩论（快速模型）
  Bull ↔ Bear（交替 max_debate_rounds 轮）
  ↓
  Research Manager（深度模型，裁判）
  ↓
Phase 3: 交易员（快速模型）
  技术快照 + 投资建议 → 输出结构化 JSON 交易方案
  ↓
Phase 4: 风险辩论（快速模型）
  Risky → Safe → Neutral（交替 max_risk_discuss_rounds 轮）
  ↓
Phase 5: 风控裁决（深度模型）
  综合 → 最终 BUY / SELL / HOLD
  ↓
信号提取: 解析 JSON 或 LLM 回退 → 最终决策
  ↓
Phase 6: 回测（不需要 LLM，直接模拟）
  加载本地 CSV 价格数据
  → 解析交易方案 JSON
  → 逐日模拟入场/止盈/止损（多轮）
  → 计算收益率/回撤/夏普/胜率等指标
```

## 模型分工

| 角色 | 模型 | 说明 |
|------|------|------|
| 4 分析师 + Bull/Bear + Trader + 3 风险辩手 | 快速模型 | 生产和传递信息 |
| Research Manager + Risk Manager | 深度模型 | 裁判，需要更强推理 |

## 输出

Trader 和 Risk Manager 输出结构化 JSON：
```json
{
  "action": "BUY",
  "position_pct": 70,
  "entry_price": 185.50,
  "take_profit_price": 192.00,
  "stop_loss_price": 181.00,
  "atr_value": 4.21
}
```
最终提取 `action` 字段作为信号，供回测系统使用。
