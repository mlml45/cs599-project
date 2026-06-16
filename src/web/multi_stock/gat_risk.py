"""GAT 方法风控 — 校验模型预测权重和交易方案，微调权重"""

import json
import re
from langchain_core.language_models import BaseChatModel
from web.services.llm_retry import invoke_with_retry

RISK_SYSTEM = """你是组合风控裁判。当前权重由 GAT 预训练模型预测。

## 核心原则
- GAT 模型通过 4829 只 A 股、6 年数据训练，权重有量化依据
- 你的任务只是在发现**明确风险**时做小幅调整（±0.5%）
- 如果没有明确风险，保持模型预测权重不变

## 校验维度
1. 集中度：单票超过 30% 时微降
2. 信号矛盾：交易方案是 SELL 但权重高时微降
3. 明确风险：重大利空等

## 约束
- 每只股票调整幅度不超过 ±0.005（0.5 百分点）
- 所有权重和 = 1.0
- 不得把权重拉平均

## 输出要求
1. 风控审核意见
2. 调整后权重（JSON 格式）：
   ```json
   {{"TICKER1": 0.3500, "TICKER2": 0.2500}}
   ```"""


def run_gat_risk_check(
    llm: BaseChatModel,
    tickers: list[str],
    weights: dict[str, float],
    trading_plans: dict[str, str],
    prev_backtest: dict = None,
    max_weight: float = 0.55,
    min_weight: float = 0.01,
) -> dict:
    weights_str = "\n".join(
        f"  {t}: {w:.2%}" for t, w in sorted(weights.items(), key=lambda x: -x[1])
    )

    plans_summary = ""
    for t in tickers:
        plan = trading_plans.get(t, "无")
        plans_summary += f"\n### {t} (权重: {weights.get(t, 0):.2%})\n{plan[:400]}\n"

    prev_info = ""
    if prev_backtest:
        pm = prev_backtest.get("portfolio_metrics", {})
        prev_info = f"""
## 上一轮回测结果
- 总收益率: {pm.get('total_return', 0):.2%}
- 夏普比率: {pm.get('sharpe_ratio', 0):.2f}
"""

    prompt = (
        f"{RISK_SYSTEM}\n\n"
        f"## 当前权重（GAT 模型预测）\n{weights_str}\n\n"
        f"## 各标的交易方案\n{plans_summary}\n"
        f"{prev_info}\n"
        f"## 股票池\n{json.dumps(tickers)}\n\n"
        f"请进行风控校验。"
    )

    response = invoke_with_retry(llm, prompt)

    adjusted = _parse_weights(response.content, tickers, weights)

    # 强制 ±0.5% clamp
    MAX_ADJ = 0.005
    for t in tickers:
        original = weights.get(t, 0)
        diff = adjusted.get(t, original) - original
        if abs(diff) > MAX_ADJ:
            adjusted[t] = original + (MAX_ADJ if diff > 0 else -MAX_ADJ)

    # 归一化
    total = sum(adjusted.values())
    if total > 0:
        for t in adjusted:
            adjusted[t] /= total

    return {
        "adjusted_weights": adjusted,
        "risk_report": response.content,
    }


def _parse_weights(text: str, tickers: list[str], fallback: dict) -> dict[str, float]:
    """从 LLM 回复中解析权重 JSON"""
    # 尝试提取 JSON 块
    json_match = re.search(r'```json\s*(\{[^}]+\})\s*```', text, re.DOTALL)
    if not json_match:
        json_match = re.search(r'\{[^{}]*"[A-Za-z0-9.]+"\s*:\s*[\d.]+[^{}]*\}', text)

    if json_match:
        try:
            raw = json.loads(json_match.group(1) if json_match.lastindex else json_match.group())
            result = {}
            for t in tickers:
                val = raw.get(t, raw.get(t.upper(), raw.get(t.lower(), None)))
                if val is not None:
                    result[t] = float(val)
            if len(result) == len(tickers):
                return result
        except (json.JSONDecodeError, ValueError):
            pass

    return dict(fallback)
