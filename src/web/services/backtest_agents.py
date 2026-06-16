"""三 Agent 回测流水线：代码生成 → 代码审核 → 回测执行"""

import json
import os
import subprocess
import sys
import uuid
import re

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage


# ============================================================
# Agent 1: 代码生成 — 根据交易报告生成 Backtrader 代码
# ============================================================

CODE_GEN_PROMPT = """你是一位量化交易程序员。请根据以下交易决策报告，将报告中的具体数值填入下方的 Backtrader 代码模板中，生成可直接执行的回测代码。

## 交易决策报告
{trading_report}

## 回测参数
- 股票代码：{ticker}
- CSV 列名：{csv_columns}
- 回测开始日期：{trade_date}
- 回测结束日期：{target_date}

## 代码模板（请填入报告中的具体数值，替换 {{变量}} 占位符）

请直接输出以下模板，将 {{变量}} 替换为报告中的具体值。不要修改模板的逻辑结构。

## 重要：方向映射规则
- 如果报告中的 action 是 BUY → direction='BUY'
- 如果报告中的 action 是 SELL → direction='SELL'
- 如果报告中的 action 是 HOLD → direction='BUY'，但 position_pct=0
- position_pct 直接从报告中提取

```python
import backtrader as bt
import datetime
import json
import sys
import statistics

class TradingStrategy(bt.Strategy):
    params = (
        ('direction', '{{BUY 或 SELL，按上方映射规则}}'),
        ('entry_price', {{从报告中提取入场价格，如 185.0}}),
        ('entry_operator', '{{从报告中提取：跌破 或 突破}}'),
        ('position_pct', {{从报告中提取仓位百分比 position_pct}}),
        ('take_profit_price', {{从报告中提取止盈价格}}),
        ('stop_loss_price', {{从报告中提取止损价格}}),
        ('valid_until_date', '{{有效期截止日期 YYYY-MM-DD}}'),
        ('initial_cash', 100000.0),
    )

    def __init__(self):
        self.order = None
        self.entry_date = None
        self.entry_price_actual = None
        self.position_size = 0
        self.has_entered = False
        self.trades = []
        self.daily_values = []
        self.peak_value = self.broker.getvalue()
        self.max_drawdown = 0.0
        self.exit_reason = ''
        self.exit_price_actual = 0

    def notify_order(self, order):
        if order.status in [order.Completed]:
            if not self.has_entered:
                self.entry_price_actual = order.executed.price
                self.entry_date = self.data.datetime.date(0)
                self.position_size = abs(order.executed.size)
                self.has_entered = True
            else:
                self.exit_price_actual = order.executed.price
            self.order = None
        elif order.status in [order.Canceled, order.Margin, order.Rejected]:
            self.order = None

    def notify_trade(self, trade):
        if trade.isclosed:
            ep = self.exit_price_actual if self.exit_price_actual > 0 else trade.price
            self.trades.append({{
                'entry_date': str(self.entry_date or ''),
                'entry_price': round(self.entry_price_actual or 0, 2),
                'position_size': self.position_size,
                'exit_date': str(self.data.datetime.date(0)),
                'exit_price': round(ep, 2),
                'pnl': round(trade.pnl, 2),
                'pnlcomm': round(trade.pnlcomm, 2),
                'exit_reason': self.exit_reason,
                'total_assets': round(self.broker.getvalue(), 2),
            }})

    def next(self):
        current_date = self.data.datetime.date(0)
        current_close = self.data.close[0]
        current_high = self.data.high[0]
        current_low = self.data.low[0]

        # 记录每日净值和最大回撤
        current_value = self.broker.getvalue()
        self.daily_values.append(current_value)
        if current_value > self.peak_value:
            self.peak_value = current_value
        dd = (self.peak_value - current_value) / self.peak_value if self.peak_value > 0 else 0
        if dd > self.max_drawdown:
            self.max_drawdown = dd

        # 到期平仓
        valid_until = datetime.datetime.strptime(self.p.valid_until_date, '%Y-%m-%d').date()
        if current_date >= valid_until and self.position:
            self.exit_reason = 'expired'
            self.close()
            return

        # 入场逻辑（持续检查直到入场条件满足，只交易一次）
        if not self.has_entered and not self.position and self.order is None:
            # 涨跌停检查
            if len(self.data) >= 2:
                prev_close = self.data.close[-1]
                if prev_close > 0:
                    pct = (current_close - prev_close) / prev_close
                    if abs(pct) > 0.095:
                        return  # 涨跌停不交易
            size = int((self.broker.getvalue() * self.p.position_pct / 100) / current_close)
            if size <= 0:
                return

            if self.p.direction == 'BUY':
                if self.p.entry_operator == '跌破' and current_low <= self.p.entry_price:
                    self.order = self.buy(size=size)
                elif self.p.entry_operator == '突破' and current_high >= self.p.entry_price:
                    self.order = self.buy(size=size)
            elif self.p.direction == 'SELL':
                if self.p.entry_operator == '突破' and current_high >= self.p.entry_price:
                    self.order = self.sell(size=size)
                elif self.p.entry_operator == '跌破' and current_low <= self.p.entry_price:
                    self.order = self.sell(size=size)
            return

        # 出场逻辑
        if self.position and self.order is None:
            if self.p.direction == 'BUY':
                if self.p.take_profit_price > 0 and current_high >= self.p.take_profit_price:
                    self.exit_reason = 'take_profit'
                    self.order = self.close()
                    return
                if self.p.stop_loss_price > 0 and current_low <= self.p.stop_loss_price:
                    self.exit_reason = 'stop_loss'
                    self.order = self.close()
                    return
            elif self.p.direction == 'SELL':
                if self.p.take_profit_price > 0 and current_low <= self.p.take_profit_price:
                    self.exit_reason = 'take_profit'
                    self.order = self.close()
                    return
                if self.p.stop_loss_price > 0 and current_high >= self.p.stop_loss_price:
                    self.exit_reason = 'stop_loss'
                    self.order = self.close()
                    return

    def stop(self):
        final_value = self.broker.getvalue()
        initial = self.p.initial_cash
        total_return = (final_value - initial) / initial * 100
        trading_days = len(self.daily_values)
        annualized_return = ((final_value / initial) ** (252 / max(trading_days, 1)) - 1) * 100 if trading_days > 1 else 0

        sharpe = sortino = 0
        if len(self.daily_values) > 1:
            returns = [(self.daily_values[i] - self.daily_values[i-1]) / self.daily_values[i-1]
                       for i in range(1, len(self.daily_values)) if self.daily_values[i-1] > 0]
            if returns:
                avg_ret = statistics.mean(returns)
                std_ret = statistics.stdev(returns) if len(returns) > 1 else 0.001
                sharpe = (avg_ret * 252 - 0.045) / (std_ret * (252 ** 0.5)) if std_ret > 0 else 0
                neg = [r for r in returns if r < 0]
                ds = statistics.stdev(neg) if len(neg) > 1 else std_ret
                sortino = (avg_ret * 252 - 0.045) / (ds * (252 ** 0.5)) if ds > 0 else 0

        wins = [t for t in self.trades if t['pnlcomm'] > 0]
        losses = [t for t in self.trades if t['pnlcomm'] <= 0]
        win_rate = len(wins) / len(self.trades) * 100 if self.trades else 0
        gp = sum(t['pnlcomm'] for t in wins)
        gl = abs(sum(t['pnlcomm'] for t in losses))
        pf = gp / gl if gl > 0 else 0
        avg_t = sum(t['pnlcomm'] for t in self.trades) / len(self.trades) if self.trades else 0
        avg_w = gp / len(wins) if wins else 0
        avg_l = gl / len(losses) if losses else 0
        mcw = mcl = cw = cl = 0
        for t in self.trades:
            if t['pnlcomm'] > 0: cw += 1; cl = 0; mcw = max(mcw, cw)
            else: cl += 1; cw = 0; mcl = max(mcl, cl)
        calmar = annualized_return / (self.max_drawdown * 100) if self.max_drawdown > 0 else 0

        print(json.dumps({{"metrics": {{
            "total_return": round(total_return, 2), "annualized_return": round(annualized_return, 2),
            "max_drawdown": round(self.max_drawdown * 100, 2), "sharpe_ratio": round(sharpe, 2),
            "win_rate": round(win_rate, 1), "profit_factor": round(pf, 2),
            "total_trades": len(self.trades), "avg_trade_pnl": round(avg_t, 2),
            "avg_winning_trade": round(avg_w, 2), "avg_losing_trade": round(avg_l, 2),
            "max_consecutive_wins": mcw, "max_consecutive_losses": mcl,
            "calmar_ratio": round(calmar, 2), "sortino_ratio": round(sortino, 2),
            "final_assets": round(final_value, 2), "initial_cash": initial,
        }}, "trades": self.trades, "params": {{
            "direction": self.p.direction, "entry_price": self.p.entry_price,
            "take_profit_price": self.p.take_profit_price, "stop_loss_price": self.p.stop_loss_price,
            "position_pct": self.p.position_pct, "valid_until_date": self.p.valid_until_date,
        }}, "daily_nav": [round(v, 2) for v in self.daily_values]}}, ensure_ascii=False))

# Cerebro
cerebro = bt.Cerebro()
data_path = sys.argv[1] if len(sys.argv) > 1 else 'data.csv'
data = bt.feeds.GenericCSVData(
    dataname=data_path,
    fromdate=datetime.datetime({from_year}, {from_month}, {from_day}),
    todate=datetime.datetime({to_year}, {to_month}, {to_day}),
    dtformat='%Y-%m-%d', openinterest=-1,
)
cerebro.adddata(data)
cerebro.addstrategy(TradingStrategy)
cerebro.broker.setcash(100000.0)
cerebro.broker.setcommission(commission=0.001)
cerebro.run()
```

## 重要
1. 直接输出填好参数的完整 Python 代码
2. 不要修改模板逻辑，只替换 {{变量}} 为报告中的具体数值
3. 日期的年月日要分开填入 fromdate/todate 参数
4. 不要用 markdown 代码块包裹
{extra_prompt}"""


def generate_backtest_code(
    trading_report: str,
    ticker: str,
    trade_date: str,
    target_date: str,
    csv_columns: list,
    llm: ChatOpenAI,
    previous_issues: list = None,
) -> str:
    """Agent 1: 根据交易报告生成 Backtrader 回测代码"""

    from datetime import datetime
    from_dt = datetime.strptime(trade_date, "%Y-%m-%d")
    to_dt = datetime.strptime(target_date, "%Y-%m-%d")

    extra = ""
    if previous_issues:
        extra = "\n## 上次审核问题（请修复）：\n" + "\n".join(f"- {i}" for i in previous_issues)

    prompt = CODE_GEN_PROMPT.format(
        trading_report=trading_report,
        ticker=ticker,
        csv_columns=", ".join(csv_columns),
        trade_date=trade_date,
        target_date=target_date,
        from_year=from_dt.year,
        from_month=from_dt.month,
        from_day=from_dt.day,
        to_year=to_dt.year,
        to_month=to_dt.month,
        to_day=to_dt.day,
        extra_prompt=extra,
    )

    response = llm.invoke([HumanMessage(content=prompt)])
    code = response.content.strip()

    # 清理 markdown 代码块
    if code.startswith("```python"):
        code = code[len("```python"):]
    elif code.startswith("```"):
        code = code[len("```"):]
    if code.endswith("```"):
        code = code[:-len("```")]
    return code.strip()


# ============================================================
# Agent 2: 代码审核
# ============================================================

CODE_REVIEW_PROMPT = """你是代码审核员。请检查以下 Backtrader 回测代码中的参数是否与交易报告一致。

## 交易决策报告
{trading_report}

## 生成的代码
{code}

## 检查清单
1. direction（BUY/SELL）是否与报告一致
2. entry_price 是否与报告一致
3. entry_operator（跌破/突破）是否与报告一致
4. position_pct 是否与报告一致
5. take_profit_price 是否与报告一致
6. stop_loss_price 是否与报告一致
7. valid_until_date 是否与报告的有效期一致
8. fromdate 是否为 {trade_date}
9. todate 是否为 {target_date}

【重要】你必须且只能输出一行 JSON，不要输出任何其他文字、解释或 markdown 代码块。
如果全部一致输出：{{"pass": true, "issues": []}}
如果有问题输出：{{"pass": false, "issues": ["具体问题描述"]}}"""


def review_backtest_code(
    code: str,
    trading_report: str,
    trade_date: str,
    target_date: str,
    llm: ChatOpenAI,
) -> dict:
    """Agent 2: 审核代码参数是否匹配报告"""

    prompt = CODE_REVIEW_PROMPT.format(
        trading_report=trading_report,
        code=code,
        trade_date=trade_date,
        target_date=target_date,
    )

    response = llm.invoke([HumanMessage(content=prompt)])
    content = response.content.strip()

    if content.startswith("```"):
        content = re.sub(r'^```(?:json)?\s*', '', content)
        content = re.sub(r'\s*```$', '', content)

    try:
        result = json.loads(content.strip())
        return {"pass": bool(result.get("pass", False)), "issues": result.get("issues", [])}
    except json.JSONDecodeError:
        # 尝试从文本中提取 JSON（LLM 可能带有多余文字）
        import re as _re
        json_match = _re.search(r'\{[^{}]*"pass"\s*:\s*(true|false)[^{}]*\}', content, _re.IGNORECASE)
        if json_match:
            try:
                result = json.loads(json_match.group())
                return {"pass": bool(result.get("pass", False)), "issues": result.get("issues", [])}
            except json.JSONDecodeError:
                pass

        # 兜底：如果所有检查项都显示"一致"，则认为通过
        consistent_count = len(_re.findall(r'一致', content))
        inconsistent_count = len(_re.findall(r'不一致|不匹配|错误|有误', content))
        if consistent_count >= 6 and inconsistent_count == 0:
            return {"pass": True, "issues": []}

        if "true" in content.lower()[:100]:
            return {"pass": True, "issues": []}
        return {"pass": False, "issues": [f"JSON 解析失败: {content[:300]}"]}


# ============================================================
# Agent 3: 回测执行
# ============================================================

def execute_backtest(code: str, csv_path: str) -> dict:
    """Agent 3（非 LLM）：执行 Backtrader 回测代码"""

    tmp_dir = os.path.join(os.path.dirname(__file__), "_backtest_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    tmp_script = os.path.join(tmp_dir, f"bt_{uuid.uuid4().hex[:8]}.py")
    try:
        with open(tmp_script, "w", encoding="utf-8") as f:
            f.write(code)

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        proc = subprocess.run(
            [sys.executable, tmp_script, csv_path],
            capture_output=True, text=True, timeout=120, encoding="utf-8",
            env=env,
        )

        if proc.returncode != 0:
            return {
                "success": False,
                "error": proc.stderr[-3000:] if proc.stderr else "Unknown error",
                "stdout": proc.stdout[-2000:] if proc.stdout else "",
            }

        stdout_lines = [l.strip() for l in proc.stdout.strip().split("\n") if l.strip()]
        json_output = None
        for line in reversed(stdout_lines):
            try:
                json_output = json.loads(line)
                break
            except json.JSONDecodeError:
                continue

        if json_output is None:
            return {"success": False, "error": "无法解析 JSON", "stdout": proc.stdout[-2000:]}

        return {"success": True, "metrics": json_output.get("metrics", {}), "trades": json_output.get("trades", []), "params": json_output.get("params", {}), "daily_nav": json_output.get("daily_nav", [])}

    except subprocess.TimeoutExpired:
        return {"success": False, "error": "回测执行超时（120秒）"}
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        try:
            os.unlink(tmp_script)
        except OSError:
            pass
