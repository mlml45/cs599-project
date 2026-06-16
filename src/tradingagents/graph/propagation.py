# TradingAgents/graph/propagation.py

import re
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
from typing import Dict, Any
from tradingagents.agents.utils.agent_states import (
    AgentState,
    InvestDebateState,
    RiskDebateState,
)


def _detect_market_type(ticker: str) -> str:
    """根据股票代码检测市场类型：A股或美股"""
    if re.match(r'^\d{6}\.(SZ|SH)$', ticker, re.IGNORECASE):
        return "A_STOCK"
    return "US"


class Propagator:
    """Handles state initialization and propagation through the graph."""

    def __init__(self, max_recur_limit=100):
        """Initialize with configuration parameters."""
        self.max_recur_limit = max_recur_limit

    def _compute_target_date(self, trade_date: str, depth: int) -> str:
        """根据分析深度计算预测目标日期"""
        td = datetime.strptime(trade_date, "%Y-%m-%d")
        if depth >= 5:
            target = td + relativedelta(months=6)
        elif depth >= 3:
            target = td + relativedelta(months=3)
        else:
            target = td + relativedelta(months=1)
        return target.strftime("%Y-%m-%d")

    def create_initial_state(
        self, company_name: str, trade_date: str, depth: int = 1
    ) -> Dict[str, Any]:
        """Create the initial state for the agent graph."""
        target_date = self._compute_target_date(trade_date, depth)
        market_type = _detect_market_type(company_name)
        return {
            "messages": [("human", company_name)],
            "company_of_interest": company_name,
            "trade_date": str(trade_date),
            "target_prediction_date": target_date,
            "analysis_depth": depth,
            "market_type": market_type,
            "investment_debate_state": InvestDebateState(
                {"history": "", "current_response": "", "count": 0}
            ),
            "risk_debate_state": RiskDebateState(
                {
                    "history": "",
                    "current_risky_response": "",
                    "current_safe_response": "",
                    "current_neutral_response": "",
                    "count": 0,
                }
            ),
            "market_report": "",
            "fundamentals_report": "",
            "sentiment_report": "",
            "news_report": "",
        }

    def get_graph_args(self) -> Dict[str, Any]:
        """Get arguments for the graph invocation."""
        return {
            "stream_mode": "values",
            "config": {"recursion_limit": self.max_recur_limit},
        }
