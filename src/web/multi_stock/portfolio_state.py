"""State definitions for comparative portfolio analysis."""

from typing import TypedDict


class CrossStockAnalysisState(TypedDict, total=False):
    tickers: list[str]
    trade_date: str
    single_stock_results: dict
    industry_comparison_report: str
    quantitative_scores: str
    investment_ranking: str
    multi_debate_history: str
    debate_summary: str
    initial_portfolio_weights: str
    deterministic_scorecards: dict
    deterministic_raw_scores: dict
    deterministic_weights: dict
    risk_adjusted_weights: dict
    weights: dict
    portfolio_risk_report: str
    final_portfolio_plan: str
    adjusted_weights: dict
    final_report: str
