"""Deterministic portfolio weighting utilities.

The current design keeps the score model simple:
- Market analysis already includes technical and alpha signals.
- Portfolio scoring uses four analyst dimensions only:
  market, news, sentiment, fundamentals.
- Temperature is the only knob used to create multiple weight schemes.
"""

from __future__ import annotations

import math
import re
from typing import Any


ANALYST_FIELDS = (
    ("market_report", "market"),
    ("news_report", "news"),
    ("sentiment_report", "sentiment"),
    ("fundamentals_report", "fundamentals"),
)

DEFAULT_COMPONENT_WEIGHTS = {
    "market": 0.30,
    "news": 0.15,
    "sentiment": 0.15,
    "fundamentals": 0.40,
}

DEFAULT_SIGNAL_MAP = {
    "BUY": 1.0,
    "HOLD": 0.0,
    "SELL": -1.0,
}

DEFAULT_TEMPERATURE_GRID = (0.7, 1.0, 1.3)


def build_scorecards(
    tickers: list[str],
    single_stock_results: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Build analyst scorecards for all tickers."""
    return {
        ticker: build_stock_scorecard(ticker, single_stock_results.get(ticker, {}))
        for ticker in tickers
    }


def build_weighting_payload(
    tickers: list[str],
    single_stock_results: dict[str, Any],
    max_weight: float = 0.55,
    min_weight: float = 0.02,
    temperature: float = 1.0,
    risk_shrink: float = 0.15,
    scorecards: dict[str, dict[str, Any]] | None = None,
    analyst_scores: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Build deterministic scores and weights from single-stock outputs."""
    scorecards = scorecards or build_scorecards(tickers, single_stock_results)
    # 优先使用外部传入的分析师平均分，否则用 scorecard 的 final_score
    if analyst_scores:
        raw_scores = {t: float(analyst_scores.get(t, scorecards[t]["final_score"])) for t in tickers}
    else:
        raw_scores = {ticker: item["final_score"] for ticker, item in scorecards.items()}
    weights = scores_to_weights(
        raw_scores,
        tickers,
        temperature=temperature,
        max_weight=max_weight,
        min_weight=min_weight,
    )
    risk_adjusted = apply_risk_shrinkage(
        scorecards,
        weights,
        tickers,
        max_weight=max_weight,
        min_weight=min_weight,
        shrink=risk_shrink,
    )

    return {
        "scorecards": scorecards,
        "raw_scores": raw_scores,
        "weights": weights,
        "risk_adjusted_weights": risk_adjusted,
        "parameters": {
            "max_weight": max_weight,
            "min_weight": min_weight,
            "temperature": temperature,
            "risk_shrink": risk_shrink,
        },
    }


def build_temperature_grid(
    center_temperature: float,
    step: float = 0.3,
    min_temperature: float = 0.3,
) -> list[float]:
    """Build three temperature candidates around a center value."""
    center = max(float(center_temperature or 1.0), min_temperature)
    lower = max(min_temperature, round(center - step, 2))
    upper = round(center + step, 2)
    grid = [lower, round(center, 2), upper]

    deduped: list[float] = []
    for value in grid:
        if value not in deduped:
            deduped.append(value)
    return deduped


def build_temperature_weight_candidates(
    tickers: list[str],
    single_stock_results: dict[str, Any],
    center_temperature: float = 1.0,
    max_weight: float = 0.55,
    min_weight: float = 0.02,
    risk_shrink: float = 0.15,
    analyst_scores: dict[str, float] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build three temperature-based candidate payloads."""
    scorecards = build_scorecards(tickers, single_stock_results)
    candidates: dict[str, dict[str, Any]] = {}
    for temperature in build_temperature_grid(center_temperature):
        name = temperature_strategy_name(temperature)
        candidates[name] = build_weighting_payload(
            tickers,
            single_stock_results,
            max_weight=max_weight,
            min_weight=min_weight,
            temperature=temperature,
            risk_shrink=risk_shrink,
            scorecards=scorecards,
            analyst_scores=analyst_scores,
        )
        candidates[name]["name"] = name
        candidates[name]["label"] = temperature_strategy_label(temperature)
    return candidates


def temperature_strategy_name(temperature: float) -> str:
    return f"temp_{temperature:.2f}"


def temperature_strategy_label(temperature: float) -> str:
    return f"Temperature {temperature:.2f}"


def build_stock_scorecard(
    ticker: str,
    result: dict[str, Any],
) -> dict[str, Any]:
    """Build a scorecard using four analyst dimensions only."""
    final_state = result.get("final_state", {}) or {}
    signal = str(result.get("signal", "HOLD")).upper()

    component_scores: dict[str, float] = {}
    component_confidences: dict[str, float] = {}
    bullish_components = 0
    bearish_components = 0

    for field_name, component_name in ANALYST_FIELDS:
        report = str(final_state.get(field_name, "") or "")
        numeric_score = extract_report_score(report)
        direction = infer_direction_from_report(report)
        confidence = min(1.0, 0.15 + abs(numeric_score - 5.0) / 3.5)
        component_scores[component_name] = numeric_score
        component_confidences[component_name] = confidence
        if direction > 0:
            bullish_components += 1
        elif direction < 0:
            bearish_components += 1

    weighted_score = sum(
        component_scores[name] * DEFAULT_COMPONENT_WEIGHTS[name]
        for name in DEFAULT_COMPONENT_WEIGHTS
    )
    consensus_strength = abs(bullish_components - bearish_components) / max(len(ANALYST_FIELDS), 1)
    disagreement_penalty = min(bullish_components, bearish_components) / max(len(ANALYST_FIELDS), 1)
    average_confidence = sum(component_confidences.values()) / max(len(component_confidences), 1)
    signal_bias = DEFAULT_SIGNAL_MAP.get(signal, 0.0)

    final_score = (
        1.15 * (weighted_score - 5.0)
        + 0.80 * consensus_strength
        - 0.55 * disagreement_penalty
        + 0.35 * (average_confidence - 0.5)
        + 0.55 * signal_bias
    )

    return {
        "ticker": ticker,
        "signal": signal,
        "component_scores": component_scores,
        "component_confidences": component_confidences,
        "weighted_analyst_score": round(weighted_score, 4),
        "consensus_strength": round(consensus_strength, 4),
        "disagreement_penalty": round(disagreement_penalty, 4),
        "average_confidence": round(average_confidence, 4),
        "signal_bias": round(signal_bias, 4),
        "final_score": round(final_score, 4),
    }


def extract_report_score(report: str) -> float:
    """Extract a 1-10 score from an analyst report, defaulting to neutral."""
    patterns = [
        r"评分\s*[:：]\s*(\d+(?:\.\d+)?)",
        r"评\s*分\s*(\d+(?:\.\d+)?)\s*分",
        r"score\s*[:：]\s*(\d+(?:\.\d+)?)",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, report, flags=re.IGNORECASE)
        for raw in reversed(matches):
            value = float(raw)
            if 1.0 <= value <= 10.0:
                return value
    return 5.0


def infer_direction_from_report(report: str) -> int:
    upper = report.upper()
    positive_hits = sum(
        1
        for token in ("BUY", "看多", "偏多", "乐观", "优秀", "突破", "强势")
        if token in upper or token in report
    )
    negative_hits = sum(
        1
        for token in ("SELL", "看空", "偏空", "悲观", "较差", "跌破", "走弱")
        if token in upper or token in report
    )
    if positive_hits > negative_hits:
        return 1
    if negative_hits > positive_hits:
        return -1
    return 0


def extract_report_score(report: str) -> float:
    """Extract a 1-10 score from an analyst report, defaulting to neutral."""
    text = str(report or "")
    if not text.strip():
        return 5.0

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in reversed(lines):
        lowered = line.lower()
        if "评分" not in line and "分数" not in line and "score" not in lowered:
            continue
        match = re.search(r"([0-9]+(?:\.[0-9]+)?)", line)
        if match:
            value = float(match.group(1))
            if 1.0 <= value <= 10.0:
                return value

    matches = re.findall(r"([0-9]+(?:\.[0-9]+)?)", text)
    for raw in reversed(matches):
        value = float(raw)
        if 1.0 <= value <= 10.0:
            return value
    return 5.0


def infer_direction_from_report(report: str) -> int:
    text = str(report or "")
    upper = text.upper()
    positive_hits = sum(
        1
        for token in ("BUY", "看多", "偏多", "乐观", "优秀", "突破", "强势", "增持", "买入")
        if token in upper or token in text
    )
    negative_hits = sum(
        1
        for token in ("SELL", "看空", "偏空", "悲观", "较差", "跌破", "转弱", "减持", "卖出")
        if token in upper or token in text
    )
    if positive_hits > negative_hits:
        return 1
    if negative_hits > positive_hits:
        return -1
    return 0


def scores_to_weights(
    scores: dict[str, float],
    tickers: list[str],
    temperature: float,
    max_weight: float,
    min_weight: float,
) -> dict[str, float]:
    """Convert scores to weights with a temperature-controlled softmax."""
    if not tickers:
        return {}

    temp = max(float(temperature), 1e-6)
    span = max(len(tickers) - 1, 1)
    logits = {
        ticker: float(scores.get(ticker, 0.0)) + 0.02 * (len(tickers) - idx - 1) / span
        for idx, ticker in enumerate(tickers)
    }
    max_logit = max(logits.values())

    exps = {
        ticker: math.exp((logits[ticker] - max_logit) / temp)
        for ticker in tickers
    }
    total = sum(exps.values())
    raw_weights = {
        ticker: (exps[ticker] / total) if total > 0 else 0.0
        for ticker in tickers
    }
    return enforce_weight_bounds(
        raw_weights,
        tickers,
        max_weight=max_weight,
        min_weight=min_weight,
    )


def apply_risk_shrinkage(
    scorecards: dict[str, dict[str, Any]],
    weights: dict[str, float],
    tickers: list[str],
    max_weight: float,
    min_weight: float,
    shrink: float = 0.15,
) -> dict[str, float]:
    """Apply light risk shrinkage so alpha is preserved."""
    adjusted = {}
    for ticker in tickers:
        scorecard = scorecards[ticker]
        risk_penalty = (
            0.60 * scorecard["disagreement_penalty"]
            + 0.40 * max(0.0, 0.70 - scorecard["average_confidence"])
        )
        multiplier = max(0.82, 1.0 - shrink * risk_penalty)
        adjusted[ticker] = weights.get(ticker, 0.0) * multiplier

        if scorecard["signal"] == "SELL":
            adjusted[ticker] *= 0.20
        elif scorecard["signal"] == "HOLD":
            adjusted[ticker] *= 0.95

    return enforce_weight_bounds(
        adjusted,
        tickers,
        max_weight=max_weight,
        min_weight=min_weight,
    )


def enforce_weight_bounds(
    weights: dict[str, float],
    tickers: list[str],
    max_weight: float,
    min_weight: float,
) -> dict[str, float]:
    """Apply hard bounds while preserving relative ranking as much as possible."""
    if not tickers:
        return {}

    cleaned = {ticker: max(0.0, float(weights.get(ticker, 0.0))) for ticker in tickers}
    ranked = sorted(tickers, key=lambda name: cleaned[name], reverse=True)
    n = len(tickers)
    if n == 1:
        return {tickers[0]: 1.0}

    floor = min(max(min_weight, 0.0), 0.8 / n)
    if floor * n >= 1.0:
        equal = 1.0 / n
        return {ticker: round(equal, 6) for ticker in tickers}

    active = list(tickers)
    result = {ticker: floor for ticker in tickers}
    extra_mass = 1.0 - floor * n
    score_total = sum(cleaned[ticker] for ticker in tickers)

    while active:
        if extra_mass <= 1e-12:
            break

        if score_total <= 0:
            share = extra_mass / len(active)
            proposed = {ticker: share for ticker in active}
        else:
            proposed = {
                ticker: extra_mass * cleaned[ticker] / score_total
                for ticker in active
            }

        overflow = [ticker for ticker in active if floor + proposed[ticker] > max_weight]
        if not overflow:
            for ticker in active:
                result[ticker] += proposed[ticker]
            break

        for ticker in overflow:
            cap_extra = max_weight - floor
            result[ticker] += cap_extra
            extra_mass -= cap_extra
            score_total -= cleaned[ticker]
            active.remove(ticker)

    if active and extra_mass > 1e-12:
        if score_total <= 0:
            share = extra_mass / len(active)
            for ticker in active:
                result[ticker] += share
        else:
            active_total = sum(cleaned[ticker] for ticker in active)
            if active_total <= 0:
                share = extra_mass / len(active)
                for ticker in active:
                    result[ticker] += share
            else:
                for ticker in active:
                    result[ticker] += extra_mass * cleaned[ticker] / active_total

    total = sum(result.values())
    if total <= 0:
        equal = 1.0 / n
        return {ticker: round(equal, 6) for ticker in tickers}
    result = {ticker: max(0.0, value) / total for ticker, value in result.items()}
    return {ticker: round(result[ticker], 6) for ticker in tickers}


def _normalize(weights: dict[str, float]) -> dict[str, float]:
    total = sum(max(0.0, value) for value in weights.values())
    if total <= 0:
        names = list(weights.keys())
        equal = 1.0 / max(len(names), 1)
        return {name: equal for name in names}
    return {name: max(0.0, value) / total for name, value in weights.items()}
