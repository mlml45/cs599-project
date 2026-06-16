import json
import re

from langchain_openai import ChatOpenAI


class SignalProcessor:
    """Processes trading signals to extract actionable decisions."""

    def __init__(self, quick_thinking_llm: ChatOpenAI):
        """Initialize with an LLM for processing."""
        self.quick_thinking_llm = quick_thinking_llm

    def process_signal(self, full_signal: str) -> str:
        """
        Process a full trading signal to extract the core decision.

        Tries to parse structured JSON first (action field),
        falls back to LLM extraction.

        Args:
            full_signal: Complete trading signal text

        Returns:
            Signal string: BUY/SELL/HOLD (single stock) or bullish/bearish/neutral (portfolio)
        """
        action = self._extract_action_from_json(full_signal)
        if action:
            return action

        # Fallback: LLM extraction
        messages = [
            (
                "system",
                "You are an efficient assistant. Extract the investment decision from this text. "
                "Look for: BUY/买入→BUY, SELL/卖出→SELL, HOLD/持有→HOLD. "
                "Also support: bullish→BUY, bearish→SELL, neutral→HOLD. "
                "Output only one word: BUY, SELL, or HOLD.",
            ),
            ("human", full_signal),
        ]

        return self.quick_thinking_llm.invoke(messages).content.strip().upper()

    @staticmethod
    def _extract_action_from_json(text: str) -> str | None:
        """Try to extract action from the last JSON block in the text."""
        if not text:
            return None

        matches = re.findall(r"```json\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE)
        if not matches:
            matches = re.findall(r"\{[^{}]*\"action\"\s*:\s*\"[^\"]+\"[^{}]*\}", text)
            if not matches:
                return None

        candidate = matches[-1] if matches else None
        if not candidate:
            return None

        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            return None

        action = data.get("action", "").upper()
        if action in ("BUY", "SELL", "HOLD"):
            return action

        # Portfolio direction mapping
        direction = data.get("direction", "").lower()
        direction_map = {"bullish": "BUY", "bearish": "SELL", "neutral": "HOLD"}
        return direction_map.get(direction)
