"""LLM 调用重试工具。"""

import logging
import time
from typing import Any


logger = logging.getLogger(__name__)


RETRYABLE_TOKENS = (
    "error code: 522",
    "connection timed out",
    "connection_timeout",
    "timed out",
    "read timeout",
    "rate limit",
    "error code: 429",
    "error code: 503",
    "error code: 504",
    "temporarily unavailable",
    "server is overloaded",
)


def is_retryable_llm_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(token in message for token in RETRYABLE_TOKENS)


def invoke_with_retry(
    llm: Any,
    prompt: Any,
    *,
    max_attempts: int = 3,
    base_delay_seconds: float = 2.0,
) -> Any:
    last_exc = None
    for attempt in range(1, max_attempts + 1):
        try:
            return llm.invoke(prompt)
        except Exception as exc:
            last_exc = exc
            if attempt >= max_attempts or not is_retryable_llm_error(exc):
                raise
            delay = base_delay_seconds * attempt
            logger.warning(
                "LLM invoke failed with retryable error on attempt %s/%s: %s; retrying in %.1fs",
                attempt,
                max_attempts,
                exc,
                delay,
            )
            time.sleep(delay)
    raise last_exc
