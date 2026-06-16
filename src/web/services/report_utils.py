"""Helpers for tagging analysis reports with model metadata."""

from __future__ import annotations


def normalize_model_name(model_name: str | None) -> str:
    return (model_name or "").strip()


def format_model_header(model_name: str | None = None) -> str:
    name = normalize_model_name(model_name)
    if not name:
        return ""
    return f"## 分析模型\n- 模型名称: {name}\n\n"


def prepend_model_header(text: str | None, model_name: str | None = None) -> str:
    body = text or ""
    header = format_model_header(model_name)
    if not header or body.startswith("## 分析模型"):
        return body
    return f"{header}{body}"
