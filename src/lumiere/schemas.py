"""Pydantic schemas and classifier for customer intent extraction."""

import json
import re
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field, field_validator

from lumiere.config import create_chat_model

IntentType = Literal[
    "order_tracking",
    "inventory_check",
    "return_exchange",
    "complaint_ticket",
    "general_inquiry",
]

INTENT_SYSTEM_PROMPT = """You are an intent classifier for Lumiere, a fashion and footwear store.
Classify the customer's message into exactly one `intent`:
- `order_tracking`: checking order status, shipping carrier, or delivery ETA.
- `inventory_check`: checking product stock availability by name, SKU, size, or color.
- `return_exchange`: asking about return/exchange policy, size exchange, or refunds.
- `complaint_ticket`: reporting order issues (wrong item, missing item, defect) or requesting a support ticket.
- `general_inquiry`: asking about opening hours, store address, sizing guides, or promotions.

Extraction rules:
- Extract `order_id` only if explicitly stated (e.g., `LUM-1002`), otherwise return `null`.
- Extract `phone` only if explicitly stated, otherwise return `null`.
- Never invent or guess missing `order_id` or `phone`.
- Provide a concise one-sentence `reason` explaining the classification."""

_JSON_FALLBACK_INSTRUCTION = (
    "Respond ONLY with a valid JSON object matching keys: "
    '{"intent": string, "order_id": string | null, "phone": string | null, "reason": string}.'
)
_NULL_LITERALS = {"", "null", "none", "n/a"}


class IntentClassification(BaseModel):
    """Structured representation of a customer's request intent and entities."""

    model_config = ConfigDict(extra="forbid")

    intent: IntentType = Field(
        description="Primary category of the customer's request."
    )
    order_id: str | None = Field(
        default=None,
        description="Extracted order identifier (e.g., LUM-1002), or None if omitted.",
    )
    phone: str | None = Field(
        default=None,
        description="Extracted customer phone number, or None if omitted.",
    )
    reason: str = Field(
        ...,
        min_length=1,
        description="Concise one-sentence justification for the chosen intent.",
    )

    @field_validator("order_id", mode="before")
    @classmethod
    def _normalize_order_id(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip().lstrip("#").strip()
        if cleaned.lower() in _NULL_LITERALS or not cleaned:
            return None
        return cleaned.upper()

    @field_validator("phone", mode="before")
    @classmethod
    def _normalize_phone(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        if cleaned.lower() in _NULL_LITERALS:
            return None
        has_leading_plus = cleaned.startswith("+")
        digits = re.sub(r"\D", "", cleaned)
        if not digits:
            return None
        return f"+{digits}" if has_leading_plus else digits

    @field_validator("reason", mode="before")
    @classmethod
    def _strip_reason(cls, value: Any) -> str:
        if value is None:
            raise ValueError("reason must not be None")
        return str(value).strip()


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse the first JSON object from raw model text."""
    # Remove reasoning tags emitted by some open-weight models before parsing JSON.
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()

    fence_match = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE
    )
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end < start:
            raise ValueError("No JSON object found in model response.")
        cleaned = cleaned[start : end + 1]

    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Parsed JSON payload must be an object.")
    return parsed


def _coerce_message_text(content: Any) -> str:
    """Normalize LangChain message content (string or content blocks) into text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return str(content)


def classify_intent(
    user_message: str, llm: BaseChatModel | None = None
) -> IntentClassification:
    """Classify a customer message into `IntentClassification` using structured output."""
    if not user_message or not user_message.strip():
        raise ValueError("user_message must not be blank.")

    model = llm if llm is not None else create_chat_model()
    messages = [
        SystemMessage(content=INTENT_SYSTEM_PROMPT),
        HumanMessage(content=user_message.strip()),
    ]

    try:
        structured_llm = model.with_structured_output(IntentClassification)
        result = structured_llm.invoke(messages)
        if isinstance(result, IntentClassification):
            return result
        if isinstance(result, dict):
            return IntentClassification.model_validate(result)
        return IntentClassification.model_validate(
            _extract_json_object(_coerce_message_text(result))
        )
    except Exception:
        # Fallback for endpoints or test doubles that do not support strict schema mode.
        fallback_messages = [
            SystemMessage(content=f"{INTENT_SYSTEM_PROMPT}\n\n{_JSON_FALLBACK_INSTRUCTION}"),
            HumanMessage(content=user_message.strip()),
        ]
        response = model.invoke(fallback_messages)
        raw_text = _coerce_message_text(getattr(response, "content", response))
        return IntentClassification.model_validate(_extract_json_object(raw_text))
