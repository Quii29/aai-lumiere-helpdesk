"""Offline unit tests for configuration, Pydantic intent schema, and classifier."""

from typing import Any

from langchain_core.messages import AIMessage
from pydantic import ValidationError
import pytest

from lumiere.config import DEFAULT_BASE_URL, DEFAULT_MODEL, load_llm_settings
from lumiere.schemas import IntentClassification, classify_intent


class _FakeStructuredRunnable:
    def __init__(self, output: Any) -> None:
        self._output = output

    def invoke(self, _messages: list[Any]) -> Any:
        return self._output


class _FakeStructuredLLM:
    def __init__(self, structured_output: Any) -> None:
        self._structured_output = structured_output

    def with_structured_output(self, _schema: type[IntentClassification]) -> _FakeStructuredRunnable:
        return _FakeStructuredRunnable(self._structured_output)


class _FakeFallbackLLM:
    def __init__(self, raw_content: str) -> None:
        self._raw_content = raw_content

    def with_structured_output(self, _schema: type[IntentClassification]) -> Any:
        raise NotImplementedError("Structured output unsupported by mock endpoint")

    def invoke(self, _messages: list[Any]) -> AIMessage:
        return AIMessage(content=self._raw_content)


def test_intent_schema_normalizes_entities() -> None:
    record = IntentClassification(
        intent="order_tracking",
        order_id="  #lum-1002 ",
        phone="0909-123 456",
        reason="  Customer asks for order shipping status.  ",
    )

    assert record.intent == "order_tracking"
    assert record.order_id == "LUM-1002"
    assert record.phone == "0909123456"
    assert record.reason == "Customer asks for order shipping status."


@pytest.mark.parametrize("raw_value", ["", "   ", "null", "None", "N/A", None])
def test_intent_schema_coerces_empty_entities_to_none(raw_value: str | None) -> None:
    record = IntentClassification(
        intent="general_inquiry",
        order_id=raw_value,
        phone=raw_value,
        reason="Customer asks about store opening hours.",
    )

    assert record.order_id is None
    assert record.phone is None


def test_intent_schema_preserves_leading_plus_in_phone() -> None:
    record = IntentClassification(
        intent="order_tracking",
        phone="+84 909 123 456",
        reason="Customer provided an international phone format.",
    )

    assert record.phone == "+84909123456"


def test_intent_schema_rejects_invalid_intent_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        IntentClassification(
            intent="unknown_intent",  # type: ignore[arg-type]
            reason="Invalid intent test.",
        )

    with pytest.raises(ValidationError):
        IntentClassification(
            intent="inventory_check",
            reason="Checking stock.",
            extra_field="not_allowed",  # type: ignore[call-arg]
        )


def test_load_llm_settings_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("lumiere.config.load_dotenv", lambda *_args, **_kwargs: False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        load_llm_settings(require_api_key=True)

    monkeypatch.setenv("OPENAI_API_KEY", "your_api_key_here")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        load_llm_settings(require_api_key=True)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-123")
    settings = load_llm_settings(require_api_key=True)
    assert settings.base_url == DEFAULT_BASE_URL
    assert settings.model == DEFAULT_MODEL
    assert settings.api_key == "sk-test-123"


def test_classify_intent_primary_structured_path() -> None:
    expected = IntentClassification(
        intent="order_tracking",
        order_id="LUM-1002",
        phone="0909123456",
        reason="Customer wants to track order LUM-1002.",
    )
    fake_llm = _FakeStructuredLLM(expected)

    result = classify_intent(
        "Kiem tra giup minh don lum-1002 sdt 0909-123-456",
        llm=fake_llm,  # type: ignore[arg-type]
    )

    assert result == expected


def test_classify_intent_fallback_parses_think_and_fenced_json() -> None:
    raw = """<think>
The user is asking whether size 42 of Sneaker Lumiere Blanc is in stock.
</think>
```json
{
  "intent": "inventory_check",
  "order_id": "null",
  "phone": "",
  "reason": "Customer asks about stock availability for Sneaker Lumiere Blanc size 42."
}
```"""
    fake_llm = _FakeFallbackLLM(raw)

    result = classify_intent(
        "Sneaker Lumiere Blanc size 42 con hang khong shop?",
        llm=fake_llm,  # type: ignore[arg-type]
    )

    assert result.intent == "inventory_check"
    assert result.order_id is None
    assert result.phone is None


def test_classify_intent_rejects_blank_message() -> None:
    with pytest.raises(ValueError, match="blank"):
        classify_intent("   ", llm=_FakeFallbackLLM("{}"))  # type: ignore[arg-type]
