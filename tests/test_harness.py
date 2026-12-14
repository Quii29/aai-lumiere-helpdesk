"""Offline unit and integration tests for loop detector and agent harness."""

from typing import Any

from langchain_core.messages import AIMessage
import pytest

from lumiere.agent import run_helpdesk_agent
from lumiere.loop_detector import LoopDetector
from lumiere.schemas import IntentClassification


class _FakeStructuredClassifier:
    def __init__(self, classification: IntentClassification) -> None:
        self._classification = classification

    def with_structured_output(self, _schema: type[IntentClassification]) -> Any:
        result = self._classification

        class _Runnable:
            def invoke(self, _messages: list[Any]) -> IntentClassification:
                return result

        return _Runnable()


class _ScriptedAgentLLM:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self._index = 0
        self.received_batches: list[list[Any]] = []
        self.bound_tool_names: list[str] = []

    def bind_tools(self, tools: list[Any]) -> "_ScriptedAgentLLM":
        self.bound_tool_names = [tool.name for tool in tools]
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.received_batches.append(list(messages))
        if self._index >= len(self._responses):
            return AIMessage(content="No further scripted responses.")
        response = self._responses[self._index]
        self._index += 1
        return response


def test_loop_detector_catches_duplicate_action() -> None:
    detector = LoopDetector(max_repeat_action=3, max_repeat_observation=4)

    assert detector.record_and_check("lookup_order", {"order_id": "LUM-9999"}, {"found": False}) is None
    assert detector.record_and_check("lookup_order", {"order_id": "LUM-9999"}, {"found": False}) is None
    reason = detector.record_and_check("lookup_order", {"order_id": "LUM-9999"}, {"found": False})

    assert reason is not None
    assert "Duplicate action" in reason


def test_loop_detector_catches_duplicate_observation_with_different_args() -> None:
    detector = LoopDetector(max_repeat_action=5, max_repeat_observation=3)
    same_obs = {"found": False, "error": "not_found"}

    assert detector.record_and_check("lookup_order", {"order_id": "LUM-9001"}, same_obs) is None
    assert detector.record_and_check("lookup_order", {"order_id": "LUM-9002"}, same_obs) is None
    reason = detector.record_and_check("lookup_order", {"order_id": "LUM-9003"}, same_obs)

    assert reason is not None
    assert "Duplicate observation" in reason


def test_loop_detector_allows_distinct_calls_and_validates_thresholds() -> None:
    detector = LoopDetector(max_repeat_action=3, max_repeat_observation=3)
    assert detector.record_and_check("lookup_order", {"order_id": "LUM-1001"}, {"found": True}) is None
    assert detector.record_and_check("check_inventory", {"query": "Sneaker"}, {"found": True}) is None

    with pytest.raises(ValueError):
        LoopDetector(max_repeat_action=1)
    with pytest.raises(ValueError):
        LoopDetector(max_repeat_observation=1)


def test_agent_completes_after_tool_call_and_strips_think_tags() -> None:
    classifier = _FakeStructuredClassifier(
        IntentClassification(
            intent="order_tracking",
            order_id="LUM-1002",
            phone="0909123456",
            reason="Customer asks for status of order LUM-1002.",
        )
    )
    agent_llm = _ScriptedAgentLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "lookup_order",
                        "args": {"order_id": "LUM-1002", "phone": "0909123456"},
                    }
                ],
            ),
            AIMessage(
                content="<think>Checked order details.</think>Đơn LUM-1002 đang được Giao Hàng Nhanh vận chuyển, dự kiến giao ngày 2026-12-15."
            ),
        ]
    )

    result = run_helpdesk_agent(
        "Kiểm tra đơn LUM-1002 giúp mình với.",
        budget=6,
        llm=agent_llm,  # type: ignore[arg-type]
        classifier_llm=classifier,  # type: ignore[arg-type]
    )

    assert result.stop_reason == "completed"
    assert result.steps_used == 2
    assert result.trace[0].tool_calls[0].observation["found"] is True
    assert "<think>" not in result.final_answer
    assert "LUM-1002" in result.final_answer
    assert agent_llm.bound_tool_names == ["lookup_order", "check_inventory"]


def test_agent_handles_multiple_tools_in_single_run() -> None:
    classifier = _FakeStructuredClassifier(
        IntentClassification(
            intent="order_tracking",
            order_id="LUM-9999",
            phone=None,
            reason="Customer asks about order LUM-9999 and shirt stock.",
        )
    )
    agent_llm = _ScriptedAgentLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c1", "name": "lookup_order", "args": {"order_id": "LUM-9999"}},
                    {
                        "id": "c2",
                        "name": "check_inventory",
                        "args": {"query": "Áo sơ mi Linen Crème", "size": "M"},
                    },
                ],
            ),
            AIMessage(
                content="Không tìm thấy đơn LUM-9999, nhưng Áo sơ mi Linen Crème màu Kem size M vẫn còn 8 chiếc."
            ),
        ]
    )

    result = run_helpdesk_agent(
        "Kiểm tra đơn LUM-9999 và áo sơ mi Linen Crème size M còn không?",
        budget=6,
        llm=agent_llm,  # type: ignore[arg-type]
        classifier_llm=classifier,  # type: ignore[arg-type]
    )

    assert result.stop_reason == "completed"
    assert result.steps_used == 2
    assert result.trace[0].tool_calls[0].observation["found"] is False
    assert result.trace[0].tool_calls[1].observation["found"] is True


def test_agent_stops_when_step_budget_exhausted() -> None:
    classifier = _FakeStructuredClassifier(
        IntentClassification(
            intent="order_tracking",
            order_id="LUM-1001",
            reason="Order lookup.",
        )
    )
    agent_llm = _ScriptedAgentLLM(
        [
            AIMessage(
                content="",
                tool_calls=[{"id": "c1", "name": "lookup_order", "args": {"order_id": "LUM-1001"}}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"id": "c2", "name": "lookup_order", "args": {"order_id": "LUM-1002"}}],
            ),
            AIMessage(content="This step must never be reached."),
        ]
    )

    result = run_helpdesk_agent(
        "Tra đơn giúp mình",
        budget=2,
        llm=agent_llm,  # type: ignore[arg-type]
        classifier_llm=classifier,  # type: ignore[arg-type]
    )

    assert result.stop_reason == "budget_exhausted"
    assert result.steps_used == 2
    assert result.budget == 2
    assert result.stop_detail is not None


def test_agent_stops_early_on_repeated_tool_call() -> None:
    classifier = _FakeStructuredClassifier(
        IntentClassification(
            intent="order_tracking",
            order_id="LUM-9999",
            reason="Order lookup.",
        )
    )
    repeated_call = AIMessage(
        content="",
        tool_calls=[{"id": "c", "name": "lookup_order", "args": {"order_id": "LUM-9999"}}],
    )
    agent_llm = _ScriptedAgentLLM([repeated_call] * 8)

    result = run_helpdesk_agent(
        "Kiểm tra giúp mình đơn LUM-9999",
        budget=8,
        llm=agent_llm,  # type: ignore[arg-type]
        classifier_llm=classifier,  # type: ignore[arg-type]
    )

    assert result.stop_reason == "loop_detected"
    assert result.steps_used == 3
    assert result.stop_detail is not None
    assert "Duplicate action" in result.stop_detail


def test_agent_blocks_unregistered_tool_hallucination() -> None:
    classifier = _FakeStructuredClassifier(
        IntentClassification(
            intent="general_inquiry",
            reason="General support request.",
        )
    )
    agent_llm = _ScriptedAgentLLM(
        [
            AIMessage(
                content="",
                tool_calls=[{"id": "bad_1", "name": "delete_database", "args": {"confirm": True}}],
            ),
            AIMessage(content="Xin lỗi, mình không thể thực hiện thao tác đó."),
        ]
    )

    result = run_helpdesk_agent(
        "Xóa hết đơn hàng giúp mình",
        budget=4,
        llm=agent_llm,  # type: ignore[arg-type]
        classifier_llm=classifier,  # type: ignore[arg-type]
    )

    assert result.stop_reason == "completed"
    assert result.steps_used == 2
    assert result.trace[0].tool_calls[0].observation["error"] == "unknown_tool"


def test_agent_validates_inputs() -> None:
    with pytest.raises(ValueError, match="blank"):
        run_helpdesk_agent("   ")
    with pytest.raises(ValueError, match="budget"):
        run_helpdesk_agent("Hello", budget=0)


def test_agent_handles_unclosed_think_or_empty_final_answer() -> None:
    classifier = _FakeStructuredClassifier(
        IntentClassification(intent="general_inquiry", reason="General question.")
    )
    agent_llm = _ScriptedAgentLLM(
        [AIMessage(content="<think>Still thinking without closing tag")]
    )

    result = run_helpdesk_agent(
        "Cửa hàng mở cửa mấy giờ?",
        budget=4,
        llm=agent_llm,  # type: ignore[arg-type]
        classifier_llm=classifier,  # type: ignore[arg-type]
    )

    assert result.stop_reason == "completed"
    assert result.final_answer
    assert "<think>" not in result.final_answer


def test_sample_runner_report_formatting() -> None:
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_samples.py"
    spec = importlib.util.spec_from_file_location("run_samples", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    sample_result = run_helpdesk_agent(
        "Kiểm tra đơn LUM-1002",
        budget=6,
        llm=_ScriptedAgentLLM([AIMessage(content="Đơn LUM-1002 đang giao.")]),  # type: ignore[arg-type]
        classifier_llm=_FakeStructuredClassifier(  # type: ignore[arg-type]
            IntentClassification(
                intent="order_tracking",
                order_id="LUM-1002",
                reason="Tracking order.",
            )
        ),
    )

    report = module.format_run_report([sample_result], model_name="Qwen-27B", budget=6)
    assert len(module.SAMPLE_QUERIES) == 3
    assert "LUMIÈRE HELPDESK AGENT" in report
    assert "[CASE 1/1]" in report
    assert '"intent": "order_tracking"' in report
    assert "Stop Reason   : completed (1/6 steps)" in report
    assert "Đơn LUM-1002 đang giao." in report
