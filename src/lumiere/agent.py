"""Harness-controlled agent loop with step budget, tool whitelist, and loop detection."""

import json
import re
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from lumiere.config import create_chat_model
from lumiere.loop_detector import LoopDetector
from lumiere.schemas import IntentClassification, classify_intent
from lumiere.tools import READ_ONLY_TOOLS

StopReason = Literal["completed", "loop_detected", "budget_exhausted"]

AGENT_SYSTEM_PROMPT = """You are a polite, accurate customer support assistant for Lumière, a fashion and footwear store.

Operating rules:
1. Reply in natural, polite Vietnamese.
2. Never fabricate order statuses, delivery dates, prices, or stock counts. Always use the provided tools (`lookup_order`, `check_inventory`) when order or inventory facts are needed.
3. If a tool returns `found: false` or reports an error, do NOT retry with the same parameters; clearly inform the customer and ask for verified details or offer human staff support.
4. For requests outside read-only lookup scope (such as processing returns, creating complaint tickets, or general policies not covered by tools), answer concisely and offer to connect the customer with Lumière staff."""

_LOOP_HANDOFF_MESSAGE = (
    "Xin lỗi quý khách, hệ thống đang gặp tình trạng tra cứu lặp lại mà chưa có thông tin mới. "
    "Yêu cầu của quý khách đã được ghi nhận để nhân viên Lumière hỗ trợ trực tiếp ngay."
)

_BUDGET_HANDOFF_MESSAGE = (
    "Xin lỗi quý khách, hệ thống đã chạm giới hạn số bước xử lý cho lượt hỏi này. "
    "Vui lòng để lại thông tin hoặc chờ nhân viên Lumière hỗ trợ trực tiếp."
)

_EMPTY_ANSWER_FALLBACK = (
    "Xin lỗi quý khách, hệ thống chưa tạo được nội dung phản hồi phù hợp. "
    "Vui lòng thử lại hoặc liên hệ nhân viên Lumière để được hỗ trợ trực tiếp."
)


class ToolCallTrace(BaseModel):
    """Structured log entry for a single tool invocation."""

    tool_name: str
    args: dict[str, Any]
    observation: dict[str, Any]


class StepTrace(BaseModel):
    """Structured log entry for a single iteration of the agent loop."""

    step: int
    assistant_content: str
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)


class AgentRunResult(BaseModel):
    """Final output and execution trace of a helpdesk agent run."""

    user_query: str
    classification: IntentClassification
    final_answer: str
    stop_reason: StopReason
    stop_detail: str | None = None
    steps_used: int
    budget: int
    trace: list[StepTrace] = Field(default_factory=list)


def _strip_reasoning_tags(text: str) -> str:
    """Remove `<think>...</think>` blocks (including unclosed tails) emitted by reasoning models."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL)
    return cleaned.strip()


def _coerce_content(content: Any) -> str:
    """Normalize LangChain message content into plain text."""
    if content is None:
        return ""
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


def _execute_tool_call(
    tool_name: str,
    args: dict[str, Any],
    tools_by_name: dict[str, BaseTool],
) -> dict[str, Any]:
    """Validate tool name against the whitelist and execute safely."""
    tool = tools_by_name.get(tool_name)
    if tool is None:
        return {
            "found": False,
            "error": "unknown_tool",
            "message": (
                f"Tool `{tool_name}` is not permitted. Available tools: "
                f"{', '.join(sorted(tools_by_name))}."
            ),
        }

    try:
        output = tool.invoke(args)
    except Exception as exc:
        return {
            "found": False,
            "error": "tool_execution_error",
            "message": f"Failed to execute `{tool_name}`: {exc}",
        }

    if isinstance(output, dict):
        return output
    return {"result": output}


def run_helpdesk_agent(
    user_query: str,
    *,
    budget: int = 6,
    llm: BaseChatModel | None = None,
    classifier_llm: BaseChatModel | None = None,
    detector: LoopDetector | None = None,
    tools: list[BaseTool] | None = None,
) -> AgentRunResult:
    """Run the Lumière helpdesk agent loop under step-budget and loop controls."""
    if not user_query or not user_query.strip():
        raise ValueError("user_query must not be blank.")
    if budget < 1:
        raise ValueError("budget must be at least 1.")

    cleaned_query = user_query.strip()
    model = llm if llm is not None else create_chat_model()
    intent_model = classifier_llm if classifier_llm is not None else model
    active_tools = list(tools) if tools is not None else list(READ_ONLY_TOOLS)
    tools_by_name = {tool_item.name: tool_item for tool_item in active_tools}
    loop_detector = detector if detector is not None else LoopDetector()

    classification = classify_intent(cleaned_query, llm=intent_model)

    context_instruction = (
        f"{AGENT_SYSTEM_PROMPT}\n\n"
        f"Pre-classified intent JSON:\n{classification.model_dump_json()}"
    )
    messages: list[BaseMessage] = [
        SystemMessage(content=context_instruction),
        HumanMessage(content=cleaned_query),
    ]

    model_with_tools = model.bind_tools(active_tools)
    trace: list[StepTrace] = []

    for step in range(1, budget + 1):
        ai_message = model_with_tools.invoke(messages)
        messages.append(ai_message)

        assistant_text = _strip_reasoning_tags(
            _coerce_content(getattr(ai_message, "content", ""))
        )
        raw_tool_calls = getattr(ai_message, "tool_calls", None) or []

        if not raw_tool_calls:
            final_text = assistant_text or _EMPTY_ANSWER_FALLBACK
            trace.append(StepTrace(step=step, assistant_content=final_text))
            return AgentRunResult(
                user_query=cleaned_query,
                classification=classification,
                final_answer=final_text,
                stop_reason="completed",
                steps_used=step,
                budget=budget,
                trace=trace,
            )

        step_tool_traces: list[ToolCallTrace] = []
        for idx, call in enumerate(raw_tool_calls):
            tool_name = str(call.get("name", ""))
            raw_args = call.get("args")
            args: dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
            call_id = str(call.get("id") or f"call_{step}_{idx}")

            observation = _execute_tool_call(tool_name, args, tools_by_name)
            step_tool_traces.append(
                ToolCallTrace(
                    tool_name=tool_name,
                    args=args,
                    observation=observation,
                )
            )
            messages.append(
                ToolMessage(
                    content=json.dumps(observation, ensure_ascii=False),
                    tool_call_id=call_id,
                )
            )

            loop_reason = loop_detector.record_and_check(tool_name, args, observation)
            if loop_reason is not None:
                trace.append(
                    StepTrace(
                        step=step,
                        assistant_content=assistant_text,
                        tool_calls=step_tool_traces,
                    )
                )
                return AgentRunResult(
                    user_query=cleaned_query,
                    classification=classification,
                    final_answer=_LOOP_HANDOFF_MESSAGE,
                    stop_reason="loop_detected",
                    stop_detail=loop_reason,
                    steps_used=step,
                    budget=budget,
                    trace=trace,
                )

        trace.append(
            StepTrace(
                step=step,
                assistant_content=assistant_text,
                tool_calls=step_tool_traces,
            )
        )

    return AgentRunResult(
        user_query=cleaned_query,
        classification=classification,
        final_answer=_BUDGET_HANDOFF_MESSAGE,
        stop_reason="budget_exhausted",
        stop_detail=f"Reached step budget ({budget}) without a final answer.",
        steps_used=budget,
        budget=budget,
        trace=trace,
    )
