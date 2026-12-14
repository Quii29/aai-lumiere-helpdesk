"""Run sample customer queries against the Lumière helpdesk agent and save the trace."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

from lumiere.agent import AgentRunResult, run_helpdesk_agent
from lumiere.config import REPO_ROOT, create_chat_model, load_llm_settings

SAMPLE_QUERIES: tuple[str, ...] = (
    "Chào Lumière, kiểm tra giúp mình đơn hàng LUM-1002 đặt bằng số 0909123456 đang ở đâu rồi ạ?",
    "Shop ơi cho mình hỏi đôi Sneaker Lumière Blanc màu trắng size 42 còn hàng không?",
    "Kiểm tra giúp mình đơn LUM-9999 xem giao chưa, với lại áo sơ mi Linen Crème size M còn hàng không shop?",
)

DEFAULT_OUTPUT_PATH = REPO_ROOT / "runs" / "buoi1.txt"


def format_run_report(
    results: list[AgentRunResult],
    *,
    model_name: str,
    budget: int,
) -> str:
    """Format agent execution traces and final answers into a readable UTF-8 report."""
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    lines: list[str] = [
        "=" * 78,
        "LUMIÈRE HELPDESK AGENT — SAMPLE RUN REPORT",
        f"Timestamp : {timestamp}",
        f"Model     : {model_name}",
        f"Budget    : {budget} steps",
        "=" * 78,
    ]

    for index, result in enumerate(results, start=1):
        lines.extend(
            [
                "",
                f"[CASE {index}/{len(results)}]",
                f"Customer Query: {result.user_query}",
                "Intent JSON   : "
                + json.dumps(result.classification.model_dump(), ensure_ascii=False),
                "Trace:",
            ]
        )

        for step in result.trace:
            if not step.tool_calls:
                lines.append(f"  - Step {step.step}: final response generated (no tool call)")
                continue
            for call in step.tool_calls:
                args_json = json.dumps(call.args, ensure_ascii=False)
                obs_json = json.dumps(call.observation, ensure_ascii=False)
                lines.append(f"  - Step {step.step} -> {call.tool_name}({args_json})")
                lines.append(f"    Observation: {obs_json}")

        stop_line = f"Stop Reason   : {result.stop_reason} ({result.steps_used}/{result.budget} steps)"
        if result.stop_detail:
            stop_line += f" — {result.stop_detail}"
        lines.extend(
            [
                stop_line,
                "Final Answer:",
                result.final_answer,
                "-" * 78,
            ]
        )

    lines.append("")
    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 3 sample customer queries and save the execution report."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output report file path (default: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=6,
        help="Maximum agent steps per query (default: 6)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute sample queries and write the formatted output file."""
    args = _parse_args(argv)
    if args.budget < 1:
        print("Error: --budget must be at least 1.", file=sys.stderr)
        return 1

    try:
        settings = load_llm_settings(require_api_key=True)
        llm = create_chat_model()
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    results: list[AgentRunResult] = []
    for index, query in enumerate(SAMPLE_QUERIES, start=1):
        print(f"[{index}/{len(SAMPLE_QUERIES)}] Running query: {query}")
        result = run_helpdesk_agent(query, budget=args.budget, llm=llm)
        results.append(result)
        print(
            f"  -> Done: stop_reason={result.stop_reason}, "
            f"steps={result.steps_used}/{result.budget}"
        )

    output_path = args.output if args.output.is_absolute() else (REPO_ROOT / args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = format_run_report(results, model_name=settings.model, budget=args.budget)
    output_path.write_text(report, encoding="utf-8")

    print(f"\nSaved report to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
