"""Loop detection guard for halting repetitive agent tool calls."""

from collections import Counter
import json
from typing import Any


def _canonical_json(payload: Any) -> str:
    """Serialize arbitrary payloads deterministically for equality checks."""
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)


class LoopDetector:
    """Detects repeated actions or identical consecutive tool observations."""

    def __init__(
        self,
        *,
        max_repeat_action: int = 3,
        max_repeat_observation: int = 3,
    ) -> None:
        if max_repeat_action < 2 or max_repeat_observation < 2:
            raise ValueError("Repeat thresholds must be at least 2.")
        self.max_repeat_action = max_repeat_action
        self.max_repeat_observation = max_repeat_observation
        self._action_counts: Counter[tuple[str, str]] = Counter()
        self._recent_observations: list[tuple[str, str]] = []

    def reset(self) -> None:
        """Clear recorded action and observation history."""
        self._action_counts.clear()
        self._recent_observations.clear()

    def record_and_check(
        self,
        tool_name: str,
        args: dict[str, Any],
        observation: Any,
    ) -> str | None:
        """Record a tool execution and return a stop reason if a loop is detected."""
        action_key = (tool_name, _canonical_json(args))
        self._action_counts[action_key] += 1
        if self._action_counts[action_key] >= self.max_repeat_action:
            return (
                f"Duplicate action detected: `{tool_name}` was called "
                f"{self._action_counts[action_key]} times with identical arguments."
            )

        obs_key = (tool_name, _canonical_json(observation))
        self._recent_observations.append(obs_key)
        window = self._recent_observations[-self.max_repeat_observation :]
        if len(window) == self.max_repeat_observation and len(set(window)) == 1:
            return (
                f"Duplicate observation detected: `{tool_name}` returned the same "
                f"result {self.max_repeat_observation} times consecutively."
            )

        return None
