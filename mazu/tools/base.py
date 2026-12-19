from dataclasses import dataclass
import json
from typing import Callable

DEFAULT_MAX_TOOL_OUTPUT_CHARS = 32_000
DEFAULT_MAX_TOOL_ROUNDS = 25
REPEATED_ERROR_THRESHOLD = 3


def truncate_tool_output(content: str, max_chars: int = DEFAULT_MAX_TOOL_OUTPUT_CHARS) -> str:
    """Keep head and tail of oversized tool output so command headers and final
    tracebacks/summaries survive without blowing up the conversation context.
    """
    if not isinstance(content, str) or len(content) <= max_chars:
        return content
    head_len = int(max_chars * 0.60)
    tail_len = max(0, max_chars - head_len - 120)
    omitted = len(content) - head_len - tail_len
    if omitted <= 0:
        return content
    head = content[:head_len].rstrip()
    tail = content[-tail_len:].lstrip() if tail_len else ""
    return (
        f"{head}\n\n"
        f"... [truncated {omitted} chars from middle of tool output] ...\n\n"
        f"{tail}"
    )


class ToolLoopGuard:
    """Per-turn safeguard against runaway tool loops and oversized tool outputs."""

    def __init__(
        self,
        max_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
        max_output_chars: int = DEFAULT_MAX_TOOL_OUTPUT_CHARS,
        repeated_error_threshold: int = REPEATED_ERROR_THRESHOLD,
    ) -> None:
        self.max_rounds = max_rounds
        self.max_output_chars = max_output_chars
        self.repeated_error_threshold = repeated_error_threshold
        self.rounds = 0
        self._last_error_sig: tuple[str, str, str] | None = None
        self._error_streak = 0

    def next_round_allowed(self) -> bool:
        if self.rounds >= self.max_rounds:
            return False
        self.rounds += 1
        return True

    def process_result(self, tool_name: str, tool_input: dict, content: str, is_error: bool) -> str:
        safe_content = truncate_tool_output(content, self.max_output_chars)
        if not is_error:
            self._last_error_sig = None
            self._error_streak = 0
            return safe_content
        try:
            input_sig = json.dumps(tool_input, sort_keys=True, default=str)[:400]
        except Exception:
            input_sig = str(tool_input)[:400]
        sig = (tool_name, input_sig, safe_content[:160])
        if sig == self._last_error_sig:
            self._error_streak += 1
        else:
            self._last_error_sig = sig
            self._error_streak = 1
        if self._error_streak >= self.repeated_error_threshold:
            safe_content += (
                f"\n[loop guard: this exact tool call has failed {self._error_streak} times in a row — "
                "try a different approach or explain the blocker to the user]"
            )
        return safe_content


@dataclass
class ToolResult:
    content: str
    is_error: bool = False


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    handler: Callable[[dict], ToolResult]
    destructive: bool = False

    def to_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }
