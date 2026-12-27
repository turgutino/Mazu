"""Isolated, read-only research sub-agent tool (`research_codebase`).

When the main agent needs to investigate a broad question across many files
(e.g. "how does authentication flow across routes?"), doing 8-10 file reads
directly in the main conversation bloats the main context window and drives up
every subsequent turn's input cost.

`research_codebase` runs a short, bounded (max 6 rounds), read-only sub-loop
using the same provider's cheap tier model (`CHEAP_MODEL_BY_PROVIDER`) with
only `read_file`, `search_files`, `list_dir`, and `glob_files` (never
destructive tools, never recursive `research_codebase`). Raw file contents stay
inside the disposable sub-conversation; only a concise, path-and-line-cited
summary is returned to the main agent.
"""

from pathlib import Path
from typing import TYPE_CHECKING

from mazu.llm.client import _split_model, default_model, extract_cost_tokens, run_turn
from mazu.llm.pricing import estimate_cost
from mazu.memory.extraction import CHEAP_MODEL_BY_PROVIDER
from mazu.tools.base import Tool, ToolResult, truncate_tool_output
from mazu.tools.fs import _safe_path, make_fs_tools
from mazu.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from mazu.usage.store import UsageStore

_RESEARCH_READ_ONLY_TOOLS = frozenset({"read_file", "search_files", "list_dir", "glob_files"})
DEFAULT_RESEARCH_MAX_ROUNDS = 6
_MAX_RESEARCH_SUMMARY_CHARS = 4_000

_RESEARCH_SYSTEM = (
    "You are a fast, read-only codebase research sub-agent helping a coding agent. "
    "Use search_files, glob_files, list_dir, and read_file (with start_line/end_line) "
    "to answer the question accurately from primary code evidence. "
    "Be concise and factual: cite exact relative file paths and line numbers, list key "
    "symbols/behaviors, and explicitly note anything not found. Do not speculate or "
    "dump whole files."
)


def _research_model(main_model: str | None) -> str:
    provider_name, _ = _split_model(main_model or default_model())
    return CHEAP_MODEL_BY_PROVIDER.get(provider_name, main_model or default_model())


def make_research_tool(
    root: Path,
    model: str | None = None,
    usage_store: "UsageStore | None" = None,
    session_id: str | None = None,
    dry_run: bool = False,
    max_rounds: int = DEFAULT_RESEARCH_MAX_ROUNDS,
) -> Tool:
    def research_codebase(input: dict) -> ToolResult:
        question = (input.get("question") or "").strip()
        if not question:
            return ToolResult("question must be a non-empty string", is_error=True)
        rel_path = (input.get("path") or ".").strip() or "."
        try:
            target = _safe_path(root, rel_path)
        except ValueError as e:
            return ToolResult(str(e), is_error=True)
        if not target.exists():
            return ToolResult(f"Path not found: {rel_path}", is_error=True)

        if dry_run:
            return ToolResult(
                f"[dry-run] Would run read-only research sub-agent in '{rel_path}' for: {question}"
            )

        sub_root = target if target.is_dir() else target.parent
        sub_registry = ToolRegistry()
        for tool in make_fs_tools(sub_root, dry_run=True):
            if tool.name in _RESEARCH_READ_ONLY_TOOLS:
                sub_registry.register(tool)

        sub_model = _research_model(model)
        provider_name, model_name = _split_model(sub_model)
        scope_hint = f" (scoped to `{rel_path}`)" if rel_path != "." else ""
        messages: list[dict] = [{"role": "user", "content": f"Research question{scope_hint}:\n{question}"}]
        final_text = ""

        try:
            for _ in range(max_rounds):
                response = run_turn(messages, _RESEARCH_SYSTEM, sub_registry.schemas(), model=sub_model)
                messages.append({"role": "assistant", "content": response.content})

                if usage_store is not None and response.usage:
                    in_tok = response.usage.get("input_tokens", response.usage.get("prompt_tokens", 0)) or 0
                    out_tok = response.usage.get("output_tokens", response.usage.get("completion_tokens", 0)) or 0
                    cost_in, _, cache_r, cache_w = extract_cost_tokens(response.usage)
                    cost = estimate_cost(
                        sub_model, cost_in, out_tok,
                        cache_read_tokens=cache_r, cache_write_tokens=cache_w,
                    )
                    usage_store.log(
                        "research", session_id, provider_name, model_name, in_tok, out_tok, cost,
                        cache_read_tokens=cache_r or None, cache_write_tokens=cache_w or None,
                    )

                text_blocks = [b["text"] for b in response.content if b.get("type") == "text" and b.get("text")]
                if text_blocks:
                    final_text = "\n".join(text_blocks)

                if response.stop_reason != "tool_use":
                    break

                tool_results = []
                for block in response.content:
                    if block.get("type") != "tool_use":
                        continue
                    t = sub_registry.get(block["name"])
                    if t is None:
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block["id"],
                            "content": f"Unknown or disallowed tool in research sub-agent: {block['name']}",
                            "is_error": True,
                        })
                        continue
                    res = t.handler(block["input"])
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block["id"],
                        "content": truncate_tool_output(res.content, max_chars=12_000),
                        "is_error": res.is_error,
                    })
                messages.append({"role": "user", "content": tool_results})
        except Exception as e:
            return ToolResult(f"Research sub-agent failed: {e}", is_error=True)

        summary = final_text.strip() or "(research sub-agent returned no summary)"
        if len(summary) > _MAX_RESEARCH_SUMMARY_CHARS:
            summary = summary[: _MAX_RESEARCH_SUMMARY_CHARS - 3].rstrip() + "..."
        return ToolResult(f"[research ({sub_model})]\n{summary}")

    return Tool(
        name="research_codebase",
        description=(
            "Delegate a broad, read-only multi-file investigation to an isolated cheap-model "
            "research sub-agent (returns a concise summary with file paths and line numbers "
            "without filling the main conversation context). Use this for broad exploration "
            "across many files; use search_files/read_file directly for quick targeted lookups."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "Specific question to investigate across the codebase",
                },
                "path": {
                    "type": "string",
                    "description": "Optional relative subdirectory to scope the search (default: '.')",
                },
            },
            "required": ["question"],
        },
        handler=research_codebase,
        destructive=False,
    )
