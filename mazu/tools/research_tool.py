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

from concurrent.futures import ThreadPoolExecutor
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

_RESEARCH_READ_ONLY_TOOLS = frozenset({"read_file", "search_files", "list_dir", "glob_files", "code_outline"})
DEFAULT_RESEARCH_MAX_ROUNDS = 6
_MAX_RESEARCH_SUMMARY_CHARS = 4_000
_MAX_PARALLEL_RESEARCH_TASKS = 4

_RESEARCH_SYSTEM = (
    "You are a fast, read-only codebase research sub-agent helping a coding agent. "
    "Use code_outline, search_files, glob_files, list_dir, and read_file (with start_line/end_line) "
    "to answer the question accurately from primary code evidence. "
    "Be concise and factual: cite exact relative file paths and line numbers, list key "
    "symbols/behaviors, and explicitly note anything not found. Do not speculate or "
    "dump whole files."
)


def _research_model(main_model: str | None) -> str:
    provider_name, _ = _split_model(main_model or default_model())
    return CHEAP_MODEL_BY_PROVIDER.get(provider_name, main_model or default_model())


def _run_single_research(
    root: Path,
    question: str,
    rel_path: str,
    model: str | None,
    max_rounds: int,
) -> tuple[bool, str, str, list[dict]]:
    """Executes one isolated read-only research sub-agent.

    Returns (ok, sub_model, summary_or_error, usage_entries). Usage entries are
    returned instead of written to SQLite directly so parallel worker threads
    never touch the caller thread's SQLite UsageStore connection.
    """
    try:
        target = _safe_path(root, rel_path)
    except ValueError as e:
        return False, "", str(e), []
    if not target.exists():
        return False, "", f"Path not found: {rel_path}", []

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
    usage_entries: list[dict] = []

    try:
        for _ in range(max_rounds):
            response = run_turn(messages, _RESEARCH_SYSTEM, sub_registry.schemas(), model=sub_model)
            messages.append({"role": "assistant", "content": response.content})

            if response.usage:
                in_tok = response.usage.get("input_tokens", response.usage.get("prompt_tokens", 0)) or 0
                out_tok = response.usage.get("output_tokens", response.usage.get("completion_tokens", 0)) or 0
                cost_in, _, cache_r, cache_w = extract_cost_tokens(response.usage)
                cost = estimate_cost(
                    sub_model, cost_in, out_tok,
                    cache_read_tokens=cache_r, cache_write_tokens=cache_w,
                )
                usage_entries.append({
                    "provider": provider_name,
                    "model": model_name,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "cost": cost,
                    "cache_read_tokens": cache_r or None,
                    "cache_write_tokens": cache_w or None,
                })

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
        return False, sub_model, f"Research sub-agent failed: {e}", usage_entries

    summary = final_text.strip() or "(research sub-agent returned no summary)"
    if len(summary) > _MAX_RESEARCH_SUMMARY_CHARS:
        summary = summary[: _MAX_RESEARCH_SUMMARY_CHARS - 3].rstrip() + "..."
    return True, sub_model, summary, usage_entries


def _flush_usage(usage_store: "UsageStore | None", session_id: str | None, entries: list[dict]) -> None:
    if usage_store is None:
        return
    for u in entries:
        usage_store.log(
            "research",
            session_id,
            u["provider"],
            u["model"],
            u["input_tokens"],
            u["output_tokens"],
            u["cost"],
            cache_read_tokens=u["cache_read_tokens"],
            cache_write_tokens=u["cache_write_tokens"],
        )


def make_research_tool(
    root: Path,
    model: str | None = None,
    usage_store: "UsageStore | None" = None,
    session_id: str | None = None,
    dry_run: bool = False,
    max_rounds: int = DEFAULT_RESEARCH_MAX_ROUNDS,
) -> Tool:
    def research_codebase(input: dict) -> ToolResult:
        raw_tasks = input.get("tasks")
        if raw_tasks is not None:
            if not isinstance(raw_tasks, list) or not raw_tasks:
                return ToolResult("tasks must be a non-empty list of {question, path?} objects", is_error=True)
            if len(raw_tasks) > _MAX_PARALLEL_RESEARCH_TASKS:
                return ToolResult(
                    f"At most {_MAX_PARALLEL_RESEARCH_TASKS} parallel research tasks are allowed per call "
                    f"(got {len(raw_tasks)}).",
                    is_error=True,
                )
            normalized: list[tuple[str, str]] = []
            for idx, item in enumerate(raw_tasks, start=1):
                if not isinstance(item, dict):
                    return ToolResult(f"tasks[{idx}] must be an object with 'question'", is_error=True)
                q = (item.get("question") or "").strip()
                if not q:
                    return ToolResult(f"tasks[{idx}].question must be non-empty", is_error=True)
                rel = (item.get("path") or ".").strip() or "."
                try:
                    target = _safe_path(root, rel)
                except ValueError as e:
                    return ToolResult(f"tasks[{idx}]: {e}", is_error=True)
                if not target.exists():
                    return ToolResult(f"tasks[{idx}]: Path not found: {rel}", is_error=True)
                normalized.append((q, rel))

            if dry_run:
                bullets = "\n".join(f"- [{rel}] {q}" for q, rel in normalized)
                return ToolResult(
                    f"[dry-run] Would run {len(normalized)} parallel read-only research sub-agents:\n{bullets}"
                )

            with ThreadPoolExecutor(max_workers=len(normalized)) as pool:
                futures = [
                    pool.submit(_run_single_research, root, q, rel, model, max_rounds)
                    for q, rel in normalized
                ]
                outcomes = [f.result() for f in futures]

            sections: list[str] = []
            all_failed = True
            sub_model_label = ""
            for idx, ((q, rel), (ok, sub_model, summary, usage_entries)) in enumerate(
                zip(normalized, outcomes), start=1
            ):
                _flush_usage(usage_store, session_id, usage_entries)
                if sub_model and not sub_model_label:
                    sub_model_label = sub_model
                if ok:
                    all_failed = False
                    sections.append(f"### Task {idx} [{rel}]: {q}\n{summary}")
                else:
                    sections.append(f"### Task {idx} [{rel}]: {q}\n[error] {summary}")
            header = f"[parallel_research ({len(normalized)} sub-agents, {sub_model_label or _research_model(model)})]"
            return ToolResult(header + "\n\n" + "\n\n".join(sections), is_error=all_failed)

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

        ok, sub_model, summary, usage_entries = _run_single_research(
            root, question, rel_path, model, max_rounds
        )
        _flush_usage(usage_store, session_id, usage_entries)
        if not ok:
            return ToolResult(summary, is_error=True)
        return ToolResult(f"[research ({sub_model})]\n{summary}")

    return Tool(
        name="research_codebase",
        description=(
            "Run 1 read-only cheap-model sub-agent (question + optional path) or up to 4 in "
            "parallel (tasks=[{question, path?}]) to investigate broad multi-file questions "
            "without bloating main context."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "path": {"type": "string"},
                "tasks": {
                    "type": "array",
                    "maxItems": _MAX_PARALLEL_RESEARCH_TASKS,
                    "items": {
                        "type": "object",
                        "properties": {"question": {"type": "string"}, "path": {"type": "string"}},
                        "required": ["question"],
                    },
                },
            },
        },
        handler=research_codebase,
        destructive=False,
    )


def make_parallel_research_tool(
    root: Path,
    model: str | None = None,
    usage_store: "UsageStore | None" = None,
    session_id: str | None = None,
    dry_run: bool = False,
    max_rounds: int = DEFAULT_RESEARCH_MAX_ROUNDS,
) -> Tool:
    """Spawns 1-4 isolated read-only research sub-agents concurrently via ThreadPoolExecutor."""

    def parallel_research(input: dict) -> ToolResult:
        raw_tasks = input.get("tasks")
        if not isinstance(raw_tasks, list) or not raw_tasks:
            return ToolResult("tasks must be a non-empty list of {question, path?} objects", is_error=True)
        if len(raw_tasks) > _MAX_PARALLEL_RESEARCH_TASKS:
            return ToolResult(
                f"At most {_MAX_PARALLEL_RESEARCH_TASKS} parallel research tasks are allowed per call "
                f"(got {len(raw_tasks)}).",
                is_error=True,
            )

        normalized: list[tuple[str, str]] = []
        for idx, item in enumerate(raw_tasks, start=1):
            if not isinstance(item, dict):
                return ToolResult(f"tasks[{idx}] must be an object with 'question'", is_error=True)
            q = (item.get("question") or "").strip()
            if not q:
                return ToolResult(f"tasks[{idx}].question must be non-empty", is_error=True)
            rel = (item.get("path") or ".").strip() or "."
            try:
                target = _safe_path(root, rel)
            except ValueError as e:
                return ToolResult(f"tasks[{idx}]: {e}", is_error=True)
            if not target.exists():
                return ToolResult(f"tasks[{idx}]: Path not found: {rel}", is_error=True)
            normalized.append((q, rel))

        if dry_run:
            bullets = "\n".join(f"- [{rel}] {q}" for q, rel in normalized)
            return ToolResult(
                f"[dry-run] Would run {len(normalized)} parallel read-only research sub-agents:\n{bullets}"
            )

        with ThreadPoolExecutor(max_workers=len(normalized)) as pool:
            futures = [
                pool.submit(_run_single_research, root, q, rel, model, max_rounds)
                for q, rel in normalized
            ]
            outcomes = [f.result() for f in futures]

        sections: list[str] = []
        all_failed = True
        sub_model_label = ""
        for idx, ((q, rel), (ok, sub_model, summary, usage_entries)) in enumerate(
            zip(normalized, outcomes), start=1
        ):
            _flush_usage(usage_store, session_id, usage_entries)
            if sub_model and not sub_model_label:
                sub_model_label = sub_model
            if ok:
                all_failed = False
                sections.append(f"### Task {idx} [{rel}]: {q}\n{summary}")
            else:
                sections.append(f"### Task {idx} [{rel}]: {q}\n[error] {summary}")

        header = f"[parallel_research ({len(normalized)} sub-agents, {sub_model_label or _research_model(model)})]"
        return ToolResult(header + "\n\n" + "\n\n".join(sections), is_error=all_failed)

    return Tool(
        name="parallel_research",
        description=(
            "Run 2 to 4 independent, read-only codebase investigations concurrently in isolated "
            "cheap-model sub-agents and return all cited summaries in one round. Ideal when you "
            "need to inspect multiple subsystems (e.g., backend, DB, UI, tests) at once."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "tasks": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": _MAX_PARALLEL_RESEARCH_TASKS,
                    "items": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string"},
                            "path": {"type": "string"},
                        },
                        "required": ["question"],
                    },
                },
            },
            "required": ["tasks"],
        },
        handler=parallel_research,
        destructive=False,
    )
