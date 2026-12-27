"""Mission / Goal Engine tools for Mazu:
- `update_mission_plan`: live structured Task Tree persisted to `.mazu/mission_state.json`
  and streamed as a live checklist card in mazu-web.
- `review_changes`: independent cheap-tier adversarial Critic that inspects the live
  git diff against the goal and returns `VERDICT: PASS` or `VERDICT: NEEDS_FIX` before
  delivery.
- `collect_delivery_summary`: zero-API helper that gathers git diff stats for the
  end-of-turn Delivery Package card.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from typing import TYPE_CHECKING

from mazu.llm.client import _split_model, default_model, extract_cost_tokens, run_turn
from mazu.llm.pricing import estimate_cost
from mazu.memory.extraction import CHEAP_MODEL_BY_PROVIDER
from mazu.tools.base import Tool, ToolResult, truncate_tool_output

if TYPE_CHECKING:
    from mazu.usage.store import UsageStore

_VALID_STATUSES = frozenset({"pending", "in_progress", "done", "failed"})
_MAX_CRITIC_DIFF_CHARS = 12_000

_CRITIC_SYSTEM = (
    "You are an independent, strict senior code reviewer (Critic) auditing a coding agent's "
    "uncommitted git diff before it is delivered to the user. Check ONLY for concrete bugs, "
    "regressions, edge cases, security flaws, syntax/logic errors, or unfulfilled parts of the "
    "goal. Do not nitpick formatting or style.\n"
    "Start your response with exactly one line:\n"
    "VERDICT: PASS\n"
    "or\n"
    "VERDICT: NEEDS_FIX\n"
    "Then list concise bullet points citing exact file paths and issues (or why it is clean)."
)


def _critic_model(main_model: str | None) -> str:
    provider_name, _ = _split_model(main_model or default_model())
    return CHEAP_MODEL_BY_PROVIDER.get(provider_name, main_model or default_model())


def _run_git(root: Path, args: list[str], timeout: float = 5.0) -> str:
    if not (root / ".git").exists():
        return ""
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return proc.stdout if proc.returncode == 0 else ""
    except Exception:
        return ""


def collect_delivery_summary(root: Path, max_diff_chars: int = 4_000) -> dict | None:
    """Zero-API git summary of current working-tree changes for the Delivery Package card."""
    if not (root / ".git").exists():
        return None
    status = _run_git(root, ["status", "--short"]).strip()
    if not status:
        return None
    files = []
    for line in status.splitlines():
        if len(line) >= 4:
            rel = line[3:].strip().replace("\\", "/")
            if rel.startswith(".mazu/") or rel == ".mazu":
                continue
            files.append(rel)
    if not files:
        return None
    numstat = _run_git(root, ["diff", "--numstat"]).strip()
    added = 0
    removed = 0
    for line in numstat.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            added += int(parts[0])
            removed += int(parts[1])
    diff_text = _run_git(root, ["diff", "--no-color"])
    if not diff_text.strip():
        diff_text = status
    if len(diff_text) > max_diff_chars:
        diff_text = diff_text[:max_diff_chars].rstrip() + "\n... [diff truncated]"
    return {
        "files": files[:20],
        "file_count": len(files),
        "added": added,
        "removed": removed,
        "diff_preview": diff_text,
    }


def load_mission_state(root: Path) -> dict | None:
    path = root / ".mazu" / "mission_state.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def make_mission_tools(
    root: Path,
    model: str | None = None,
    usage_store: "UsageStore | None" = None,
    session_id: str | None = None,
    dry_run: bool = False,
) -> list[Tool]:
    def update_mission_plan(inp: dict) -> ToolResult:
        goal = str(inp.get("goal") or "").strip()
        raw_steps = inp.get("steps")
        if not goal:
            return ToolResult("update_mission_plan requires a non-empty 'goal'.", is_error=True)
        if not isinstance(raw_steps, list) or not raw_steps:
            return ToolResult("update_mission_plan requires a non-empty 'steps' list.", is_error=True)

        steps: list[dict[str, str]] = []
        for idx, item in enumerate(raw_steps[:12], start=1):
            if not isinstance(item, dict):
                return ToolResult(f"steps[{idx}] must be an object with title and status.", is_error=True)
            title = str(item.get("title") or "").strip()
            status = str(item.get("status") or "pending").strip().lower()
            if not title:
                return ToolResult(f"steps[{idx}].title must be non-empty.", is_error=True)
            if status not in _VALID_STATUSES:
                status = "pending"
            steps.append({
                "id": str(item.get("id") or idx),
                "title": title[:120],
                "status": status,
            })

        state = {
            "goal": goal[:200],
            "steps": steps,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        if not dry_run:
            state_path = root / ".mazu" / "mission_state.json"
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

        done_cnt = sum(1 for s in steps if s["status"] == "done")
        lines = [f"Mission: {state['goal']} ({done_cnt}/{len(steps)} done)"]
        for s in steps:
            mark = {"done": "[x]", "in_progress": "[>]", "failed": "[!]", "pending": "[ ]"}[s["status"]]
            lines.append(f"  {mark} {s['title']}")
        return ToolResult("\n".join(lines))

    def review_changes(inp: dict) -> ToolResult:
        goal = str(inp.get("goal") or "").strip() or "Verify uncommitted changes for correctness."
        if dry_run:
            return ToolResult(f"[dry-run] Would run independent Critic review for: {goal}")

        status = _run_git(root, ["status", "--short"]).strip()
        diff = _run_git(root, ["diff", "HEAD", "--no-color"]).strip()
        if not diff:
            diff = _run_git(root, ["diff", "--no-color"]).strip()
        if not status and not diff:
            return ToolResult("VERDICT: PASS\n- No uncommitted changes found to review.")

        diff_trimmed = truncate_tool_output(diff or status, max_chars=_MAX_CRITIC_DIFF_CHARS)
        critic_model = _critic_model(model)
        provider_name, model_name = _split_model(critic_model)
        prompt = (
            f"Goal:\n{goal}\n\n"
            f"Git status:\n{status or '(clean)'}\n\n"
            f"Git diff:\n{diff_trimmed}"
        )
        try:
            response = run_turn(
                [{"role": "user", "content": prompt}],
                _CRITIC_SYSTEM,
                [],
                model=critic_model,
            )
        except Exception as exc:
            return ToolResult(f"Critic review failed: {exc}", is_error=True)

        if usage_store is not None and response.usage:
            in_tok = response.usage.get("input_tokens", response.usage.get("prompt_tokens", 0)) or 0
            out_tok = response.usage.get("output_tokens", response.usage.get("completion_tokens", 0)) or 0
            cost_in, _, cache_r, cache_w = extract_cost_tokens(response.usage)
            cost = estimate_cost(
                critic_model, cost_in, out_tok,
                cache_read_tokens=cache_r, cache_write_tokens=cache_w,
            )
            usage_store.log(
                "critic", session_id, provider_name, model_name, in_tok, out_tok, cost,
                cache_read_tokens=cache_r or None, cache_write_tokens=cache_w or None,
            )

        text = "\n".join(
            b["text"] for b in response.content if b.get("type") == "text" and b.get("text")
        ).strip()
        if not text:
            return ToolResult("VERDICT: PASS\n- Critic returned no issues.")
        return ToolResult(f"[critic ({critic_model})]\n{text}")

    return [
        Tool(
            name="update_mission_plan",
            description="Create/update a live step checklist for multi-step goals (zero API cost).",
            input_schema={
                "type": "object",
                "properties": {
                    "goal": {"type": "string"},
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "title": {"type": "string"},
                                "status": {"type": "string", "enum": ["pending", "in_progress", "done", "failed"]},
                            },
                            "required": ["title", "status"],
                        },
                    },
                },
                "required": ["goal", "steps"],
            },
            handler=update_mission_plan,
            destructive=False,
        ),
        Tool(
            name="review_changes",
            description="Run an independent Critic model to audit your git diff for bugs before finishing.",
            input_schema={
                "type": "object",
                "properties": {"goal": {"type": "string"}},
                "required": ["goal"],
            },
            handler=review_changes,
            destructive=False,
        ),
    ]
