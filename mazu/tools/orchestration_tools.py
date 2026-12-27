"""Unified orchestration tools so the Chat agent can automatically invoke Mazu's
built-in engines (Checkpoints, Verification, Council, Explore, Curator) right
inside a single conversation instead of forcing the user to switch tabs.

Safety & cost contract:
- Read-only / safe tools (`list_checkpoints`, `create_checkpoint`, `verify_project`)
  have `destructive=False`.
- Expensive multi-model tools (`ask_council`, `explore_approaches`, `run_curator`)
  and state-reverting tools (`rollback_checkpoint`) have `destructive=True`:
  in normal (`Ask first`) mode the system asks the user for 1-click confirmation;
  in `Auto-approve` mode they run automatically; in `Plan mode` they are blocked.
"""

from pathlib import Path
from typing import TYPE_CHECKING

from mazu.checkpoint.manager import CheckpointManager
from mazu.config import load_config
from mazu.llm.client import default_model
from mazu.runs.detect_test_command import detect_test_command
from mazu.tools.base import Tool, ToolResult

if TYPE_CHECKING:
    from mazu.memory.store import MemoryStore
    from mazu.skills.manager import SkillManager
    from mazu.tools.registry import ToolRegistry
    from mazu.usage.store import UsageStore


def make_orchestration_tools(
    root: Path,
    registry_ref: "ToolRegistry",
    memory_store: "MemoryStore | None" = None,
    global_memory_store: "MemoryStore | None" = None,
    skill_manager: "SkillManager | None" = None,
    usage_store: "UsageStore | None" = None,
    session_id: str | None = None,
    model: str | None = None,
    dry_run: bool = False,
) -> list[Tool]:
    def create_checkpoint(input: dict) -> ToolResult:
        summary = (input.get("summary") or "manual checkpoint from chat").strip()
        if dry_run:
            return ToolResult(f"[dry-run] Would create checkpoint: {summary}")
        try:
            cm = CheckpointManager(root)
            entry = cm.snapshot([], trigger="agent_tool", summary=summary, session_id=session_id)
            return ToolResult(
                f"Created checkpoint {entry['id']} (git {entry['git_commit'][:8]}): {summary}"
            )
        except Exception as e:
            return ToolResult(f"Failed to create checkpoint: {e}", is_error=True)

    def list_checkpoints(input: dict) -> ToolResult:
        try:
            limit = min(max(int(input.get("limit", 10)), 1), 50)
            cm = CheckpointManager(root)
            entries = cm.list_checkpoints()
            if not entries:
                return ToolResult("No checkpoints saved yet for this project.")
            shown = entries[-limit:][::-1]
            lines = [
                f"- {e['id']} ({e.get('created_at', '')[:19]} | {e.get('git_commit', '')[:8]} | "
                f"branch: {e.get('branch', '-')}) — {e.get('summary') or e.get('trigger', '')}"
                for e in shown
            ]
            return ToolResult("\n".join(lines))
        except Exception as e:
            return ToolResult(f"Failed to list checkpoints: {e}", is_error=True)

    def rollback_checkpoint(input: dict) -> ToolResult:
        cp_id = (input.get("checkpoint_id") or "").strip()
        if not cp_id:
            return ToolResult("checkpoint_id is required", is_error=True)
        if dry_run:
            return ToolResult(f"[dry-run] Would roll back project to checkpoint {cp_id}")
        try:
            cm = CheckpointManager(root)
            cm.restore(cp_id)
            return ToolResult(f"Rolled back project files, memory, and skills to checkpoint {cp_id}.")
        except Exception as e:
            return ToolResult(f"Rollback failed: {e}", is_error=True)

    def verify_project(input: dict) -> ToolResult:
        from mazu.agent.autonomous import _run_verify_command

        raw_cmd = (input.get("command") or "").strip()
        cmd = raw_cmd or detect_test_command(root)
        if not cmd:
            return ToolResult(
                "No test command detected for this project. Pass an explicit `command` argument.",
                is_error=True,
            )
        if dry_run:
            return ToolResult(f"[dry-run] Would run verification command: {cmd}")
        passed, output = _run_verify_command(cmd, root)
        status = "PASSED" if passed else "FAILED"
        return ToolResult(f"[verify: {status}] `{cmd}`\n{output}", is_error=not passed)

    def ask_council(input: dict) -> ToolResult:
        from mazu.agent.council import run_council

        question = (input.get("question") or "").strip()
        if not question:
            return ToolResult("question is required", is_error=True)
        cfg = load_config()
        models = input.get("models")
        if not isinstance(models, list) or not models:
            raw_cfg_models = cfg.get("council_models") or ""
            parsed_cfg = [m.strip() for m in str(raw_cfg_models).split(",") if m.strip()]
            models = parsed_cfg or [model or default_model()]
        models = [str(m).strip() for m in models if str(m).strip()][:5]
        lead_model = (input.get("lead_model") or "").strip() or (cfg.get("council_lead") or "").strip() or models[0]
        max_cost = input.get("max_cost")
        if max_cost is not None:
            max_cost = float(max_cost)
        if dry_run:
            return ToolResult(
                f"[dry-run] Would convene council ({', '.join(models)}; lead={lead_model}) on: {question}"
            )
        try:
            answer = run_council(
                question=question,
                models=models,
                lead_model=lead_model,
                full_registry=registry_ref,
                memory_store=memory_store,
                global_memory_store=global_memory_store,
                skill_manager=skill_manager,
                usage_store=usage_store,
                session_id=session_id,
                max_cost=max_cost,
            )
            return ToolResult(f"[council ({', '.join(models)})]\n{answer}")
        except Exception as e:
            return ToolResult(f"Council failed: {e}", is_error=True)

    def explore_approaches(input: dict) -> ToolResult:
        from mazu.agent.explore import format_explore_report, run_explore

        task = (input.get("task") or "").strip()
        if not task:
            return ToolResult("task is required", is_error=True)
        models = input.get("models")
        if not isinstance(models, list) or not models:
            base = model or default_model()
            models = [base, base]
        models = [str(m).strip() for m in models if str(m).strip()][:5]
        test_command = (input.get("test_command") or "").strip() or detect_test_command(root)
        max_steps = min(max(int(input.get("max_steps", 12)), 1), 30)
        max_cost = input.get("max_cost")
        if max_cost is not None:
            max_cost = float(max_cost)
        if dry_run:
            return ToolResult(
                f"[dry-run] Would run parallel explore ({', '.join(models)}, test={test_command}) for: {task}"
            )
        try:
            cm = CheckpointManager(root)
            if not cm.list_checkpoints():
                cm.snapshot([], trigger="pre_explore_auto", summary=f"pre-explore: {task[:60]}", session_id=session_id)
            results = run_explore(
                task=task,
                models=models,
                root=root,
                checkpoint_manager=cm,
                max_cost=max_cost,
                test_command=test_command,
                max_steps=max_steps,
            )
            report = format_explore_report(results, has_test_command=bool(test_command))
            return ToolResult(report)
        except Exception as e:
            return ToolResult(f"Explore failed: {e}", is_error=True)

    def run_curator_tool(input: dict) -> ToolResult:
        from mazu.curator.orchestrator import run_curator

        areas = input.get("areas")
        if areas is not None and not isinstance(areas, list):
            areas = None
        full = bool(input.get("full", False))
        max_cost = input.get("max_cost")
        if max_cost is not None:
            max_cost = float(max_cost)
        if dry_run:
            return ToolResult(f"[dry-run] Would run Curator (areas={areas or 'auto'}, full={full})")
        try:
            summary = run_curator(root=root, areas=areas, full=full, dry_run=False, max_cost=max_cost)
            if not summary.ran:
                return ToolResult(f"Curator did not run: {summary.skip_reason or 'not configured/enabled'}")
            area_lines = [
                f"- {a.area}: {a.stop_reason} (cost ~${a.total_cost:.4f})"
                for a in (summary.area_results or [])
            ]
            body = "\n".join(area_lines) if area_lines else "Completed."
            return ToolResult(f"[curator] total cost ~${summary.total_cost:.4f}\n{body}")
        except Exception as e:
            return ToolResult(f"Curator failed: {e}", is_error=True)

    return [
        Tool(
            name="create_checkpoint",
            description=(
                "Create a git-backed snapshot of the current project files and memory before "
                "a risky or large change so you can cleanly roll back if needed."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Short label for this checkpoint"},
                },
            },
            handler=create_checkpoint,
            destructive=False,
        ),
        Tool(
            name="list_checkpoints",
            description="List recent saved checkpoints for this project.",
            input_schema={
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                },
            },
            handler=list_checkpoints,
            destructive=False,
        ),
        Tool(
            name="rollback_checkpoint",
            description="Restore project files, memory, and skills to a previous checkpoint ID.",
            input_schema={
                "type": "object",
                "properties": {
                    "checkpoint_id": {"type": "string", "description": "Checkpoint ID, e.g. 'cp_000003'"},
                },
                "required": ["checkpoint_id"],
            },
            handler=rollback_checkpoint,
            destructive=True,
        ),
        Tool(
            name="verify_project",
            description=(
                "Run the project's test/verification command (auto-detected if `command` is omitted) "
                "and return pass/fail status with trimmed output. Use this after code edits to "
                "verify your changes actually pass tests."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Optional explicit test command; omit to auto-detect",
                    },
                },
            },
            handler=verify_project,
            destructive=False,
        ),
        Tool(
            name="ask_council",
            description=(
                "Consult multiple AI models independently (read-only) on a tough architecture, "
                "design, or debugging question and return a synthesized recommendation. "
                "Incurs extra multi-model API calls; use for genuinely hard tradeoffs or when asked."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "models": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of provider:model strings",
                    },
                    "lead_model": {"type": "string"},
                    "max_cost": {"type": "number"},
                },
                "required": ["question"],
            },
            handler=ask_council,
            destructive=True,
        ),
        Tool(
            name="explore_approaches",
            description=(
                "Run parallel autonomous approaches in isolated git worktrees, evaluate each with "
                "tests, and return a ranked comparison report. Expensive (Nx API cost); use for "
                "tricky problems where comparing multiple implementations in parallel is worthwhile."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "task": {"type": "string"},
                    "models": {"type": "array", "items": {"type": "string"}},
                    "test_command": {"type": "string"},
                    "max_steps": {"type": "integer", "minimum": 1, "maximum": 30},
                    "max_cost": {"type": "number"},
                },
                "required": ["task"],
            },
            handler=explore_approaches,
            destructive=True,
        ),
        Tool(
            name="run_curator",
            description=(
                "Run Mazu's background Curator maintenance pass to clean up stale/duplicate "
                "memories and repair broken skills."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "areas": {"type": "array", "items": {"type": "string"}},
                    "full": {"type": "boolean"},
                    "max_cost": {"type": "number"},
                },
            },
            handler=run_curator_tool,
            destructive=True,
        ),
    ]
