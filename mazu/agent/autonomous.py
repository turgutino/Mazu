import os
from pathlib import Path
import subprocess

from mazu.action_log.store import ActionLogStore, record_action
from mazu.agent.compaction import compact_if_needed, force_compact
from mazu.agent.context import build_system_prompt
from mazu.agent.prompts import PROTECT_TESTS_NOTE
from mazu.agent.council import _SharedCostTracker
from mazu.agent.interaction import safe_confirm
from mazu.agent.session import finalize_session
from mazu.banner import print_banner
from mazu.checkpoint.manager import CheckpointManager
from mazu.llm.client import _split_model, default_model, extract_cost_tokens, run_turn, summarize_usage
from mazu.llm.errors import MazuAPIError, MazuContextLengthError
from mazu.llm.pricing import estimate_cost
from mazu.memory.belief_log import BeliefShadowLogStore
from mazu.memory.store import MemoryStore
from mazu.runs.detect_test_command import detect_test_command
from mazu.runs.store import RunStore
from mazu.skills.manager import SkillManager
from mazu.tools.base import ToolLoopGuard, truncate_tool_output
from mazu.tools.registry import ToolRegistry
from mazu.tools.shell import denylist_reason, is_allowed_by_shell_allowlist
from mazu.usage.store import UsageStore


def _build_run_report(action_log_store: ActionLogStore | None, session_id: str) -> dict:
    if action_log_store is None:
        return {"files_changed": [], "tool_error_count": 0, "tool_call_count": 0}
    actions = action_log_store.session_actions(session_id)
    files_changed = sorted({a["changed_file"] for a in actions if a["changed_file"]})
    tool_error_count = sum(1 for a in actions if a["outcome"] == "error")
    return {
        "files_changed": files_changed,
        "tool_error_count": tool_error_count,
        "tool_call_count": len(actions),
    }


_VERIFY_TIMEOUT_SECONDS = 180
_VERIFY_OUTPUT_MAX_CHARS = 8_000


def _run_verify_command(command: str, root: Path, timeout: int = _VERIFY_TIMEOUT_SECONDS) -> tuple[bool, str]:
    """Execute a verification/test command in `root` with UTF-8 safe decoding and
    bounded head/tail output so failing test tracebacks can be fed back cleanly
    into the autonomous self-healing loop.
    """
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=root,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            env={
                **os.environ,
                "PYTHONIOENCODING": "utf-8",
                "PYTHONUTF8": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            },
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False, f"Verification command timed out after {timeout}s: {command}"
    except Exception as e:
        return False, f"Verification command failed to run: {e}"
    combined = (proc.stdout or "")
    if proc.stderr:
        combined = (combined + "\n--- stderr ---\n" + proc.stderr).strip()
    if not combined:
        combined = f"(no output; exit code {proc.returncode})"
    return proc.returncode == 0, truncate_tool_output(combined, max_chars=_VERIFY_OUTPUT_MAX_CHARS)


def _print_run_report(
    session_id: str,
    stop_reason: str | None,
    step: int,
    max_steps: int,
    checkpoints_created: int,
    memories_saved: int,
    report: dict,
    dry_run: bool,
    verify_status: str | None = None,
) -> None:
    header = "=== Dry-run report (nothing was actually changed) ===" if dry_run else "=== Run report ==="
    print(f"\n{header}")
    print(f"Session: {session_id}")
    print(f"Stop reason: {stop_reason or 'unknown'}")
    print(f"Steps: {step}/{max_steps}")
    files_label = "Files that would change" if dry_run else "Files changed"
    print(f"{files_label}: {', '.join(report['files_changed']) if report['files_changed'] else '(none)'}")
    print(f"Checkpoints created: {checkpoints_created}")
    print(f"Memories saved: {memories_saved}")
    print(f"Tool errors: {report['tool_error_count']}")
    if verify_status is not None:
        print(f"Verification: {verify_status}")


def run_autonomous(
    registry: ToolRegistry,
    task: str,
    session_id: str,
    checkpoint_manager: CheckpointManager,
    memory_store: MemoryStore | None = None,
    global_memory_store: MemoryStore | None = None,
    skill_manager: SkillManager | None = None,
    max_steps: int = 15,
    checkpoint_every: int = 1,
    allow_shell: bool = False,
    max_consecutive_failures: int = 3,
    max_cost: float | None = None,
    model: str | None = None,
    usage_store: UsageStore | None = None,
    action_log_store: ActionLogStore | None = None,
    shell_allowlist: list[str] | None = None,
    dry_run: bool = False,
    run_store: RunStore | None = None,
    resume_messages: list[dict] | None = None,
    origin_checkpoint_id: str | None = None,
    parent_run_id: str | None = None,
    branch_name: str | None = None,
    shared_cost_tracker: "_SharedCostTracker | None" = None,
    belief_log: "BeliefShadowLogStore | None" = None,
    auto_commit_baseline: bool = False,
    protect_tests: bool = False,
    verify_command: str | None = None,
    rollback_on_fail: bool = False,
    max_verify_retries: int = 3,
) -> None:
    # The clean-baseline requirement exists so a real run's checkpoints are
    # meaningful diffs against a known-good starting point. A dry run never writes
    # a file, runs a command for real, or creates a checkpoint, so there's nothing
    # for a dirty tree to make ambiguous -- and refusing to preview a plan just
    # because you have other uncommitted work in progress would be actively unhelpful.
    if not dry_run and checkpoint_manager.is_dirty():
        if not auto_commit_baseline:
            print(
                "Working tree has uncommitted changes. `mazu run` requires a clean baseline "
                "so checkpoints are meaningful. Commit your changes first (or run `mazu checkpoint`), "
                "or pass --auto-commit-baseline to have `mazu run` commit them for you."
            )
            return
        print(
            "[baseline] working tree has uncommitted changes -- auto-committing them as a "
            "starting point (--auto-commit-baseline is on). Disable this flag if you'd rather "
            "review and commit manually."
        )
        if not checkpoint_manager.commit_baseline():
            print(
                "[baseline] auto-commit failed (commonly: no git user.name/user.email "
                "configured). Aborting -- commit manually and retry."
            )
            return

    # A forked run (origin_checkpoint_id set) is seeded with an origin checkpoint's
    # conversation just like a resume is, but it is NOT a resume: it gets a brand-new
    # session_id (minted by the caller) rather than continuing an existing one, so
    # start_session()/run_store.start() must run for it exactly like a fresh run --
    # only a true resume (same session_id as before) needs to skip them.
    is_fork = origin_checkpoint_id is not None
    is_resume = resume_messages is not None and not is_fork

    # A resumed run reuses the SAME session_id (and therefore the same `sessions` row
    # MemoryStore already has for it) -- start_session()'s INSERT would violate that
    # row's primary key and crash. run_store.start() is skipped the same way: the
    # original row already describes this run's config; a resume just keeps writing
    # progress into it via update_progress()/finish() below.
    if not is_resume:
        if memory_store is not None:
            memory_store.start_session(session_id)
    system_prompt = build_system_prompt(
        memory_store, skill_manager, query=task, global_memory_store=global_memory_store,
        root=checkpoint_manager.root,
    )
    if protect_tests:
        system_prompt += "\n\n" + PROTECT_TESTS_NOTE

    provider_name, model_name = _split_model(model or default_model())
    resolved_model = f"{provider_name}:{model_name}"
    cost_trackable = estimate_cost(resolved_model, 0, 0) is not None
    track_auxiliary_cost = cost_trackable and (
        max_cost is not None or shared_cost_tracker is not None
    )
    if max_cost is not None and not cost_trackable:
        print(
            f"[cost] warning: no pricing data for '{resolved_model}' — --max-cost can't be "
            "enforced for this model and will be ignored."
        )

    if not is_resume and run_store is not None:
        run_store.start(
            session_id, task, resolved_model, max_steps, checkpoint_every, allow_shell,
            shell_allowlist, max_cost, dry_run,
            origin_checkpoint_id=origin_checkpoint_id, parent_run_id=parent_run_id, branch_name=branch_name,
        )

    # A resume continues the exact same task/history as-is (resume_messages already
    # ends with that task as its first message). A fork seeds from the origin
    # checkpoint's history too, but then appends the new, divergent task the user
    # actually asked for -- that's the whole point of forking rather than resuming.
    if is_fork:
        messages: list[dict] = [*resume_messages, {"role": "user", "content": task}]
    elif is_resume:
        messages = resume_messages
    else:
        messages = [{"role": "user", "content": task}]
    print_banner()
    print(f"model: {resolved_model}")
    print(
        f"run — task: {task}\n"
        f"max-steps={max_steps} checkpoint-every={checkpoint_every} allow-shell={allow_shell}"
        f"{f' max-cost=${max_cost:.2f}' if max_cost is not None and cost_trackable else ''}"
        f"{' [DRY RUN — no files will be written, no commands will be run, no checkpoints will be created]' if dry_run else ''}"
        f"{f' [RESUMED session {session_id}, {len(messages)} prior message(s)]' if is_resume else ''}"
        f"{f' [FORKED from checkpoint {origin_checkpoint_id} onto branch {branch_name!r}]' if is_fork else ''}\n"
    )

    resolved_verify_cmd: str | None = None
    if verify_command:
        if verify_command.strip().lower() == "auto":
            resolved_verify_cmd = detect_test_command(checkpoint_manager.root)
            if not resolved_verify_cmd:
                print("[verify] --verify auto: no test command detected for this project; skipping verification.")
        else:
            resolved_verify_cmd = verify_command.strip()

    if resolved_verify_cmd:
        system_prompt += (
            f"\n\nVerification is enabled (`{resolved_verify_cmd}`). When you finish, Mazu will "
            "automatically run this command; if it fails, you will receive the failure output "
            "and must fix the underlying issue rather than weakening tests."
        )

    step = 0
    consecutive_failures = 0
    loop_guard = ToolLoopGuard()
    total_in = 0
    total_out = 0
    usage_cost_seen = (
        usage_store.summary(session_id=session_id)["total_cost"]
        if track_auxiliary_cost and usage_store is not None else 0.0
    )
    total_cost = usage_cost_seen
    checkpoints_created = 0
    stop_reason: str | None = None
    verify_passed: bool | None = None
    verify_attempts = 0
    last_verify_output = ""
    baseline_checkpoint: dict | None = None
    rolled_back = False
    # Only the very first snapshot of a forked run needs an explicit
    # parent_checkpoint_id override -- latest_for_session(session_id) can't find it
    # itself yet, since this brand-new session_id has never checkpointed before.
    # Every later snapshot in this run auto-resolves its parent via that same lookup.
    first_checkpoint_of_run = True
    if resolved_verify_cmd and not dry_run:
        baseline_checkpoint = checkpoint_manager.snapshot(
            messages,
            trigger="pre_run_verify_baseline",
            summary=f"pre-run baseline: {task[:60]}",
            session_id=session_id,
            parent_checkpoint_id=(origin_checkpoint_id if first_checkpoint_of_run else None),
        )
        first_checkpoint_of_run = False
        checkpoints_created += 1
        print(f"[verify] enabled: {resolved_verify_cmd} (baseline {baseline_checkpoint['id']})")
    elif resolved_verify_cmd and dry_run:
        print(f"[dry-run] Would verify with: {resolved_verify_cmd}")
    try:
        while step < max_steps:
            if max_cost is not None and cost_trackable and total_cost >= max_cost:
                print(
                    f"\nStopping: estimated run cost ~${total_cost:.4f} reached the "
                    f"--max-cost limit (${max_cost:.2f})."
                )
                stop_reason = "max_cost"
                break
            if shared_cost_tracker is not None and shared_cost_tracker.is_exhausted():
                print("\nStopping: the shared --max-cost budget across all explore branches was reached.")
                stop_reason = "shared_max_cost"
                break
            step += 1
            if track_auxiliary_cost:
                messages, compacted = compact_if_needed(
                    messages, model, usage_store=usage_store, session_id=session_id,
                )
            else:
                messages, compacted = compact_if_needed(messages, model)
            if track_auxiliary_cost and usage_store is not None:
                current_usage_cost = usage_store.summary(session_id=session_id)["total_cost"]
                compaction_cost = max(0.0, current_usage_cost - usage_cost_seen)
                usage_cost_seen = current_usage_cost
                total_cost += compaction_cost
                shared_exhausted = (
                    shared_cost_tracker.add_and_check(compaction_cost)
                    if shared_cost_tracker is not None else False
                )
                if max_cost is not None and total_cost >= max_cost:
                    print(
                        f"\nStopping: estimated run cost ~${total_cost:.4f} reached the "
                        f"--max-cost limit (${max_cost:.2f}) after compaction."
                    )
                    stop_reason = "max_cost"
                    break
                if shared_exhausted:
                    print("\nStopping: compaction reached the shared --max-cost budget across explore branches.")
                    stop_reason = "shared_max_cost"
                    break
            if compacted:
                print(f"[context] compacted conversation history ({len(messages)} messages remain)")
            try:
                try:
                    try:
                        response = run_turn(messages, system_prompt, registry.schemas(), model=model)
                    except MazuContextLengthError:
                        # The proactive char-based estimate can undershoot (very dense
                        # tool output, a single huge message) -- this is the safety net.
                        # Compact much more aggressively than the proactive pass and
                        # retry exactly once; if it still fails, the error falls through
                        # to the same MazuAPIError handling as any other failure below.
                        print(
                            "\n[context] hit the model's context limit — compacting "
                            "aggressively and retrying once"
                        )
                        if track_auxiliary_cost:
                            messages = force_compact(
                                messages, model, usage_store=usage_store, session_id=session_id,
                            )
                        else:
                            messages = force_compact(messages, model)
                        if track_auxiliary_cost and usage_store is not None:
                            current_usage_cost = usage_store.summary(session_id=session_id)["total_cost"]
                            compaction_cost = max(0.0, current_usage_cost - usage_cost_seen)
                            usage_cost_seen = current_usage_cost
                            total_cost += compaction_cost
                            shared_exhausted = (
                                shared_cost_tracker.add_and_check(compaction_cost)
                                if shared_cost_tracker is not None else False
                            )
                            if max_cost is not None and total_cost >= max_cost:
                                print(
                                    f"\nStopping: estimated run cost ~${total_cost:.4f} reached the "
                                    f"--max-cost limit (${max_cost:.2f}) after compaction."
                                )
                                stop_reason = "max_cost"
                                break
                            if shared_exhausted:
                                print("\nStopping: compaction reached the shared --max-cost budget across explore branches.")
                                stop_reason = "shared_max_cost"
                                break
                        response = run_turn(messages, system_prompt, registry.schemas(), model=model)
                except MazuAPIError as e:
                    print(f"\n[error] {e}")
                    consecutive_failures += 1
                    if consecutive_failures >= max_consecutive_failures:
                        print(
                            f"\nStopping: {max_consecutive_failures} consecutive failures "
                            "(including API errors)."
                        )
                        stop_reason = "consecutive_api_failures"
                        break
                    continue

                messages.append({"role": "assistant", "content": response.content})

                usage = response.usage
                step_in = usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0
                step_out = usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0
                total_in += step_in
                total_out += step_out
                cost_step_in, _, cache_read_tokens, cache_write_tokens = extract_cost_tokens(usage)
                step_cost = (
                    estimate_cost(
                        resolved_model, cost_step_in, step_out,
                        cache_read_tokens=cache_read_tokens, cache_write_tokens=cache_write_tokens,
                    )
                    if cost_trackable else None
                )
                cost_suffix = ""
                if step_cost is not None:
                    total_cost += step_cost
                    cost_suffix = f" | ~${total_cost:.4f} so far"
                # Fed into the shared tracker (mazu explore's cross-branch budget) in
                # addition to, never instead of, this run's own local total_cost/
                # max_cost gate below -- a branch with no local --max-cost set can
                # still be cut short by a SIBLING branch's spend exhausting the
                # shared pool, same as council.py's _ask_member already does.
                shared_exhausted = (
                    shared_cost_tracker.add_and_check(step_cost) if shared_cost_tracker is not None else False
                )
                if usage_store is not None:
                    usage_store.log(
                        "run", session_id, provider_name, model_name, step_in, step_out, step_cost,
                        cache_read_tokens=cache_read_tokens or None, cache_write_tokens=cache_write_tokens or None,
                    )
                    if track_auxiliary_cost:
                        usage_cost_seen += step_cost or 0.0
                print(
                    f"[usage] step: {summarize_usage(usage)} | "
                    f"running total: {total_in} in, {total_out} out{cost_suffix}"
                )

                text_blocks = [b["text"] for b in response.content if b["type"] == "text"]
                if text_blocks:
                    print(f"[step {step}] " + "\n".join(text_blocks))

                if response.stop_reason != "tool_use":
                    if resolved_verify_cmd and not dry_run:
                        passed, verify_out = _run_verify_command(resolved_verify_cmd, checkpoint_manager.root)
                        last_verify_output = verify_out
                        record_action(
                            action_log_store, session_id, "run", "verify_tests",
                            {"command": resolved_verify_cmd},
                            "ok" if passed else "error", verify_out,
                        )
                        if passed:
                            verify_passed = True
                            print(f"\n[verify] PASSED ({resolved_verify_cmd}). Task complete.")
                            stop_reason = "end_turn"
                            break
                        verify_passed = False
                        verify_attempts += 1
                        print(
                            f"\n[verify] FAILED (attempt {verify_attempts}/{max_verify_retries}): "
                            f"{resolved_verify_cmd}"
                        )
                        if verify_attempts < max_verify_retries and step < max_steps:
                            messages.append(
                                {
                                    "role": "user",
                                    "content": (
                                        f"Verification failed (`{resolved_verify_cmd}` exited with non-zero status). "
                                        "Fix the underlying issue before finishing. Do not weaken existing tests.\n\n"
                                        f"Output:\n{verify_out}"
                                    ),
                                }
                            )
                            continue
                        stop_reason = "verify_failed"
                        break
                    print("\nTask complete (model signaled end_turn).")
                    stop_reason = "end_turn"
                    break

                if max_cost is not None and cost_trackable and total_cost >= max_cost:
                    print(
                        f"\nStopping: estimated cost ~${total_cost:.4f} reached the "
                        f"--max-cost limit (${max_cost:.2f})."
                    )
                    stop_reason = "max_cost"
                    break

                if shared_exhausted:
                    print(
                        f"\nStopping: the shared --max-cost budget across all explore "
                        f"branches was reached (this branch's own share: ~${total_cost:.4f})."
                    )
                    stop_reason = "shared_max_cost"
                    break

                tool_results, round_failed = _execute_round(
                    response, registry, allow_shell, action_log_store, session_id, shell_allowlist, dry_run,
                    loop_guard=loop_guard,
                )
                messages.append({"role": "user", "content": tool_results})

                consecutive_failures = consecutive_failures + 1 if round_failed else 0
                if consecutive_failures >= max_consecutive_failures:
                    print(f"\nStopping: {max_consecutive_failures} consecutive tool failures.")
                    stop_reason = "consecutive_tool_failures"
                    break

                if not dry_run and step % checkpoint_every == 0:
                    summary = text_blocks[0][:100] if text_blocks else f"step {step}"
                    entry = checkpoint_manager.snapshot(
                        messages, trigger="auto_after_tool_round", summary=summary, session_id=session_id,
                        parent_checkpoint_id=(origin_checkpoint_id if first_checkpoint_of_run else None),
                    )
                    first_checkpoint_of_run = False
                    print(f"[checkpoint {entry['id']} @ {entry['git_commit'][:8]}]")
                    checkpoints_created += 1
                    if run_store is not None:
                        run_store.update_progress(session_id, step, checkpoint_id=entry["id"])
            except KeyboardInterrupt:
                if dry_run:
                    # Nothing was actually written, so there's nothing to preview a
                    # rollback of and no live conversation state to preserve across
                    # a restore -- just stop, matching the "no side effects" contract.
                    stop_reason = "interrupted"
                    break
                if not _handle_interrupt(checkpoint_manager, messages):
                    stop_reason = "interrupted"
                    break
        else:
            print(f"\nStopped: reached max-steps ({max_steps}).")
            stop_reason = "max_steps"
    finally:
        memories_saved = 0
        had_memory_store = memory_store is not None
        memory_db_path = (checkpoint_manager.root / ".mazu" / "memory.db") if had_memory_store else None
        if memory_store is not None:
            usage_cost_before_finalize = (
                usage_store.summary(session_id=session_id)["total_cost"]
                if track_auxiliary_cost and usage_store is not None else 0.0
            )
            memories_saved = finalize_session(
                memory_store, session_id, messages, model=model, usage_store=usage_store,
                belief_log=belief_log, dry_run=dry_run,
            )
            if track_auxiliary_cost and usage_store is not None:
                usage_cost_after_finalize = usage_store.summary(session_id=session_id)["total_cost"]
                extraction_cost = max(0.0, usage_cost_after_finalize - usage_cost_before_finalize)
                total_cost += extraction_cost
                if shared_cost_tracker is not None:
                    shared_cost_tracker.add_and_check(extraction_cost)
        if resolved_verify_cmd and not dry_run and verify_passed is not True:
            if rollback_on_fail and baseline_checkpoint is not None:
                try:
                    checkpoint_manager.restore(baseline_checkpoint["id"])
                    rolled_back = True
                    print(
                        f"[verify] rolled back working tree to clean pre-run checkpoint "
                        f"{baseline_checkpoint['id']}"
                    )
                except Exception as e:
                    print(f"[verify] rollback failed: {e}")
            if had_memory_store and memory_db_path is not None and last_verify_output:
                try:
                    ms = MemoryStore(memory_db_path)
                    try:
                        ms.add(
                            category="mistake",
                            title=f"Verification failed for run: {task[:60]}",
                            body=(
                                f"Command `{resolved_verify_cmd}` failed after {verify_attempts} attempt(s).\n"
                                f"Last output:\n{last_verify_output[:600]}"
                            ),
                            tags="verify-failed",
                            source="auto_extracted",
                            session_id=session_id,
                        )
                        memories_saved += 1
                    finally:
                        ms.close()
                except Exception:
                    pass
        if global_memory_store is not None:
            global_memory_store.close()
        if belief_log is not None:
            belief_log.close()
        if run_store is not None:
            status = "completed" if stop_reason == "end_turn" else "stopped"
            run_store.finish(session_id, status=status, stop_reason=stop_reason or "unknown", memories_saved=memories_saved)
        verify_status: str | None = None
        if resolved_verify_cmd:
            if dry_run:
                verify_status = f"skipped (dry-run; would run `{resolved_verify_cmd}`)"
            elif verify_passed is True:
                verify_status = f"PASSED (`{resolved_verify_cmd}`)"
            elif rolled_back:
                verify_status = f"FAILED (`{resolved_verify_cmd}`) — rolled back to {baseline_checkpoint['id']}"
            else:
                verify_status = f"FAILED (`{resolved_verify_cmd}`)"
        report = _build_run_report(action_log_store, session_id)
        _print_run_report(
            session_id, stop_reason, step, max_steps, checkpoints_created, memories_saved, report, dry_run,
            verify_status=verify_status,
        )
        if usage_store is not None:
            usage_store.close()
        if action_log_store is not None:
            action_log_store.close()
        if run_store is not None:
            run_store.close()


def _execute_round(
    response,
    registry: ToolRegistry,
    allow_shell: bool,
    action_log_store: ActionLogStore | None = None,
    session_id: str | None = None,
    shell_allowlist: list[str] | None = None,
    dry_run: bool = False,
    loop_guard: ToolLoopGuard | None = None,
) -> tuple[list[dict], bool]:
    tool_results = []
    round_failed = False
    for block in response.content:
        if block["type"] != "tool_use":
            continue
        tool = registry.get(block["name"])
        if tool is None:
            record_action(
                action_log_store, session_id, "run", block["name"], block["input"],
                "unknown_tool", f"Unknown tool: {block['name']}",
            )
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block["id"],
                    "content": f"Unknown tool: {block['name']}",
                    "is_error": True,
                }
            )
            round_failed = True
            continue

        if tool.name == "run_shell":
            command = block["input"].get("command", "")
            reason = denylist_reason(command)
            if reason is not None:
                msg = f"Blocked: command {reason} (safety denylist)."
                record_action(action_log_store, session_id, "run", tool.name, block["input"], "blocked", msg)
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": block["id"], "content": msg, "is_error": True}
                )
                round_failed = True
                continue
            if not is_allowed_by_shell_allowlist(command, shell_allowlist):
                msg = f"Blocked: command is not in the shell allowlist ({', '.join(shell_allowlist)})."
                record_action(action_log_store, session_id, "run", tool.name, block["input"], "blocked", msg)
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": block["id"], "content": msg, "is_error": True}
                )
                round_failed = True
                continue
            # In dry-run mode the shell tool itself is a no-op (make_shell_tool's
            # dry_run branch), so there is nothing destructive to gate behind a
            # confirmation prompt -- skip it entirely rather than interrupting an
            # unattended preview run for a question with no real consequence either way.
            if not allow_shell and not dry_run:
                print(f"\n[confirm] run_shell({block['input']})")
                if not safe_confirm("Run this? [y/N] "):
                    record_action(
                        action_log_store, session_id, "run", tool.name, block["input"],
                        "declined", "User declined to run this tool.",
                    )
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block["id"],
                            "content": "User declined to run this tool.",
                            "is_error": True,
                        }
                    )
                    continue
        elif tool.name == "run_skill" and not allow_shell and not dry_run:
            # Saved skills execute arbitrary Python in a subprocess with Mazu's
            # privileges and environment, so gate them behind the same confirmation
            # prompt as run_shell unless --allow-shell or --dry-run is active.
            print(f"\n[confirm] run_skill({block['input']})")
            if not safe_confirm("Run this? [y/N] "):
                record_action(
                    action_log_store, session_id, "run", tool.name, block["input"],
                    "declined", "User declined to run this tool.",
                )
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block["id"],
                        "content": "User declined to run this tool.",
                        "is_error": True,
                    }
                )
                continue

        result = tool.handler(block["input"])
        if result.is_error:
            round_failed = True
        safe_output = (
            loop_guard.process_result(tool.name, block["input"], result.content, result.is_error)
            if loop_guard is not None else truncate_tool_output(result.content)
        )
        record_action(
            action_log_store, session_id, "run", tool.name, block["input"],
            "error" if result.is_error else "ok", safe_output,
        )
        tool_results.append(
            {
                "type": "tool_result",
                "tool_use_id": block["id"],
                "content": safe_output,
                "is_error": result.is_error,
            }
        )
    return tool_results, round_failed


def _handle_interrupt(checkpoint_manager: CheckpointManager, messages: list[dict]) -> bool:
    """Returns True to continue the run, False to stop it."""
    print("\n\nInterrupted.")
    while True:
        try:
            choice = input("[c]ontinue, [r]ollback <id>, [q]uit: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n(no input available — quitting)")
            return False
        if choice == "c":
            return True
        if choice == "q":
            return False
        if choice.startswith("r"):
            parts = choice.split(maxsplit=1)
            checkpoint_id = parts[1] if len(parts) > 1 else None
            try:
                entry, _ = checkpoint_manager.preview_rollback(checkpoint_id)
            except ValueError as e:
                print(str(e))
                continue
            print(f"Rolling back to {entry['id']}: {entry['summary']}")
            result = checkpoint_manager.restore(entry["id"])
            messages[:] = result["messages"]
            print(f"Restored to {entry['id']}.")
            return True
