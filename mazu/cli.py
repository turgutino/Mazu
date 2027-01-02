import dataclasses
import json
import sys
import uuid
from pathlib import Path
from urllib.parse import quote

import click

from mazu import __version__
from mazu.action_log.store import ActionLogStore
from mazu.agent.autonomous import run_autonomous
from mazu.agent.council import run_council
from mazu.agent.explore import DEFAULT_MAX_EXPLORE_STEPS, MAX_EXPLORE_APPROACHES, format_explore_report, run_explore
from mazu.agent.loop import run_chat_loop
from mazu.agent.registry_factory import build_registry as _build_registry
from mazu.banner import print_banner
from mazu.chat.store import ChatStore
from mazu.checkpoint.manager import CheckpointManager
from mazu.config import (
    _SECRET_CONFIG_KEYS,
    config_path,
    ensure_api_key,
    list_config,
    router_suggestions_enabled,
    set_config_value,
    unset_config_value,
)
from mazu.curator.config import curator_configured, curator_enabled, curator_model
from mazu.curator.orchestrator import run_curator
from mazu.curator.store import CuratorStore
from mazu.diagnostics import apply_fixes, check_live_api_key, ensure_gitignore, run_diagnostics
from mazu.llm.capabilities import list_capabilities
from mazu.memory.belief_log import BeliefShadowLogStore
from mazu.memory.consolidate import apply_consolidation, find_duplicate_clusters
from mazu.memory.retrieval import explain_retrieval
from mazu.memory.staleness import DEFAULT_STALE_DAYS, apply_archival, find_stale_candidates
from mazu.memory.store import (
    FUZZY_DUPLICATE_THRESHOLD,
    VALID_CATEGORIES,
    VALID_SOURCES,
    MemoryStore,
)
from mazu.output import emit_json, row_to_dict, unwrap_json
from mazu.runs.router import TASK_TYPES, model_stats_by_task_type, suggest_model
from mazu.runs.store import RunStore
from mazu.skills.manager import SkillManager
from mazu.tools.fs import make_fs_tools
from mazu.tools.memory_tools import make_memory_tools
from mazu.tools.registry import ToolRegistry
from mazu.tools.shell import make_shell_tool
from mazu.tools.skill_tools import make_skill_tools
from mazu.usage.store import UsageStore

# Model output can contain arbitrary Unicode (arrows, em-dashes, emoji) that the
# default Windows console codepage (cp1252) can't encode, which otherwise crashes
# `print()` mid-response. Force UTF-8 with a safe fallback instead of failing.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


def _mazu_dir(root: Path) -> Path:
    return root / ".mazu"


def _memory_db_path(root: Path) -> Path:
    return _mazu_dir(root) / "memory.db"


def _belief_shadow_db_path(root: Path) -> Path:
    # Project-scoped, next to memory.db -- SHADOW-MODE ONLY (mazu/memory/belief.py):
    # records what a live contradiction-detection system WOULD do, never mutates
    # memory.db itself. See that module's docstring for the full design.
    return _mazu_dir(root) / "belief_shadow.db"


def _global_memory_db_path() -> Path:
    # Deliberately not tied to any project root — this is the one store shared across
    # every project, for durable facts about the person, not the codebase.
    return Path.home() / ".mazu" / "global_memory.db"


def _action_log_db_path(root: Path) -> Path:
    # Project-scoped like memory.db, not global like usage.db -- "what did the agent
    # do in this project" is a per-project question, and correlates with checkpoints
    # and project memory writes that are themselves project-scoped.
    return _mazu_dir(root) / "action_log.db"


def _runs_db_path(root: Path) -> Path:
    # Project-scoped like memory.db/action_log.db -- a run's id is a session_id, and
    # session-scoped state is per-project throughout Mazu.
    return _mazu_dir(root) / "runs.db"


def _chat_db_path(root: Path) -> Path:
    # Project-scoped like memory.db/action_log.db -- a chat transcript belongs to
    # whichever project it happened in, same as everything else keyed by session_id.
    return _mazu_dir(root) / "chat_history.db"


def _usage_db_path() -> Path:
    # Global like global_memory.db — spend is tied to the person/API keys, not any
    # one project. A separate file on purpose (see UsageStore's docstring).
    return Path.home() / ".mazu" / "usage.db"


def _print_router_suggestion(root: Path, task: str) -> None:
    """Passive, best-effort suggestion based on this project's own `mazu explore`
    history -- never applied automatically (see mazu/runs/router.py's module
    docstring). Wrapped defensively: a suggestion feature must never be able to
    crash or block a real `mazu run`/`mazu chat` invocation.
    """
    if not router_suggestions_enabled():
        return
    try:
        run_store = RunStore(_runs_db_path(root))
        usage_store = UsageStore(_usage_db_path())
        try:
            suggestion = suggest_model(run_store, usage_store, task)
        finally:
            run_store.close()
            usage_store.close()
        if suggestion:
            click.echo(suggestion)
    except Exception:
        pass


def _parse_shell_allowlist(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    names = [name.strip() for name in raw.split(",") if name.strip()]
    return names or None


@click.group()
@click.version_option(version=__version__, prog_name="mazu")
def main() -> None:
    """Mazu — a memory-augmented, checkpointable coding agent."""


@main.command()
def init() -> None:
    """Set up .mazu/ (project memory) and git in the current directory."""
    root = Path.cwd()
    mazu_dir = _mazu_dir(root)
    already_existed = mazu_dir.exists()

    store = MemoryStore(_memory_db_path(root))
    store.close()
    ensure_gitignore(root)

    checkpoint_manager = CheckpointManager(root)
    was_git_repo = checkpoint_manager.is_git_repo()
    checkpoint_manager.ensure_git_repo()

    if already_existed:
        click.echo(f"Mazu already initialized at {mazu_dir}")
    else:
        click.echo(f"Initialized Mazu project memory at {mazu_dir}")
    if not was_git_repo:
        click.echo("Initialized a git repository (needed for checkpoints).")


_STATUS_MARK = {"ok": "[OK]  ", "warn": "[WARN]", "fail": "[FAIL]"}


@main.command()
@click.option(
    "--live",
    is_flag=True,
    default=False,
    help="Also make one minimal real API call per configured provider to confirm the "
    "key actually authenticates (costs a fraction of a cent per provider checked).",
)
@click.option(
    "--fix",
    is_flag=True,
    default=False,
    help="Automatically fix what's safely fixable without a value only you have: "
    "adds .mazu/ to .gitignore if missing, initializes a git repo if this directory "
    "isn't one yet. Doesn't touch API keys, Python version, or package installs -- "
    "use `mazu setup` for API keys.",
)
@click.option(
    "--json", "as_json", is_flag=True, default=False,
    help="Emit machine-readable JSON; inspect data.ok for diagnostic failures.",
)
def doctor(live: bool, fix: bool, as_json: bool) -> None:
    """Diagnose common setup problems: Python/git availability, which provider keys
    are configured, and whether the current directory is ready for `mazu run`."""
    root = Path.cwd()

    fixed = []
    if fix:
        fixed = apply_fixes(root)
        if not as_json:
            if fixed:
                for description in fixed:
                    click.echo(f"[fix] {description}")
                click.echo()
            else:
                click.echo("[fix] Nothing to fix.\n")

    results = run_diagnostics(root, live=live)

    if as_json:
        data = {
            "ok": not any(r.status == "fail" for r in results),
            "checks": [{"name": r.name, "status": r.status, "message": r.message} for r in results],
        }
        if fix:
            data["fixes"] = fixed
        emit_json(data)
        return

    for r in results:
        click.echo(f"{_STATUS_MARK[r.status]} {r.name}: {r.message}")

    fail_count = sum(1 for r in results if r.status == "fail")
    warn_count = sum(1 for r in results if r.status == "warn")
    click.echo()
    if fail_count:
        click.echo(f"{fail_count} problem(s) found that will likely block mazu from working.")
    elif warn_count:
        click.echo(f"No blocking problems, but {warn_count} thing(s) worth a look.")
    else:
        click.echo("Everything looks good.")


_SETUP_PROVIDER_CHOICES = ["anthropic", "openai", "deepseek", "gemini"]

# provider -> (module to import-check, pip extra name). Only providers whose
# client library isn't a core dependency need an entry here -- anthropic is
# installed unconditionally by `pip install mazu` itself, so it's deliberately
# absent. deepseek reuses the `openai` package (its API is OpenAI-compatible),
# hence the shared entry.
_SETUP_PROVIDER_PACKAGE = {
    "openai": ("openai", "openai"),
    "deepseek": ("openai", "openai"),
    "gemini": ("google.genai", "gemini"),
}


def _ensure_setup_provider_package(provider_name: str) -> bool:
    """Real gap caught live: a fresh `pip install mazu` (no extras) + `mazu setup`
    choosing deepseek/openai/gemini would save a real, valid key, then immediately
    fail verification with an unrelated-looking "package isn't installed" error --
    the key itself was never the problem. Checked (and offered to fix) *before*
    asking for the key, not after. Returns False only if the user declines the
    install and the package still isn't importable (setup continues regardless --
    the key still gets saved either way, just unverifiable until the package is
    there).
    """
    entry = _SETUP_PROVIDER_PACKAGE.get(provider_name)
    if entry is None:
        return True
    module_name, extra_name = entry
    try:
        __import__(module_name)
        return True
    except ImportError:
        pass

    click.echo(
        f"\n{provider_name} models need the \"{extra_name}\" extra, which isn't "
        f"installed yet (pip install \"mazu[{extra_name}]\")."
    )
    if not click.confirm("Install it now?", default=True):
        click.echo("Skipping -- the key will still be saved, but verification below will fail until it's installed.\n")
        return False

    import subprocess
    import sys

    result = subprocess.run([sys.executable, "-m", "pip", "install", f"mazu[{extra_name}]"])
    if result.returncode != 0:
        click.echo(f"Install failed (exit {result.returncode}) -- continuing anyway; try `pip install mazu[{extra_name}]` yourself.\n")
        return False
    click.echo()
    return True


@main.command("setup")
def setup_wizard() -> None:
    """Interactive first-run wizard: pick a provider, paste an API key, verify it
    works, and initialize the current directory. Everything it does is also doable
    piece by piece via `mazu config set` / `mazu init` / `mazu doctor` -- this just
    walks through them in one guided pass for a first-time setup."""
    from mazu.llm.client import _PROVIDER_DEFAULT_MODELS, _PROVIDERS

    click.echo("Mazu setup -- let's get you connected to a model provider.\n")
    provider_name = click.prompt(
        "Which provider do you want to use?",
        type=click.Choice(_SETUP_PROVIDER_CHOICES),
        default="anthropic",
    )
    provider = _PROVIDERS[provider_name]
    env_var = provider.api_key_env

    _ensure_setup_provider_package(provider_name)

    key = click.prompt(f"Paste your {env_var}", hide_input=True)
    config_key = f"{provider_name}_api_key"
    set_config_value(config_key, key)
    click.echo(f"Saved to {config_path()} (masked in `mazu config list`).\n")

    if click.confirm("Verify this key works with a real API call now?", default=True):
        import os

        # Verifying in-process needs the key in the environment right now --
        # set_config_value() only persists it to disk; env vars aren't re-read from
        # config.toml until the next command's load_config() call.
        os.environ[env_var] = key
        model = _PROVIDER_DEFAULT_MODELS[provider_name]
        result = check_live_api_key(provider_name, model)
        click.echo(f"[{result.status.upper()}] {result.message}")
        if result.status != "ok":
            click.echo(
                "The key is still saved -- fix and re-run `mazu setup`, or "
                "`mazu config set` directly, whenever you're ready."
            )
        click.echo()

    default_model_choice = _PROVIDER_DEFAULT_MODELS[provider_name]
    if click.confirm(f"Set {default_model_choice} as your default model?", default=True):
        set_config_value("default_model", default_model_choice)
        click.echo(f"default_model set to {default_model_choice}.\n")

    root = Path.cwd()
    if not (root / ".mazu").exists():
        if click.confirm(f"Initialize Mazu in the current directory ({root})?", default=True):
            click.get_current_context().invoke(init)

    click.echo('\nSetup complete. Try `mazu chat` or `mazu run "..."` to get started.')


MODELS_DISCLAIMER = (
    "Context windows and pricing are best-effort (see mazu/llm/capabilities.py, "
    "mazu/llm/pricing.py) and may be stale -- treat as approximate."
)


@main.command("models")
@click.option(
    "--json", "as_json", is_flag=True, default=False,
    help="Emit machine-readable JSON instead of formatted text.",
)
def models_cmd(as_json: bool) -> None:
    """Show what Mazu knows about each provider/model: real streaming support, tool
    use, context window, and approximate pricing. Best-effort and may go stale --
    verify against your provider's own docs before relying on it for capacity planning."""
    rows = list_capabilities()
    if as_json:
        emit_json({"models": [dataclasses.asdict(r) for r in rows], "note": MODELS_DISCLAIMER})
        return
    click.echo(f"{'MODEL':<32} {'STREAM':<7} {'TOOLS':<6} {'CONTEXT':<10} {'$/1M IN':<9} {'$/1M OUT'}")
    for r in rows:
        key = f"{r.provider}:{r.model}"
        stream = "yes" if r.streaming else "no"
        tools = "yes" if r.tool_use else "no"
        ctx = f"{r.context_window:,}" if r.context_window is not None else "?"
        price_in = f"${r.input_price_per_million:.2f}" if r.input_price_per_million is not None else "?"
        price_out = f"${r.output_price_per_million:.2f}" if r.output_price_per_million is not None else "?"
        click.echo(f"{key:<32} {stream:<7} {tools:<6} {ctx:<10} {price_in:<9} {price_out}")
    click.echo(f"\n{MODELS_DISCLAIMER}")


def _mask_secret(value: str) -> str:
    if len(value) <= 4:
        return "*" * len(value)
    return "*" * (len(value) - 4) + value[-4:]


@main.group("config")
def config_group() -> None:
    """Manage persistent settings (~/.mazu/config.toml): default model, per-provider
    API keys. Env vars always take priority over anything set here."""


@config_group.command("list")
def config_list() -> None:
    """Show every config value currently set. API keys are masked."""
    values = list_config()
    if not values:
        click.echo(f"No config set. ({config_path()} doesn't exist or is empty.)")
        return
    for key, value in sorted(values.items()):
        display = _mask_secret(value) if key in _SECRET_CONFIG_KEYS else value
        click.echo(f"{key} = {display}")


@config_group.command("set")
@click.argument("key")
@click.argument("value")
def config_set(key: str, value: str) -> None:
    """Set a config value, e.g. `mazu config set default_model anthropic:claude-opus-4-8`."""
    try:
        set_config_value(key, value)
    except ValueError as e:
        raise click.UsageError(str(e))
    display = _mask_secret(value) if key in _SECRET_CONFIG_KEYS else value
    click.echo(f"Set {key} = {display}")


@config_group.command("unset")
@click.argument("key")
def config_unset(key: str) -> None:
    """Remove a config value."""
    ok = unset_config_value(key)
    click.echo(f"Unset {key}." if ok else f"{key} was not set.")


@main.command()
@click.option(
    "--model",
    default=None,
    help="Override the model, e.g. 'deepseek:deepseek-chat' (default: env MAZU_MODEL, "
    "or auto-detected from whichever provider's API key is set).",
)
@click.option(
    "--shell-allowlist",
    default=None,
    help="Comma-separated program names (e.g. 'git,npm,pytest') -- if set, shell "
    "commands are only allowed if they start with one of these. The safety denylist "
    "still applies on top regardless. Default: no allowlist, every non-denylisted "
    "command is allowed (unchanged behavior).",
)
@click.option(
    "--resume",
    "resume_session_id",
    default=None,
    metavar="SESSION_ID",
    help="Continue a past chat session, replaying its full saved history first. "
    "See `mazu chat --list` for session ids.",
)
@click.option(
    "--list",
    "list_sessions",
    is_flag=True,
    default=False,
    help="List past chat sessions in this project (most recently active first) and exit.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="With --list, print sessions as a JSON array instead of a table.",
)
@click.option(
    "--delete",
    "delete_session_id",
    default=None,
    metavar="SESSION_ID",
    help="Permanently delete a past chat session's saved history and exit. "
    "See `mazu chat --list` for session ids.",
)
@click.option(
    "--auto-approve",
    is_flag=True,
    default=False,
    help="Run destructive tools (shell commands, file/skill deletion) without asking for "
    "confirmation each time. The safety denylist and --shell-allowlist still apply on top "
    "regardless -- this only skips the interactive y/N prompt. Off by default; can also be "
    "toggled mid-session with /auto.",
)
@click.option(
    "--max-cost",
    default=None,
    type=float,
    help="Stop this chat session once estimated spend reaches this many USD. "
    "Checked after each model call, so the call that reaches the limit is still charged. "
    "Ignored with a warning if the selected model has no pricing data.",
)
def chat(
    model: str | None,
    shell_allowlist: str | None,
    resume_session_id: str | None,
    list_sessions: bool,
    as_json: bool,
    delete_session_id: str | None,
    auto_approve: bool,
    max_cost: float | None,
) -> None:
    """Start an interactive chat session in the current directory."""
    root = Path.cwd()

    if delete_session_id is not None:
        chat_store = ChatStore(_chat_db_path(root))
        ok = chat_store.delete_session(delete_session_id)
        chat_store.close()
        if ok:
            click.echo(f"Deleted chat session {delete_session_id}.")
        else:
            click.echo(f"No chat session found with id {delete_session_id}.")
        return

    if list_sessions:
        chat_store = ChatStore(_chat_db_path(root))
        rows = chat_store.list_sessions(limit=50)
        chat_store.close()
        if as_json:
            emit_json([row_to_dict(r) for r in rows])
            return
        if not rows:
            click.echo("No chat sessions yet in this project.")
            return
        for row in rows:
            title = row["title"] or "(no title)"
            click.echo(
                f"{row['session_id']}  {row['updated_at']}  "
                f"{row['message_count']} message(s)  {title}"
            )
        return

    ensure_api_key(model)
    ensure_gitignore(root)

    memory_store = MemoryStore(_memory_db_path(root))
    global_memory_store = MemoryStore(_global_memory_db_path())
    skill_manager = SkillManager(root)
    checkpoint_manager = CheckpointManager(root)
    usage_store = UsageStore(_usage_db_path())
    action_log_store = ActionLogStore(_action_log_db_path(root))
    chat_store = ChatStore(_chat_db_path(root))
    belief_log = BeliefShadowLogStore(_belief_shadow_db_path(root))

    resumed_messages = None
    if resume_session_id is not None:
        resumed_messages = chat_store.get_messages(resume_session_id)
        if not resumed_messages:
            chat_store.close()
            click.echo(f"No saved messages found for chat session {resume_session_id}.")
            return
        session_id = resume_session_id
        click.echo(f"Resuming chat {session_id} ({len(resumed_messages)} prior message(s)).")
        if model is None:
            # Real bug found live: without this, resuming always fell back to
            # --model/MAZU_MODEL/default_model() as if the session had never used
            # anything else -- silently reverting a conversation that had been
            # switched to a different model mid-chat back to whatever the FIRST
            # turn used. An explicit --model on THIS invocation still wins (it's
            # the more specific, just-stated intent).
            stored_session = chat_store.get_session(resume_session_id)
            if stored_session is not None and stored_session["model"]:
                model = stored_session["model"]
    else:
        session_id = str(uuid.uuid4())

    registry = _build_registry(
        root, memory_store, global_memory_store, skill_manager, session_id, belief_log=belief_log
    )

    run_chat_loop(
        registry,
        session_id=session_id,
        memory_store=memory_store,
        global_memory_store=global_memory_store,
        skill_manager=skill_manager,
        checkpoint_manager=checkpoint_manager,
        model=model,
        usage_store=usage_store,
        action_log_store=action_log_store,
        chat_store=chat_store,
        resumed_messages=resumed_messages,
        shell_allowlist=_parse_shell_allowlist(shell_allowlist),
        belief_log=belief_log,
        auto_approve=auto_approve,
        max_cost=max_cost,
    )


@main.command()
@click.argument("task", required=False)
@click.option("--max-steps", default=15, show_default=True, help="Stop after this many tool-use rounds.")
@click.option(
    "--checkpoint-every", default=1, show_default=True, help="Snapshot every N rounds."
)
@click.option(
    "--allow-shell",
    is_flag=True,
    default=False,
    help="Skip the confirmation prompt for shell commands (a hardcoded safety denylist still applies).",
)
@click.option(
    "--keep-checkpoints",
    default=None,
    type=click.IntRange(min=0),
    help="Keep this many most-recent checkpoints on disk, pruning older ones automatically (default: 50).",
)
@click.option(
    "--max-cost",
    default=None,
    type=float,
    help="Stop once the estimated spend (approximate, based on a built-in pricing table) "
    "reaches this many USD. Ignored with a warning if the model has no pricing data. "
    "Checked after each step completes, so one step's cost can land after the limit is "
    "reached before the run stops.",
)
@click.option(
    "--shell-allowlist",
    default=None,
    help="Comma-separated program names (e.g. 'git,npm,pytest') -- if set, shell "
    "commands are only allowed if they start with one of these. The safety denylist "
    "still applies on top regardless. Default: no allowlist, every non-denylisted "
    "command is allowed (unchanged behavior).",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Show what the task would do -- which files would be written/edited and which "
    "shell commands would run -- without touching disk, executing anything, or creating "
    "checkpoints. Read-only tools (read_file, list_dir, glob_files, recall) still run for "
    "real so the model can gather real information while planning.",
)
@click.option(
    "--resume",
    "resume_run_id",
    default=None,
    help="Resume an earlier run by its id (shown in the end-of-run report, or via `mazu "
    "runs`), continuing from its last checkpoint's conversation state. Reuses that run's "
    "original task/model/options exactly -- other flags on this invocation are ignored. "
    "Mutually exclusive with passing a new TASK.",
)
@click.option(
    "--from-checkpoint",
    "from_checkpoint_id",
    default=None,
    help="Fork a new, divergent line of execution from an earlier checkpoint's state "
    "(git commit + memory.db + skills), then run TASK on it -- unlike --resume, this is "
    "NOT a continuation of the original run: it gets its own new run id on a new git "
    "branch, and the original branch's later history is untouched. Requires --branch. "
    "Mutually exclusive with --resume.",
)
@click.option(
    "--branch",
    "fork_branch_name",
    default=None,
    help="Name for the new git branch created by --from-checkpoint. Required together "
    "with --from-checkpoint.",
)
@click.option("--model", default=None, help="Override the model.")
@click.option(
    "--auto-commit-baseline",
    is_flag=True,
    default=False,
    help="If the working tree has uncommitted changes, commit them as a plain git commit "
    "(not a full Mazu checkpoint) before starting, instead of refusing to run. Off by "
    "default -- an unattended run silently committing your in-progress changes is "
    "surprising unless you've opted in.",
)
@click.option(
    "--protect-tests",
    is_flag=True,
    default=False,
    help="Tell the agent not to edit, delete or weaken existing tests to make its change "
    "pass. Off by default; added after a benchmark showed agents rewriting a passing test "
    "to fit their own fix.",
)
@click.option(
    "--verify",
    is_flag=True,
    default=False,
    help="Verify-and-Heal: automatically detect and run the project's test command when the "
    "agent signals completion; if tests fail, feed the failure output back so the agent "
    "self-corrects before finishing.",
)
@click.option(
    "--test-command",
    "verify_command",
    default=None,
    help="Explicit verification command to run when the agent finishes (implies Verify-and-Heal).",
)
@click.option(
    "--rollback-on-fail",
    is_flag=True,
    default=False,
    help="When verification is enabled and still fails at run end, automatically restore the "
    "clean pre-run checkpoint so the working tree is never left broken.",
)
def run(
    task: str | None,
    max_steps: int,
    checkpoint_every: int,
    allow_shell: bool,
    keep_checkpoints: int | None,
    max_cost: float | None,
    shell_allowlist: str | None,
    dry_run: bool,
    resume_run_id: str | None,
    from_checkpoint_id: str | None,
    fork_branch_name: str | None,
    model: str | None,
    auto_commit_baseline: bool,
    protect_tests: bool,
    verify: bool,
    verify_command: str | None,
    rollback_on_fail: bool,
) -> None:
    """Run a task autonomously (multi-step, unattended), checkpointing along the way."""
    root = Path.cwd()
    ensure_gitignore(root)
    checkpoint_kwargs = {"retention": keep_checkpoints} if keep_checkpoints is not None else {}
    checkpoint_manager = CheckpointManager(root, **checkpoint_kwargs)
    run_store = RunStore(_runs_db_path(root))

    if from_checkpoint_id is not None and resume_run_id is not None:
        run_store.close()
        raise click.UsageError("Pass either --from-checkpoint or --resume, not both.")
    if fork_branch_name is not None and from_checkpoint_id is None:
        run_store.close()
        raise click.UsageError("--branch requires --from-checkpoint.")

    resume_messages = None
    origin_checkpoint_id = None
    parent_run_id = None
    branch_name = None
    if from_checkpoint_id is not None:
        if not fork_branch_name:
            run_store.close()
            raise click.UsageError("--from-checkpoint requires --branch <new-branch-name>.")
        if task is None:
            run_store.close()
            raise click.UsageError("--from-checkpoint requires a TASK to run on the new branch.")
        try:
            origin_entry = checkpoint_manager.show_entry(from_checkpoint_id)
        except ValueError as e:
            run_store.close()
            click.echo(str(e))
            return
        try:
            fork_result = checkpoint_manager.fork(origin_entry["id"], fork_branch_name)
        except ValueError as e:
            run_store.close()
            click.echo(str(e))
            return
        origin_checkpoint_id = origin_entry["id"]
        parent_run_id = origin_entry.get("session_id")
        branch_name = fork_branch_name
        resume_messages = fork_result["messages"]
        click.echo(
            f"Forked from {origin_checkpoint_id} onto new branch {branch_name!r} "
            f"({len(resume_messages)} prior message(s)). Will run: {task}"
        )
    elif resume_run_id is not None:
        if task is not None:
            run_store.close()
            raise click.UsageError("Pass either a new TASK or --resume <run_id>, not both.")
        run_row = run_store.get(resume_run_id)
        if run_row is None:
            run_store.close()
            click.echo(f"No run found with id {resume_run_id}.")
            return
        checkpoint_entry = checkpoint_manager.latest_for_session(resume_run_id)
        if checkpoint_entry is None:
            run_store.close()
            click.echo(
                f"No checkpoint found for run {resume_run_id} -- nothing to resume from "
                "(a dry run never checkpoints, and a run that failed before its first "
                "checkpoint-every boundary has no saved state either)."
            )
            return
        resume_messages = checkpoint_manager.inspect_conversation(checkpoint_entry["id"])
        task = run_row["task"]
        model = run_row["model"]
        max_steps = run_row["max_steps"]
        checkpoint_every = run_row["checkpoint_every"]
        allow_shell = bool(run_row["allow_shell"])
        shell_allowlist = run_row["shell_allowlist"]
        max_cost = run_row["max_cost"]
        dry_run = bool(run_row["dry_run"])
        click.echo(
            f"Resuming run {resume_run_id} from {checkpoint_entry['id']} "
            f"({len(resume_messages)} prior message(s)). Using this run's original config: "
            f"model={model} max-steps={max_steps} checkpoint-every={checkpoint_every} "
            f"allow-shell={allow_shell} dry-run={dry_run}."
        )
    elif task is None:
        run_store.close()
        raise click.UsageError("Provide a TASK, or use --resume <run_id> to continue an earlier run.")

    ensure_api_key(model)
    if model is None and task is not None:
        _print_router_suggestion(root, task)

    memory_store = MemoryStore(_memory_db_path(root))
    global_memory_store = MemoryStore(_global_memory_db_path())
    skill_manager = SkillManager(root)
    usage_store = UsageStore(_usage_db_path())
    action_log_store = ActionLogStore(_action_log_db_path(root))
    belief_log = BeliefShadowLogStore(_belief_shadow_db_path(root))
    session_id = resume_run_id if resume_run_id is not None else str(uuid.uuid4())

    registry = _build_registry(
        root, memory_store, global_memory_store, skill_manager, session_id, dry_run=dry_run,
        belief_log=belief_log,
    )

    run_autonomous(
        registry,
        task=task,
        session_id=session_id,
        checkpoint_manager=checkpoint_manager,
        memory_store=memory_store,
        global_memory_store=global_memory_store,
        skill_manager=skill_manager,
        max_steps=max_steps,
        checkpoint_every=checkpoint_every,
        allow_shell=allow_shell,
        max_cost=max_cost,
        model=model,
        usage_store=usage_store,
        action_log_store=action_log_store,
        shell_allowlist=_parse_shell_allowlist(shell_allowlist),
        dry_run=dry_run,
        run_store=run_store,
        resume_messages=resume_messages,
        origin_checkpoint_id=origin_checkpoint_id,
        parent_run_id=parent_run_id,
        branch_name=branch_name,
        belief_log=belief_log,
        auto_commit_baseline=auto_commit_baseline,
        protect_tests=protect_tests,
        verify_command=verify_command or ("auto" if verify else None),
        rollback_on_fail=rollback_on_fail,
    )


@main.command("runs")
@click.option("--limit", default=20, show_default=True, type=int)
@click.option(
    "--json", "as_json", is_flag=True, default=False,
    help="Emit machine-readable JSON instead of formatted text.",
)
def runs_cmd(limit: int, as_json: bool) -> None:
    """List recent `mazu run` invocations: id, status, stop reason, step progress."""
    root = Path.cwd()
    store = RunStore(_runs_db_path(root))
    rows = store.list_runs(limit=limit)
    store.close()
    if as_json:
        emit_json(
            [
                {
                    **row_to_dict(r, bool_fields=("dry_run", "allow_shell")),
                    "shell_allowlist": r["shell_allowlist"].split(",") if r["shell_allowlist"] else [],
                }
                for r in rows
            ]
        )
        return
    if not rows:
        click.echo("No runs recorded yet.")
        return
    for r in rows:
        dry_marker = " [dry-run]" if r["dry_run"] else ""
        click.echo(
            f"{r['id']}  [{r['status']}]{dry_marker}  stop: {r['stop_reason'] or '-'}  "
            f"step {r['last_step']}/{r['max_steps']}  checkpoints: {r['checkpoints_created']}  "
            f"{r['started_at']}"
        )


@main.group("router")
def router_group() -> None:
    """Inspect the local, project-scoped `mazu explore` history that router
    suggestions (the "[router] ... consider --model X" lines in `mazu run`/`mazu
    chat`) are computed from -- nothing here is a black box."""


@router_group.command("stats")
@click.option(
    "--task-type", default=None, type=click.Choice(TASK_TYPES),
    help="Filter to one task type (see mazu/runs/router.py's keyword heuristic). "
    "Omit to show stats across all explore history.",
)
@click.option(
    "--json", "as_json", is_flag=True, default=False,
    help="Emit machine-readable JSON instead of formatted text.",
)
def router_stats(task_type: str | None, as_json: bool) -> None:
    """Win rate, average cost, and test-pass rate per model, aggregated from every
    past `mazu explore` run in this project. This is the raw data any router
    suggestion is derived from -- recomputed fresh each call, never cached."""
    root = Path.cwd()
    run_store = RunStore(_runs_db_path(root))
    usage_store = UsageStore(_usage_db_path())
    stats = model_stats_by_task_type(run_store, usage_store, task_type=task_type)
    run_store.close()
    usage_store.close()

    if as_json:
        emit_json(
            [
                {
                    "model": s.model, "total": s.total, "wins": s.wins,
                    "win_rate": s.win_rate, "tested": s.tested, "passed": s.passed,
                    "pass_rate": s.pass_rate, "total_cost": s.total_cost, "avg_cost": s.avg_cost,
                }
                for s in stats
            ]
        )
        return
    if not stats:
        suffix = f" for task type '{task_type}'" if task_type else ""
        click.echo(f"No explore history recorded yet{suffix}.")
        return
    for s in stats:
        pass_str = f", tests passed {s.passed}/{s.tested}" if s.tested else ""
        click.echo(f"{s.model}: {s.wins}/{s.total} wins ({s.win_rate:.0%}), avg cost ~${s.avg_cost:.4f}{pass_str}")


@main.command("ui")
def ui_cmd() -> None:
    """Launch the terminal UI: browse checkpoints, memory, and the action log
    interactively. Requires the current directory to already be a Mazu project
    (`mazu init` first) and the optional `mazu[ui]` extra."""
    root = Path.cwd()
    if not (root / ".mazu").exists():
        click.echo("No .mazu/ here yet -- run `mazu init` first.")
        return
    try:
        from mazu.ui.app import MazuApp
    except ImportError:
        click.echo(
            'The terminal UI needs the "ui" extra. Install it with: pip install "mazu[ui]"'
        )
        return
    MazuApp(root).run()


DEFAULT_COUNCIL_MODELS = "anthropic:claude-sonnet-5,anthropic:claude-opus-4-8"
DEFAULT_COUNCIL_LEAD = "anthropic:claude-opus-4-8"


@main.command()
@click.argument("question")
@click.option(
    "--models",
    default=None,
    help="Comma-separated provider:model list to ask independently, e.g. "
    "'anthropic:claude-sonnet-5,openai:gpt-5'. Defaults to `mazu config set "
    f"council_models ...` if set, else '{DEFAULT_COUNCIL_MODELS}'.",
)
@click.option(
    "--lead",
    default=None,
    help="Model that reviews all answers and gives the final recommendation. Defaults to "
    f"`mazu config set council_lead ...` if set, else '{DEFAULT_COUNCIL_LEAD}'.",
)
@click.option(
    "--max-cost",
    default=None,
    type=float,
    help="Stop once the estimated spend (approximate, based on a built-in pricing table) "
    "reaches this many USD across all council members combined. Ignored with a warning "
    "if none of the models have pricing data. Checked after each round completes, so one "
    "round's cost can land after the limit is reached before members stop; the lead "
    "synthesis call is skipped entirely if the budget is already exhausted.",
)
def council(question: str, models: str | None, lead: str | None, max_cost: float | None) -> None:
    """Ask multiple models the same question (read-only, advisory) and have a lead model
    pick the best answer. Costs one API call per model plus one for the lead — an opt-in,
    higher-cost mode for decisions worth a second (and third) opinion, not the default flow.
    """
    # Resolved at call time (not as click option defaults) so a config value set after
    # this process started -- e.g. by Curator's set_council_roster tool -- is picked up
    # on the next invocation without needing a code change or restart.
    models = models or list_config().get("council_models") or DEFAULT_COUNCIL_MODELS
    lead = lead or list_config().get("council_lead") or DEFAULT_COUNCIL_LEAD
    ensure_api_key(lead)  # members that lack a configured key fail individually and are reported, not fatal
    print_banner()
    root = Path.cwd()
    ensure_gitignore(root)

    memory_store = MemoryStore(_memory_db_path(root))
    global_memory_store = MemoryStore(_global_memory_db_path())
    skill_manager = SkillManager(root)
    usage_store = UsageStore(_usage_db_path())
    action_log_store = ActionLogStore(_action_log_db_path(root))
    session_id = str(uuid.uuid4())
    registry = _build_registry(root, memory_store, global_memory_store, skill_manager, session_id)

    model_list = [m.strip() for m in models.split(",") if m.strip()]
    try:
        run_council(
            question,
            models=model_list,
            lead_model=lead,
            full_registry=registry,
            memory_store=memory_store,
            global_memory_store=global_memory_store,
            skill_manager=skill_manager,
            usage_store=usage_store,
            session_id=session_id,
            action_log_store=action_log_store,
            max_cost=max_cost,
        )
    finally:
        memory_store.close()
        global_memory_store.close()
        usage_store.close()
        action_log_store.close()


def _auto_pick_models(root: Path, task: str, approaches: int) -> list[str]:
    """Ranks candidates by this project's own router history for this kind of task
    (win rate desc, then cost asc -- same ordering `mazu router stats` prints), then
    tops up with one model per other available provider (same auto-detect order as
    default_model()) for any slots history can't fill yet. Raises UsageError rather
    than padding with a repeated model -- an explore comparison with a duplicate
    entry burns money for zero comparative signal.
    """
    import os

    from mazu.llm.client import _PROVIDER_DEFAULT_MODELS, _PROVIDER_PRIORITY, _PROVIDERS
    from mazu.runs.router import classify_task, model_stats_by_task_type

    run_store = RunStore(_runs_db_path(root))
    usage_store = UsageStore(_usage_db_path())
    try:
        task_type = classify_task(task)
        stats = model_stats_by_task_type(run_store, usage_store, task_type=task_type)
    finally:
        run_store.close()
        usage_store.close()

    picks = [s.model for s in stats]  # already sorted: win rate desc, then cost asc
    for provider_name in _PROVIDER_PRIORITY:
        if os.environ.get(_PROVIDERS[provider_name].api_key_env):
            candidate = _PROVIDER_DEFAULT_MODELS[provider_name]
            if candidate not in picks:
                picks.append(candidate)

    if len(picks) < approaches:
        raise click.UsageError(
            f"--auto-models could only find {len(picks)} distinct model(s) (from router "
            f"history for '{task_type}' tasks plus available provider API keys) but "
            f"--approaches is {approaches}. Set more provider API keys, run more `mazu "
            "explore` sessions first to build history, or pass --models explicitly."
        )
    picked = picks[:approaches]
    click.echo(f"[auto-models] picked {', '.join(picked)} (task type: {task_type})")
    return picked


@main.command()
@click.argument("task")
@click.option(
    "--approaches",
    default=2,
    show_default=True,
    type=int,
    help=f"How many models to run in parallel (max {MAX_EXPLORE_APPROACHES}).",
)
@click.option(
    "--models",
    default=None,
    help="Comma-separated provider:model list, one per approach -- required whenever "
    "--approaches is more than 1 (silently repeating the same default model would "
    "burn money with no comparative signal, so this refuses rather than guesses).",
)
@click.option(
    "--auto-models",
    is_flag=True,
    default=False,
    help="Fill --models automatically: this project's router history (see `mazu router "
    "stats`) for this kind of task, ranked by past win rate, topped up with one model per "
    "other available provider (detected the same way `mazu run` auto-detects a default "
    "model). Mutually exclusive with --models. Fails loudly if fewer than --approaches "
    "distinct models can be found, rather than silently repeating one.",
)
@click.option(
    "--from-checkpoint",
    "from_checkpoint_id",
    default=None,
    help="Fork all branches from this checkpoint instead of the current branch's most "
    "recent one.",
)
@click.option(
    "--test-command",
    default=None,
    help="Shell command run inside each branch's own worktree after its agent finishes "
    "(e.g. 'pytest -q') -- pass/fail becomes the primary ranking signal. Without this, "
    "branches are only ranked by estimated cost; no test-based winner is ever guessed.",
)
@click.option(
    "--max-cost",
    default=None,
    type=float,
    help="Stop once the estimated spend (approximate, based on a built-in pricing table) "
    "reaches this many USD, shared across ALL branches combined -- one expensive branch "
    "can cut its siblings short. Optional, but a loud warning is printed if omitted, "
    "since this runs N full autonomous agents in parallel with --allow-shell forced on.",
)
@click.option(
    "--max-steps", default=DEFAULT_MAX_EXPLORE_STEPS, show_default=True, help="Per-branch step limit."
)
def explore(
    task: str,
    approaches: int,
    models: str | None,
    auto_models: bool,
    from_checkpoint_id: str | None,
    test_command: str | None,
    max_cost: float | None,
    max_steps: int,
) -> None:
    """Fork N branches from one checkpoint, run TASK on each with a different model
    in parallel (real git worktrees, not sequential checkouts), optionally evaluate
    each with --test-command, and print a ranked comparison. Opt-in only -- never
    triggered by `mazu run`/`mazu chat`. Nothing is auto-merged or auto-adopted;
    every branch's adoption command is printed for you to run yourself.
    """
    if approaches > MAX_EXPLORE_APPROACHES:
        raise click.UsageError(
            f"--approaches {approaches} exceeds the maximum of {MAX_EXPLORE_APPROACHES} "
            "(a hard cap so a typo can't turn into an accidental large bill)."
        )
    if models and auto_models:
        raise click.UsageError("--models and --auto-models cannot be combined -- pick one.")

    root = Path.cwd()

    if auto_models:
        model_list = _auto_pick_models(root, task, approaches)
    else:
        if approaches > 1 and not models:
            raise click.UsageError(
                "--models is required whenever --approaches is more than 1 -- pass one "
                "provider:model per approach, e.g. --models "
                "anthropic:claude-sonnet-5,deepseek:deepseek-chat, or use --auto-models."
            )
        model_list = [m.strip() for m in models.split(",") if m.strip()] if models else [None]
        if len(model_list) != approaches:
            raise click.UsageError(
                f"--models lists {len(model_list)} model(s) but --approaches is {approaches} -- "
                "these must match exactly, one model per branch."
            )

    ensure_gitignore(root)
    checkpoint_manager = CheckpointManager(root)

    for model in model_list:
        ensure_api_key(model)

    print_banner()
    click.echo(
        f"[cost] Explore mode runs {approaches} full autonomous agents in parallel — "
        f"expect roughly {approaches}x the cost of a single `mazu run`, plus each branch "
        "may make multiple tool-call rounds."
    )
    click.echo(
        "[safety] --allow-shell is forced on for every branch (parallel/unattended "
        "branches cannot use the interactive confirmation prompt); the hardcoded shell "
        "denylist still applies."
    )
    if max_cost is None:
        click.echo(
            "[cost] warning: no --max-cost set — this runs with no shared spending cap."
        )
    else:
        click.echo(f"[cost] Shared budget across all {approaches} branches: ${max_cost:.2f}.")

    try:
        results = run_explore(
            task,
            models=model_list,
            root=root,
            checkpoint_manager=checkpoint_manager,
            from_checkpoint_id=from_checkpoint_id,
            max_cost=max_cost,
            test_command=test_command,
            max_steps=max_steps,
        )
    except ValueError as e:
        click.echo(str(e))
        return
    except RuntimeError as e:
        click.echo(f"[error] {e}")
        return

    click.echo("\n" + format_explore_report(results, test_command))


@main.group(invoke_without_command=True)
@click.pass_context
def checkpoint(ctx: click.Context) -> None:
    """Manually snapshot the current code + memory state, or manage checkpoints.
    Run with no subcommand to take a snapshot (no live conversation to attach)."""
    if ctx.invoked_subcommand is not None:
        return
    root = Path.cwd()
    ensure_gitignore(root)
    checkpoint_manager = CheckpointManager(root)
    entry = checkpoint_manager.snapshot(messages=[], trigger="manual_cli")
    click.echo(f"Checkpoint {entry['id']} saved (commit {entry['git_commit'][:8]}).")


@checkpoint.command("list")
@click.option(
    "--json", "as_json", is_flag=True, default=False,
    help="Emit machine-readable JSON instead of formatted text.",
)
def checkpoint_list(as_json: bool) -> None:
    """List all checkpoints for the current project, most recent last."""
    root = Path.cwd()
    checkpoint_manager = CheckpointManager(root)
    entries = checkpoint_manager.list_checkpoints()
    if as_json:
        click.echo(json.dumps(entries, indent=2))
        return
    if not entries:
        click.echo("No checkpoints yet.")
        return
    for entry in entries:
        click.echo(
            f"{entry['id']}  {entry['created_at']}  ({entry['trigger']}) {entry['summary']}"
        )


@checkpoint.command("show")
@click.argument("checkpoint_id", required=False)
def checkpoint_show(checkpoint_id: str | None) -> None:
    """Show one checkpoint's full detail (defaults to the most recent one)."""
    root = Path.cwd()
    checkpoint_manager = CheckpointManager(root)
    try:
        entry = checkpoint_manager.show_entry(checkpoint_id)
    except ValueError as e:
        click.echo(str(e))
        return
    click.echo(f"Checkpoint {entry['id']}")
    click.echo(f"  Created:          {entry['created_at']}")
    click.echo(f"  Trigger:          {entry['trigger']}")
    click.echo(f"  Summary:          {entry['summary']}")
    click.echo(f"  Git commit:       {entry['git_commit'][:8]}")
    click.echo(f"  Conversation:     {entry['message_count']} message(s)")
    click.echo(f"  Memory snapshot:  {'yes' if entry['has_memory_snapshot'] else 'no'}")
    click.echo(f"  Skills snapshot:  {'yes' if entry['has_skills_snapshot'] else 'no'}")


@checkpoint.command("diff")
@click.argument("checkpoint_id", required=False)
def checkpoint_diff(checkpoint_id: str | None) -> None:
    """Show what's changed between a checkpoint and the current working tree
    (defaults to the most recent checkpoint). Read-only -- does not touch anything,
    unlike `mazu rollback`."""
    root = Path.cwd()
    checkpoint_manager = CheckpointManager(root)
    try:
        entry, diff = checkpoint_manager.diff_against_current(checkpoint_id)
    except ValueError as e:
        click.echo(str(e))
        return
    click.echo(f"Diff since {entry['id']} ({entry['created_at']}):\n")
    if diff.strip():
        click.echo(diff)
    else:
        click.echo("(no changes)")


@checkpoint.command("inspect")
@click.argument("checkpoint_id", required=False)
@click.option("--memory", "show_memory", is_flag=True, default=False, help="Show the memory captured in this checkpoint's snapshot.")
@click.option("--conversation", "show_conversation", is_flag=True, default=False, help="Show the conversation transcript captured in this checkpoint.")
def checkpoint_inspect(checkpoint_id: str | None, show_memory: bool, show_conversation: bool) -> None:
    """Show the actual content of a checkpoint's snapshot -- not just its metadata
    (see `checkpoint show` for that). Reads straight from the frozen snapshot, not
    the live/current state, so this reflects exactly what things looked like at
    that point in history."""
    if not show_memory and not show_conversation:
        click.echo("Pass --memory and/or --conversation to choose what to show.")
        return
    root = Path.cwd()
    checkpoint_manager = CheckpointManager(root)
    try:
        entry = checkpoint_manager.show_entry(checkpoint_id)
    except ValueError as e:
        click.echo(str(e))
        return

    click.echo(f"Checkpoint {entry['id']} ({entry['created_at']})\n")

    if show_memory:
        memories = checkpoint_manager.inspect_memory(entry["id"])
        click.echo(f"Memory snapshot ({len(memories)} active row(s)):")
        if not memories:
            click.echo("  (none captured)")
        for m in memories:
            click.echo(f"  [{m['id']}] ({m['category']}) {m['title']}: {m['body']}")
        click.echo()

    if show_conversation:
        messages = checkpoint_manager.inspect_conversation(entry["id"])
        click.echo(f"Conversation snapshot ({len(messages)} message(s)):")
        if not messages:
            click.echo("  (none captured)")
        for msg in messages:
            content = msg["content"]
            text = content if isinstance(content, str) else str(content)
            preview = text if len(text) <= 200 else text[:200] + "..."
            click.echo(f"  [{msg['role']}] {preview}")


@checkpoint.command("compare")
@click.argument("checkpoint_id_a")
@click.argument("checkpoint_id_b")
def checkpoint_compare(checkpoint_id_a: str, checkpoint_id_b: str) -> None:
    """Diff between two checkpoints directly, not either one vs. the current
    working tree (see `checkpoint diff` for that)."""
    root = Path.cwd()
    checkpoint_manager = CheckpointManager(root)
    try:
        entry_a, entry_b, diff = checkpoint_manager.compare(checkpoint_id_a, checkpoint_id_b)
    except ValueError as e:
        click.echo(str(e))
        return
    click.echo(f"Diff from {entry_a['id']} ({entry_a['created_at']}) to {entry_b['id']} ({entry_b['created_at']}):\n")
    click.echo(diff if diff.strip() else "(no changes)")


def _common_ancestor_id(
    checkpoint_manager: CheckpointManager, checkpoint_id_a: str, checkpoint_id_b: str, max_hops: int = 20
) -> str | None:
    """Walks each checkpoint's parent_checkpoint_id chain looking for the first id
    shared by both -- purely a readability aid for `compare-branches`, recomputed on
    demand from data already in index.json rather than tracked as its own stored
    field. Capped at max_hops so a corrupted/cyclic parent chain (should never
    happen, but this is display code, not something that should be able to hang)
    can't cause an unbounded walk.
    """
    by_id = {e["id"]: e for e in checkpoint_manager.list_checkpoints()}

    def ancestors(start_id: str) -> list[str]:
        chain = []
        current_id = start_id
        hops = 0
        while current_id is not None and current_id in by_id and hops < max_hops:
            chain.append(current_id)
            current_id = by_id[current_id].get("parent_checkpoint_id")
            hops += 1
        return chain

    chain_a = ancestors(checkpoint_id_a)
    chain_b = set(ancestors(checkpoint_id_b))
    return next((cid for cid in chain_a if cid in chain_b), None)


@checkpoint.command("compare-branches")
@click.argument("run_id_a")
@click.argument("run_id_b")
def checkpoint_compare_branches(run_id_a: str, run_id_b: str) -> None:
    """Compare two runs' outcomes side by side -- status, steps, estimated cost,
    checkpoints, memories saved -- plus a diff between their final checkpointed
    states. Meant for comparing sibling branches forked from a shared ancestor
    checkpoint (`mazu run --from-checkpoint`), but works for any two run ids."""
    root = Path.cwd()
    run_store = RunStore(_runs_db_path(root))
    row_a = run_store.get(run_id_a)
    row_b = run_store.get(run_id_b)
    if row_a is None or row_b is None:
        missing = run_id_a if row_a is None else run_id_b
        run_store.close()
        click.echo(f"No run found with id {missing}.")
        return
    run_store.close()

    usage_store = UsageStore(_usage_db_path())
    cost_a = usage_store.summary(session_id=run_id_a)["total_cost"]
    cost_b = usage_store.summary(session_id=run_id_b)["total_cost"]
    usage_store.close()

    def _print_run(label: str, row, cost: float) -> None:
        click.echo(f"{label}: {row['id']}")
        click.echo(f"  Branch:            {row['branch_name'] or '(default)'}")
        click.echo(f"  Status:            {row['status']}")
        click.echo(f"  Stop reason:       {row['stop_reason'] or 'unknown'}")
        click.echo(f"  Steps:             {row['last_step']}/{row['max_steps']}")
        click.echo(f"  Checkpoints:       {row['checkpoints_created']}")
        click.echo(f"  Memories saved:    {row['memories_saved']}")
        click.echo(f"  Estimated cost:    ~${cost:.4f}")
        click.echo(f"  Final checkpoint:  {row['last_checkpoint_id'] or '(none)'}")

    _print_run("Run A", row_a, cost_a)
    click.echo()
    _print_run("Run B", row_b, cost_b)
    click.echo()

    if not row_a["last_checkpoint_id"] or not row_b["last_checkpoint_id"]:
        click.echo("At least one run has no checkpoints -- nothing to diff.")
        return

    checkpoint_manager = CheckpointManager(root)
    try:
        entry_a, entry_b, diff = checkpoint_manager.compare(
            row_a["last_checkpoint_id"], row_b["last_checkpoint_id"]
        )
    except ValueError as e:
        click.echo(str(e))
        return

    ancestor_id = _common_ancestor_id(checkpoint_manager, entry_a["id"], entry_b["id"])
    if ancestor_id is not None:
        click.echo(f"Common ancestor: {ancestor_id}\n")

    click.echo(f"Diff between final states ({entry_a['id']} vs {entry_b['id']}):\n")
    click.echo(diff if diff.strip() else "(no changes)")


@checkpoint.command("prune")
@click.option(
    "--keep",
    default=None,
    type=click.IntRange(min=0),
    help="Keep this many most-recent checkpoints (default: 50). Git history is untouched — "
    "this only removes the redundant memory.db/skills/conversation.json copies.",
)
def checkpoint_prune(keep: int | None) -> None:
    """Delete on-disk snapshot data for checkpoints beyond the most recent N."""
    root = Path.cwd()
    checkpoint_kwargs = {"retention": keep} if keep is not None else {}
    checkpoint_manager = CheckpointManager(root, **checkpoint_kwargs)
    pruned = checkpoint_manager.prune()
    click.echo(f"Pruned {pruned} checkpoint(s)." if pruned else "Nothing to prune.")


@main.command("timeline")
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Emit machine-readable JSON instead of formatted text. Note: branch/"
    "parent_checkpoint_id may be entirely absent (not just null) on checkpoints "
    "recorded before branching support existed.",
)
def timeline(as_json: bool) -> None:
    """Readable history of every checkpoint: what changed since the previous one,
    and whether a memory/skills snapshot exists — a step-by-step view, not just a
    flat id list (see `mazu checkpoint list` for that)."""
    root = Path.cwd()
    checkpoint_manager = CheckpointManager(root)
    entries = checkpoint_manager.timeline_entries()
    if as_json:
        emit_json(entries)
        return
    if not entries:
        click.echo("No checkpoints yet.")
        return
    for index, entry in enumerate(entries):
        click.echo(f"{entry['id']}  {entry['created_at']}  ({entry['trigger']}) {entry['summary']}")
        click.echo(f"    commit: {entry['git_commit'][:8]}")
        if entry["files_changed"]:
            click.echo(f"    files:  {', '.join(entry['files_changed'])}")
        else:
            # Empty files_changed is ambiguous on its own: it means either "this is
            # a true root, nothing to diff against" OR "a real predecessor exists,
            # but that round simply didn't touch any tracked file" (e.g. a
            # read-only/inspection-only tool round) -- these are different facts and
            # showing the same "first checkpoint" message for both is misleading.
            # New entries carry parent_checkpoint_id explicitly (None = true root,
            # even for a non-zero index, e.g. the first checkpoint of a forked
            # branch). Older entries predating that field fall back to index 0,
            # matching this command's original pre-branching behavior exactly.
            has_parent = (
                entry["parent_checkpoint_id"] is not None
                if "parent_checkpoint_id" in entry
                else index > 0
            )
            if has_parent:
                click.echo("    files:  (no files changed since the previous checkpoint)")
            else:
                click.echo("    files:  (first checkpoint — nothing to compare against)")
        flags = []
        flags.append("memory" if entry["has_memory_snapshot"] else "no memory")
        flags.append("skills" if entry["has_skills_snapshot"] else "no skills")
        click.echo(f"    snapshot: {', '.join(flags)}")
        click.echo()


@main.command("branch-from")
@click.argument("checkpoint_id")
@click.argument("branch_name")
def branch_from(checkpoint_id: str, branch_name: str) -> None:
    """Create a new git branch pointing at a checkpoint's commit, without rolling
    back or touching your current branch/working tree. Git-only -- memory and
    skills stay as they currently are; use `mazu rollback` instead if you need
    those restored too. Switch to the new branch yourself when ready: `git
    checkout <branch_name>`."""
    root = Path.cwd()
    checkpoint_manager = CheckpointManager(root)
    try:
        entry = checkpoint_manager.branch_from(checkpoint_id, branch_name)
    except ValueError as e:
        click.echo(str(e))
        return
    click.echo(f"Created branch '{branch_name}' at {entry['id']} (commit {entry['git_commit'][:8]}).")
    click.echo(f"Your current branch is unchanged. Switch with: git checkout {branch_name}")


@main.command("usage")
@click.option(
    "--since-days",
    default=None,
    type=int,
    help="Only include the last N days (default: all time).",
)
@click.option(
    "--command",
    "command_filter",
    default=None,
    help="Only include calls tagged with this command (e.g. 'curator', 'run', 'chat', 'council').",
)
@click.option(
    "--json", "as_json", is_flag=True, default=False,
    help="Emit machine-readable JSON instead of formatted text.",
)
def usage_cmd(since_days: int | None, command_filter: str | None, as_json: bool) -> None:
    """Show estimated API spend across every mazu session (all projects, all
    providers) — approximate, based on the same built-in pricing table --max-cost
    uses, not a real billing figure."""
    store = UsageStore(_usage_db_path())
    summary = store.summary(since_days=since_days, command=command_filter)
    store.close()

    if as_json:
        click.echo(json.dumps(summary, indent=2))
        return

    if summary["total_calls"] == 0:
        click.echo("No usage recorded yet.")
        return

    window = f"last {since_days} day(s)" if since_days is not None else "all time"
    scope = f" (command={command_filter})" if command_filter else ""
    click.echo(f"Estimated spend ({window}){scope}: ${summary['total_cost']:.4f} across {summary['total_calls']} calls\n")
    click.echo("By model:")
    for row in summary["by_model"]:
        cost = f"${row['cost']:.4f}" if row["cost"] is not None else "(no pricing data)"
        click.echo(
            f"  {row['provider']}:{row['model']:<28} {row['calls']:>4} calls   "
            f"{row['input_tokens']:>8} in / {row['output_tokens']:>8} out   {cost}"
        )
    if summary["total_cache_read_tokens"] or summary["total_cache_write_tokens"]:
        click.echo(
            f"\nPrompt caching: {summary['total_cache_read_tokens']:,} cache-read token(s), "
            f"{summary['total_cache_write_tokens']:,} cache-write token(s) — cache reads are "
            f"billed at a fraction of the normal input rate and are already reflected in the "
            f"cost above. Only counted where the provider actually reports it (Anthropic, "
            f"and OpenAI-compatible providers with automatic prompt caching)."
        )
    if summary["has_unpriced_calls"]:
        click.echo(
            "\nNote: some calls used a model with no entry in the pricing table and "
            "aren't reflected in the totals above."
        )


@main.group(invoke_without_command=True)
@click.option(
    "--json", "as_json", is_flag=True, default=False,
    help="Emit machine-readable JSON instead of formatted text. Must come before "
    "the subcommand (a group-level flag): `mazu log --json show <id>`, not "
    "`mazu log show <id> --json`.",
)
@click.pass_context
def log(ctx: click.Context, as_json: bool) -> None:
    """Inspect the persistent agent action log: every tool call, across every
    session, in this project. With no subcommand, lists recent sessions."""
    ctx.ensure_object(dict)
    ctx.obj["as_json"] = as_json
    if ctx.invoked_subcommand is None:
        _print_recent_sessions(as_json)


def _print_recent_sessions(as_json: bool = False) -> None:
    store = ActionLogStore(_action_log_db_path(Path.cwd()))
    sessions = store.list_sessions()
    store.close()
    if as_json:
        emit_json([row_to_dict(s) for s in sessions])
        return
    if not sessions:
        click.echo("No actions recorded yet.")
        return
    for s in sessions:
        click.echo(
            f"{s['session_id']}  ({s['command']})  {s['action_count']} action(s), "
            f"{s['error_count']} not-ok  {s['started_at']} -> {s['last_at']}"
        )


@log.command("show")
@click.argument("session_id")
@click.pass_context
def log_show(ctx: click.Context, session_id: str) -> None:
    """Show the full action log for one session: every tool call, its input, outcome,
    and output, in order."""
    as_json = ctx.obj.get("as_json", False) if ctx.obj else False
    store = ActionLogStore(_action_log_db_path(Path.cwd()))
    actions = store.session_actions(session_id)
    store.close()
    if as_json:
        emit_json([row_to_dict(a) for a in actions])
        return
    if not actions:
        click.echo(f"No actions recorded for session {session_id}.")
        return
    for a in actions:
        click.echo(f"[{a['created_at']}] {a['tool_name']} — {a['outcome']}")
        click.echo(f"    input: {a['tool_input']}")
        click.echo(f"    output: {a['output_summary']}")
        if a["changed_file"]:
            click.echo(f"    changed: {a['changed_file']}")


@main.command()
@click.argument("checkpoint_id", required=False)
def rollback(checkpoint_id: str | None) -> None:
    """Roll back code + memory to a checkpoint (run outside an active `mazu chat` session)."""
    root = Path.cwd()
    checkpoint_manager = CheckpointManager(root)
    try:
        entry, diff_stat = checkpoint_manager.preview_rollback(checkpoint_id)
    except ValueError as e:
        click.echo(str(e))
        return
    click.echo(f"Rolling back to {entry['id']} ({entry['created_at']}): {entry['summary']}")
    if diff_stat.strip():
        click.echo(diff_stat)
    if not click.confirm("This discards code and memory changes since then. Proceed?"):
        click.echo("Rollback cancelled.")
        return
    checkpoint_manager.restore(entry["id"])
    click.echo(f"Restored to {entry['id']}. (Conversation state only restores inside a live `mazu chat` session.)")


@main.group()
def memory() -> None:
    """Inspect and manage project memory."""


@memory.command("list")
@click.option("--category", default=None, help="Filter by category.")
@click.option(
    "--global",
    "use_global",
    is_flag=True,
    default=False,
    help="List the global store (user_preference facts shared across every project) instead of this project's.",
)
@click.option(
    "--json", "as_json", is_flag=True, default=False,
    help="Emit machine-readable JSON instead of formatted text.",
)
def memory_list(category: str | None, use_global: bool, as_json: bool) -> None:
    """List stored memories for the current project."""
    db_path = _global_memory_db_path() if use_global else _memory_db_path(Path.cwd())
    store = MemoryStore(db_path)
    rows = store.search(category=category, limit=200)
    store.close()
    if as_json:
        memory_dicts = []
        for r in rows:
            d = row_to_dict(r, bool_fields=("pinned",))
            # embedding is an internal representation detail (only populated with
            # MAZU_SEMANTIC_MEMORY=1), not something a --json consumer needs -- exclude
            # it explicitly rather than relying on search()'s SELECT * to omit it (it
            # doesn't; SELECT * includes every column, embedding included).
            d.pop("embedding", None)
            memory_dicts.append(d)
        emit_json(memory_dicts)
        return
    if not rows:
        click.echo("No memories stored yet.")
        return
    for row in rows:
        pin = "*" if row["pinned"] else " "
        click.echo(
            f"[{row['id']:>4}]{pin} ({row['category']}, {row['source']}) {row['title']}"
        )
        click.echo(f"       {row['body']}")
        if row["tags"]:
            click.echo(f"       tags: {row['tags']}")
        retrieval_count = row["retrieval_count"] if "retrieval_count" in row.keys() else 0
        if retrieval_count:
            click.echo(f"       used {retrieval_count}x, last: {row['last_used_at']}")


_EXPORT_CATEGORY_ORDER = (
    "decision",
    "convention",
    "mistake",
    "task_outcome",
    "fact",
    "user_preference",
)


def _render_memories_markdown(items: list[dict]) -> str:
    if not items:
        return "# Memories\n\n_No memories stored yet._\n"

    grouped: dict[str, list[dict]] = {}
    for item in items:
        grouped.setdefault(item["category"], []).append(item)

    ordered_cats = [c for c in _EXPORT_CATEGORY_ORDER if c in grouped] + sorted(
        c for c in grouped if c not in _EXPORT_CATEGORY_ORDER
    )

    lines = ["# Memories"]
    for cat in ordered_cats:
        lines.append("")
        lines.append(f"## {cat}")
        for item in grouped[cat]:
            badges = [
                label
                for label, active in (
                    ("pinned", item.get("pinned")),
                    ("archived", item.get("archived")),
                )
                if active
            ]
            suffix = f" [{', '.join(badges)}]" if badges else ""
            lines.append("")
            lines.append(f"### {item['title']}{suffix}")
            lines.append(item["body"])
            raw_paths = item.get("file_paths")
            if raw_paths:
                paths = [p.strip() for p in str(raw_paths).split(",") if p.strip()]
                if paths:
                    formatted_paths = ", ".join(
                        f"[`{path}`]({quote(path)})" for path in paths
                    )
                    lines.append(f"- Files: {formatted_paths}")
    return "\n".join(lines) + "\n"


@memory.command("export")
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["md", "json"], case_sensitive=False),
    default="md",
    show_default=True,
    help="Export format: human-readable Markdown ('md') or portable JSON ('json').",
)
@click.option(
    "--output",
    "output_path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Write UTF-8 output to this file path instead of stdout.",
)
@click.option(
    "--global",
    "use_global",
    is_flag=True,
    default=False,
    help="Export from the global store (~/.mazu/global_memory.db) instead of this project's.",
)
@click.option(
    "--include-archived",
    is_flag=True,
    default=False,
    help="Include archived memories in the export.",
)
def memory_export(
    fmt: str,
    output_path: Path | None,
    use_global: bool,
    include_archived: bool,
) -> None:
    """Export stored memories as Markdown or JSON for backup or sharing."""
    db_path = _global_memory_db_path() if use_global else _memory_db_path(Path.cwd())
    items: list[dict] = []
    if output_path is not None:
        destination = output_path.resolve()
        for db in (_memory_db_path(Path.cwd()), _global_memory_db_path()):
            if destination == db.resolve() or (
                destination.exists() and db.exists() and destination.samefile(db)
            ):
                raise click.ClickException("Cannot export over a memory database.")
    if db_path.exists():
        rows = MemoryStore.list_for_export(db_path, include_archived=include_archived)
        for r in rows:
            d = row_to_dict(r, bool_fields=("pinned", "archived", "needs_review"))
            # Older stores can be exported without persisting schema migrations.
            d.setdefault("archived", False)
            d.setdefault("file_paths", None)
            d.pop("embedding", None)
            items.append(d)

    if fmt.lower() == "json":
        rendered = json.dumps(items, indent=2, ensure_ascii=False) + "\n"
    else:
        rendered = _render_memories_markdown(items)

    if output_path is not None:
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with click.open_file(output_path.absolute(), "w", encoding="utf-8", atomic=True) as out:
                out.write(rendered)
        except OSError as exc:
            raise click.ClickException(f"Cannot write {output_path}: {exc}") from exc
        click.echo(
            f"Exported {len(items)} memor{'y' if len(items) == 1 else 'ies'} to {output_path}."
        )
        return

    click.echo(rendered, nl=False)


@memory.command("forget")
@click.argument("memory_id", type=int)
@click.option(
    "--global",
    "use_global",
    is_flag=True,
    default=False,
    help="Forget from the global store instead of this project's.",
)
def memory_forget(memory_id: int, use_global: bool) -> None:
    """Delete a memory by id."""
    db_path = _global_memory_db_path() if use_global else _memory_db_path(Path.cwd())
    store = MemoryStore(db_path)
    ok = store.forget(memory_id)
    store.close()
    if ok:
        click.echo(f"Forgot memory {memory_id}.")
    else:
        click.echo(f"No memory with id {memory_id}.")


@memory.command("consolidate")
@click.option(
    "--threshold",
    default=FUZZY_DUPLICATE_THRESHOLD,
    show_default=True,
    type=float,
    help="Similarity threshold (0-1) for treating two memories as duplicates of "
    "each other. Same scale as remember's own fuzzy dedup check.",
)
@click.option(
    "--global",
    "use_global",
    is_flag=True,
    default=False,
    help="Consolidate the global store instead of this project's.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Show what would be merged without actually changing anything.",
)
def memory_consolidate(threshold: float, use_global: bool, dry_run: bool) -> None:
    """Find near-duplicate memories (only within the same category) and merge each
    group down to its newest entry, marking the rest as superseded. Nothing is
    deleted -- superseded memories stay in the database, just excluded from
    context injection and mazu memory list. Entirely local; no API calls."""
    if not 0 <= threshold <= 1:  # also rejects NaN
        raise click.BadParameter("must be between 0 and 1", param_hint="--threshold")
    db_path = _global_memory_db_path() if use_global else _memory_db_path(Path.cwd())
    store = MemoryStore(db_path)
    clusters = find_duplicate_clusters(store, threshold=threshold)

    if not clusters:
        click.echo("No near-duplicate memories found.")
        store.close()
        return

    if dry_run:
        click.echo(f"Would merge {len(clusters)} group(s) of near-duplicates:\n")
        for cluster in clusters:
            newest = max(cluster, key=lambda r: r["created_at"])
            others = [r for r in cluster if r["id"] != newest["id"]]
            click.echo(f"  Keep [{newest['id']}] {newest['title']} ({newest['category']})")
            for o in others:
                click.echo(f"    ← merges [{o['id']}] {o['title']}")
        click.echo("\n(dry run — nothing changed; re-run without --dry-run to apply)")
        store.close()
        return

    summary = apply_consolidation(store, clusters)
    store.close()
    click.echo(f"Merged {len(summary)} group(s) of near-duplicates:\n")
    for entry in summary:
        click.echo(f"  Kept [{entry['survivor_id']}] {entry['survivor_title']} ({entry['category']})")
        for s in entry["superseded"]:
            click.echo(f"    ← merged [{s['id']}] {s['title']}")


@memory.command("why")
@click.argument("query")
@click.option("--limit", default=15, show_default=True, type=int, help="Max ranked slots (matches build_context_block's default).")
@click.option(
    "--global",
    "use_global",
    is_flag=True,
    default=False,
    help="Explain retrieval against the global store instead of this project's.",
)
def memory_why(query: str, limit: int, use_global: bool) -> None:
    """Show which memories would be retrieved for QUERY and why (score, floor reason)."""
    db_path = _global_memory_db_path() if use_global else _memory_db_path(Path.cwd())
    store = MemoryStore(db_path)
    explanations = explain_retrieval(store, query=query, limit=limit)
    store.close()

    if not explanations:
        click.echo("No memories stored yet.")
        return

    for e in explanations:
        row = e["row"]
        mark = "x" if e["included"] else " "
        if e["combined"] is None:
            score_str = e["reason"]
        else:
            score_str = f"bm25={e['bm25']:.2f}"
            if e["semantic"] is not None:
                score_str += f" semantic={e['semantic']:.2f}"
            score_str += f" combined={e['combined']:.2f}"
            if e["reason"] == "linked":
                score_str += " (linked)"
        click.echo(f"[{mark}] [{row['id']:>4}] ({row['category']}) {row['title']} — {score_str}")


@memory.command("pin")
@click.argument("memory_id", type=int)
@click.option("--global", "use_global", is_flag=True, default=False, help="Pin in the global store instead of this project's.")
def memory_pin(memory_id: int, use_global: bool) -> None:
    """Pin a memory so it's always included in context, regardless of relevance ranking."""
    db_path = _global_memory_db_path() if use_global else _memory_db_path(Path.cwd())
    store = MemoryStore(db_path)
    ok = store.pin(memory_id)
    store.close()
    click.echo(f"Pinned memory {memory_id}." if ok else f"No memory with id {memory_id}.")


@memory.command("unpin")
@click.argument("memory_id", type=int)
@click.option("--global", "use_global", is_flag=True, default=False, help="Unpin in the global store instead of this project's.")
def memory_unpin(memory_id: int, use_global: bool) -> None:
    """Unpin a memory, letting it be ranked normally again."""
    db_path = _global_memory_db_path() if use_global else _memory_db_path(Path.cwd())
    store = MemoryStore(db_path)
    ok = store.unpin(memory_id)
    store.close()
    click.echo(f"Unpinned memory {memory_id}." if ok else f"No memory with id {memory_id}.")


@memory.command("edit")
@click.argument("memory_id", type=int)
@click.option("--title", default=None, help="New title.")
@click.option("--body", default=None, help="New body.")
@click.option("--global", "use_global", is_flag=True, default=False, help="Edit in the global store instead of this project's.")
def memory_edit(memory_id: int, title: str | None, body: str | None, use_global: bool) -> None:
    """Edit a memory's title and/or body in place."""
    if title is None and body is None:
        raise click.UsageError("Provide --title and/or --body to edit.")
    db_path = _global_memory_db_path() if use_global else _memory_db_path(Path.cwd())
    store = MemoryStore(db_path)
    ok = store.edit(memory_id, title=title, body=body)
    store.close()
    click.echo(f"Updated memory {memory_id}." if ok else f"No memory with id {memory_id}.")


@memory.command("supersede")
@click.argument("old_id", type=int)
@click.argument("new_id", type=int)
@click.option("--global", "use_global", is_flag=True, default=False, help="Supersede within the global store instead of this project's.")
def memory_supersede(old_id: int, new_id: int, use_global: bool) -> None:
    """Mark OLD_ID as replaced by NEW_ID -- retires it from context/list without deleting it."""
    db_path = _global_memory_db_path() if use_global else _memory_db_path(Path.cwd())
    store = MemoryStore(db_path)
    if store.get(old_id) is None:
        store.close()
        click.echo(f"No memory with id {old_id}.")
        return
    if store.get(new_id) is None:
        store.close()
        click.echo(f"No memory with id {new_id}.")
        return
    ok = store.supersede(old_id, new_id)
    store.close()
    if not ok:
        raise click.ClickException("Invalid replacement chain: cycle or missing memory.")
    click.echo(f"Memory {old_id} marked as superseded by {new_id}.")


@memory.command("stale")
@click.option(
    "--days",
    default=DEFAULT_STALE_DAYS,
    show_default=True,
    type=click.IntRange(min=0),
    help="Flag active memories older than this with no recent retrieval.",
)
@click.option("--global", "use_global", is_flag=True, default=False, help="Check the global store instead of this project's.")
@click.option(
    "--auto",
    is_flag=True,
    default=False,
    help="Archive every candidate immediately instead of just listing them. Reversible via "
    "'mazu memory unarchive' -- never a delete.",
)
def memory_stale(days: int, use_global: bool, auto: bool) -> None:
    """List (or, with --auto, archive) active memories that haven't been retrieved
    in --days days. Pinned memories and the most-recent 'mistake' entries are
    never flagged, since they're always injected into context regardless of
    relevance. Archiving is reversible -- see 'mazu memory unarchive'."""
    db_path = _global_memory_db_path() if use_global else _memory_db_path(Path.cwd())
    store = MemoryStore(db_path)
    candidates = find_stale_candidates(store, min_days=days)

    if not candidates:
        store.close()
        click.echo(f"No memories stale for {days}+ days.")
        return

    if not auto:
        click.echo(f"{len(candidates)} memor{'y is' if len(candidates) == 1 else 'ies are'} stale ({days}+ days, no recent retrieval):\n")
        for row in candidates:
            last_used = row["last_used_at"] or "never"
            click.echo(f"  [{row['id']:>4}] ({row['category']}) {row['title']} — created {row['created_at'][:10]}, last used {last_used}")
        click.echo("\n(nothing changed — re-run with --auto to archive these, or 'mazu memory forget <id>' to delete individually)")
        store.close()
        return

    summary = apply_archival(store, candidates)
    store.close()
    click.echo(f"Archived {len(summary)} stale memor{'y' if len(summary) == 1 else 'ies'} (reversible via 'mazu memory unarchive'):\n")
    for entry in summary:
        click.echo(f"  [{entry['id']:>4}] ({entry['category']}) {entry['title']}")


@memory.command("unarchive")
@click.argument("memory_id", type=int)
@click.option("--global", "use_global", is_flag=True, default=False, help="Unarchive in the global store instead of this project's.")
def memory_unarchive(memory_id: int, use_global: bool) -> None:
    """Restore an archived memory to active use."""
    db_path = _global_memory_db_path() if use_global else _memory_db_path(Path.cwd())
    store = MemoryStore(db_path)
    ok = store.unarchive(memory_id)
    store.close()
    click.echo(f"Unarchived memory {memory_id}." if ok else f"No memory with id {memory_id}.")


@memory.command("stats")
@click.option("--global", "use_global", is_flag=True, default=False, help="Show stats for the global store instead of this project's.")
def memory_stats(use_global: bool) -> None:
    """Summarize memory counts by category/source, plus oldest/newest and superseded count."""
    db_path = _global_memory_db_path() if use_global else _memory_db_path(Path.cwd())
    store = MemoryStore(db_path)
    stats = store.stats()
    store.close()

    click.echo(
        f"Total: {stats['total']} ({stats['active']} active, "
        f"{stats['superseded']} superseded, {stats['archived']} archived, {stats['pinned']} pinned)"
    )
    if stats["by_category"]:
        click.echo("\nBy category:")
        for category, count in sorted(stats["by_category"].items()):
            click.echo(f"  {category}: {count}")
    if stats["by_source"]:
        click.echo("\nBy source:")
        for source, count in sorted(stats["by_source"].items()):
            click.echo(f"  {source}: {count}")
    if stats["oldest"]:
        click.echo(f"\nOldest: [{stats['oldest']['id']}] {stats['oldest']['title']} ({stats['oldest']['created_at']})")
    if stats["newest"]:
        click.echo(f"Newest: [{stats['newest']['id']}] {stats['newest']['title']} ({stats['newest']['created_at']})")


def _parse_memory_import_entries(file_path: Path) -> list[dict]:
    """Read and validate a memory JSON payload before opening or mutating SQLite."""
    try:
        raw = file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise click.ClickException(f"Cannot read {file_path}: {exc}") from exc

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise click.ClickException(
            f"Invalid JSON in {file_path}: {exc.msg} (line {exc.lineno}, column {exc.colno})."
        ) from exc

    entries = unwrap_json(payload)
    if not isinstance(entries, list):
        raise click.ClickException(
            "Invalid memory JSON schema: expected a JSON array of memory objects."
        )

    validated: list[dict] = []
    for idx, item in enumerate(entries, start=1):
        if not isinstance(item, dict):
            raise click.ClickException(f"Entry #{idx} must be a JSON object.")

        for field in ("category", "title", "body"):
            val = item.get(field)
            if not isinstance(val, str) or not val.strip():
                raise click.ClickException(
                    f"Entry #{idx} is missing required non-empty string field '{field}'."
                )

        category = item["category"].strip()
        if category not in VALID_CATEGORIES:
            raise click.ClickException(
                f"Entry #{idx} has invalid category {category!r}; "
                f"expected one of: {', '.join(VALID_CATEGORIES)}."
            )

        flags = {}
        for flag in ("pinned", "archived"):
            value = item.get(flag)
            if value is not None and not (isinstance(value, int) and value in (0, 1)):
                raise click.ClickException(f"Entry #{idx} field '{flag}' must be a boolean.")
            flags[flag] = bool(value)

        raw_paths = item.get("file_paths")
        if raw_paths is None:
            file_paths: list[str] | str | None = None
        elif isinstance(raw_paths, str) or (
            isinstance(raw_paths, list) and all(isinstance(p, str) for p in raw_paths)
        ):
            file_paths = raw_paths
        else:
            raise click.ClickException(
                f"Entry #{idx} field 'file_paths' must be a string or list of strings."
            )

        raw_tags = item.get("tags", "")
        if raw_tags is None:
            tags = ""
        elif isinstance(raw_tags, str):
            tags = raw_tags
        elif isinstance(raw_tags, list) and all(isinstance(t, str) for t in raw_tags):
            tags = ",".join(t.strip() for t in raw_tags if t.strip())
        else:
            raise click.ClickException(
                f"Entry #{idx} field 'tags' must be a string or list of strings."
            )

        raw_source = item.get("source", "explicit")
        source = "explicit" if raw_source is None else raw_source
        if not isinstance(source, str) or source not in VALID_SOURCES:
            raise click.ClickException(
                f"Entry #{idx} has invalid source {source!r}; "
                f"expected one of: {', '.join(VALID_SOURCES)}."
            )

        validated.append(
            {
                "category": category,
                "title": item["title"],
                "body": item["body"],
                "tags": tags,
                "source": source,
                **flags,
                "file_paths": file_paths,
            }
        )
    return validated


@memory.command("import")
@click.argument("file_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--global",
    "use_global",
    is_flag=True,
    default=False,
    help="Import into the global store (~/.mazu/global_memory.db) instead of this project's.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Preview how many memories would be added vs skipped without writing.",
)
def memory_import(file_path: Path, use_global: bool, dry_run: bool) -> None:
    """Import memories from a JSON file, skipping exact (category, title, body) duplicates."""
    entries = _parse_memory_import_entries(file_path)
    db_path = _global_memory_db_path() if use_global else _memory_db_path(Path.cwd())

    unique = {}
    for entry in entries:
        key = (entry["category"], entry["title"], entry["body"])
        unique.setdefault(key, entry)

    existing = MemoryStore.matching_keys(db_path, unique)
    added = len(unique) - len(existing)
    skipped = len(entries) - added
    if not dry_run and added:
        store = MemoryStore(db_path)
        try:
            for key, entry in unique.items():
                if key not in existing:
                    store.add(**entry)
        finally:
            store.close()

    if dry_run:
        click.echo(f"Dry run: {added} would be added, {skipped} skipped (nothing written).")
    else:
        click.echo(
            f"Imported {added} memor{'y' if added == 1 else 'ies'}, "
            f"skipped {skipped} duplicate{'s' if skipped != 1 else ''}."
        )


# Below this many logged shadow decisions, any distribution/accuracy claim would
# be noise dressed up as a statistic -- `mazu memory-belief stats` refuses to
# draw conclusions and says so explicitly instead. Not a hard technical limit,
# just an honesty threshold: real evidence-gathering (mazu.memory.belief's whole
# purpose) shouldn't be undercut by a report that looks confident on 2 rows.
MIN_DECISIONS_FOR_STATS = 20


@main.group("memory-belief")
def memory_belief() -> None:
    """Inspect Phase 3's SHADOW-MODE belief-maintenance decisions
    (.mazu/belief_shadow.db) -- read-only evidence-gathering only. Nothing here
    ever touches memory.db: no memory is superseded, edited, archived, or
    flagged by these commands, no matter what the logged data shows. See
    mazu/memory/belief.py for what actually writes to this log."""


@memory_belief.command("stats")
@click.option(
    "--json", "as_json", is_flag=True, default=False,
    help="Emit machine-readable JSON instead of formatted text.",
)
def memory_belief_stats(as_json: bool) -> None:
    """Summarize every shadow decision logged so far for this project: real
    counts only, never estimated or extrapolated. Read-only against
    belief_shadow.db; never touches memory.db."""
    db_path = _belief_shadow_db_path(Path.cwd())
    log = BeliefShadowLogStore(db_path)
    stats = log.stats()
    log.close()

    if as_json:
        emit_json({**stats, "min_decisions_for_confidence": MIN_DECISIONS_FOR_STATS})
        return

    click.echo(f"Total shadow decisions: {stats['total']}")
    if stats["total"] == 0:
        click.echo("No shadow decisions logged yet — nothing to evaluate.")
        return
    if stats["total"] < MIN_DECISIONS_FOR_STATS:
        click.echo(
            f"\n[caveat] Only {stats['total']} decision(s) logged so far — below the "
            f"{MIN_DECISIONS_FOR_STATS}-decision floor for drawing any real conclusion "
            "about classifier accuracy. The breakdown below is shown for visibility "
            "only; treat it as too small a sample to act on."
        )

    def _echo_distribution(title: str, dist: dict) -> None:
        click.echo(f"\n{title}:")
        if not dist:
            click.echo("  (none)")
            return
        for key, count in sorted(dist.items(), key=lambda kv: -kv[1]):
            label = key if key is not None else "(unset — classifier failed)"
            click.echo(f"  {label}: {count}")

    _echo_distribution("By relationship", stats["by_relationship"])
    _echo_distribution("By confidence", stats["by_confidence"])
    _echo_distribution("By proposed action", stats["by_proposed_action"])

    avg_sim = stats["avg_similarity_score"]
    click.echo(f"\nAverage similarity score: {avg_sim:.3f}" if avg_sim is not None else "\nAverage similarity score: n/a")
    click.echo(f"Classifier failures: {stats['classifier_failed_count']}")
    click.echo(f"Would have superseded an old memory: {stats['would_supersede_count']}")
    click.echo(f"Flagged for review (not auto-resolved): {stats['flagged_for_review_count']}")
    click.echo(
        "\nNote: this is SHADOW MODE data. Nothing listed here was actually applied "
        "to any memory — every real memory is exactly as it was before this decision "
        "was logged."
    )


@memory_belief.command("review")
@click.option("--relationship", default=None, help="Filter by classified relationship (e.g. contradiction).")
@click.option("--confidence", default=None, help="Filter by confidence (low, medium, high).")
@click.option("--limit", default=20, show_default=True, type=int, help="Maximum decisions to show, most recent first.")
@click.option(
    "--json", "as_json", is_flag=True, default=False,
    help="Emit machine-readable JSON instead of formatted text.",
)
def memory_belief_review(relationship: str | None, confidence: str | None, limit: int, as_json: bool) -> None:
    """Show recent shadow decisions in human-readable form for manual review.
    Read-only against belief_shadow.db; never touches memory.db, and never
    applies, approves, or rejects anything -- purely for a human to read."""
    db_path = _belief_shadow_db_path(Path.cwd())
    log = BeliefShadowLogStore(db_path)
    rows = log.recent(limit=limit, relationship=relationship, confidence=confidence)
    log.close()

    if as_json:
        emit_json([row_to_dict(r, bool_fields=("would_supersede", "classifier_failed")) for r in rows])
        return

    if not rows:
        click.echo("No shadow decisions match.")
        return

    for row in rows:
        click.echo(f"\n[{row['id']}] {row['created_at']}  (category: {row['category']})")
        click.echo(f"  NEW: {row['new_title']}")
        click.echo(f"       {row['new_body']}")
        if row["related_memory_id"] is not None:
            sim = f"{row['similarity_score']:.3f}" if row["similarity_score"] is not None else "n/a"
            click.echo(f"  OLD: [{row['related_memory_id']}] {row['related_title']}  (similarity: {sim})")
        if row["classifier_failed"]:
            click.echo(f"  CLASSIFIER FAILED: {row['reasoning']}")
        else:
            click.echo(f"  relationship: {row['relationship']}  confidence: {row['confidence']}")
            click.echo(f"  proposed action: {row['proposed_action']} (would_supersede={bool(row['would_supersede'])})")
            if row["reasoning"]:
                click.echo(f"  reasoning: {row['reasoning']}")
    click.echo(
        "\n(shadow mode — none of the above was actually applied to any memory)"
    )


def _curator_db_path(root: Path) -> Path:
    return _mazu_dir(root) / "curator.db"


@main.group()
def curator() -> None:
    """Autonomous maintenance of Mazu's own state (memory, skills, history) using a
    separate, independently-configured API key -- never your main model's key.
    Fully inert (zero API calls, zero files written) until configured; see
    `mazu curator setup`."""


@curator.command("setup")
def curator_setup() -> None:
    """Interactive wizard: choose Curator's provider/model and save its API key,
    fully independent from your main model's key."""
    click.echo("Curator uses its OWN, separate API key -- never your main model's key.\n")
    provider = click.prompt(
        "Provider for Curator",
        type=click.Choice(["anthropic", "openai", "deepseek", "gemini", "local"]),
        default="anthropic",
    )
    default_model_name = {"anthropic": "claude-haiku-4-5"}.get(provider, "")
    model_name = click.prompt("Model name (just the model, not 'provider:model')", default=default_model_name)
    model = f"{provider}:{model_name}"
    key = click.prompt(
        "API key for Curator (leave blank if using a local server)",
        default="", hide_input=True, show_default=False,
    )

    set_config_value("curator_model", model)
    if key:
        set_config_value("curator_api_key", key)
    click.echo(f"\nSaved. Curator will use {model}.")
    click.echo("Try it with: mazu curator run --dry-run --verbose")


@curator.command("status")
def curator_status() -> None:
    """Show whether Curator is configured/enabled, and each area's last-run
    watermark. Makes no API call."""
    if not curator_configured():
        click.echo("Curator is not configured. Run `mazu curator setup` to get started.")
        return
    click.echo(f"Model: {curator_model()}")
    click.echo(f"Enabled: {curator_enabled()}")
    root = Path.cwd()
    db_path = _curator_db_path(root)
    if not db_path.exists():
        click.echo("No curator runs yet in this project.")
        return
    from mazu.curator.orchestrator import KNOWN_AREAS

    store = CuratorStore(db_path)
    for area_name in KNOWN_AREAS:
        watermark = store.get_watermark(area_name)
        if watermark is None or watermark["last_run_at"] is None:
            click.echo(f"  {area_name}: never curated")
        else:
            click.echo(f"  {area_name}: last curated {watermark['last_run_at']}")
    store.close()


@curator.command("run")
@click.option("--area", "areas", multiple=True, help="Only curate this area (repeatable). Default: all known areas.")
@click.option("--full", is_flag=True, default=False, help="Ignore watermarks -- re-check every area regardless of when it last ran.")
@click.option("--dry-run", is_flag=True, default=False, help="Show what Curator would do without changing anything.")
@click.option("--max-cost", default=None, type=float, help="Stop once estimated spend reaches this many USD.")
@click.option("--max-rounds", default=8, show_default=True, type=int, help="Max tool-use rounds per area.")
@click.option("--verbose", is_flag=True, default=False, help="Print each round's usage and tool calls.")
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit machine-readable JSON instead of text.")
def curator_run_cmd(
    areas: tuple[str, ...], full: bool, dry_run: bool, max_cost: float | None,
    max_rounds: int, verbose: bool, as_json: bool,
) -> None:
    """Run a Curator pass. A complete no-op (zero API calls, zero files written) if
    Curator isn't configured yet -- see `mazu curator setup`."""
    root = Path.cwd()
    summary = run_curator(
        root, areas=list(areas) or None, full=full, dry_run=dry_run,
        max_cost=max_cost, max_rounds=max_rounds, verbose=verbose,
    )
    if as_json:
        emit_json(dataclasses.asdict(summary))
        return
    if not summary.ran:
        reasons = {
            "not_configured": "Curator is not configured. Run `mazu curator setup` first.",
            "disabled": "Curator is disabled. Run `mazu curator enable` to turn it back on.",
        }
        click.echo(reasons.get(summary.reason, summary.reason or "Curator did not run."))
        return
    click.echo(f"Curator run {summary.run_id} ({'dry-run' if dry_run else 'applied'}):\n")
    for area_result in summary.areas:
        if not area_result.ran:
            click.echo(f"  {area_result.area}: skipped ({area_result.skipped_reason})")
            continue
        click.echo(f"  {area_result.area}: {area_result.log_entries} decision(s), ~${area_result.cost:.4f}")
    click.echo(f"\nTotal estimated cost: ${summary.total_cost:.4f}")
    click.echo("See details with: mazu curator log / mazu curator report")


@curator.command("log")
@click.option("--area", default=None, help="Only show entries for this area.")
@click.option("--since-days", default=None, type=int)
@click.option("--limit", default=50, show_default=True, type=int)
@click.option("--json", "as_json", is_flag=True, default=False)
def curator_log_cmd(area: str | None, since_days: int | None, limit: int, as_json: bool) -> None:
    """Show Curator's diary -- every decision it made, with its rationale."""
    root = Path.cwd()
    db_path = _curator_db_path(root)
    if not db_path.exists():
        click.echo("No curator runs yet in this project.")
        return
    store = CuratorStore(db_path)
    rows = store.log_recent(area=area, since_days=since_days, limit=limit)
    store.close()
    if as_json:
        emit_json([row_to_dict(r) for r in rows])
        return
    if not rows:
        click.echo("No log entries.")
        return
    for r in rows:
        applied = "" if r["applied"] else " (dry-run)"
        target = f" {r['target_type']}:{r['target_id']}" if r["target_type"] else ""
        click.echo(f"[{r['created_at'][:19]}] ({r['area']}) {r['action']}{target}{applied}\n    {r['rationale']}")
        if r["reversal_hint"]:
            click.echo(f"    reverse: {r['reversal_hint']}")


@curator.command("report")
@click.option("--run-id", default=None, help="Show this specific run instead of the most recent.")
@click.option("--json", "as_json", is_flag=True, default=False)
def curator_report_cmd(run_id: str | None, as_json: bool) -> None:
    """Show a summary of one Curator run."""
    root = Path.cwd()
    db_path = _curator_db_path(root)
    if not db_path.exists():
        click.echo("No curator runs yet in this project.")
        return
    store = CuratorStore(db_path)
    run = store.last_run(run_id)
    if run is None:
        store.close()
        click.echo("No matching curator run.")
        return
    entries = store.log_for_run(run["id"])
    store.close()
    if as_json:
        emit_json({"run": row_to_dict(run), "entries": [row_to_dict(e) for e in entries]})
        return
    click.echo(f"Run {run['id']} ({run['status']}) -- areas: {run['areas']}, dry_run={bool(run['dry_run'])}")
    click.echo(f"Started {run['started_at']}, ended {run['ended_at']}, cost ~${run['total_cost_usd'] or 0:.4f}\n")
    for e in entries:
        click.echo(f"  ({e['area']}) {e['action']}: {e['rationale']}")


@curator.command("enable")
def curator_enable_cmd() -> None:
    """Turn Curator back on after `mazu curator disable`. Configuration (model/key)
    is kept across enable/disable."""
    set_config_value("curator_enabled", "true")
    click.echo("Curator enabled.")


@curator.command("disable")
def curator_disable_cmd() -> None:
    """Turn Curator off without discarding its configured model/key -- `mazu
    curator run` becomes a no-op until re-enabled."""
    set_config_value("curator_enabled", "false")
    click.echo("Curator disabled. Configuration (model/key) is kept -- re-enable with `mazu curator enable`.")


# Actions with a direct, safe programmatic reversal -- undo dispatches to the
# actual store method for these (never by re-parsing/shelling out to the printed
# reversal_hint text, which is human-facing guidance, not a command to execute).
# Anything not listed here (edit_memory, add_memory, supersede_memory/skill,
# write_skill, record_conflict/resolve_conflict) has no safe generic undo --
# `mazu curator undo` just prints the logged reversal_hint/rationale for those,
# for a human to act on manually.
_CURATOR_UNDO_MEMORY_ACTIONS = {
    "archive_memory": "unarchive", "unarchive_memory": "archive",
    "pin_memory": "unpin", "unpin_memory": "pin",
}
_CURATOR_UNDO_SKILL_ACTIONS = {
    "archive_skill": "unarchive", "unarchive_skill": "archive",
}


@curator.command("undo")
@click.argument("log_id", type=int)
def curator_undo_cmd(log_id: int) -> None:
    """Reverse one Curator diary entry by its log id (see `mazu curator log`).
    Directly reverses memory/skill archive/pin actions; for anything else, prints
    the logged reversal guidance for you to apply yourself."""
    root = Path.cwd()
    db_path = _curator_db_path(root)
    if not db_path.exists():
        click.echo("No curator runs yet in this project.")
        return
    store = CuratorStore(db_path)
    row = store.conn.execute("SELECT * FROM curator_log WHERE id = ?", (log_id,)).fetchone()
    store.close()
    if row is None:
        click.echo(f"No curator log entry with id {log_id}.")
        return

    action = row["action"]
    if action in _CURATOR_UNDO_MEMORY_ACTIONS:
        memory_store = MemoryStore(_memory_db_path(root))
        method = getattr(memory_store, _CURATOR_UNDO_MEMORY_ACTIONS[action])
        ok = method(int(row["target_id"]))
        memory_store.close()
        click.echo(
            f"{'Reversed' if ok else 'Could not reverse (memory not found)'}: {action} on memory {row['target_id']}."
        )
        return
    if action in _CURATOR_UNDO_SKILL_ACTIONS:
        manager = SkillManager(root)
        method = getattr(manager, _CURATOR_UNDO_SKILL_ACTIONS[action])
        ok = method(row["target_id"])
        click.echo(
            f"{'Reversed' if ok else 'Could not reverse (skill not found)'}: {action} on skill '{row['target_id']}'."
        )
        return

    if row["reversal_hint"]:
        click.echo(f"No automatic undo for '{action}'. Logged guidance:\n  {row['reversal_hint']}")
    else:
        click.echo(f"No automatic undo for '{action}', and no reversal guidance was logged for this entry.")


@main.group()
def skills() -> None:
    """Inspect and manage the local skill library."""


@skills.command("list")
@click.option("--archived", is_flag=True, default=False, help="Show archived skills instead of active ones.")
def skills_list(archived: bool) -> None:
    """List saved skills for the current project."""
    root = Path.cwd()
    manager = SkillManager(root)
    metas = manager.list(include_archived=archived)
    if archived:
        metas = [m for m in metas if m.get("archived")]
    if not metas:
        click.echo("No archived skills." if archived else "No skills saved yet.")
        return
    for m in metas:
        click.echo(f"- {m['name']}: {m['description']} (used {m.get('usage_count', 0)}x)")


@skills.command("unarchive")
@click.argument("name")
def skills_unarchive(name: str) -> None:
    """Restore an archived skill to active use."""
    root = Path.cwd()
    manager = SkillManager(root)
    ok = manager.unarchive(name)
    click.echo(f"Unarchived skill '{name}'." if ok else f"No skill named '{name}'.")


@skills.command("forget")
@click.argument("name")
def skills_forget(name: str) -> None:
    """Delete a saved skill by name."""
    root = Path.cwd()
    manager = SkillManager(root)
    if manager.delete(name):
        click.echo(f"Deleted skill '{name}'.")
    else:
        click.echo(f"No skill named '{name}'.")


@main.group("bench")
def bench_group() -> None:
    """Measure Mazu itself: replay a fixed task suite under one or more configs,
    several times each, and compare pass rate and cost per solved task. Every trial
    runs in a fresh clone with a throwaway HOME (your real ~/.mazu is untouched) and
    is judged by the task's own verify command, not by the agent's claims."""


@bench_group.command("run")
@click.option("--suite", "suite_path", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="JSON list of tasks: id, repo (local git path), prompt, verify_command, optional max_steps/ref.")
@click.option("--configs", "configs_path", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="JSON list of configs: name, optional model, extra_args (list), env (object).")
@click.option("--repeats", default=3, show_default=True, type=click.IntRange(min=1),
              help="Trials per (task, config). Run-to-run variance is large; 1 repeat proves nothing.")
@click.option("--out", "results_path", default=Path("bench-results.jsonl"), show_default=True, type=click.Path(path_type=Path),
              help="Append-only results file. Re-running resumes: already-recorded trials are skipped.")
@click.option("--agent-timeout", default=1800, show_default=True, type=int, help="Seconds before one agent run is killed.")
@click.option("--workers", default=1, show_default=True, type=click.IntRange(min=1, max=16),
              help="Trials to run at the same time. Trials are independent, so this only saves wall-clock time; "
              "spend is the same, but a provider may rate-limit many parallel requests.")
def bench_run(
    suite_path: Path, configs_path: Path, repeats: int, results_path: Path, agent_timeout: int, workers: int
) -> None:
    """Run the suite. THIS MAKES REAL, BILLED MODEL CALLS: tasks x configs x repeats runs."""
    from mazu.bench.runner import load_results, run_suite
    from mazu.bench.spec import load_configs, load_suite
    from mazu.bench.stats import format_report, summarize

    try:
        tasks = load_suite(suite_path)
        configs = load_configs(configs_path)
    except ValueError as e:
        raise click.ClickException(str(e))

    total = len(tasks) * len(configs) * repeats
    click.echo(f"{len(tasks)} task(s) x {len(configs)} config(s) x {repeats} repeat(s) = {total} trial(s) (real model calls).")

    def _progress(r: dict) -> None:
        verdict = "PASS" if r["passed"] else ("ERROR" if r.get("error") else "fail")
        click.echo(f"  [{r['repeat'] + 1}] {r['task']} / {r['config']}: {verdict}  ${r.get('cost_usd') or 0:.4f}  {r.get('duration_s', 0)}s")

    try:
        run_suite(tasks, configs, repeats, results_path, agent_timeout=agent_timeout, on_result=_progress, workers=workers)
    except ValueError as e:
        raise click.ClickException(str(e)) from e
    click.echo("")
    click.echo(format_report(summarize(load_results(results_path))))


@bench_group.command("report")
@click.argument("results_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def bench_report(results_path: Path) -> None:
    """Summarize a results file: pass rate with 95% interval, cost, and cost per solved task."""
    from mazu.bench.runner import load_results
    from mazu.bench.stats import format_report, summarize

    results = load_results(results_path)
    if not results:
        raise click.ClickException("No trials recorded in that file.")
    click.echo(format_report(summarize(results)))


if __name__ == "__main__":
    main()
