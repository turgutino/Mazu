import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

MIN_PYTHON = (3, 11)

GITIGNORE_ENTRY = ".mazu/"


def ensure_gitignore(root: Path) -> None:
    """Makes sure .gitignore excludes .mazu/ (project memory/checkpoints), creating
    .gitignore if it doesn't exist yet. Called by every command that touches .mazu/
    (init, chat, run, council) and by `mazu doctor --fix`.
    """
    gitignore = root / ".gitignore"
    if gitignore.exists():
        if GITIGNORE_ENTRY not in gitignore.read_text(encoding="utf-8"):
            with open(gitignore, "a", encoding="utf-8") as f:
                f.write(f"\n{GITIGNORE_ENTRY}\n")
    else:
        gitignore.write_text(f"{GITIGNORE_ENTRY}\n", encoding="utf-8")


@dataclass
class CheckResult:
    name: str
    status: str  # "ok", "warn", "fail"
    message: str


def check_python_version(version_info: tuple = sys.version_info) -> CheckResult:
    current = (version_info[0], version_info[1])
    if current >= MIN_PYTHON:
        return CheckResult(
            "Python version", "ok", f"{version_info[0]}.{version_info[1]}.{version_info[2]}"
        )
    return CheckResult(
        "Python version",
        "fail",
        f"{version_info[0]}.{version_info[1]} is below the minimum "
        f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]} — checkpoints and some tooling may not work correctly.",
    )


def check_git_available() -> CheckResult:
    if shutil.which("git") is not None:
        return CheckResult("git", "ok", "found on PATH")
    return CheckResult(
        "git", "fail", "not found on PATH — required for checkpoints/rollback (mazu init, mazu run)"
    )


def check_openai_package() -> CheckResult:
    try:
        import openai  # noqa: F401
    except ImportError:
        return CheckResult(
            "openai package",
            "warn",
            "not installed — only needed for openai:*/deepseek:* models. "
            'Install with: pip install "mazu[openai]"',
        )
    return CheckResult("openai package", "ok", "installed")


def check_api_keys() -> list[CheckResult]:
    # Real bug caught via live testing: every real call site (ensure_api_key(),
    # default_model()) calls load_config() first, which injects any key saved via
    # `mazu setup`/`mazu config set` into os.environ (if the env var isn't already
    # set) -- but this check never did, so `mazu doctor` reported "no provider has
    # a key set" and FAILed even for a project where `mazu chat` was working fine
    # against a config.toml-stored key moments earlier.
    from mazu.config import load_config
    from mazu.llm.client import _PROVIDERS

    load_config()

    results = []
    any_present = False
    for provider_name, provider in _PROVIDERS.items():
        env_var = provider.api_key_env
        value = os.environ.get(env_var)
        if not value:
            results.append(CheckResult(f"{provider_name} ({env_var})", "warn", "not set"))
            continue
        any_present = True
        if not value.isascii():
            results.append(
                CheckResult(
                    f"{provider_name} ({env_var})",
                    "fail",
                    "contains non-ASCII characters — this can't be a real API key "
                    "(likely a placeholder pasted by mistake)",
                )
            )
        else:
            results.append(CheckResult(f"{provider_name} ({env_var})", "ok", "set"))

    if not any_present:
        results.append(
            CheckResult(
                "API keys",
                "fail",
                "no provider has a key set — mazu chat/run/council will not work until "
                "at least one of ANTHROPIC_API_KEY, OPENAI_API_KEY, or DEEPSEEK_API_KEY is set",
            )
        )
    return results


def check_live_api_key(provider_name: str, model: str) -> CheckResult:
    """Makes one minimal real API call to confirm the key actually authenticates --
    NOT run by default (see run_diagnostics' `live` flag) since it costs a fraction
    of a cent and requires network access, unlike every other check here. `model`
    must be a full "provider:model" identifier (e.g. "deepseek:deepseek-chat"), not
    just the bare provider name -- passing a bare provider name here previously sent
    it to run_turn as a model string, which silently defaulted to Anthropic with a
    nonsense model name instead of calling the intended provider at all.
    """
    from mazu.llm.client import run_turn
    from mazu.llm.errors import MazuAPIError, MazuAuthError

    try:
        run_turn(
            messages=[{"role": "user", "content": "hi"}],
            system="Reply with a single word.",
            tools=[],
            model=model,
        )
    except MazuAuthError as e:
        return CheckResult(f"{provider_name} (live)", "fail", f"key rejected: {e}")
    except MazuAPIError as e:
        return CheckResult(f"{provider_name} (live)", "warn", f"couldn't verify (non-auth error): {e}")
    return CheckResult(f"{provider_name} (live)", "ok", "authenticated successfully")


def check_curator_live_key() -> CheckResult:
    """Same idea as check_live_api_key, but through Curator's own isolated client
    (mazu.curator.client.run_curator_turn) instead of the shared mazu.llm.client
    provider singletons.

    Real bug found live: `mazu doctor --live` / the web Doctor tab's "Also verify
    keys" checkbox implied every key-related line got a real check, but Curator
    authenticates through a completely separate key/provider instance (see
    curator/client.py's docstring on why it can never share the main _PROVIDERS
    dict) -- so run_diagnostics()'s live loop, which only iterates
    mazu.llm.client._PROVIDERS, structurally could never reach it. check_curator()
    itself is also purely static (reads config, never calls anything). Result: the
    curator status line looked identical whether --live was passed or not, with no
    indication that Curator's key had never actually been exercised.

    Only meaningful to call once curator_configured() is true (both key and model
    set) -- callers check that first, same as the rest of Curator's call sites.
    """
    from mazu.curator.client import run_curator_turn
    from mazu.llm.errors import MazuAPIError, MazuAuthError

    try:
        run_curator_turn(
            messages=[{"role": "user", "content": "hi"}],
            system="Reply with a single word.",
            tools=[],
        )
    except MazuAuthError as e:
        return CheckResult("curator (live)", "fail", f"key rejected: {e}")
    except MazuAPIError as e:
        return CheckResult("curator (live)", "warn", f"couldn't verify (non-auth error): {e}")
    return CheckResult("curator (live)", "ok", "authenticated successfully")


def check_project_git_repo(root: Path) -> CheckResult:
    if (root / ".git").exists():
        return CheckResult("Project git repo", "ok", "initialized")
    return CheckResult(
        "Project git repo", "warn", "not initialized yet — run `mazu init` before `mazu run`"
    )


def check_gitignore(root: Path) -> CheckResult:
    gitignore = root / ".gitignore"
    if not gitignore.exists():
        return CheckResult(
            ".gitignore", "warn", "no .gitignore yet — `mazu init`/`mazu chat` will create one"
        )
    if ".mazu/" in gitignore.read_text(encoding="utf-8"):
        return CheckResult(".gitignore", "ok", ".mazu/ is excluded")
    return CheckResult(
        ".gitignore",
        "warn",
        ".mazu/ is not excluded — project memory/checkpoints could get committed by accident",
    )


def check_pending_restore(root: Path) -> CheckResult:
    from mazu.checkpoint.manager import CheckpointManager

    pending_id = CheckpointManager(root, auto_recover=False).pending_restore()
    if pending_id is None:
        return CheckResult("Checkpoints", "ok", "no interrupted rollback")
    return CheckResult(
        "Checkpoints",
        "warn",
        f"interrupted rollback to {pending_id} — run `mazu doctor --fix` or `mazu rollback {pending_id}` to finish recovery",
    )


def check_curator() -> CheckResult:
    """Purely informational, never "fail" -- Curator being unconfigured is the
    normal, fully-supported default state (see mazu/curator/config.py's
    curator_configured()), not a problem to warn about like a missing main-model
    key would be."""
    from mazu.curator.config import curator_configured, curator_enabled, curator_model

    if not curator_configured():
        return CheckResult("curator", "ok", "not configured (optional -- see `mazu curator setup`)")
    if not curator_enabled():
        return CheckResult("curator", "ok", f"configured ({curator_model()}) but disabled")
    return CheckResult("curator", "ok", f"configured and enabled ({curator_model()})")


def run_diagnostics(root: Path, live: bool = False) -> list[CheckResult]:
    results = [
        check_python_version(),
        check_git_available(),
        check_openai_package(),
        *check_api_keys(),
        check_project_git_repo(root),
        check_gitignore(root),
        check_pending_restore(root),
        check_curator(),
    ]
    if live:
        from mazu.curator.config import curator_configured
        from mazu.llm.client import _PROVIDER_DEFAULT_MODELS, _PROVIDERS

        for provider_name, provider in _PROVIDERS.items():
            if os.environ.get(provider.api_key_env):
                results.append(
                    check_live_api_key(provider_name, _PROVIDER_DEFAULT_MODELS[provider_name])
                )
        if curator_configured():
            results.append(check_curator_live_key())
    return results


def apply_fixes(root: Path) -> list[str]:
    """Auto-fixes the subset of `mazu doctor` problems that are safe to fix without
    asking first -- a missing/incomplete .gitignore entry, and a project directory
    that isn't a git repo yet (checkpoints need one). Deliberately does NOT touch
    anything requiring a judgment call or a value only the user has (API keys,
    Python version, installing packages) -- those stay report-only in `mazu doctor`,
    or go through `mazu setup`/`mazu config set` instead. Returns a human-readable
    description of each fix actually applied; empty if nothing needed fixing.
    """
    fixed = []

    gitignore = root / ".gitignore"
    gitignore_needs_fix = not gitignore.exists() or GITIGNORE_ENTRY not in gitignore.read_text(
        encoding="utf-8"
    )
    if gitignore_needs_fix:
        ensure_gitignore(root)
        fixed.append(f"Added '{GITIGNORE_ENTRY}' to .gitignore")

    if not (root / ".git").exists():
        from mazu.checkpoint.manager import CheckpointManager

        CheckpointManager(root).ensure_git_repo()
        fixed.append("Initialized a git repository (needed for checkpoints)")

    from mazu.checkpoint.manager import CheckpointManager

    cm = CheckpointManager(root, auto_recover=False)
    pending_id = cm.pending_restore()
    if pending_id is not None:
        cm.recover_interrupted_restore()
        fixed.append(f"Completed interrupted checkpoint rollback to {pending_id}")

    return fixed
