"""Zero-API live workspace snapshot injected at session start so the agent has
immediate orientation (git branch, dirty files, top-level tree, detected test
command) on turn 1 instead of spending 2-3 API round-trips running `list_dir`
and `git status`.

Strictly read-only, deterministic, fail-open, and capped at MAX_SNAPSHOT_CHARS
so it never bloats the system prompt.
"""

from pathlib import Path
import subprocess

from mazu.runs.detect_test_command import detect_test_command
from mazu.tools.fs import _IGNORED_DIRS

MAX_SNAPSHOT_CHARS = 1_500
_MAX_TOP_ENTRIES = 25
_MAX_DIRTY_FILES = 8
_GIT_TIMEOUT_SECONDS = 2.0


def _run_git_readonly(root: Path, *args: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
        if proc.returncode != 0:
            return None
        return (proc.stdout or "").strip()
    except Exception:
        return None


def build_workspace_snapshot(root: Path) -> str:
    """Return a compact Markdown snapshot of `root`, or '' if `root` does not
    exist or cannot be read.
    """
    if not root or not root.exists() or not root.is_dir():
        return ""

    lines: list[str] = [
        "## Live Workspace Snapshot (auto-loaded at session start)",
        f"- Root: `{root.name}`",
    ]

    # Git branch & working tree status (only if inside a git repo)
    if (root / ".git").exists():
        branch = _run_git_readonly(root, "rev-parse", "--abbrev-ref", "HEAD")
        if branch:
            lines.append(f"- Git branch: `{branch}`")
        porcelain = _run_git_readonly(root, "status", "--porcelain")
        if porcelain is not None:
            dirty_lines = [ln for ln in porcelain.splitlines() if ln.strip()]
            if not dirty_lines:
                lines.append("- Working tree: clean")
            else:
                shown = [ln.strip() for ln in dirty_lines[:_MAX_DIRTY_FILES]]
                extra = f" (+{len(dirty_lines) - _MAX_DIRTY_FILES} more)" if len(dirty_lines) > _MAX_DIRTY_FILES else ""
                lines.append(f"- Modified/untracked ({len(dirty_lines)}): {', '.join(shown)}{extra}")

    # Detected test command (reuses Mazu's existing breadth-first detector)
    try:
        test_cmd = detect_test_command(root)
    except Exception:
        test_cmd = None
    if test_cmd:
        lines.append(f"- Detected test command: `{test_cmd}`")

    # Top-level directory layout (skips noisy build/env dirs)
    try:
        entries = sorted(
            (
                p for p in root.iterdir()
                if p.name not in _IGNORED_DIRS and p.name != ".mazu"
            ),
            key=lambda p: (not p.is_dir(), p.name.lower()),
        )
    except OSError:
        entries = []

    if entries:
        names = [p.name + ("/" if p.is_dir() else "") for p in entries[:_MAX_TOP_ENTRIES]]
        extra = f" (+{len(entries) - _MAX_TOP_ENTRIES} more)" if len(entries) > _MAX_TOP_ENTRIES else ""
        lines.append(f"- Top-level layout: {', '.join(names)}{extra}")

    text = "\n".join(lines)
    if len(text) > MAX_SNAPSHOT_CHARS:
        text = text[: MAX_SNAPSHOT_CHARS - 3].rstrip() + "..."
    return text
