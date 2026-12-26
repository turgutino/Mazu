import subprocess
from pathlib import Path

from mazu.agent.context import build_system_prompt
from mazu.agent.workspace_snapshot import MAX_SNAPSHOT_CHARS, build_workspace_snapshot


def test_workspace_snapshot_captures_git_layout_and_test_command(tmp_path: Path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=tmp_path, check=True)
    (tmp_path / "src").mkdir()
    (tmp_path / ".venv").mkdir()
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Demo\n", encoding="utf-8")
    subprocess.run(["git", "add", "pytest.ini", "README.md"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=tmp_path, check=True)
    (tmp_path / "README.md").write_text("# Modified\n", encoding="utf-8")

    snap = build_workspace_snapshot(tmp_path)
    assert "## Live Workspace Snapshot" in snap
    assert f"`{tmp_path.name}`" in snap
    assert "Git branch:" in snap
    assert "Modified/untracked" in snap
    assert "README.md" in snap
    assert "Detected test command:" in snap
    assert "pytest" in snap
    assert "src/" in snap
    assert ".venv" not in snap
    assert "node_modules" not in snap
    assert len(snap) <= MAX_SNAPSHOT_CHARS


def test_workspace_snapshot_handles_non_git_and_missing_dirs(tmp_path: Path):
    assert build_workspace_snapshot(tmp_path / "does_not_exist") == ""
    (tmp_path / "hello.py").write_text("print(1)\n", encoding="utf-8")
    snap = build_workspace_snapshot(tmp_path)
    assert "hello.py" in snap
    assert "Git branch:" not in snap


def test_build_system_prompt_includes_snapshot_only_when_root_passed(tmp_path: Path):
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    without_root = build_system_prompt(None, None, query="hi")
    with_root = build_system_prompt(None, None, query="hi", root=tmp_path)
    assert "Live Workspace Snapshot" not in without_root
    assert "Live Workspace Snapshot" in with_root
    assert "app.py" in with_root
