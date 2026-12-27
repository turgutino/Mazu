import subprocess
import sys
from pathlib import Path

from mazu.memory.store import MemoryStore
from mazu.skills.manager import SkillManager
from mazu.agent.registry_factory import build_registry


def _init_git_repo(root: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=root, check=True)
    (root / ".gitignore").write_text(".mazu/\n__pycache__/\n", encoding="utf-8")
    (root / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=root, check=True)


def test_orchestration_tools_destructive_flags_and_plan_mode_exclusion(tmp_path: Path):
    _init_git_repo(tmp_path)
    ms = MemoryStore(tmp_path / ".mazu" / "memory.db")
    gs = MemoryStore(tmp_path / "global.db")
    sm = SkillManager(tmp_path)
    reg = build_registry(tmp_path, ms, gs, sm, session_id="s1")

    # Expensive / state-reverting tools MUST be destructive=True (ask in normal mode, auto in auto-approve)
    assert reg.get("ask_council").destructive is True
    assert reg.get("explore_approaches").destructive is True
    assert reg.get("run_curator").destructive is True
    assert reg.get("rollback_checkpoint").destructive is True

    # Safe inspection / snapshot / verification tools are non-destructive
    assert reg.get("create_checkpoint").destructive is False
    assert reg.get("list_checkpoints").destructive is False
    assert reg.get("verify_project").destructive is False

    # Plan mode excludes expensive/mutating orchestration tools
    ro_names = {s["name"] for s in reg.read_only_schemas()}
    assert "list_checkpoints" in ro_names
    assert "verify_project" in ro_names
    assert "ask_council" not in ro_names
    assert "explore_approaches" not in ro_names
    assert "run_curator" not in ro_names
    assert "rollback_checkpoint" not in ro_names
    assert "create_checkpoint" not in ro_names

    ms.close()
    gs.close()


def test_checkpoint_and_verify_tools_work_end_to_end(tmp_path: Path):
    _init_git_repo(tmp_path)
    ms = MemoryStore(tmp_path / ".mazu" / "memory.db")
    gs = MemoryStore(tmp_path / "global.db")
    sm = SkillManager(tmp_path)
    reg = build_registry(tmp_path, ms, gs, sm, session_id="s1")

    # Create & list checkpoint
    cp_res = reg.get("create_checkpoint").handler({"summary": "before edit"})
    assert not cp_res.is_error
    assert "cp_000001" in cp_res.content

    ls_res = reg.get("list_checkpoints").handler({})
    assert not ls_res.is_error
    assert "before edit" in ls_res.content

    # Modify file, verify fails, then rollback restores it
    (tmp_path / "app.py").write_text("VALUE = 999\n", encoding="utf-8")
    check_cmd = f'"{sys.executable}" -B -c "import app; assert app.VALUE == 1"'
    fail_res = reg.get("verify_project").handler({"command": check_cmd})
    assert fail_res.is_error
    assert "[verify: FAILED]" in fail_res.content

    rb_res = reg.get("rollback_checkpoint").handler({"checkpoint_id": "cp_000001"})
    assert not rb_res.is_error
    assert "VALUE = 1" in (tmp_path / "app.py").read_text(encoding="utf-8")

    pass_res = reg.get("verify_project").handler({"command": check_cmd})
    assert not pass_res.is_error
    assert "[verify: PASSED]" in pass_res.content

    ms.close()
    gs.close()
