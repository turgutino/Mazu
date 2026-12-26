import subprocess
import sys
from pathlib import Path

from mazu.agent import autonomous as autonomous_module
from mazu.agent.autonomous import run_autonomous
from mazu.checkpoint.manager import CheckpointManager
from mazu.llm.types import AgentResponse
from mazu.memory.store import MemoryStore
from mazu.runs.store import RunStore
from mazu.tools.fs import make_fs_tools
from mazu.tools.registry import ToolRegistry


def _init_git_repo(root: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
    (root / ".gitignore").write_text(".mazu/\n__pycache__/\n", encoding="utf-8")
    (root / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=root, check=True)


def _registry(root: Path) -> ToolRegistry:
    reg = ToolRegistry()
    for tool in make_fs_tools(root):
        reg.register(tool)
    return reg


def test_verify_and_heal_self_corrects_after_failed_check(tmp_path: Path, monkeypatch, capsys):
    _init_git_repo(tmp_path)
    cm = CheckpointManager(tmp_path)
    run_store = RunStore(tmp_path / ".mazu" / "runs.db")

    verify_cmd = f'"{sys.executable}" -B -c "import calc; assert calc.add(2, 3) == 5"'

    # Turn 1: agent introduces a bug
    # Turn 2: agent signals done (verification will FAIL and feed assertion error back)
    # Turn 3: agent sees failure output and fixes calc.py
    # Turn 4: agent signals done (verification PASSES!)
    responses = iter([
        AgentResponse(
            content=[{
                "type": "tool_use", "id": "t1", "name": "write_file",
                "input": {"path": "calc.py", "content": "def add(a, b):\n    return a - b\n"},
            }],
            stop_reason="tool_use", usage={},
        ),
        AgentResponse(
            content=[{"type": "text", "text": "Done!"}],
            stop_reason="end_turn", usage={},
        ),
        AgentResponse(
            content=[{
                "type": "tool_use", "id": "t2", "name": "write_file",
                "input": {"path": "calc.py", "content": "def add(a, b):\n    return a + b\n"},
            }],
            stop_reason="tool_use", usage={},
        ),
        AgentResponse(
            content=[{"type": "text", "text": "Fixed!"}],
            stop_reason="end_turn", usage={},
        ),
    ])
    seen_messages: list[list[dict]] = []

    def _fake_run_turn(messages, system, tools, model=None):
        seen_messages.append(list(messages))
        return next(responses)

    monkeypatch.setattr(autonomous_module, "run_turn", _fake_run_turn)

    run_autonomous(
        _registry(tmp_path),
        task="update add",
        session_id="s-heal",
        checkpoint_manager=cm,
        max_steps=8,
        model="deepseek:deepseek-chat",
        run_store=run_store,
        verify_command=verify_cmd,
        rollback_on_fail=True,
    )

    out = capsys.readouterr().out
    assert "[verify] FAILED" in out
    assert "[verify] PASSED" in out
    assert "Verification: PASSED" in out
    assert "return a + b" in (tmp_path / "calc.py").read_text(encoding="utf-8")
    # Turn 3 must have received the failure traceback feedback
    assert any(
        isinstance(m.get("content"), str) and "Verification failed" in m["content"]
        for m in seen_messages[2]
    )
    rs_check = RunStore(tmp_path / ".mazu" / "runs.db")
    row = rs_check.get("s-heal")
    rs_check.close()
    assert row["status"] == "completed"
    assert row["stop_reason"] == "end_turn"


def test_verify_rollback_on_fail_restores_clean_file_and_saves_mistake(tmp_path: Path, monkeypatch, capsys):
    _init_git_repo(tmp_path)
    cm = CheckpointManager(tmp_path)
    memory_store = MemoryStore(tmp_path / ".mazu" / "memory.db")
    run_store = RunStore(tmp_path / ".mazu" / "runs.db")

    verify_cmd = f'"{sys.executable}" -B -c "import calc; assert calc.add(2, 3) == 5"'

    # Agent breaks calc.py and keeps saying Done without fixing it
    responses = iter([
        AgentResponse(
            content=[{
                "type": "tool_use", "id": "t1", "name": "write_file",
                "input": {"path": "calc.py", "content": "def add(a, b):\n    return 999\n"},
            }],
            stop_reason="tool_use", usage={},
        ),
        AgentResponse(content=[{"type": "text", "text": "Done 1"}], stop_reason="end_turn", usage={}),
        AgentResponse(content=[{"type": "text", "text": "Done 2"}], stop_reason="end_turn", usage={}),
    ])
    monkeypatch.setattr(autonomous_module, "run_turn", lambda *a, **k: next(responses))
    monkeypatch.setattr(autonomous_module, "finalize_session", lambda ms, *a, **k: (ms.close(), 0)[1])

    run_autonomous(
        _registry(tmp_path),
        task="refactor calc",
        session_id="s-rollback",
        checkpoint_manager=cm,
        memory_store=memory_store,
        max_steps=6,
        model="deepseek:deepseek-chat",
        run_store=run_store,
        verify_command=verify_cmd,
        rollback_on_fail=True,
        max_verify_retries=2,
    )

    out = capsys.readouterr().out
    assert "rolled back working tree" in out
    # Clean original file must be restored
    assert "return a + b" in (tmp_path / "calc.py").read_text(encoding="utf-8")

    # Mistake memory must survive the rollback!
    ms_check = MemoryStore(tmp_path / ".mazu" / "memory.db")
    mistakes = ms_check.search(category="mistake")
    ms_check.close()
    assert len(mistakes) == 1
    assert "verify-failed" in (mistakes[0]["tags"] or "")

    rs_check = RunStore(tmp_path / ".mazu" / "runs.db")
    row = rs_check.get("s-rollback")
    rs_check.close()
    assert row["status"] == "stopped"
    assert row["stop_reason"] == "verify_failed"


def test_verify_skipped_in_dry_run(tmp_path: Path, monkeypatch, capsys):
    _init_git_repo(tmp_path)
    cm = CheckpointManager(tmp_path)
    called = {"ran": False}

    def _should_not_run(*a, **k):
        called["ran"] = True
        return False, "boom"

    monkeypatch.setattr(autonomous_module, "_run_verify_command", _should_not_run)
    monkeypatch.setattr(
        autonomous_module,
        "run_turn",
        lambda *a, **k: AgentResponse(content=[{"type": "text", "text": "plan"}], stop_reason="end_turn", usage={}),
    )

    run_autonomous(
        _registry(tmp_path),
        task="preview",
        session_id="s-dry",
        checkpoint_manager=cm,
        dry_run=True,
        model="deepseek:deepseek-chat",
        verify_command="pytest -q",
        rollback_on_fail=True,
    )

    assert called["ran"] is False
    out = capsys.readouterr().out
    assert "[dry-run] Would verify with: pytest -q" in out
