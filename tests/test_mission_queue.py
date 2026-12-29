"""Tests for Mazu's Autonomous Background Mission Queue (MissionQueueStore + MissionQueueRunner)."""

from pathlib import Path
import subprocess

from mazu.agent.mission_queue import MissionQueueRunner, MissionQueueStore


def _init_git(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=tmp_path, check=True)
    (tmp_path / "app.py").write_text("v = 0\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)


def test_mission_queue_runs_sequentially_with_checkpoints_and_delivery(tmp_path: Path):
    _init_git(tmp_path)
    store = MissionQueueStore(tmp_path / ".mazu" / "mission_queue.db")
    id1 = store.enqueue("Add feature A", verify=True)
    id2 = store.enqueue("Add feature B", verify=True)
    store.close()

    executed: list[int] = []

    def _fake_exec(root: Path, mission: dict, model: str | None):
        executed.append(mission["id"])
        (root / "app.py").write_text(f"v = {mission['id']}\n", encoding="utf-8")
        return True, f"Completed {mission['goal']}"

    runner = MissionQueueRunner(tmp_path, model="deepseek:deepseek-flash", executor=_fake_exec)
    assert runner.start() is True
    runner.join(timeout=15)
    assert runner.is_running is False
    assert executed == [id1, id2]

    check = MissionQueueStore(tmp_path / ".mazu" / "mission_queue.db")
    items = check.list_missions()
    check.close()
    assert len(items) == 2
    assert all(m["status"] == "done" for m in items)
    assert items[0]["checkpoint_id"]
    assert items[1]["delivery"] is not None
    assert items[1]["delivery"]["file_count"] == 1


def test_default_mission_executor_wires_run_autonomous_signature(tmp_path: Path, monkeypatch):
    from mazu.agent import autonomous as autonomous_mod
    from mazu.llm.types import AgentResponse

    _init_git(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setattr(autonomous_mod, "finalize_session", lambda *a, **k: 0)
    monkeypatch.setattr(
        autonomous_mod,
        "run_turn",
        lambda messages, system, tools, model=None: AgentResponse(
            stop_reason="end_turn",
            content=[{"type": "text", "text": "Mission done."}],
            usage={"input_tokens": 50, "output_tokens": 10},
        ),
    )

    store = MissionQueueStore(tmp_path / ".mazu" / "mission_queue.db")
    store.enqueue("Say hello", verify=False)
    store.close()

    runner = MissionQueueRunner(tmp_path, model="anthropic:claude-sonnet-5")
    assert runner.start()
    # A timed join can return while the worker is still checkpointing on
    # Windows. Never treat an in-progress queue row as the final result.
    runner.join(timeout=60)
    assert not runner.is_running, "mission worker did not finish within 60 seconds"

    check = MissionQueueStore(tmp_path / ".mazu" / "mission_queue.db")
    items = check.list_missions()
    check.close()
    assert len(items) == 1
    assert items[0]["status"] == "done", f"Unexpected error: {items[0]['error']}"
