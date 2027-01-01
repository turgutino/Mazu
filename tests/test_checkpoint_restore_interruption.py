"""restore() is a sequence of steps, not one transaction. These tests interrupt it before each step
(by making that step raise) and pin down what is guaranteed:

* an interrupted restore may leave code, memory, and skills out of step with each other, and
* running restore again always repairs it, so the interruption is recoverable.

Spawned children also exit during staging and publication, without Python cleanup.
"""

import json
import multiprocessing
import os
import shutil
import sqlite3
import subprocess
import types
from contextlib import closing
from pathlib import Path
from unittest import mock

import pytest

import mazu.checkpoint.manager as mgr
from mazu.checkpoint.manager import CheckpointManager
from mazu.memory.store import MemoryStore
from mazu.skills.manager import SkillManager

STEPS = [
    "git reset --hard",
    "git clean -fd",
    "memory.db restore",
    "skills copy",
    "old skills cleanup",
    "read conversation",
    "truncate index",
]
# Steps whose interruption leaves code, memory, and skills in different eras. Pinned so a change in
# restore()'s order is noticed: update this set only after thinking about what the new order means.
MIXED_AFTER_INTERRUPTION = {2, 3, 4}


class Interrupted(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def _git_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()


def _state_a_then_b(tmp_path):
    """A project checkpointed in state A (cp1), then changed to state B and checkpointed again."""
    p = tmp_path / "proj"
    p.mkdir()
    for args in (["init", "-q"], ["config", "user.email", "t@t.invalid"], ["config", "user.name", "t"]):
        subprocess.run(["git", *args], cwd=p, check=True, capture_output=True)
    (p / "a.py").write_text("A\n")
    subprocess.run(["git", "add", "-A"], cwd=p, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=p, check=True, capture_output=True)
    store = MemoryStore(p / ".mazu" / "memory.db")
    store.add(category="fact", title="m1", body="first", source="explicit", session_id="s")
    store.close()
    skills = SkillManager(p)
    skills.save("s1", "d", "def run(args):\n    return 'x'\n")
    manager = CheckpointManager(p)
    cp1 = manager.snapshot([{"role": "user", "content": "A"}], "A")["id"]
    (p / "a.py").write_text("B\n")
    store = MemoryStore(p / ".mazu" / "memory.db")
    store.add(category="fact", title="m2", body="second", source="explicit", session_id="s")
    store.close()
    skills.save("s2", "d", "def run(args):\n    return 'y'\n")
    manager.snapshot([{"role": "user", "content": "B"}], "B")
    return p, manager, cp1


def _observe(p):
    store = MemoryStore(p / ".mazu" / "memory.db")
    memory = sorted(r["title"] for r in store.all_active())
    store.close()
    skills_dir = p / ".mazu" / "skills"
    skills = sorted(d.name for d in skills_dir.iterdir()) if skills_dir.exists() else []
    return (p / "a.py").read_text().strip(), memory, skills


def _eras(state):
    code, memory, skills = state
    return {"A" if code == "A" else "B", "A" if memory == ["m1"] else "B", "A" if skills == ["s1"] else "B"}


def _restore_interrupted_before(manager, checkpoint_id, step_number):
    calls = {"n": 0}

    def tick(real):
        def wrapped(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == step_number:
                raise Interrupted(STEPS[step_number - 1])
            return real(*args, **kwargs)
        return wrapped

    shutil_proxy = types.SimpleNamespace(**{n: getattr(shutil, n) for n in dir(shutil) if not n.startswith("__")})
    shutil_proxy.rmtree = tick(shutil.rmtree)
    shutil_proxy.copytree = tick(shutil.copytree)
    json_proxy = types.SimpleNamespace(**{n: getattr(json, n) for n in dir(json) if not n.startswith("__")})
    json_proxy.loads = tick(json.loads)
    index_cls = type(manager.index)
    with mock.patch.object(mgr, "_git", tick(mgr._git)), \
            mock.patch.object(mgr, "_backup_sqlite", tick(mgr._backup_sqlite)), \
            mock.patch.object(mgr, "shutil", shutil_proxy), mock.patch.object(mgr, "json", json_proxy), \
            mock.patch.object(index_cls, "truncate_after", tick(index_cls.truncate_after)):
        with pytest.raises(Interrupted):
            manager.restore(checkpoint_id)


@pytest.mark.parametrize("step_number", range(1, len(STEPS) + 1), ids=STEPS)
def test_interrupted_restore_is_recoverable_by_running_it_again(tmp_path, step_number):
    p, manager, cp1 = _state_a_then_b(tmp_path)

    _restore_interrupted_before(manager, cp1, step_number)
    interrupted_state = _observe(p)
    assert (len(_eras(interrupted_state)) > 1) == (step_number in MIXED_AFTER_INTERRUPTION), (
        f"interrupted before '{STEPS[step_number - 1]}': {interrupted_state}"
    )

    manager.restore(cp1)  # simply run it again

    assert _observe(p) == ("A", ["m1"], ["s1"])
    assert [e["id"] for e in manager.list_checkpoints()] == [cp1]
    assert manager.pending_restore() is None


@pytest.mark.parametrize("step_number", range(1, len(STEPS) + 1), ids=STEPS)
def test_interrupted_restore_auto_recovers_on_next_start(tmp_path, step_number):
    p, manager, cp1 = _state_a_then_b(tmp_path)

    _restore_interrupted_before(manager, cp1, step_number)
    assert manager.pending_restore() == cp1

    # Simulate next startup: constructing a fresh CheckpointManager detects
    # the .restore_in_progress marker and finishes the rollback automatically.
    next_start_manager = CheckpointManager(p)

    assert next_start_manager.pending_restore() is None
    assert _observe(p) == ("A", ["m1"], ["s1"])
    assert [e["id"] for e in next_start_manager.list_checkpoints()] == [cp1]


def _restore_until_partial_write(project, checkpoint_id, pipe):
    """Spawn target. Block inside the open destination file until the parent kills us."""
    def copy_skill(src, dst):
        if Path(dst).name != "skill.py":
            return shutil.copy2(src, dst)
        with open(dst, "wb") as out:
            out.write(Path(src).read_bytes()[:4])
            out.flush()
            os.fsync(out.fileno())
            pipe.send("partial write")
            pipe.recv()

    with pipe, mock.patch.object(mgr, "_copy_skill", copy_skill):
        CheckpointManager(project).restore(checkpoint_id)


def test_killed_skill_copy_recovers_on_next_start(tmp_path):
    p, manager, cp1 = _state_a_then_b(tmp_path)
    skill = p / ".mazu" / "skills" / "s1" / "skill.py"
    original = skill.read_bytes()
    assert len(original) > 4

    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=_restore_until_partial_write, args=(p, cp1, child))
    with parent, child:
        proc.start()
        try:
            child.close()
            assert parent.poll(30), "restore never reached the skill write"
            assert parent.recv() == "partial write"
        finally:
            if proc.is_alive():
                proc.kill()
            proc.join(timeout=10)
        assert not proc.is_alive()
        assert proc.exitcode != 0
        proc.close()

    assert manager.pending_restore() == cp1
    assert skill.read_bytes() == original
    assert (p / ".mazu/skills.restore.tmp/s1/skill.py").read_bytes() == original[:4]
    assert (p / ".mazu/skills/s2").exists()
    for _ in range(2):  # first startup repairs the copy, the second stays clean
        recovered = CheckpointManager(p)
        assert recovered.pending_restore() is None
        assert skill.read_bytes() == original
        assert _observe(p) == ("A", ["m1"], ["s1"])
        assert [entry["id"] for entry in recovered.list_checkpoints()] == [cp1]


def test_auto_recover_false_exposes_pending_restore_without_mutating(tmp_path):
    p, manager, cp1 = _state_a_then_b(tmp_path)

    _restore_interrupted_before(manager, cp1, step_number=3)  # mixed: git A, memory/skills B
    inspector = CheckpointManager(p, auto_recover=False)

    assert inspector.pending_restore() == cp1
    assert _observe(p) == ("A", ["m1", "m2"], ["s1", "s2"])

    recovered = inspector.recover_interrupted_restore()
    assert recovered is not None
    assert recovered["entry"]["id"] == cp1
    assert inspector.pending_restore() is None
    assert _observe(p) == ("A", ["m1"], ["s1"])


def test_stale_or_corrupt_restore_marker_is_cleaned_up_safely(tmp_path):
    p, manager, cp1 = _state_a_then_b(tmp_path)
    marker = p / ".mazu" / "checkpoints" / ".restore_in_progress"

    marker.write_text("{not valid json", encoding="utf-8")
    fresh = CheckpointManager(p)
    assert not marker.exists()
    assert fresh.pending_restore() is None
    assert _observe(p) == ("B", ["m1", "m2"], ["s1", "s2"])

    marker.write_text(json.dumps({"checkpoint_id": "cp_999999"}), encoding="utf-8")
    fresh2 = CheckpointManager(p)
    assert not marker.exists()
    assert fresh2.pending_restore() is None
    assert _observe(p) == ("B", ["m1", "m2"], ["s1", "s2"])


def _exit_during_restore(project, checkpoint_id, point):
    """Spawn target: exit without unwinding any finally blocks."""
    manager = CheckpointManager(project)
    if point == "db":
        def backup(src, dst):
            def stop_after_page(status, remaining, total):
                if 0 < remaining < total:
                    os._exit(9)

            with closing(sqlite3.connect(src)) as source, closing(sqlite3.connect(dst)) as target:
                source.backup(target, pages=1, progress=stop_after_page)

        mgr._backup_sqlite = backup
    elif point == "skills":
        replace = os.replace

        def stop_between_renames(src, dst):
            replace(src, dst)
            if Path(dst).name == "skills.old.tmp":
                os._exit(9)

        os.replace = stop_between_renames
    elif point == "marker":
        manager._clear_restore_marker = lambda: os._exit(9)
    elif point == "wal":
        conn = sqlite3.connect(manager.memory_db_path)
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        conn.execute("UPDATE memories SET title='stale'")
        conn.commit()
        os._exit(9)
    manager.restore(checkpoint_id)


def _crash(project, checkpoint_id, point):
    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(target=_exit_during_restore, args=(project, checkpoint_id, point))
    proc.start()
    try:
        proc.join(timeout=30)
        assert proc.exitcode == 9
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join()
        proc.close()


def _check_database(path):
    assert path.is_file()
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]


@pytest.mark.parametrize("point", ["db", "skills", "marker"])
def test_abrupt_exit_replays_restore(tmp_path, point):
    project, manager, cp1 = _state_a_then_b(tmp_path)
    state = project / ".mazu"
    _crash(project, cp1, point)
    assert manager.pending_restore() == cp1
    _check_database(manager.memory_db_path)
    if point == "db":
        assert (state / "memory.db.restore.tmp").exists()
        assert _observe(project) == ("A", ["m1", "m2"], ["s1", "s2"])
    elif point == "skills":
        assert (state / "skills.old.tmp/s2").is_dir()
        assert (state / "skills.restore.tmp/s1").is_dir()
        assert not manager.skills_dir.exists()
    else:
        assert [entry["id"] for entry in manager.list_checkpoints()] == [cp1]

    for _ in range(2):
        fresh = CheckpointManager(project)
        assert fresh.pending_restore() is None
        assert not list(state.glob("*.tmp*"))
        _check_database(fresh.memory_db_path)
        assert _observe(project) == ("A", ["m1"], ["s1"])
        assert [entry["id"] for entry in fresh.list_checkpoints()] == [cp1]
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=project, text=True)
        assert head.strip() == fresh.list_checkpoints()[0]["git_commit"]


def test_restore_discards_crashed_writer_wal(tmp_path):
    project, manager, cp1 = _state_a_then_b(tmp_path)
    _crash(project, cp1, "wal")
    assert (project / ".mazu/memory.db-wal").stat().st_size > 0
    manager.restore(cp1)
    assert not list((project / ".mazu").glob("memory.db-*"))
    _check_database(manager.memory_db_path)
    assert _observe(project) == ("A", ["m1"], ["s1"])


def test_open_store_reads_restored_database(tmp_path):
    project, manager, cp1 = _state_a_then_b(tmp_path)
    with closing(MemoryStore(manager.memory_db_path)) as store:
        manager.restore(cp1)
        assert [row["title"] for row in store.all_active()] == ["m1"]
        store.add(category="fact", title="m3", body="new", source="explicit", session_id="s")
    assert _observe(project) == ("A", ["m1", "m3"], ["s1"])


@pytest.mark.parametrize("live_present", [True, False])
def test_orphan_cleanup_preserves_complete_skills(tmp_path, live_present):
    project, manager, _ = _state_a_then_b(tmp_path)
    state = project / ".mazu"
    old = state / "skills.old.tmp"
    if live_present:
        old.mkdir()
    else:
        manager.skills_dir.rename(old)
    (state / "skills.restore.tmp").mkdir()
    (state / "memory.db.restore.tmp").write_bytes(b"partial")
    (state / "memory.db.restore.tmp-journal").touch()
    CheckpointManager(project, auto_recover=False)
    assert old.exists()
    CheckpointManager(project)
    assert not list(state.glob("*.tmp*"))
    assert _observe(project) == ("B", ["m1", "m2"], ["s1", "s2"])


def test_restore_preserves_pending_transaction_until_retry(tmp_path):
    project, manager, cp1 = _state_a_then_b(tmp_path)
    with closing(MemoryStore(manager.memory_db_path)) as store:
        store.conn.execute("BEGIN")
        with pytest.raises(RuntimeError, match="active transaction"):
            manager.restore(cp1)
        assert store.conn.in_transaction
        assert manager.pending_restore() == cp1
        store.conn.rollback()
    CheckpointManager(project)
    assert _observe(project) == ("A", ["m1"], ["s1"])


def test_restore_leaves_busy_sqlite_journal_intact(tmp_path):
    project, manager, cp1 = _state_a_then_b(tmp_path)
    with closing(sqlite3.connect(manager.memory_db_path)) as writer:
        writer.execute("PRAGMA journal_mode=DELETE")
        writer.execute("UPDATE memories SET title='pending'")
        journal = project / ".mazu/memory.db-journal"
        assert journal.exists()
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            manager.restore(cp1)
        assert journal.exists()
        assert manager.pending_restore() == cp1
        writer.rollback()
    CheckpointManager(project)
    assert _observe(project) == ("A", ["m1"], ["s1"])
