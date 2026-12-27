"""Autonomous Background Mission Queue (Overnight / Away Runner) for Mazu.

Lets the user queue multiple goals (e.g. 3-5 features/fixes), walk away, and
have Mazu execute them sequentially in the background:
- Pre-mission git checkpoint before each goal (independent 1-click rollback)
- Full autonomous execution (`run_autonomous`) with Verify-and-Heal
- End-of-mission Delivery Package summary persisted to `.mazu/mission_queue.db`
- Clean stop between missions without corrupting in-progress work
"""

from __future__ import annotations

from contextlib import redirect_stdout
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sqlite3
import threading
from typing import Callable

from mazu.checkpoint.manager import CheckpointManager
from mazu.tools.mission_tools import collect_delivery_summary


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class MissionQueueStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS missions ("
            "  id INTEGER PRIMARY KEY AUTOINCREMENT,"
            "  goal TEXT NOT NULL,"
            "  status TEXT NOT NULL DEFAULT 'pending',"
            "  max_steps INTEGER NOT NULL DEFAULT 15,"
            "  max_cost REAL,"
            "  verify INTEGER NOT NULL DEFAULT 1,"
            "  rollback_on_fail INTEGER NOT NULL DEFAULT 0,"
            "  checkpoint_id TEXT,"
            "  summary TEXT,"
            "  delivery_json TEXT,"
            "  error TEXT,"
            "  created_at TEXT NOT NULL,"
            "  started_at TEXT,"
            "  finished_at TEXT"
            ")"
        )
        self.conn.commit()

    def enqueue(
        self,
        goal: str,
        *,
        max_steps: int = 15,
        max_cost: float | None = None,
        verify: bool = True,
        rollback_on_fail: bool = False,
    ) -> int:
        goal_clean = goal.strip()
        if not goal_clean:
            raise ValueError("Mission goal must be non-empty.")
        cur = self.conn.execute(
            "INSERT INTO missions (goal, status, max_steps, max_cost, verify, rollback_on_fail, created_at) "
            "VALUES (?, 'pending', ?, ?, ?, ?, ?)",
            (goal_clean, int(max_steps), max_cost, int(bool(verify)), int(bool(rollback_on_fail)), _now()),
        )
        self.conn.commit()
        return cur.lastrowid

    def list_missions(self, limit: int = 50) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM missions ORDER BY id ASC LIMIT ?", (limit,)
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["verify"] = bool(d["verify"])
            d["rollback_on_fail"] = bool(d["rollback_on_fail"])
            try:
                d["delivery"] = json.loads(d["delivery_json"]) if d["delivery_json"] else None
            except Exception:
                d["delivery"] = None
            out.append(d)
        return out

    def next_pending(self) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM missions WHERE status = 'pending' ORDER BY id ASC LIMIT 1"
        ).fetchone()
        return dict(row) if row is not None else None

    def mark_running(self, mission_id: int, checkpoint_id: str | None = None) -> None:
        self.conn.execute(
            "UPDATE missions SET status = 'running', checkpoint_id = ?, started_at = ? WHERE id = ?",
            (checkpoint_id, _now(), mission_id),
        )
        self.conn.commit()

    def mark_finished(
        self,
        mission_id: int,
        *,
        ok: bool,
        summary: str = "",
        delivery: dict | None = None,
        error: str | None = None,
    ) -> None:
        self.conn.execute(
            "UPDATE missions SET status = ?, summary = ?, delivery_json = ?, error = ?, finished_at = ? "
            "WHERE id = ?",
            (
                "done" if ok else "failed",
                summary[:4000],
                json.dumps(delivery) if delivery is not None else None,
                (error or "")[:2000] if error else None,
                _now(),
                mission_id,
            ),
        )
        self.conn.commit()

    def mark_reverted(self, mission_id: int) -> bool:
        cur = self.conn.execute(
            "UPDATE missions SET status = 'reverted', finished_at = ? WHERE id = ? AND status != 'running'",
            (_now(), mission_id),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def delete_mission(self, mission_id: int) -> bool:
        cur = self.conn.execute(
            "DELETE FROM missions WHERE id = ? AND status != 'running'", (mission_id,)
        )
        self.conn.commit()
        return cur.rowcount > 0

    def close(self) -> None:
        self.conn.close()


class _LiveLogBuffer(io.TextIOBase):
    """Thread-safe ring buffer capturing live stdout from run_autonomous."""

    def __init__(self, max_chars: int = 8_000) -> None:
        self._buf: list[str] = []
        self._size = 0
        self._max = max_chars
        self._lock = threading.Lock()

    def write(self, s: str) -> int:
        if not s:
            return 0
        with self._lock:
            self._buf.append(s)
            self._size += len(s)
            if self._size > self._max * 2:
                joined = "".join(self._buf)[-self._max :]
                self._buf = [joined]
                self._size = len(joined)
        return len(s)

    def flush(self) -> None:
        pass

    def text(self) -> str:
        with self._lock:
            return "".join(self._buf)[-self._max :]


def _default_execute_mission(
    root: Path,
    mission: dict,
    model: str | None,
    log_buf: _LiveLogBuffer | None = None,
) -> tuple[bool, str]:
    """Runs one mission through Mazu's existing autonomous Verify-and-Heal loop."""
    from mazu.agent.autonomous import run_autonomous
    from mazu.agent.registry_factory import build_registry
    from mazu.config import load_config
    from mazu.memory.store import MemoryStore
    from mazu.runs.detect_test_command import detect_test_command
    from mazu.runs.store import RunStore
    from mazu.skills.manager import SkillManager
    from mazu.usage.store import UsageStore

    load_config()
    mem = MemoryStore(root / ".mazu" / "memory.db")
    gmem = MemoryStore(Path.home() / ".mazu" / "global_memory.db")
    sm = SkillManager(root / ".mazu" / "skills")
    usage = UsageStore(Path.home() / ".mazu" / "usage.db")
    run_store = RunStore(root / ".mazu" / "runs.db")
    cm = CheckpointManager(root)
    sid = f"mission_{mission['id']}"
    verify_cmd = detect_test_command(root) if mission.get("verify", True) else None
    try:
        reg = build_registry(
            root, mem, gmem, sm, sid,
            model=model, usage_store=usage, include_orchestration=True,
        )
        if log_buf is not None:
            with redirect_stdout(log_buf):
                run_autonomous(
                    registry=reg,
                    task=mission["goal"],
                    session_id=sid,
                    checkpoint_manager=cm,
                    memory_store=mem,
                    global_memory_store=gmem,
                    skill_manager=sm,
                    max_steps=int(mission.get("max_steps") or 15),
                    allow_shell=True,
                    max_cost=mission.get("max_cost"),
                    model=model,
                    usage_store=usage,
                    run_store=run_store,
                    verify_command=verify_cmd,
                    rollback_on_fail=bool(mission.get("rollback_on_fail", False)),
                )
        else:
            run_autonomous(
                registry=reg,
                task=mission["goal"],
                session_id=sid,
                checkpoint_manager=cm,
                memory_store=mem,
                global_memory_store=gmem,
                skill_manager=sm,
                max_steps=int(mission.get("max_steps") or 15),
                allow_shell=True,
                max_cost=mission.get("max_cost"),
                model=model,
                usage_store=usage,
                run_store=run_store,
                verify_command=verify_cmd,
                rollback_on_fail=bool(mission.get("rollback_on_fail", False)),
            )
        read_store = RunStore(root / ".mazu" / "runs.db")
        try:
            rec = read_store.get(sid)
        finally:
            read_store.close()
        stop_reason = (rec["stop_reason"] if rec is not None else None) or "completed"
        ok = stop_reason in ("completed", "end_turn", "verified")
        tail = (log_buf.text().strip()[-4000:] if log_buf is not None else "")
        summary = tail or (f"Completed ({stop_reason})" if ok else f"Stopped: {stop_reason}")
        return ok, summary
    finally:
        for s in (mem, gmem, usage, run_store):
            try:
                s.close()
            except Exception:
                pass


class MissionQueueRunner:
    """Sequential background worker executing queued missions one by one."""

    def __init__(
        self,
        root: Path,
        model: str | None = None,
        executor: Callable[[Path, dict, str | None], tuple[bool, str]] | None = None,
    ) -> None:
        self.root = root
        self.model = model
        self._custom_executor = executor
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._live_logs: dict[int, _LiveLogBuffer] = {}

    def get_live_log(self, mission_id: int) -> str:
        buf = self._live_logs.get(mission_id)
        return buf.text() if buf is not None else ""

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> bool:
        with self._lock:
            if self.is_running:
                return False
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
            return True

    def stop(self) -> None:
        self._stop_event.set()

    def join(self, timeout: float | None = None) -> None:
        t = self._thread
        if t is not None:
            t.join(timeout=timeout)

    def _loop(self) -> None:
        db_path = self.root / ".mazu" / "mission_queue.db"
        store = MissionQueueStore(db_path)
        try:
            while not self._stop_event.is_set():
                mission = store.next_pending()
                if mission is None:
                    break
                cp_id: str | None = None
                if (self.root / ".git").exists():
                    try:
                        cm = CheckpointManager(self.root)
                        entry = cm.snapshot(
                            [],
                            trigger="pre_mission",
                            summary=f"before mission #{mission['id']}: {mission['goal'][:60]}",
                            session_id=f"mission_{mission['id']}",
                        )
                        cp_id = entry["id"]
                    except Exception:
                        cp_id = None
                store.mark_running(mission["id"], checkpoint_id=cp_id)
                log_buf = _LiveLogBuffer()
                self._live_logs[mission["id"]] = log_buf
                try:
                    if self._custom_executor is not None:
                        ok, summary = self._custom_executor(self.root, mission, self.model)
                    else:
                        ok, summary = _default_execute_mission(self.root, mission, self.model, log_buf=log_buf)
                    delivery = collect_delivery_summary(self.root)
                    if delivery is not None and cp_id:
                        delivery["undo_checkpoint_id"] = cp_id
                    store.mark_finished(
                        mission["id"],
                        ok=ok,
                        summary=summary,
                        delivery=delivery,
                        error=None if ok else summary,
                    )
                except Exception as exc:
                    store.mark_finished(
                        mission["id"],
                        ok=False,
                        summary="",
                        delivery=None,
                        error=str(exc),
                    )
        finally:
            store.close()
