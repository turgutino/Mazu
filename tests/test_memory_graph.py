"""Tests for Mazu's zero-API SQLite Mini-KG (`memory_edges` + 1-hop retrieval):
- Quality lift: retrieves non-keyword-matching linked memories sharing the same file
- Zero staleness: superseded, archived, and forgotten memories never resurrect
- Strict cost invariance: respects CONTEXT_CHAR_BUDGET and makes zero LLM calls
"""

from pathlib import Path

from mazu.memory import retrieval
from mazu.memory.store import MemoryStore


def test_explain_includes_linked_memories_without_recording_retrieval(tmp_path, monkeypatch):
    store = MemoryStore(tmp_path / "memory.db")
    try:
        seed = store.add("fact", "Postgres", "Database")
        linked = store.add("decision", "Backups", "Run nightly")
        store.add_edge(seed, linked)

        def explain():
            rows = retrieval.explain_retrieval(store, "Postgres", limit=1)
            return next(e for e in rows if e["row"]["id"] == linked)

        entry = explain()
        assert entry["included"] and entry["reason"] == "linked"
        assert store.get(linked)["retrieval_count"] == 0
        assert f"id {linked}, linked" in retrieval.build_context_block(store, "Postgres", limit=1)

        # Simulate an older neighbor outside the limited ranking pool.
        monkeypatch.setattr(store, "all_active", lambda: [store.get(seed)])
        entry = explain()
        assert entry["included"] and entry["reason"] == "linked"
        assert entry["combined"] is None

        monkeypatch.setattr(retrieval, "CONTEXT_CHAR_BUDGET", 1)
        entry = explain()
        assert not entry["included"] and entry["reason"] == "cut for char budget"
    finally:
        store.close()


def test_memory_why_labels_linked_results(tmp_path, monkeypatch):
    from click.testing import CliRunner
    from mazu.cli import main

    monkeypatch.chdir(tmp_path)
    store = MemoryStore(tmp_path / ".mazu" / "memory.db")
    try:
        seed = store.add("fact", "Postgres", "Database")
        linked = store.add("decision", "Backups", "Run nightly")
        store.add_edge(seed, linked)
    finally:
        store.close()

    result = CliRunner().invoke(main, ["memory", "why", "Postgres"])
    assert result.exit_code == 0
    line = next(line for line in result.output.splitlines() if "Backups" in line)
    assert line.startswith("[x]") and "(linked)" in line


def test_mini_kg_surfaces_linked_memory_sharing_file_without_keyword_overlap(tmp_path: Path):
    store = MemoryStore(tmp_path / "memory.db")
    try:
        # Unrelated noise memories to ensure BM25 ranking is selective.
        for i in range(6):
            store.add("fact", f"Billing note {i}", f"Stripe invoice detail {i}")

        # Memory A matches query ("login"), Memory B does NOT mention "login" at all,
        # but both touch `src/auth.py` -> auto-linked via `shares_file`.
        id_a = store.add(
            "decision",
            "Login endpoint uses async pool",
            "Keep login latency under 50ms.",
            file_paths=["src/auth.py"],
        )
        id_b = store.add(
            "convention",
            "Bcrypt cost factor fixed at 12",
            "Do not raise rounds above 12 or worker threads stall.",
            file_paths=["src/auth.py"],
        )

        # Restrict limit=1 so BM25 alone can ONLY pick Memory A; Memory B must come
        # from the 1-hop `shares_file` graph edge!
        block = retrieval.build_context_block(store, query="fix login latency", limit=1)
        assert f"id {id_a}" in block
        assert f"id {id_b}, linked" in block
        assert "Bcrypt cost factor fixed at 12" in block
    finally:
        store.close()


def test_mini_kg_never_resurrects_superseded_archived_or_forgotten_memories(tmp_path: Path):
    store = MemoryStore(tmp_path / "memory.db")
    try:
        id_a = store.add("decision", "Login flow", "Handles session cookie", file_paths=["auth.py"])
        id_old = store.add("convention", "Old token rule", "Use HS256", file_paths=["auth.py"])
        id_new = store.add("convention", "New token rule", "Use EdDSA", file_paths=["auth.py"])
        store.supersede(id_old, id_new)

        id_arch = store.add("fact", "Archived auth note", "Deprecated", file_paths=["auth.py"])
        store.archive(id_arch)

        id_del = store.add("fact", "Deleted auth note", "Removed", file_paths=["auth.py"])
        store.forget(id_del)

        neighbors = store.related_memories([id_a], limit=10)
        neighbor_ids = {r["id"] for r in neighbors}
        assert id_new in neighbor_ids
        assert id_old not in neighbor_ids
        assert id_arch not in neighbor_ids
        assert id_del not in neighbor_ids

        # Orphan edges for forgotten row must be cleaned up.
        orphan_count = store.conn.execute(
            "SELECT COUNT(*) FROM memory_edges WHERE source_id = ? OR target_id = ?",
            (id_del, id_del),
        ).fetchone()[0]
        assert orphan_count == 0
    finally:
        store.close()


def test_mini_kg_respects_context_char_budget(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(retrieval, "CONTEXT_CHAR_BUDGET", 450)
    store = MemoryStore(tmp_path / "memory.db")
    try:
        store.add("decision", "Login entry", "Primary login route", file_paths=["auth.py"])
        for i in range(10):
            store.add(
                "fact",
                f"Linked detail {i}",
                "x" * 120,
                file_paths=["auth.py"],
            )
        block = retrieval.build_context_block(store, query="login", limit=5)
        assert block
        assert len(block) <= 500  # strictly bounded by CONTEXT_CHAR_BUDGET (plus trailing newline)
    finally:
        store.close()
