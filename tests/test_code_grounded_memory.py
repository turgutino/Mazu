import subprocess
from pathlib import Path

from mazu.memory.retrieval import build_context_block
from mazu.memory.store import MemoryStore
from mazu.tools.memory_tools import make_memory_tools


def _init_repo(root: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=root, check=True)
    (root / "src").mkdir()
    (root / "src" / "auth.py").write_text("TOKEN_TTL = 3600\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=root, check=True)


def test_code_grounded_memory_flags_modified_and_deleted_files(tmp_path: Path):
    _init_repo(tmp_path)
    store = MemoryStore(tmp_path / ".mazu" / "memory.db")
    global_store = MemoryStore(tmp_path / "global.db")
    tools = {
        t.name: t
        for t in make_memory_tools(store, global_store, session_id="s1", project=str(tmp_path))
    }

    # Auto-extracts src/auth.py from body and captures git HEAD
    res = tools["remember"].handler({
        "category": "fact",
        "title": "Auth token TTL",
        "body": "Tokens expire after 3600s in src/auth.py.",
    })
    assert not res.is_error
    row = store.get(1)
    assert row["file_paths"] == "src/auth.py"
    assert row["git_commit"] and len(row["git_commit"]) >= 7

    # Fresh right after saving -> NOT stale
    fresh_block = build_context_block(store, query="auth", root=tmp_path)
    assert "[id 1]" in fresh_block
    assert "stale:" not in fresh_block

    # Modify src/auth.py (uncommitted) -> immediately flagged stale
    (tmp_path / "src" / "auth.py").write_text("TOKEN_TTL = 7200\n", encoding="utf-8")
    dirty_block = build_context_block(store, query="auth", root=tmp_path)
    assert "[id 1, stale: src/auth.py changed]" in dirty_block

    # Commit the change -> STILL flagged stale vs original git_commit
    subprocess.run(["git", "add", "src/auth.py"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "bump ttl"], cwd=tmp_path, check=True)
    committed_block = build_context_block(store, query="auth", root=tmp_path)
    assert "[id 1, stale: src/auth.py changed]" in committed_block

    # Delete src/auth.py -> flagged deleted
    (tmp_path / "src" / "auth.py").unlink()
    deleted_block = build_context_block(store, query="auth", root=tmp_path)
    assert "[id 1, stale: src/auth.py deleted]" in deleted_block

    # Global user_preference stays unlinked to project files/commits
    tools["remember"].handler({
        "category": "user_preference",
        "title": "Language",
        "body": "Chat in Azerbaijani (mentions src/auth.py)",
    })
    g_row = global_store.get(1)
    assert g_row["file_paths"] is None
    assert g_row["git_commit"] is None

    store.close()
    global_store.close()
