import re
import sqlite3
from collections.abc import Iterable
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import ClassVar
from weakref import WeakSet

from mazu.memory.embeddings import serialize_embedding

SCHEMA_PATH = Path(__file__).parent / "schema.sql"

VALID_CATEGORIES: tuple[str, ...] = (
    "decision",
    "convention",
    "mistake",
    "task_outcome",
    "fact",
    "user_preference",
)
VALID_SOURCES: tuple[str, ...] = ("explicit", "auto_extracted")

_WORD_RE = re.compile(r"[a-zA-Z0-9]+")

# Below this, two memories are treated as unrelated rather than near-duplicates —
# tuned to catch obvious rephrasings of the same fact without flagging genuinely
# different facts that just happen to share a few common words. Titles alone are
# usually too short/sparse for word-overlap to be meaningful, so this compares
# title+body combined when body is available.
FUZZY_DUPLICATE_THRESHOLD = 0.5


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _word_set(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def _memory_similarity(title_a: str, body_a: str, title_b: str, body_b: str) -> float:
    """Jaccard word-overlap similarity over title+body combined — deliberately
    simple (not embeddings/semantic), just enough to catch near-identical
    rephrasings that exact-title-match dedup misses. Real paraphrases with little
    shared vocabulary still won't be caught; that needs semantic search, which is
    intentionally out of scope for this MVP-level check.
    """
    wa = _word_set(f"{title_a} {body_a}")
    wb = _word_set(f"{title_b} {body_b}")
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


class MemoryStore:
    _open_stores: ClassVar[WeakSet] = WeakSet()

    @classmethod
    @contextmanager
    def pause_for_restore(cls, db_path: Path):
        """Release idle handles for Windows and avoid stale inodes on POSIX."""
        target = db_path.resolve()
        paused = []
        try:
            for store in list(cls._open_stores):
                if store.db_path.resolve() != target:
                    continue
                if store.conn.in_transaction:
                    raise RuntimeError("Cannot restore memory during an active transaction")
                store.conn.close()
                paused.append(store)
            yield
        finally:
            for store in paused:
                store._connect()

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._connect()
        self._open_stores.add(self)

    def _connect(self):
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_PATH.read_text())
        self.conn.commit()
        self._migrate()

    def _migrate(self) -> None:
        """Additive-only migration for DBs created before a given column existed.
        CREATE TABLE IF NOT EXISTS (above) only applies the current schema to brand
        new databases -- an existing one (like anyone's real .mazu/memory.db or
        ~/.mazu/global_memory.db from before this column existed) needs an explicit
        ALTER TABLE, or every subsequent INSERT/SELECT referencing `embedding` would
        fail against it.
        """
        columns = {row["name"] for row in self.conn.execute("PRAGMA table_info(memories)")}
        migrations = (
            ("embedding", "TEXT"),
            ("retrieval_count", "INTEGER NOT NULL DEFAULT 0"),
            ("last_used_at", "TEXT"),
            ("archived", "INTEGER NOT NULL DEFAULT 0"),
            ("needs_review", "INTEGER NOT NULL DEFAULT 0"),
            ("file_paths", "TEXT"),
            ("git_commit", "TEXT"),
        )
        for col, col_def in migrations:
            if col not in columns:
                try:
                    self.conn.execute(f"ALTER TABLE memories ADD COLUMN {col} {col_def}")
                    self.conn.commit()
                except sqlite3.OperationalError as exc:
                    if "duplicate column name" not in str(exc).lower():
                        raise
        self.conn.executescript(
            "CREATE TABLE IF NOT EXISTS memory_edges ("
            "  source_id INTEGER NOT NULL,"
            "  target_id INTEGER NOT NULL,"
            "  relation TEXT NOT NULL,"
            "  created_at TEXT NOT NULL,"
            "  PRIMARY KEY (source_id, target_id, relation)"
            ");"
            "CREATE INDEX IF NOT EXISTS idx_memory_edges_src ON memory_edges(source_id);"
            "CREATE INDEX IF NOT EXISTS idx_memory_edges_dst ON memory_edges(target_id);"
        )
        self.conn.commit()

    def add(
        self,
        category: str,
        title: str,
        body: str,
        tags: str = "",
        source: str = "explicit",
        session_id: str | None = None,
        pinned: bool = False,
        embedding: list[float] | None = None,
        file_paths: list[str] | str | None = None,
        git_commit: str | None = None,
        archived: bool = False,
    ) -> int:
        now = _now()
        embedding_json = serialize_embedding(embedding) if embedding is not None else None
        if isinstance(file_paths, list):
            cleaned_paths = [str(p).strip().replace("\\", "/") for p in file_paths if str(p).strip()]
            file_paths_str = ",".join(dict.fromkeys(cleaned_paths)) or None
        elif isinstance(file_paths, str):
            file_paths_str = file_paths.strip() or None
        else:
            file_paths_str = None
        cur = self.conn.execute(
            "INSERT INTO memories "
            "(created_at, updated_at, category, title, body, tags, source, session_id, pinned, embedding, file_paths, git_commit, archived) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                now, now, category, title, body, tags, source, session_id,
                int(pinned), embedding_json, file_paths_str, git_commit, int(archived),
            ),
        )
        self.conn.commit()
        new_id = cur.lastrowid
        if file_paths_str and not archived:
            self._auto_link_shared_files(new_id, file_paths_str)
        return new_id

    def add_edge(self, source_id: int, target_id: int, relation: str = "relates_to") -> bool:
        """Records a lightweight graph edge between two memories (zero LLM cost)."""
        if source_id == target_id or not relation:
            return False
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO memory_edges (source_id, target_id, relation, created_at) "
            "VALUES (?, ?, ?, ?)",
            (source_id, target_id, relation, _now()),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def _auto_link_shared_files(self, memory_id: int, file_paths_str: str, max_links: int = 5) -> None:
        """Links `memory_id` to up to `max_links` recent active memories touching the same file(s)."""
        paths = {p.strip() for p in file_paths_str.split(",") if p.strip()}
        if not paths:
            return
        candidates = self.conn.execute(
            "SELECT id, file_paths FROM memories "
            "WHERE id != ? AND superseded_by IS NULL AND archived = 0 AND file_paths IS NOT NULL "
            "ORDER BY created_at DESC, id DESC LIMIT 200",
            (memory_id,),
        ).fetchall()
        linked = 0
        now = _now()
        for row in candidates:
            other_paths = {p.strip() for p in str(row["file_paths"]).split(",") if p.strip()}
            if paths & other_paths:
                self.conn.execute(
                    "INSERT OR IGNORE INTO memory_edges (source_id, target_id, relation, created_at) "
                    "VALUES (?, ?, 'shares_file', ?)",
                    (memory_id, row["id"], now),
                )
                linked += 1
                if linked >= max_links:
                    break
        if linked:
            self.conn.commit()

    def related_memories(
        self,
        seed_ids: list[int],
        exclude_ids: set[int] | None = None,
        limit: int = 3,
    ) -> list[sqlite3.Row]:
        """1-hop active neighbor lookup over `memory_edges` (never returns superseded,
        archived, or `supersedes`-retired rows so stale memories cannot resurrect).
        """
        if not seed_ids or limit <= 0:
            return []
        excluded = set(seed_ids) | (exclude_ids or set())
        placeholders = ",".join("?" for _ in seed_ids)
        rows = self.conn.execute(
            f"SELECT DISTINCT m.* FROM memory_edges e "
            f"JOIN memories m ON ("
            f"  (e.source_id IN ({placeholders}) AND m.id = e.target_id) OR "
            f"  (e.target_id IN ({placeholders}) AND m.id = e.source_id)"
            f") "
            f"WHERE e.relation != 'supersedes' "
            f"  AND m.superseded_by IS NULL AND m.archived = 0 "
            f"ORDER BY CASE m.category WHEN 'mistake' THEN 0 WHEN 'decision' THEN 1 "
            f"  WHEN 'convention' THEN 2 ELSE 3 END, m.created_at DESC, m.id DESC",
            (*seed_ids, *seed_ids),
        ).fetchall()
        out = [r for r in rows if r["id"] not in excluded]
        return out[:limit]

    def find_duplicate(
        self,
        category: str,
        title: str,
        body: str = "",
        fuzzy_threshold: float = FUZZY_DUPLICATE_THRESHOLD,
    ) -> sqlite3.Row | None:
        """First tries an exact, case/whitespace-normalized title match (fast, indexed
        SQL, catches the common case of the same fact re-extracted verbatim). If that
        finds nothing and `body` is provided, falls back to word-overlap similarity
        (title+body combined, since titles alone are usually too short to compare
        meaningfully) against same-category candidates, so an obvious rephrasing is
        still caught instead of silently accumulating as a near-duplicate. Pass
        fuzzy_threshold=1.1 (impossible to reach) to disable the fuzzy fallback.
        """
        normalized = title.strip().lower()
        row = self.conn.execute(
            "SELECT * FROM memories WHERE category = ? AND superseded_by IS NULL "
            "AND LOWER(TRIM(title)) = ? LIMIT 1",
            (category, normalized),
        ).fetchone()
        if row is not None:
            return row
        if not body:
            return None

        candidates = self.conn.execute(
            "SELECT * FROM memories WHERE category = ? AND superseded_by IS NULL",
            (category,),
        ).fetchall()
        best_row, best_score = None, 0.0
        for candidate in candidates:
            score = _memory_similarity(title, body, candidate["title"], candidate["body"])
            if score > best_score:
                best_row, best_score = candidate, score
        return best_row if best_score >= fuzzy_threshold else None

    @staticmethod
    def matching_keys(
        db_path: Path, keys: Iterable[tuple[str, str, str]],
    ) -> set[tuple[str, str, str]]:
        """Check exact matches without creating or migrating the database on preview."""
        if not db_path.exists():
            return set()
        sql = (
            "SELECT 1 FROM memories WHERE superseded_by IS NULL "
            "AND category = ? AND title = ? AND body = ? LIMIT 1"
        )
        with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            return {key for key in keys if conn.execute(sql, key).fetchone()}

    def search(
        self, query: str = "", category: str | None = None, limit: int = 20
    ) -> list[sqlite3.Row]:
        sql = "SELECT * FROM memories WHERE superseded_by IS NULL AND archived = 0"
        params: list = []
        if category:
            sql += " AND category = ?"
            params.append(category)
        if query:
            sql += " AND (title LIKE ? OR body LIKE ? OR tags LIKE ?)"
            like = f"%{query}%"
            params += [like, like, like]
        sql += " ORDER BY pinned DESC, created_at DESC, id DESC LIMIT ?"
        params.append(limit)
        return self.conn.execute(sql, params).fetchall()

    def recent_by_category(self, category: str, limit: int = 3) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM memories WHERE category = ? AND superseded_by IS NULL AND archived = 0 "
            "ORDER BY created_at DESC, id DESC LIMIT ?",
            (category, limit),
        ).fetchall()

    def pinned(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM memories WHERE pinned = 1 AND superseded_by IS NULL AND archived = 0 "
            "ORDER BY created_at DESC, id DESC"
        ).fetchall()

    def all_active(self, limit: int = 10000) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM memories WHERE superseded_by IS NULL AND archived = 0 "
            "ORDER BY created_at DESC, id DESC LIMIT ?",
            (limit,),
        ).fetchall()

    def list_archived(self, limit: int = 200) -> list[sqlite3.Row]:
        """Rows retired via archive()/`mazu memory stale --auto`, most recently archived first.
        Superseded rows aren't included here -- they have their own audit trail via supersede()."""
        return self.conn.execute(
            "SELECT * FROM memories WHERE archived = 1 ORDER BY updated_at DESC, id DESC LIMIT ?",
            (limit,),
        ).fetchall()

    @staticmethod
    def list_for_export(db_path: Path, include_archived: bool = False) -> list[sqlite3.Row]:
        """Read an existing store without running migrations on the backup source."""
        from contextlib import closing

        with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(memories)")}
            sql = "SELECT * FROM memories WHERE superseded_by IS NULL"
            if not include_archived and "archived" in columns:
                sql += " AND archived = 0"
            sql += " ORDER BY pinned DESC, created_at ASC, id ASC"
            return conn.execute(sql).fetchall()

    def get(self, memory_id: int) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()

    def pin(self, memory_id: int) -> bool:
        cur = self.conn.execute(
            "UPDATE memories SET pinned = 1, updated_at = ? WHERE id = ?", (_now(), memory_id)
        )
        self.conn.commit()
        return cur.rowcount > 0

    def unpin(self, memory_id: int) -> bool:
        cur = self.conn.execute(
            "UPDATE memories SET pinned = 0, updated_at = ? WHERE id = ?", (_now(), memory_id)
        )
        self.conn.commit()
        return cur.rowcount > 0

    def edit(self, memory_id: int, title: str | None = None, body: str | None = None) -> bool:
        """Updates title and/or body in place, leaving whichever field isn't passed
        unchanged. Returns False if the memory doesn't exist or neither field was given.
        """
        if title is None and body is None:
            return False
        # A vector describes the original text. Fall back to keyword retrieval
        # after a real edit without making an embedding API call.
        cur = self.conn.execute(
            """UPDATE memories SET
                   embedding = CASE WHEN COALESCE(:title, title) = title
                                     AND COALESCE(:body, body) = body THEN embedding END,
                   title = COALESCE(:title, title), body = COALESCE(:body, body),
                   updated_at = :now
               WHERE id = :id""",
            {"title": title, "body": body, "now": _now(), "id": memory_id},
        )
        self.conn.commit()
        return cur.rowcount > 0

    def mark_retrieved(self, memory_ids: list[int]) -> None:
        """Bumps retrieval_count and last_used_at for memories that were actually
        rendered into a system prompt's context block. Not called for inspection-only
        reads (search/list/why) -- only for real retrieval into a live session.
        """
        if not memory_ids:
            return
        now = _now()
        self.conn.executemany(
            "UPDATE memories SET retrieval_count = retrieval_count + 1, last_used_at = ? WHERE id = ?",
            [(now, mid) for mid in memory_ids],
        )
        self.conn.commit()

    def stats(self) -> dict:
        # "active" matches all_active()'s own definition exactly (not superseded,
        # not archived) -- these were the same condition before `archived` existed,
        # now genuinely two different reasons a row can be retired.
        total = self.conn.execute("SELECT COUNT(*) c FROM memories").fetchone()["c"]
        active = self.conn.execute(
            "SELECT COUNT(*) c FROM memories WHERE superseded_by IS NULL AND archived = 0"
        ).fetchone()["c"]
        superseded = self.conn.execute(
            "SELECT COUNT(*) c FROM memories WHERE superseded_by IS NOT NULL"
        ).fetchone()["c"]
        archived = self.conn.execute(
            "SELECT COUNT(*) c FROM memories WHERE archived = 1"
        ).fetchone()["c"]
        pinned = self.conn.execute(
            "SELECT COUNT(*) c FROM memories WHERE pinned = 1 AND superseded_by IS NULL AND archived = 0"
        ).fetchone()["c"]
        by_category = {
            row["category"]: row["c"]
            for row in self.conn.execute(
                "SELECT category, COUNT(*) c FROM memories WHERE superseded_by IS NULL AND archived = 0 GROUP BY category"
            )
        }
        by_source = {
            row["source"]: row["c"]
            for row in self.conn.execute(
                "SELECT source, COUNT(*) c FROM memories WHERE superseded_by IS NULL AND archived = 0 GROUP BY source"
            )
        }
        oldest = self.conn.execute(
            "SELECT * FROM memories WHERE superseded_by IS NULL AND archived = 0 ORDER BY created_at ASC, id ASC LIMIT 1"
        ).fetchone()
        newest = self.conn.execute(
            "SELECT * FROM memories WHERE superseded_by IS NULL AND archived = 0 ORDER BY created_at DESC, id DESC LIMIT 1"
        ).fetchone()
        return {
            "total": total,
            "active": active,
            "superseded": superseded,
            "archived": archived,
            "pinned": pinned,
            "by_category": by_category,
            "by_source": by_source,
            "oldest": oldest,
            "newest": newest,
        }

    def forget(self, memory_id: int) -> bool:
        self.conn.execute(
            "DELETE FROM memory_edges WHERE source_id = ? OR target_id = ?",
            (memory_id, memory_id),
        )
        cur = self.conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def supersede(self, old_id: int, new_id: int) -> bool:
        """Marks `old_id` as replaced by `new_id`, retiring it from all_active()/
        search()/context injection without deleting it (audit trail preserved).
        Returns False for missing memories or a cyclic replacement.
        """
        now = _now()
        # Follow the replacement chain in the UPDATE itself, so concurrent
        # writers cannot both pass a separate cycle check. Exclude old_id
        # and require a terminal row. UNION stops even on legacy cycles.
        with self.conn:
            cur = self.conn.execute(
                """UPDATE memories SET superseded_by = :new, updated_at = :now
                   WHERE id = :old AND EXISTS (
                       WITH RECURSIVE chain(id, next_id) AS (
                           SELECT id, superseded_by FROM memories WHERE id = :new AND id != :old
                           UNION
                           SELECT m.id, m.superseded_by FROM memories m
                           JOIN chain c ON m.id = c.next_id WHERE m.id != :old
                       )
                       SELECT 1 FROM chain WHERE next_id IS NULL
                   )""",
                {"old": old_id, "new": new_id, "now": now},
            )
            if not cur.rowcount:
                return False
            self.conn.execute(
                "INSERT OR IGNORE INTO memory_edges (source_id, target_id, relation, created_at) "
                "VALUES (?, ?, 'supersedes', ?)",
                (new_id, old_id, now),
            )
        return True

    def archive(self, memory_id: int) -> bool:
        """Like supersede(), but for `mazu memory stale`'s use case: retiring a
        memory that's gone unused for a long time, with no specific replacement to
        point superseded_by at. Reversible via unarchive() -- unlike forget()
        (a real DELETE), the row and its full history stay in the database.
        """
        cur = self.conn.execute(
            "UPDATE memories SET archived = 1, updated_at = ? WHERE id = ?",
            (_now(), memory_id),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def unarchive(self, memory_id: int) -> bool:
        cur = self.conn.execute(
            "UPDATE memories SET archived = 0, updated_at = ? WHERE id = ?",
            (_now(), memory_id),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def start_session(self, session_id: str) -> None:
        self.conn.execute(
            "INSERT INTO sessions (id, started_at) VALUES (?, ?)", (session_id, _now())
        )
        self.conn.commit()

    def end_session(self, session_id: str, task_summary: str = "") -> None:
        self.conn.execute(
            "UPDATE sessions SET ended_at = ?, task_summary = ? WHERE id = ?",
            (_now(), task_summary, session_id),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()
        self._open_stores.discard(self)
