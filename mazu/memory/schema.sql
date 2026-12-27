CREATE TABLE IF NOT EXISTS memories (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    category        TEXT NOT NULL CHECK (category IN ('decision', 'convention', 'mistake', 'task_outcome', 'fact', 'user_preference')),
    title           TEXT NOT NULL,
    body            TEXT NOT NULL,
    tags            TEXT,
    source          TEXT NOT NULL CHECK (source IN ('explicit', 'auto_extracted')),
    session_id      TEXT,
    relevance_score REAL NOT NULL DEFAULT 1.0,
    superseded_by   INTEGER REFERENCES memories(id),
    pinned          INTEGER NOT NULL DEFAULT 0,
    -- JSON-encoded embedding vector, NULL unless semantic search is opted into via
    -- MAZU_SEMANTIC_MEMORY (see mazu/memory/embeddings.py) at write time.
    embedding       TEXT,
    -- Retrieval usage tracking: bumped whenever this memory is actually rendered
    -- into a system prompt's context block (build_context_block /
    -- build_global_context_block), not on every DB read. NULL last_used_at means
    -- never retrieved since creation.
    retrieval_count INTEGER NOT NULL DEFAULT 0,
    last_used_at    TEXT,
    -- Set by `mazu memory archive` / `mazu memory stale --auto`: removed from
    -- all_active()/search()/context injection like superseded_by, but (unlike
    -- superseded_by) with no replacement memory -- this is "retired, nothing took
    -- its place" rather than "replaced by something newer". Reversible via
    -- `mazu memory unarchive`, unlike forget() (a real, permanent DELETE).
    archived        INTEGER NOT NULL DEFAULT 0,
    -- Reserved for the live belief-maintenance system (mazu/memory/belief.py):
    -- flags a memory as involved in an unresolved contradiction/uncertain
    -- replacement, so retrieval/context construction can eventually avoid
    -- presenting it as unqualified ground truth. NOT YET READ OR WRITTEN by any
    -- automatic code path as of this column's introduction -- belief.py currently
    -- only logs what it WOULD set this to (see mazu/memory/belief_log.py), it never
    -- actually sets it. Defaults to 0 for every row, old and new, so this column's
    -- mere existence changes no behavior by itself.
    needs_review    INTEGER NOT NULL DEFAULT 0,
    file_paths      TEXT,
    git_commit      TEXT
);

CREATE INDEX IF NOT EXISTS idx_memories_category ON memories(category);
CREATE INDEX IF NOT EXISTS idx_memories_pinned ON memories(pinned);
CREATE INDEX IF NOT EXISTS idx_memories_superseded_created ON memories(superseded_by, created_at);

CREATE TABLE IF NOT EXISTS sessions (
    id           TEXT PRIMARY KEY,
    started_at   TEXT NOT NULL,
    ended_at     TEXT,
    task_summary TEXT
);
