import json
import os
import shutil
import sqlite3
import subprocess
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from mazu.checkpoint.store import CheckpointIndex

DEFAULT_RETENTION = 50


def _git(root: Path, args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True
    )


def _backup_sqlite(src_path: Path, dst_path: Path) -> None:
    """Uses SQLite's own online backup API instead of a raw file copy. A plain
    shutil.copy2 could copy a partially-written file if a write transaction is in
    flight on the source at the exact moment of the checkpoint; the backup API
    produces a consistent snapshot even under concurrent writes.
    """
    with closing(sqlite3.connect(src_path)) as src, closing(sqlite3.connect(dst_path)) as dst:
        src.backup(dst)


def _sidecars(db: Path) -> list[Path]:
    return [db.with_name(db.name + suffix) for suffix in ("-wal", "-shm", "-journal")]


def _copy_skill(src, dst):
    shutil.copyfile(src, dst)
    with open(dst, "r+b") as copied:
        os.fsync(copied.fileno())
    shutil.copystat(src, dst)
    return dst


def _remove_tree(path: Path) -> None:
    if path.is_symlink():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


def _sync_directory(path: Path) -> None:
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class CheckpointManager:
    """Each checkpoint = a git commit + a copy of memory.db + the skills directory +
    the conversation at that point. Rollback (restore()) is still a destructive,
    linear `git reset --hard` in place on whatever branch is current -- but
    checkpoints can also be forked (fork()) onto a new git branch non-destructively,
    with the checkpoint's memory/skills/conversation restored onto that branch too.
    `retention` bounds how many checkpoints' worth of memory.db/skills/
    conversation.json copies are kept on disk at once, per branch -- without this,
    `.mazu/checkpoints/` grows forever. Git history itself is never pruned, only our
    redundant snapshot copies.
    """

    def __init__(self, root: Path, retention: int = DEFAULT_RETENTION, auto_recover: bool = True):
        self.root = root
        self.checkpoints_dir = root / ".mazu" / "checkpoints"
        self.index = CheckpointIndex(self.checkpoints_dir)
        self.memory_db_path = root / ".mazu" / "memory.db"
        self.skills_dir = root / ".mazu" / "skills"
        self.retention = retention
        self._restore_marker_path = self.checkpoints_dir / ".restore_in_progress"
        self._staged_db = self.memory_db_path.with_name("memory.db.restore.tmp")
        self._staged_skills = self.skills_dir.with_name("skills.restore.tmp")
        self._old_skills = self.skills_dir.with_name("skills.old.tmp")
        self._scratch_files = (
            self._staged_db, *_sidecars(self._staged_db), self._restore_marker_path.with_suffix(".tmp"),
        )
        if auto_recover and any(path.exists() for path in (
            self._restore_marker_path, self._staged_skills, self._old_skills, *self._scratch_files,
        )):
            self.recover_interrupted_restore()

    def pending_restore(self) -> str | None:
        """Returns the checkpoint id of an interrupted restore if a recovery marker
        is present on disk, or None if no restore was interrupted (or the marker is
        unreadable).
        """
        if not self._restore_marker_path.exists():
            return None
        try:
            data = json.loads(self._restore_marker_path.read_text(encoding="utf-8"))
            checkpoint_id = data.get("checkpoint_id")
            return checkpoint_id if isinstance(checkpoint_id, str) and checkpoint_id else None
        except (json.JSONDecodeError, OSError, AttributeError):
            return None

    def _write_restore_marker(self, checkpoint_id: str) -> None:
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self._restore_marker_path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as marker:
            json.dump(
                {"checkpoint_id": checkpoint_id, "started_at": datetime.now(UTC).isoformat()},
                marker,
            )
            marker.flush()
            os.fsync(marker.fileno())
        os.replace(tmp_path, self._restore_marker_path)
        _sync_directory(self.checkpoints_dir)

    def _clean_restore_files(self) -> None:
        """Under the index lock, never promote a potentially incomplete copy."""
        if self._old_skills.exists():
            if self.skills_dir.exists():
                _remove_tree(self._old_skills)
            else:
                os.replace(self._old_skills, self.skills_dir)
        _remove_tree(self._staged_skills)
        for path in self._scratch_files:
            path.unlink(missing_ok=True)

    def _restore_memory(self, snapshot: Path) -> None:
        from mazu.memory.store import MemoryStore

        _backup_sqlite(snapshot, self._staged_db)
        with self._staged_db.open("r+b") as staged:
            os.fsync(staged.fileno())
        with MemoryStore.pause_for_restore(self.memory_db_path):
            # Let SQLite recover hot journals and checkpoint WAL before removing
            # sidecars. A busy database must fail with the marker still intact.
            sidecars = _sidecars(self.memory_db_path)
            if self.memory_db_path.exists() and any(path.exists() for path in sidecars):
                with closing(sqlite3.connect(self.memory_db_path, timeout=0)) as live:
                    live.execute("PRAGMA journal_mode=DELETE").fetchone()
                    # An unchanged journal mode alone does not exclude a writer.
                    live.execute("BEGIN EXCLUSIVE")
                    live.rollback()
            for path in sidecars:
                path.unlink(missing_ok=True)
            os.replace(self._staged_db, self.memory_db_path)
            _sync_directory(self.memory_db_path.parent)

    def _restore_skills(self, snapshot: Path) -> None:
        if snapshot.exists():
            shutil.copytree(snapshot, self._staged_skills, copy_function=_copy_skill)
            for directory, _, _ in os.walk(self._staged_skills, topdown=False):
                _sync_directory(Path(directory))
        if self.skills_dir.exists():
            os.replace(self.skills_dir, self._old_skills)
        if self._staged_skills.exists():
            os.replace(self._staged_skills, self.skills_dir)
        _sync_directory(self.skills_dir.parent)
        _remove_tree(self._old_skills)

    def _clear_restore_marker(self) -> None:
        self._restore_marker_path.unlink(missing_ok=True)
        _sync_directory(self.checkpoints_dir)

    def recover_interrupted_restore(self) -> dict | None:
        """Detects a `.restore_in_progress` marker left behind by a previously
        interrupted restore() and re-runs restore() to bring git, memory.db, skills,
        and the checkpoint index back into a consistent state. Returns the restore
        result dict if recovery ran, or None if there was nothing to recover (or if
        the marker was stale/corrupt, in which case it is cleaned up).
        """
        with self.index.locked():
            checkpoint_id = self.pending_restore()
            if checkpoint_id is None or self.index.get(checkpoint_id) is None:
                self._clean_restore_files()
                self._clear_restore_marker()
                return None
            return self.restore(checkpoint_id)

    def is_git_repo(self) -> bool:
        return (self.root / ".git").exists()

    def ensure_git_repo(self) -> None:
        # Every real caller (cli.py) also calls diagnostics.ensure_gitignore() before
        # touching checkpoints, but that's an external convention this class can't
        # enforce -- a caller that skips it (a third-party embedder, a test, an
        # already-existing repo where .mazu/ predates this mechanism) ends up with
        # .mazu/memory.db tracked by git. restore()'s `git reset --hard` then tries to
        # overwrite that tracked file on disk, which on Windows fails outright
        # ("unable to unlink old '.mazu/memory.db': Invalid argument") the instant
        # anything else -- another MemoryStore connection, an editor, antivirus --
        # has the file open, since Windows won't let git unlink/replace an in-use
        # file the way POSIX does. Calling it here too, on every ensure_git_repo(),
        # closes that gap at the source regardless of caller discipline: .mazu/ is
        # excluded before the first `git add -A` ever runs, so git never tracks
        # memory.db and never tries to touch it during a hard reset.
        from mazu.diagnostics import ensure_gitignore

        ensure_gitignore(self.root)
        if self.is_git_repo():
            return
        _git(self.root, ["init"])
        _git(self.root, ["add", "-A"])
        _git(self.root, ["commit", "-m", "Mazu: initial commit", "--allow-empty"])

    def is_dirty(self) -> bool:
        if not self.is_git_repo():
            return False
        result = _git(self.root, ["status", "--porcelain"])
        return bool(result.stdout.strip())

    def commit_baseline(self, message: str = "mazu: auto-committed baseline before autonomous run") -> bool:
        """A plain git commit of whatever's currently on disk -- not a full Mazu
        checkpoint (no memory.db/skills/conversation snapshot, no checkpoints/index.json
        entry) -- just enough to make is_dirty() false so `mazu run`'s clean-baseline
        gate passes. Returns False (without raising) if the commit itself fails (e.g.
        no git user.name/user.email configured) -- callers should treat that as the
        tree still being unusable for a run, not crash the whole process over it.
        """
        self.ensure_git_repo()
        _git(self.root, ["add", "-A"])
        result = _git(self.root, ["commit", "-m", message])
        return result.returncode == 0

    def _current_branch(self) -> str:
        return _git(self.root, ["rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip()

    def snapshot(
        self,
        messages: list[dict],
        trigger: str,
        summary: str = "",
        session_id: str | None = None,
        parent_checkpoint_id: str | None = None,
    ) -> dict:
        # Held across the ENTIRE method -- git commands included, not just the
        # id-assignment/file-bookkeeping part -- as ONE critical section. A real
        # bug caught live (via a genuine two-process CI run on Linux, not just
        # reasoning about it): with only the bookkeeping part locked, two
        # concurrent `mazu` processes could each run `git add -A` / `git commit`
        # unsynchronized. One process's `git commit` could land on HEAD in the
        # narrow window between the OTHER process's own `git commit` and its
        # `git rev-parse HEAD` read -- so that process's checkpoint entry would
        # silently record the WRONG (someone else's) commit hash, corrupting the
        # rollback target for that checkpoint id. Locking the git calls too makes
        # each checkpoint's git-commit-then-read sequence fully atomic against
        # concurrent checkpoints from other processes, not just our own index.json
        # writes.
        with self.index.locked():
            self.ensure_git_repo()
            _git(self.root, ["add", "-A"])
            commit_msg = f"mazu checkpoint: {summary or trigger}"
            commit_result = _git(self.root, ["commit", "-m", commit_msg, "--allow-empty"])
            if commit_result.returncode != 0:
                raise RuntimeError(
                    f"git commit failed while creating a checkpoint: "
                    f"{commit_result.stderr.strip() or commit_result.stdout.strip()}"
                )
            commit_hash = _git(self.root, ["rev-parse", "HEAD"]).stdout.strip()
            branch = self._current_branch()

            # parent_checkpoint_id is normally left to auto-resolve. A session_id'd
            # checkpoint (mazu run) points at that session's own last checkpoint --
            # the real logical predecessor, not just "whatever the previous list
            # entry happens to be". This deliberately does NOT fall back further: a
            # session_id that has never checkpointed under itself yet (a fresh run,
            # or the first checkpoint of a fork) must stay a root unless fork()
            # explicitly overrides it via the parent_checkpoint_id param --
            # falling back to "whatever else was last on this branch" here would
            # wrongly link an unrelated run's history in.
            #
            # A checkpoint with NO session_id (manual `mazu checkpoint`, `mazu
            # chat`) has no session chain to consult at all, so it falls back to
            # "the current branch's own last checkpoint, from any session" -- this
            # is what actually reproduces the pre-branching behavior (diff against
            # whatever came right before it), since these calls are inherently
            # sequential single-chain uses.
            if parent_checkpoint_id is None:
                if session_id is not None:
                    parent_entry = self.latest_for_session(session_id)
                else:
                    parent_entry = self.index.last_for_branch(branch)
                if parent_entry is not None:
                    parent_checkpoint_id = parent_entry["id"]

            entries = self.index.load()
            # Must be based on the highest id/step ever issued, not len(entries) --
            # once pruning (below) removes old entries, len(entries) shrinks and
            # would start reissuing ids that collide with still-kept checkpoints,
            # corrupting them.
            next_num = max((e["step"] for e in entries), default=0) + 1
            checkpoint_id = f"cp_{next_num:06d}"
            checkpoint_dir = self.checkpoints_dir / checkpoint_id

            # If anything below fails partway through (disk full, permissions,
            # Ctrl+C) before the index entry is ever appended, the partially
            # written checkpoint_dir would otherwise be left orphaned on disk --
            # harmless (nothing references it) but confusing clutter. Clean it up
            # and re-raise rather than silently swallowing the error: the caller
            # still needs to know this checkpoint didn't actually happen. Note
            # this can only ever run cleanup code that Python itself gets a chance
            # to execute -- a true OS-level crash or `kill -9` here would still
            # leave the git commit made above (line ~84) untracked by Mazu's own
            # index, recoverable manually via `git log` but invisible to `mazu
            # timeline`/`rollback`. That residual gap is inherent to checkpointing
            # being git commit (atomic on its own) + separate file bookkeeping
            # (not a single transaction spanning both) and isn't something
            # userspace cleanup code can close -- documented here rather than
            # silently assumed away.
            try:
                checkpoint_dir.mkdir(parents=True, exist_ok=True)

                (checkpoint_dir / "conversation.json").write_text(
                    json.dumps(messages, indent=2), encoding="utf-8"
                )
                if self.memory_db_path.exists():
                    _backup_sqlite(self.memory_db_path, checkpoint_dir / "memory.db")
                if self.skills_dir.exists():
                    skills_snapshot_dir = checkpoint_dir / "skills"
                    if skills_snapshot_dir.exists():  # defensive: stale/reused id
                        shutil.rmtree(skills_snapshot_dir)
                    shutil.copytree(self.skills_dir, skills_snapshot_dir)
            except BaseException:
                shutil.rmtree(checkpoint_dir, ignore_errors=True)
                raise

            entry = {
                "id": checkpoint_id,
                "step": next_num,
                "created_at": datetime.now(UTC).isoformat(),
                "git_commit": commit_hash,
                "trigger": trigger,
                "summary": summary or trigger,
                # Optional and additive -- older index entries simply lack this key
                # (.get("session_id") returns None for them). Lets a `mazu run` be
                # resumed from its own last checkpoint via latest_for_session()
                # below, without needing a separate session-to-checkpoint mapping.
                "session_id": session_id,
                # Also optional/additive, same reasoning as session_id above.
                # Sourced from git itself (not a separate naming scheme) so it can
                # never drift from what `git branch`/`git log` actually show.
                "branch": branch,
                # None means "true root" -- either the very first checkpoint of
                # the project, or the first checkpoint of a session forked onto a
                # fresh branch via fork() with no history of its own yet.
                "parent_checkpoint_id": parent_checkpoint_id,
            }
            self.index.append(entry)
            self.prune()
            return entry

    def latest_for_session(self, session_id: str) -> dict | None:
        """The most recent checkpoint recorded under a given session/run id, or None
        if that session never checkpointed (e.g. a dry run, which never snapshots, or
        a session that ended before its first checkpoint-every boundary)."""
        matches = [e for e in self.index.load() if e.get("session_id") == session_id]
        if not matches:
            return None
        return max(matches, key=lambda e: e["step"])

    def prune(self, keep_last: int | None = None) -> int:
        """Deletes on-disk snapshot data (memory.db/skills/conversation.json copies)
        for all but the most recent `keep_last` checkpoints *per branch*, and removes
        their index entries to match (a pruned checkpoint is no longer a valid
        rollback target — its git commit is still reachable via `git log`/`git
        checkout` manually, only our redundant bookkeeping copy is gone). Returns how
        many were pruned.

        Grouped by branch (not one global suffix) so that a branch with few
        checkpoints doesn't get wiped out just because a different, more active
        branch produced many newer ones in the meantime — a global entries[-keep:]
        would otherwise happily prune away the only checkpoint a divergent branch
        has, purely because of chronological bad luck. Entries with no "branch" key
        (pre-branching history) are grouped together under None, same convention as
        CheckpointIndex.last_for_branch.
        """
        keep = keep_last if keep_last is not None else self.retention
        if keep < 0:
            raise ValueError("Checkpoint retention must be non-negative.")
        # Reentrant with snapshot()'s own lock (see ReentrantFileLock) -- prune()
        # is called both standalone (`mazu checkpoint prune`) and from inside
        # snapshot() while it's already holding this same lock; either way, the
        # load()-then-save() below must be one atomic unit against a concurrent
        # process, not two separately-locked calls that a second process could
        # interleave between.
        with self.index.locked():
            entries = self.index.load()

            by_branch: dict[str | None, list[dict]] = {}
            for entry in entries:
                by_branch.setdefault(entry.get("branch"), []).append(entry)

            to_prune: list[dict] = []
            for branch_entries in by_branch.values():
                if len(branch_entries) > keep:
                    to_prune.extend(branch_entries[:-keep] if keep > 0 else branch_entries)

            if not to_prune:
                return 0
            # Recombine preserving original index order (not branch-grouped
            # order) so index.json's ordering/append semantics are unaffected.
            pruned_ids = {e["id"] for e in to_prune}
            kept_in_order = [e for e in entries if e["id"] not in pruned_ids]
            for entry in to_prune:
                checkpoint_dir = self.checkpoints_dir / entry["id"]
                if checkpoint_dir.exists():
                    shutil.rmtree(checkpoint_dir, ignore_errors=True)
            self.index.save(kept_in_order)
            return len(to_prune)

    def list_checkpoints(self) -> list[dict]:
        return self.index.load()

    def _resolve_entry(self, checkpoint_id: str | None) -> dict:
        """Shared lookup for every method that takes an optional checkpoint id --
        None means "the most recent one on the current branch" (falling back to
        "most recent overall" only if the current branch has no checkpoints of its
        own yet, e.g. every pre-branching repo), matching how /rollback and `mazu
        rollback` already behave with no argument. Without the branch scoping, a
        no-argument `mazu rollback` on a feature branch could silently target a
        checkpoint that was actually made on a different, divergent branch just
        because it happened to be appended to the index later.
        """
        if checkpoint_id:
            entry = self.index.get(checkpoint_id)
        else:
            entry = self.index.last_for_branch(self._current_branch()) or self.index.last()
        if entry is None:
            available = ", ".join(e["id"] for e in self.index.load()) or "(none)"
            raise ValueError(f"No checkpoint found for id={checkpoint_id!r}. Available: {available}")
        return entry

    def _diff_args(self, commit_hash: str, against: str) -> list[str]:
        # "HEAD" is the sentinel for "the live working tree, including uncommitted
        # changes" -- `git diff <commit> HEAD` (two explicit refs) compares two
        # *commits* and would silently show nothing for any edit that hasn't been
        # committed yet (a very real case: this checkpoint IS the current HEAD, and
        # the working tree has since been hand-edited). Omitting the second ref
        # entirely is git's own way of diffing a commit against the working tree.
        # A real commit hash (used by timeline_entries for checkpoint-to-checkpoint
        # comparisons) is passed through as an explicit second ref as normal.
        return ["diff", commit_hash] if against == "HEAD" else ["diff", commit_hash, against]

    def _diff_stat(self, commit_hash: str, against: str = "HEAD") -> str:
        return _git(self.root, [*self._diff_args(commit_hash, against), "--stat"]).stdout

    def _diff_names(self, commit_hash: str, against: str) -> list[str]:
        result = _git(self.root, [*self._diff_args(commit_hash, against), "--name-only"])
        names = [line for line in result.stdout.splitlines() if line.strip()]
        if against == "HEAD":
            # `git diff` never lists untracked files regardless of which ref it's
            # compared against -- a file created since the checkpoint but never
            # `git add`ed would otherwise silently vanish from "what changed",
            # which defeats the point of a diff view. Only relevant when comparing
            # against the live working tree ("HEAD"); a commit-to-commit diff (used
            # by timeline_entries) is always clean, since snapshot() always `git
            # add -A`s before committing.
            names.extend(f for f in self._untracked_files() if f not in names)
        return names

    def _untracked_files(self) -> list[str]:
        result = _git(self.root, ["status", "--porcelain"])
        return [line[3:] for line in result.stdout.splitlines() if line.startswith("??")]

    def has_memory_snapshot(self, checkpoint_id: str) -> bool:
        return (self.checkpoints_dir / checkpoint_id / "memory.db").exists()

    def has_skills_snapshot(self, checkpoint_id: str) -> bool:
        return (self.checkpoints_dir / checkpoint_id / "skills").exists()

    def preview_rollback(self, checkpoint_id: str | None = None) -> tuple[dict, str]:
        # Rollback runs git clean -fd, so untracked files are at risk too.
        return self.diff_against_current(checkpoint_id)

    def diff_against_current(self, checkpoint_id: str | None = None) -> tuple[dict, str]:
        """Show tracked changes and untracked files omitted by git diff --stat."""
        entry = self._resolve_entry(checkpoint_id)
        diff = self._diff_stat(entry["git_commit"])
        untracked = self._untracked_files()
        if untracked:
            listing = "New (untracked) files:\n" + "\n".join(f"  {f}" for f in untracked)
            diff = f"{diff.rstrip()}\n\n{listing}" if diff.strip() else listing
        return entry, diff

    def inspect_memory(self, checkpoint_id: str | None = None) -> list[dict]:
        """Reads the memories captured in a checkpoint's memory.db *snapshot*
        directly (not the live, current memory.db) -- what the project's memory
        actually looked like at that point in history. Empty list if no memory
        snapshot was captured for this checkpoint (e.g. .mazu/memory.db didn't
        exist yet when it was taken).
        """
        entry = self._resolve_entry(checkpoint_id)
        snapshot_db = self.checkpoints_dir / entry["id"] / "memory.db"
        if not snapshot_db.exists():
            return []
        from mazu.memory.store import MemoryStore

        store = MemoryStore(snapshot_db)
        try:
            return [dict(row) for row in store.all_active()]
        finally:
            store.close()

    def inspect_conversation(self, checkpoint_id: str | None = None) -> list[dict]:
        """Returns the raw message list captured in a checkpoint's
        conversation.json snapshot. Empty list if none was captured.
        """
        entry = self._resolve_entry(checkpoint_id)
        conversation_path = self.checkpoints_dir / entry["id"] / "conversation.json"
        if not conversation_path.exists():
            return []
        try:
            return json.loads(conversation_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []

    def compare(self, checkpoint_id_a: str, checkpoint_id_b: str) -> tuple[dict, dict, str]:
        """Diff between two checkpoints' commits directly (not either one vs. the
        current working tree, unlike diff_against_current) -- both refs are real
        commits here, so no working-tree-vs-HEAD subtlety applies.
        """
        entry_a = self._resolve_entry(checkpoint_id_a)
        entry_b = self._resolve_entry(checkpoint_id_b)
        diff = self._diff_stat(entry_a["git_commit"], entry_b["git_commit"])
        return entry_a, entry_b, diff

    def branch_from(self, checkpoint_id: str | None, branch_name: str) -> dict:
        """Creates a new git branch pointing at a checkpoint's commit, without
        touching the current branch or working tree -- unlike restore(), this
        never runs `git reset`/`git clean` and never touches memory.db or skills.
        The current branch stays checked out; the new branch is just a pointer the
        user can `git checkout` into themselves when ready. Deliberately
        lightweight and git-only: the point is a cheap way to explore an alternate
        path from history without a full, stateful rollback.
        """
        entry = self._resolve_entry(checkpoint_id)
        result = _git(self.root, ["branch", branch_name, entry["git_commit"]])
        if result.returncode != 0:
            raise ValueError(result.stderr.strip() or f"Failed to create branch {branch_name!r}")
        return entry

    def fork(self, checkpoint_id: str | None, branch_name: str) -> dict:
        """The stateful counterpart to branch_from(): creates the branch pointer
        (reusing branch_from() as-is), checks it out, and restores memory.db/skills
        onto it -- the same restore logic restore() already uses, at the same
        fidelity, so a forked branch's working state actually matches the
        checkpoint it forked from, not just its git commit.

        Deliberately never calls index.truncate_after() (unlike restore()): forking
        is additive divergence, not a rollback. The origin branch's later
        checkpoints must stay exactly as valid as they were before the fork --
        truncating them here would silently destroy history restore() has no
        business touching. This is the one property that makes fork() safe to use
        as a "try something different" operation instead of a destructive one.
        """
        with self.index.locked():
            entry = self.branch_from(checkpoint_id, branch_name)
            result = _git(self.root, ["checkout", branch_name])
            if result.returncode != 0:
                raise ValueError(result.stderr.strip() or f"Failed to check out branch {branch_name!r}")

            checkpoint_dir = self.checkpoints_dir / entry["id"]
            snapshot_db = checkpoint_dir / "memory.db"
            if snapshot_db.exists():
                _backup_sqlite(snapshot_db, self.memory_db_path)

            if self.skills_dir.exists():
                shutil.rmtree(self.skills_dir)
            snapshot_skills = checkpoint_dir / "skills"
            if snapshot_skills.exists():
                shutil.copytree(snapshot_skills, self.skills_dir)

            messages = self.inspect_conversation(entry["id"])
            return {"entry": entry, "messages": messages}

    def show_entry(self, checkpoint_id: str | None = None) -> dict:
        """Full detail for one checkpoint: its index metadata plus how many messages
        its conversation snapshot holds and whether memory/skills were captured.
        """
        entry = self._resolve_entry(checkpoint_id)
        conversation_path = self.checkpoints_dir / entry["id"] / "conversation.json"
        message_count = 0
        if conversation_path.exists():
            try:
                message_count = len(json.loads(conversation_path.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                message_count = 0
        return {
            **entry,
            "message_count": message_count,
            "has_memory_snapshot": self.has_memory_snapshot(entry["id"]),
            "has_skills_snapshot": self.has_skills_snapshot(entry["id"]),
        }

    def timeline_entries(self) -> list[dict]:
        """Every checkpoint's index metadata enriched with what changed since its
        *logical parent* (via parent_checkpoint_id -- its actual git ancestor, not
        just whatever entry happens to sit before it in the flat index list, which
        stops being the same thing the moment two branches' checkpoints interleave
        chronologically in one list) and whether a memory/skills snapshot exists.
        A root checkpoint (parent_checkpoint_id is None, or points at an entry that
        has since been pruned out of the index) has no predecessor to diff against,
        so its files_changed is empty rather than guessed at. For pre-branching
        entries that never had parent_checkpoint_id recorded, this falls back to the
        previous list entry -- identical to the old behavior, so output for today's
        single-chain case is unchanged.
        """
        entries = self.index.load()
        by_id = {e["id"]: e for e in entries}
        result = []
        prev_commit = None
        for entry in entries:
            if "parent_checkpoint_id" in entry:
                parent_entry = by_id.get(entry.get("parent_checkpoint_id"))
                parent_commit = parent_entry["git_commit"] if parent_entry else None
            else:
                parent_commit = prev_commit
            files_changed = (
                self._diff_names(parent_commit, entry["git_commit"]) if parent_commit is not None else []
            )
            result.append(
                {
                    **entry,
                    "files_changed": files_changed,
                    "has_memory_snapshot": self.has_memory_snapshot(entry["id"]),
                    "has_skills_snapshot": self.has_skills_snapshot(entry["id"]),
                }
            )
            prev_commit = entry["git_commit"]
        return result

    def restore(self, checkpoint_id: str) -> dict:
        with self.index.locked():
            entry = self.index.get(checkpoint_id)
            if entry is None:
                raise ValueError(f"No checkpoint found for id={checkpoint_id!r}")

            # Record a recovery marker before mutating anything so that if restore()
            # is interrupted at any step below, the next CheckpointManager startup
            # detects the unfinished rollback and completes it automatically.
            self._write_restore_marker(entry["id"])

            # Both checked explicitly rather than fire-and-forget: a failure here used to
            # be silently swallowed, so a botched reset (e.g. git can't unlink a file
            # something else has open) left the live tree in its PRE-rollback state while
            # the rest of restore() carried on as if the rollback had succeeded --
            # reporting success for a restore that changed nothing.
            reset_result = _git(self.root, ["reset", "--hard", entry["git_commit"]])
            if reset_result.returncode != 0:
                raise RuntimeError(
                    f"git reset --hard failed while restoring checkpoint {checkpoint_id!r}: "
                    f"{reset_result.stderr.strip() or reset_result.stdout.strip()}"
                )
            # Removes untracked files created after this checkpoint. Respects .gitignore
            # by default, so .mazu/ (which ensure_git_repo() always gitignores) is untouched.
            clean_result = _git(self.root, ["clean", "-fd"])
            if clean_result.returncode != 0:
                raise RuntimeError(
                    f"git clean -fd failed while restoring checkpoint {checkpoint_id!r}: "
                    f"{clean_result.stderr.strip() or clean_result.stdout.strip()}"
                )

            checkpoint_dir = self.checkpoints_dir / entry["id"]
            self._clean_restore_files()
            snapshot_db = checkpoint_dir / "memory.db"
            if snapshot_db.exists():
                self._restore_memory(snapshot_db)
            self._restore_skills(checkpoint_dir / "skills")

            conversation_path = checkpoint_dir / "conversation.json"
            messages = (
                json.loads(conversation_path.read_text(encoding="utf-8"))
                if conversation_path.exists()
                else []
            )

            self.index.truncate_after(entry["id"], self._current_branch())
            self._clear_restore_marker()
            return {"entry": entry, "messages": messages}
