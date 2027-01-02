"""Tests for mazu/cli.py's new Faza 4 additions: `mazu --version` and
`mazu checkpoint list`. Uses Click's CliRunner against an isolated filesystem, so
these exercise the real command wiring, not just the underlying functions.
"""

import json
import subprocess
from importlib.metadata import version as installed_version

import pytest
from click.testing import CliRunner

import mazu
import mazu.cli as cli_module
from mazu.action_log.store import ActionLogStore
from mazu.checkpoint.manager import CheckpointManager
from mazu.cli import (
    _action_log_db_path,
    _memory_db_path,
    _parse_shell_allowlist,
    _runs_db_path,
    _usage_db_path,
    main,
)
from mazu.diagnostics import CheckResult
from mazu.memory.store import MemoryStore
from mazu.runs.store import RunStore
from mazu.usage.store import UsageStore


@pytest.fixture(autouse=True)
def _git_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    subprocess.run(["git", "config", "--global", "user.email", "test@example.com"])
    subprocess.run(["git", "config", "--global", "user.name", "Test"])


def test_version_flag_reports_the_real_installed_version():
    runner = CliRunner()
    result = runner.invoke(main, ["--version"])

    assert result.exit_code == 0
    assert "mazu" in result.output.lower()
    assert installed_version("mazu") in result.output


def test_mazu_dunder_version_matches_installed_package():
    # Regression test for a real bug: mazu/__init__.py used to hardcode
    # __version__ = "0.1.0" as a plain string that nothing ever kept in sync with
    # pyproject.toml's actual version, so it silently drifted out of date on every
    # release after the first. It must now be derived from package metadata.
    assert mazu.__version__ == installed_version("mazu")


def test_checkpoint_list_empty_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(main, ["checkpoint", "list"])

    assert result.exit_code == 0
    assert "No checkpoints yet." in result.output


def test_checkpoint_list_shows_created_checkpoints(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()

    result = runner.invoke(main, ["checkpoint"])
    assert result.exit_code == 0, result.output

    result = runner.invoke(main, ["checkpoint", "list"])
    assert result.exit_code == 0, result.output
    assert "cp_000001" in result.output


def test_usage_empty(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(main, ["usage"])

    assert result.exit_code == 0
    assert "No usage recorded yet." in result.output


def test_usage_shows_logged_spend(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # _usage_db_path() resolves via Path.home(), which respects HOME/USERPROFILE --
    # both already redirected to tmp_path by the autouse _git_identity fixture.
    store = UsageStore(_usage_db_path())
    store.log("chat", "s1", "anthropic", "claude-sonnet-5", 1000, 500, 0.0105)
    store.log("run", "s2", "deepseek", "deepseek-chat", 2000, 1000, 0.0016)
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["usage"])

    assert result.exit_code == 0, result.output
    assert "claude-sonnet-5" in result.output
    assert "deepseek-chat" in result.output
    assert "0.0121" in result.output  # total = 0.0105 + 0.0016


def test_checkpoint_list_json_empty_and_populated(tmp_path, monkeypatch):
    import json

    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    empty = runner.invoke(main, ["checkpoint", "list", "--json"])
    assert empty.exit_code == 0, empty.output
    assert json.loads(empty.output) == []

    snap = runner.invoke(main, ["checkpoint"])
    assert snap.exit_code == 0, snap.output

    populated = runner.invoke(main, ["checkpoint", "list", "--json"])
    assert populated.exit_code == 0, populated.output
    data = json.loads(populated.output)
    assert isinstance(data, list) and len(data) == 1
    assert data[0]["id"] == "cp_000001"


def test_usage_json_empty_and_populated(tmp_path, monkeypatch):
    import json

    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    empty = runner.invoke(main, ["usage", "--json"])
    assert empty.exit_code == 0, empty.output
    empty_data = json.loads(empty.output)
    assert empty_data["total_calls"] == 0

    store = UsageStore(_usage_db_path())
    store.log("chat", "s1", "anthropic", "claude-sonnet-5", 1000, 500, 0.0105)
    store.log("run", "s2", "deepseek", "deepseek-chat", 2000, 1000, 0.0016)
    store.close()

    populated = runner.invoke(main, ["usage", "--json"])
    assert populated.exit_code == 0, populated.output
    data = json.loads(populated.output)
    assert data["total_calls"] == 2
    assert len(data["by_model"]) == 2
    assert data["total_cost"] == pytest.approx(0.0121)

    filtered = runner.invoke(main, ["usage", "--command", "chat", "--json"])
    assert filtered.exit_code == 0, filtered.output
    filtered_data = json.loads(filtered.output)
    assert filtered_data["total_calls"] == 1
    assert filtered_data["by_model"][0]["model"] == "claude-sonnet-5"


def test_usage_shows_cache_token_summary_when_present(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = UsageStore(_usage_db_path())
    store.log(
        "chat", "s1", "anthropic", "claude-sonnet-5", 1000, 500, 0.0105,
        cache_read_tokens=1792, cache_write_tokens=300,
    )
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["usage"])

    assert result.exit_code == 0, result.output
    assert "Prompt caching" in result.output
    assert "1,792 cache-read" in result.output
    assert "300 cache-write" in result.output


def test_usage_omits_cache_summary_when_no_cache_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = UsageStore(_usage_db_path())
    store.log("chat", "s1", "anthropic", "claude-sonnet-5", 1000, 500, 0.0105)
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["usage"])

    assert result.exit_code == 0, result.output
    assert "Prompt caching" not in result.output


def test_doctor_reports_problems(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    runner = CliRunner()
    result = runner.invoke(main, ["doctor"])

    assert result.exit_code == 0
    assert "[FAIL]" in result.output
    assert "problem(s) found" in result.output


def test_doctor_all_good_with_key_set(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-fake")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".gitignore").write_text(".mazu/\n", encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(main, ["doctor"])

    assert result.exit_code == 0
    assert "[FAIL]" not in result.output


def test_doctor_live_flag_does_not_crash_without_keys(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    runner = CliRunner()
    result = runner.invoke(main, ["doctor", "--live"])

    assert result.exit_code == 0
    assert "(live)" not in result.output  # nothing to live-check with no keys set


def test_doctor_fix_creates_gitignore_and_git_repo(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    subprocess.run(["git", "config", "--global", "user.email", "test@example.com"])
    subprocess.run(["git", "config", "--global", "user.name", "Test"])
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-fake")

    runner = CliRunner()
    result = runner.invoke(main, ["doctor", "--fix"])

    assert result.exit_code == 0, result.output
    assert "[fix]" in result.output
    assert (tmp_path / ".git").exists()
    assert ".mazu/" in (tmp_path / ".gitignore").read_text(encoding="utf-8")
    assert "[FAIL]" not in result.output


def test_doctor_fix_reports_nothing_to_fix_when_already_correct(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    (tmp_path / ".gitignore").write_text(".mazu/\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=tmp_path, capture_output=True)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-fake")

    runner = CliRunner()
    result = runner.invoke(main, ["doctor", "--fix"])

    assert result.exit_code == 0, result.output
    assert "Nothing to fix." in result.output


@pytest.mark.parametrize(
    ("status", "expected_ok"), [("ok", True), ("warn", True), ("fail", False)]
)
def test_doctor_json_checks_and_compatible_exit_code(tmp_path, monkeypatch, status, expected_ok):
    monkeypatch.chdir(tmp_path)
    calls = []
    checks = [
        CheckResult("First check", "ok", "ready"),
        CheckResult("Test check", status, 'Synthetic "quoted" detail — café'),
    ]

    def diagnostics(root, live=False):
        calls.append((root, live))
        return checks

    monkeypatch.setattr(cli_module, "run_diagnostics", diagnostics)
    result = CliRunner().invoke(main, ["doctor", "--json"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload == {
        "schema_version": 1,
        "mazu_version": mazu.__version__,
        "data": {
            "ok": expected_ok,
            "checks": [{"name": check.name, "status": check.status, "message": check.message} for check in checks],
        },
    }
    assert [(root.resolve(), live) for root, live in calls] == [(tmp_path.resolve(), False)]


def test_doctor_json_fix_reports_applied_and_empty_fixes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-test-key")
    runner = CliRunner()
    result = runner.invoke(main, ["doctor", "--json", "--fix"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)["data"]
    assert report["ok"] is True
    assert report["fixes"] == [
        "Added '.mazu/' to .gitignore", "Initialized a git repository (needed for checkpoints)"
    ]
    checks = {row["name"]: row["status"] for row in report["checks"]}
    assert checks["Project git repo"] == "ok"
    assert checks[".gitignore"] == "ok"
    assert (tmp_path / ".git").exists()
    assert ".mazu/" in (tmp_path / ".gitignore").read_text(encoding="utf-8")
    assert "synthetic-test-key" not in result.output

    result = runner.invoke(main, ["doctor", "--fix", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["data"]["fixes"] == []


def test_doctor_json_live_fix_reports_mocked_failure_after_fixing(tmp_path, monkeypatch):
    from mazu.llm.errors import MazuAuthError

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-test-key")
    calls = []

    def fake_run_turn(**kwargs):
        calls.append(kwargs["model"])
        assert (tmp_path / ".git").exists()
        assert ".mazu/" in (tmp_path / ".gitignore").read_text(encoding="utf-8")
        raise MazuAuthError('synthetic "rejected" detail')

    monkeypatch.setattr("mazu.llm.client.run_turn", fake_run_turn)
    result = CliRunner().invoke(main, ["doctor", "--live", "--fix", "--json"])

    assert result.exit_code == 0, result.output
    report = json.loads(result.output)["data"]
    assert report["ok"] is False
    assert len(report["fixes"]) == 2
    assert calls == ["deepseek:deepseek-chat"]
    assert {
        "name": "deepseek (live)", "status": "fail", "message": 'key rejected: synthetic "rejected" detail'
    } in report["checks"]
    assert "synthetic-test-key" not in result.output


def test_usage_since_days_filters(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = UsageStore(_usage_db_path())
    store.conn.execute(
        "INSERT INTO usage_log "
        "(created_at, command, session_id, provider, model, input_tokens, output_tokens, estimated_cost_usd) "
        "VALUES ('2020-01-01T00:00:00+00:00', 'chat', 's-old', 'anthropic', 'claude-sonnet-5', 100, 50, 1.0)"
    )
    store.conn.commit()
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["usage", "--since-days", "7"])

    assert result.exit_code == 0, result.output
    assert "No usage recorded yet." in result.output  # the only row is far outside the window


@pytest.mark.parametrize("args", [
    ["consolidate", "--threshold", "-0.1"],
    ["consolidate", "--threshold", "1.1", "--dry-run"],
    ["consolidate", "--threshold", "nan"],
    ["stale", "--days", "-1"],
    ["stale", "--days", "-1", "--auto"],
])
def test_invalid_memory_options_fail_before_opening_store(tmp_path, monkeypatch, args):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(main, ["memory", *args])
    assert result.exit_code == 2, result.output
    assert args[1] in result.output
    assert not _memory_db_path(tmp_path).exists()


@pytest.mark.parametrize("args", [
    ["consolidate", "--threshold", "0", "--dry-run"],
    ["consolidate", "--threshold", "1"],
    ["stale", "--days", "0"],
])
def test_memory_option_bounds_are_inclusive(tmp_path, monkeypatch, args):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(main, ["memory", *args])
    assert result.exit_code == 0, result.output


def test_memory_consolidate_no_duplicates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = MemoryStore(_memory_db_path(tmp_path))
    store.add(category="decision", title="Use PostgreSQL", body="For concurrency")
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["memory", "consolidate"])

    assert result.exit_code == 0
    assert "No near-duplicate memories found." in result.output


def test_memory_consolidate_dry_run_does_not_modify(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = MemoryStore(_memory_db_path(tmp_path))
    store.add(category="decision", title="Use PostgreSQL", body="For concurrency and JSON")
    store.add(
        category="decision", title="PostgreSQL for storage", body="For concurrency and JSON"
    )
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["memory", "consolidate", "--dry-run"])

    assert result.exit_code == 0
    assert "Would merge 1 group" in result.output
    assert "dry run" in result.output

    store = MemoryStore(_memory_db_path(tmp_path))
    assert len(store.all_active()) == 2  # nothing actually changed
    store.close()


def test_memory_consolidate_applies_merge(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = MemoryStore(_memory_db_path(tmp_path))
    store.add(category="decision", title="Use PostgreSQL", body="For concurrency and JSON")
    store.add(
        category="decision", title="PostgreSQL for storage", body="For concurrency and JSON"
    )
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["memory", "consolidate"])

    assert result.exit_code == 0
    assert "Merged 1 group" in result.output

    store = MemoryStore(_memory_db_path(tmp_path))
    assert len(store.all_active()) == 1
    store.close()


def test_memory_consolidate_global_flag_uses_global_store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # HOME already redirected here by _git_identity fixture
    from mazu.cli import _global_memory_db_path

    store = MemoryStore(_global_memory_db_path())
    store.add(category="user_preference", title="Name", body="Turgut")
    store.add(category="user_preference", title="User's name", body="Turgut")
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["memory", "consolidate", "--global"])

    assert result.exit_code == 0
    assert "Merged 1 group" in result.output

    # The project-local store (empty, untouched) proves --global routed correctly.
    project_store = MemoryStore(_memory_db_path(tmp_path))
    assert project_store.all_active() == []
    project_store.close()


# ---------------------------------------------------------------------------
# timeline / checkpoint show / checkpoint diff (Checkpoint UX)
# ---------------------------------------------------------------------------


def test_timeline_empty_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(main, ["timeline"])

    assert result.exit_code == 0
    assert "No checkpoints yet." in result.output


def test_timeline_shows_files_changed_between_checkpoints(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()

    runner.invoke(main, ["checkpoint"])
    (tmp_path / "new_file.py").write_text("x")
    result = runner.invoke(main, ["checkpoint"])
    assert result.exit_code == 0, result.output

    result = runner.invoke(main, ["timeline"])
    assert result.exit_code == 0, result.output
    assert "cp_000001" in result.output
    assert "cp_000002" in result.output
    assert "new_file.py" in result.output


def test_timeline_distinguishes_true_root_from_no_file_changes(tmp_path, monkeypatch):
    """Regression test for a real bug found via live testing: a checkpoint with no
    files_changed used to always print "(first checkpoint -- nothing to compare
    against)", even when it had a real parent and the round simply didn't touch any
    tracked file (e.g. a read-only/inspection-only tool round). These are different
    facts and must not share the same message.
    """
    monkeypatch.chdir(tmp_path)
    from mazu.checkpoint.manager import CheckpointManager

    (tmp_path / ".gitignore").write_text(".mazu/\n", encoding="utf-8")
    manager = CheckpointManager(tmp_path)
    manager.snapshot(messages=[], trigger="auto_after_tool_round", summary="step1", session_id="s1")
    (tmp_path / "a.py").write_text("1")
    manager.snapshot(messages=[], trigger="auto_after_tool_round", summary="step2", session_id="s1")
    # No file change this round -- real parent (the previous snapshot under the same
    # session), but nothing new to diff.
    manager.snapshot(
        messages=[], trigger="auto_after_tool_round", summary="step3 no change", session_id="s1"
    )

    runner = CliRunner()
    result = runner.invoke(main, ["timeline"])
    assert result.exit_code == 0, result.output

    entries = result.output.split("\n\n")
    step3_block = next(b for b in entries if "step3 no change" in b)
    assert "no files changed since the previous checkpoint" in step3_block
    assert "first checkpoint" not in step3_block

    # The genuine root (step1) keeps the original message.
    step1_block = next(b for b in entries if "step1" in b)
    assert "first checkpoint — nothing to compare against" in step1_block


def test_checkpoint_show_unknown_id_reports_cleanly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    runner.invoke(main, ["checkpoint"])  # ensure a git repo + at least one checkpoint exist

    result = runner.invoke(main, ["checkpoint", "show", "cp_999999"])
    assert result.exit_code == 0  # reports the error, doesn't crash
    assert "No checkpoint found" in result.output


def test_checkpoint_show_defaults_to_most_recent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    runner.invoke(main, ["checkpoint"])

    result = runner.invoke(main, ["checkpoint", "show"])
    assert result.exit_code == 0, result.output
    assert "cp_000001" in result.output
    assert "Memory snapshot:" in result.output


def test_checkpoint_diff_shows_untracked_new_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    runner.invoke(main, ["checkpoint"])

    (tmp_path / "brand_new.py").write_text("x")

    result = runner.invoke(main, ["checkpoint", "diff"])
    assert result.exit_code == 0, result.output
    assert "brand_new.py" in result.output
    assert "untracked" in result.output.lower()


@pytest.mark.parametrize("tracked_change", [False, True])
def test_rollback_shows_untracked_files_before_confirmation(tmp_path, monkeypatch, tracked_change):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    (tmp_path / ".gitignore").write_text("ignored.txt\n")
    tracked = tmp_path / "tracked.txt"
    tracked.write_text("before")
    assert runner.invoke(main, ["checkpoint"]).exit_code == 0
    if tracked_change:
        tracked.write_text("after")
    draft = tmp_path / "draft.txt"
    draft.write_text("unfinished")
    (tmp_path / "ignored.txt").write_text("local")

    result = runner.invoke(main, ["rollback"], input="n\n")

    assert result.exit_code == 0, result.output
    preview, prompt, _ = result.output.partition("Proceed?")
    assert prompt and "draft.txt" in preview and "untracked" in preview
    assert ("tracked.txt" in preview) == tracked_change
    assert "ignored.txt" not in preview
    assert "Rollback cancelled" in result.output
    assert draft.read_text() == "unfinished"
    assert tracked.read_text() == ("after" if tracked_change else "before")


def test_checkpoint_diff_no_changes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    runner.invoke(main, ["checkpoint"])

    result = runner.invoke(main, ["checkpoint", "diff"])
    assert result.exit_code == 0, result.output
    assert "(no changes)" in result.output


# ---------------------------------------------------------------------------
# checkpoint inspect / compare / branch-from (rest of Phase B)
# ---------------------------------------------------------------------------


def test_checkpoint_inspect_requires_a_flag(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    runner.invoke(main, ["checkpoint"])

    result = runner.invoke(main, ["checkpoint", "inspect"])
    assert result.exit_code == 0
    assert "--memory" in result.output


def test_checkpoint_inspect_memory_shows_captured_facts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from mazu.cli import _memory_db_path

    store = MemoryStore(_memory_db_path(tmp_path))
    store.add(category="decision", title="Use PostgreSQL", body="for concurrency")
    store.close()

    runner = CliRunner()
    runner.invoke(main, ["checkpoint"])

    result = runner.invoke(main, ["checkpoint", "inspect", "--memory"])
    assert result.exit_code == 0, result.output
    assert "Use PostgreSQL" in result.output


def test_checkpoint_inspect_conversation_shows_captured_messages(tmp_path, monkeypatch):
    # checkpoint inspect --conversation reads conversation.json, which is only
    # populated with real messages via a live session -- the CLI's bare
    # `mazu checkpoint` snapshot always passes an empty message list. Exercise the
    # manager directly here to prove the CLI wiring formats real messages
    # correctly, same pattern as other tests that seed data below the CLI layer.
    monkeypatch.chdir(tmp_path)
    from mazu.checkpoint.manager import CheckpointManager

    manager = CheckpointManager(tmp_path)
    manager.snapshot(
        messages=[{"role": "user", "content": "hello there"}], trigger="manual"
    )

    runner = CliRunner()
    result = runner.invoke(main, ["checkpoint", "inspect", "--conversation"])
    assert result.exit_code == 0, result.output
    assert "hello there" in result.output


def test_checkpoint_compare_shows_diff(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    runner.invoke(main, ["checkpoint"])
    (tmp_path / "new_file.py").write_text("x")
    runner.invoke(main, ["checkpoint"])

    result = runner.invoke(main, ["checkpoint", "compare", "cp_000001", "cp_000002"])
    assert result.exit_code == 0, result.output
    assert "new_file.py" in result.output


def test_checkpoint_compare_unknown_id_reports_cleanly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    runner.invoke(main, ["checkpoint"])

    result = runner.invoke(main, ["checkpoint", "compare", "cp_000001", "cp_999999"])
    assert result.exit_code == 0
    assert "No checkpoint found" in result.output


def test_branch_from_creates_branch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    runner.invoke(main, ["checkpoint"])

    result = runner.invoke(main, ["branch-from", "cp_000001", "my-experiment"])
    assert result.exit_code == 0, result.output
    assert "my-experiment" in result.output

    branches = subprocess.run(
        ["git", "branch", "--list", "my-experiment"], cwd=tmp_path, capture_output=True, text=True
    )
    assert "my-experiment" in branches.stdout


def test_branch_from_unknown_checkpoint_reports_cleanly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    runner.invoke(main, ["checkpoint"])

    result = runner.invoke(main, ["branch-from", "cp_999999", "my-experiment"])
    assert result.exit_code == 0
    assert "No checkpoint found" in result.output


# ---------------------------------------------------------------------------
# Memory UX (Phase C): why / pin / unpin / edit / supersede / stats
# ---------------------------------------------------------------------------


def test_memory_why_shows_included_and_excluded_memories(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = MemoryStore(_memory_db_path(tmp_path))
    store.add(category="decision", title="Use PostgreSQL", body="for the database")
    store.add(category="decision", title="Adopted React", body="for frontend components")
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["memory", "why", "what database do we use"])

    assert result.exit_code == 0, result.output
    assert "Use PostgreSQL" in result.output
    assert "Adopted React" in result.output
    assert "[x]" in result.output  # at least one included row


def test_memory_why_empty_store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(main, ["memory", "why", "anything"])

    assert result.exit_code == 0
    assert "No memories stored yet." in result.output


def test_memory_why_marks_pinned_memory_with_its_reason(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = MemoryStore(_memory_db_path(tmp_path))
    store.add(category="fact", title="Pinned fact", body="x", pinned=True)
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["memory", "why", "unrelated query"])

    assert result.exit_code == 0, result.output
    assert "pinned" in result.output.lower()


def test_memory_pin_and_unpin(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = MemoryStore(_memory_db_path(tmp_path))
    memory_id = store.add(category="fact", title="A", body="a")
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["memory", "pin", str(memory_id)])
    assert result.exit_code == 0, result.output
    assert f"Pinned memory {memory_id}" in result.output

    store = MemoryStore(_memory_db_path(tmp_path))
    assert store.get(memory_id)["pinned"] == 1
    store.close()

    result = runner.invoke(main, ["memory", "unpin", str(memory_id)])
    assert result.exit_code == 0, result.output
    assert f"Unpinned memory {memory_id}" in result.output

    store = MemoryStore(_memory_db_path(tmp_path))
    assert store.get(memory_id)["pinned"] == 0
    store.close()


def test_memory_pin_missing_id_reports_cleanly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(main, ["memory", "pin", "9999"])

    assert result.exit_code == 0
    assert "No memory with id 9999" in result.output


def test_memory_edit_updates_title_and_body(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = MemoryStore(_memory_db_path(tmp_path))
    memory_id = store.add(category="fact", title="Old", body="Old body")
    store.close()

    runner = CliRunner()
    result = runner.invoke(
        main, ["memory", "edit", str(memory_id), "--title", "New", "--body", "New body"]
    )
    assert result.exit_code == 0, result.output
    assert f"Updated memory {memory_id}" in result.output

    store = MemoryStore(_memory_db_path(tmp_path))
    row = store.get(memory_id)
    assert row["title"] == "New"
    assert row["body"] == "New body"
    store.close()


def test_memory_edit_without_flags_is_a_usage_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(main, ["memory", "edit", "1"])

    assert result.exit_code != 0
    assert "Provide --title and/or --body" in result.output


def test_memory_edit_missing_id_reports_cleanly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(main, ["memory", "edit", "9999", "--title", "X"])

    assert result.exit_code == 0
    assert "No memory with id 9999" in result.output


def test_memory_supersede_retires_old_memory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = MemoryStore(_memory_db_path(tmp_path))
    old_id = store.add(category="decision", title="Use MySQL", body="Initial choice")
    new_id = store.add(category="decision", title="Use PostgreSQL", body="Better fit")
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["memory", "supersede", str(old_id), str(new_id)])
    assert result.exit_code == 0, result.output
    assert f"Memory {old_id} marked as superseded by {new_id}" in result.output

    store = MemoryStore(_memory_db_path(tmp_path))
    active_ids = {row["id"] for row in store.all_active()}
    assert old_id not in active_ids
    assert new_id in active_ids
    store.close()


def test_memory_supersede_reports_cycle(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = MemoryStore(_memory_db_path(tmp_path))
    mid = store.add("fact", "A", "body")
    store.close()
    result = CliRunner().invoke(main, ["memory", "supersede", str(mid), str(mid)])
    assert result.exit_code == 1
    assert "cycle" in result.output


def test_memory_supersede_unknown_old_id_reports_cleanly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = MemoryStore(_memory_db_path(tmp_path))
    new_id = store.add(category="decision", title="Use PostgreSQL", body="Better fit")
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["memory", "supersede", "9999", str(new_id)])
    assert result.exit_code == 0
    assert "No memory with id 9999" in result.output


def test_memory_supersede_unknown_new_id_reports_cleanly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = MemoryStore(_memory_db_path(tmp_path))
    old_id = store.add(category="decision", title="Use MySQL", body="Initial choice")
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["memory", "supersede", str(old_id), "9999"])
    assert result.exit_code == 0
    assert "No memory with id 9999" in result.output


def _backdate(store, memory_id, days_ago, also_last_used=False):
    from datetime import datetime, timedelta, timezone

    ts = (datetime.now(timezone.utc) - timedelta(days=days_ago)).isoformat()
    if also_last_used:
        store.conn.execute("UPDATE memories SET created_at = ?, last_used_at = ? WHERE id = ?", (ts, ts, memory_id))
    else:
        store.conn.execute("UPDATE memories SET created_at = ? WHERE id = ?", (ts, memory_id))
    store.conn.commit()


def test_memory_stale_lists_candidates_without_changing_anything(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = MemoryStore(_memory_db_path(tmp_path))
    stale_id = store.add(category="fact", title="Old fact", body="body")
    _backdate(store, stale_id, days_ago=40)
    fresh_id = store.add(category="fact", title="Fresh fact", body="body")
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["memory", "stale"])

    assert result.exit_code == 0, result.output
    assert "Old fact" in result.output
    assert "Fresh fact" not in result.output
    assert "nothing changed" in result.output

    store = MemoryStore(_memory_db_path(tmp_path))
    active_ids = {row["id"] for row in store.all_active()}
    assert stale_id in active_ids
    assert fresh_id in active_ids
    store.close()


def test_memory_stale_no_candidates_reports_cleanly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = MemoryStore(_memory_db_path(tmp_path))
    store.add(category="fact", title="Fresh fact", body="body")
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["memory", "stale"])

    assert result.exit_code == 0, result.output
    assert "No memories stale" in result.output


def test_memory_stale_auto_archives_candidates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = MemoryStore(_memory_db_path(tmp_path))
    stale_id = store.add(category="fact", title="Old fact", body="body")
    _backdate(store, stale_id, days_ago=40)
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["memory", "stale", "--auto"])

    assert result.exit_code == 0, result.output
    assert "Archived 1" in result.output
    assert "Old fact" in result.output

    store = MemoryStore(_memory_db_path(tmp_path))
    active_ids = {row["id"] for row in store.all_active()}
    assert stale_id not in active_ids
    stats = store.stats()
    assert stats["archived"] == 1
    store.close()


def test_memory_stale_respects_days_option(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = MemoryStore(_memory_db_path(tmp_path))
    memory_id = store.add(category="fact", title="Ten days old", body="body")
    _backdate(store, memory_id, days_ago=10)
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["memory", "stale", "--days", "30"])
    assert "No memories stale" in result.output

    result = runner.invoke(main, ["memory", "stale", "--days", "5"])
    assert "Ten days old" in result.output


def test_memory_unarchive_restores_visibility(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = MemoryStore(_memory_db_path(tmp_path))
    memory_id = store.add(category="fact", title="Archived fact", body="body")
    store.archive(memory_id)
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["memory", "unarchive", str(memory_id)])

    assert result.exit_code == 0, result.output
    assert f"Unarchived memory {memory_id}" in result.output

    store = MemoryStore(_memory_db_path(tmp_path))
    active_ids = {row["id"] for row in store.all_active()}
    assert memory_id in active_ids
    store.close()


def test_memory_unarchive_unknown_id_reports_cleanly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(main, ["memory", "unarchive", "9999"])
    assert result.exit_code == 0
    assert "No memory with id 9999" in result.output


# ---------------------------------------------------------------------------
# Memory export: mazu memory export (#50)
# ---------------------------------------------------------------------------


def test_memory_export_empty_db_markdown_and_json_without_creating_db(tmp_path, monkeypatch):
    import json

    monkeypatch.chdir(tmp_path)
    runner = CliRunner()

    md_res = runner.invoke(main, ["memory", "export"])
    assert md_res.exit_code == 0, md_res.output
    assert "# Memories" in md_res.output
    assert "No memories stored yet" in md_res.output
    assert not _memory_db_path(tmp_path).exists()

    json_res = runner.invoke(main, ["memory", "export", "--format", "json"])
    assert json_res.exit_code == 0, json_res.output
    assert json.loads(json_res.output) == []
    assert not _memory_db_path(tmp_path).exists()


def test_memory_export_markdown_groups_by_category_with_pinned_and_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = MemoryStore(_memory_db_path(tmp_path))
    store.add(
        category="convention",
        title="Redirect HOME in CLI tests",
        body="Use tmp_path for HOME and USERPROFILE.",
        pinned=True,
        file_paths=["tests/test_cli.py", "mazu/cli.py"],
    )
    store.add(
        category="decision",
        title="Keep memory local",
        body="Store project facts in .mazu/memory.db.",
    )
    archived_id = store.add(
        category="fact",
        title="Retired note",
        body="Old note retired from active retrieval.",
    )
    store.archive(archived_id)
    store.close()

    runner = CliRunner()
    active_md = runner.invoke(main, ["memory", "export"])
    assert active_md.exit_code == 0, active_md.output
    assert "## decision" in active_md.output
    assert "## convention" in active_md.output
    assert "### Redirect HOME in CLI tests [pinned]" in active_md.output
    assert "- Files: [`tests/test_cli.py`](tests/test_cli.py), [`mazu/cli.py`](mazu/cli.py)" in active_md.output
    assert "Retired note" not in active_md.output

    with_archived = runner.invoke(main, ["memory", "export", "--include-archived"])
    assert with_archived.exit_code == 0, with_archived.output
    assert "### Retired note [archived]" in with_archived.output


def test_memory_export_json_output_file_and_global_store(tmp_path, monkeypatch):
    import json

    proj = tmp_path / "proj"
    proj.mkdir()
    monkeypatch.chdir(proj)

    store = MemoryStore(_memory_db_path(proj))
    mid = store.add(
        category="mistake",
        title="UTF-8 file encoding",
        body="Always pass encoding='utf-8' on Windows — héllo.",
        pinned=True,
        file_paths="mazu/cli.py",
    )
    arch_id = store.add(category="fact", title="Archived fact", body="Old")
    store.archive(arch_id)
    store.close()

    runner = CliRunner()
    stdout_json = runner.invoke(main, ["memory", "export", "--format", "json"])
    assert stdout_json.exit_code == 0, stdout_json.output
    parsed = json.loads(stdout_json.output)
    assert len(parsed) == 1
    row = parsed[0]
    for required_key in (
        "id",
        "category",
        "title",
        "body",
        "pinned",
        "archived",
        "file_paths",
        "created_at",
    ):
        assert required_key in row
    assert row["id"] == mid
    assert row["pinned"] is True
    assert row["archived"] is False
    assert row["file_paths"] == "mazu/cli.py"
    assert "embedding" not in row

    all_json = runner.invoke(
        main, ["memory", "export", "--format", "json", "--include-archived"]
    )
    assert all_json.exit_code == 0, all_json.output
    assert len(json.loads(all_json.output)) == 2

    out_file = proj / "backups" / "memories.md"
    file_res = runner.invoke(main, ["memory", "export", "--output", str(out_file)])
    assert file_res.exit_code == 0, file_res.output
    assert "Exported 1 memory" in file_res.output
    written = out_file.read_text(encoding="utf-8")
    assert "héllo" in written
    assert "### UTF-8 file encoding [pinned]" in written

    gstore = MemoryStore(tmp_path / ".mazu" / "global_memory.db")
    gstore.add(category="user_preference", title="Short replies", body="Be concise.")
    gstore.close()
    global_res = runner.invoke(main, ["memory", "export", "--global", "--format", "json"])
    assert global_res.exit_code == 0, global_res.output
    gdata = json.loads(global_res.output)
    assert len(gdata) == 1 and gdata[0]["title"] == "Short replies"


@pytest.mark.parametrize("global_store", [False, True])
def test_memory_export_refuses_to_overwrite_database(tmp_path, monkeypatch, global_store):
    from contextlib import closing

    monkeypatch.chdir(tmp_path)
    db = tmp_path / ".mazu" / ("global_memory.db" if global_store else "memory.db")
    with closing(MemoryStore(db)) as store:
        store.add(category="fact", title="A", body="B")
    before = db.read_bytes()
    args = ["memory", "export", "--output", str(db)]
    if global_store:
        args.append("--global")
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 1
    assert "database" in result.output
    assert db.read_bytes() == before


def test_memory_export_does_not_migrate_legacy_store(tmp_path, monkeypatch):
    import json
    import sqlite3
    from contextlib import closing

    monkeypatch.chdir(tmp_path)
    db = _memory_db_path(tmp_path)
    db.parent.mkdir()
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE memories (id INTEGER, category TEXT, title TEXT, body TEXT, "
                     "superseded_by INTEGER, pinned INTEGER, created_at TEXT)")
        conn.execute("INSERT INTO memories VALUES (1, 'fact', 'A', 'B', NULL, 0, 'today')")
        conn.commit()
    before = db.read_bytes()
    result = CliRunner().invoke(main, ["memory", "export", "--format", "json"])
    assert result.exit_code == 0, result.output
    row = json.loads(result.output)[0]
    assert row["archived"] is False
    assert row["file_paths"] is None
    assert db.read_bytes() == before


def test_memory_stats_empty_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(main, ["memory", "stats"])

    assert result.exit_code == 0, result.output
    assert "Total: 0" in result.output


def test_memory_stats_counts_by_category_and_source(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = MemoryStore(_memory_db_path(tmp_path))
    store.add(category="decision", title="A", body="a", source="explicit")
    store.add(category="decision", title="B", body="b", source="auto_extracted")
    store.add(category="mistake", title="C", body="c", source="explicit", pinned=True)
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["memory", "stats"])

    assert result.exit_code == 0, result.output
    assert "Total: 3" in result.output
    assert "1 pinned" in result.output
    assert "decision: 2" in result.output
    assert "mistake: 1" in result.output
    assert "explicit: 2" in result.output
    assert "auto_extracted: 1" in result.output


def test_memory_stats_global_flag_uses_global_store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # HOME already redirected here by _git_identity fixture
    from mazu.cli import _global_memory_db_path

    store = MemoryStore(_global_memory_db_path())
    store.add(category="user_preference", title="Name", body="Turgut")
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["memory", "stats", "--global"])

    assert result.exit_code == 0, result.output
    assert "Total: 1" in result.output


def test_memory_list_shows_retrieval_usage_after_context_build(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MAZU_SEMANTIC_MEMORY", raising=False)
    from mazu.memory.retrieval import build_context_block

    store = MemoryStore(_memory_db_path(tmp_path))
    store.add(category="decision", title="Use PostgreSQL", body="for the database")
    build_context_block(store, query="what database do we use")
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["memory", "list"])

    assert result.exit_code == 0, result.output
    assert "used 1x" in result.output


# ---------------------------------------------------------------------------
# Agent Action Log (Phase D): mazu log / mazu log show
# ---------------------------------------------------------------------------


def test_log_empty_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(main, ["log"])

    assert result.exit_code == 0
    assert "No actions recorded yet." in result.output


def test_log_lists_recent_sessions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = ActionLogStore(_action_log_db_path(tmp_path))
    store.log("s1", "chat", "read_file", '{"path": "a.py"}', "ok", "contents", None)
    store.log("s1", "chat", "write_file", '{"path": "a.py"}', "error", "boom", "a.py")
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["log"])

    assert result.exit_code == 0, result.output
    assert "s1" in result.output
    assert "(chat)" in result.output
    assert "2 action(s)" in result.output
    assert "1 not-ok" in result.output


def test_log_show_unknown_session(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(main, ["log", "show", "nope"])

    assert result.exit_code == 0
    assert "No actions recorded for session nope." in result.output


def test_log_show_displays_full_action_detail(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = ActionLogStore(_action_log_db_path(tmp_path))
    store.log(
        "s1", "run", "write_file", '{"path": "a.py"}', "ok", "Wrote 5 bytes to a.py", "a.py"
    )
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["log", "show", "s1"])

    assert result.exit_code == 0, result.output
    assert "write_file" in result.output
    assert "ok" in result.output
    assert "Wrote 5 bytes to a.py" in result.output
    assert "a.py" in result.output


def test_log_show_only_shows_the_requested_session(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = ActionLogStore(_action_log_db_path(tmp_path))
    store.log("s1", "chat", "read_file", "{}", "ok", "s1 output", None)
    store.log("s2", "chat", "read_file", "{}", "ok", "s2 output", None)
    store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["log", "show", "s1"])

    assert result.exit_code == 0, result.output
    assert "s1 output" in result.output
    assert "s2 output" not in result.output


# ---------------------------------------------------------------------------
# Safer Execution (Phase E): --dry-run, --shell-allowlist
# ---------------------------------------------------------------------------


def test_parse_shell_allowlist_none_when_unset():
    assert _parse_shell_allowlist(None) is None
    assert _parse_shell_allowlist("") is None


def test_parse_shell_allowlist_splits_and_trims():
    assert _parse_shell_allowlist("git, npm , pytest") == ["git", "npm", "pytest"]


def test_parse_shell_allowlist_drops_empty_entries():
    assert _parse_shell_allowlist("git,,npm,") == ["git", "npm"]


def test_run_dry_run_flag_reaches_run_autonomous(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-fake")

    captured = {}

    def _fake_run_autonomous(registry, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(cli_module, "run_autonomous", _fake_run_autonomous)

    runner = CliRunner()
    result = runner.invoke(main, ["run", "do something", "--dry-run", "--model", "deepseek:deepseek-chat"])

    assert result.exit_code == 0, result.output
    assert captured["dry_run"] is True


def test_run_without_dry_run_flag_defaults_false(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-fake")

    captured = {}

    def _fake_run_autonomous(registry, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(cli_module, "run_autonomous", _fake_run_autonomous)

    runner = CliRunner()
    result = runner.invoke(main, ["run", "do something", "--model", "deepseek:deepseek-chat"])

    assert result.exit_code == 0, result.output
    assert captured["dry_run"] is False


def test_run_shell_allowlist_flag_reaches_run_autonomous(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-fake")

    captured = {}

    def _fake_run_autonomous(registry, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(cli_module, "run_autonomous", _fake_run_autonomous)

    runner = CliRunner()
    result = runner.invoke(
        main,
        ["run", "do something", "--shell-allowlist", "git,npm", "--model", "deepseek:deepseek-chat"],
    )

    assert result.exit_code == 0, result.output
    assert captured["shell_allowlist"] == ["git", "npm"]


def test_chat_shell_allowlist_flag_reaches_run_chat_loop(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-fake")

    captured = {}

    def _fake_run_chat_loop(registry, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(cli_module, "run_chat_loop", _fake_run_chat_loop)

    runner = CliRunner()
    result = runner.invoke(
        main, ["chat", "--shell-allowlist", "git,npm", "--model", "deepseek:deepseek-chat", "--max-cost", "0.5"]
    )

    assert result.exit_code == 0, result.output
    assert captured["shell_allowlist"] == ["git", "npm"]
    assert captured["max_cost"] == 0.5


def test_run_help_documents_dry_run_and_shell_allowlist():
    runner = CliRunner()
    result = runner.invoke(main, ["run", "--help"])

    assert result.exit_code == 0
    assert "--dry-run" in result.output
    assert "--shell-allowlist" in result.output


# ---------------------------------------------------------------------------
# Better Autonomous Runs (Phase F): mazu run --resume, mazu runs
# ---------------------------------------------------------------------------


def test_run_without_task_or_resume_is_a_usage_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(main, ["run"])

    assert result.exit_code != 0
    assert "Provide a TASK" in result.output


def test_run_with_both_task_and_resume_is_a_usage_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(main, ["run", "do something", "--resume", "r1"])

    assert result.exit_code != 0
    assert "not both" in result.output


def test_run_resume_unknown_run_id_reports_cleanly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(main, ["run", "--resume", "nope"])

    assert result.exit_code == 0
    assert "No run found with id nope." in result.output


def test_run_resume_with_no_checkpoint_reports_cleanly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run_store = RunStore(_runs_db_path(tmp_path))
    run_store.start("r1", "do something", "deepseek:deepseek-chat", 15, 1, False, None, None, False)
    run_store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["run", "--resume", "r1"])

    assert result.exit_code == 0
    assert "No checkpoint found for run r1" in result.output


def test_run_resume_recovers_stored_config_and_reaches_run_autonomous(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    subprocess.run(["git", "config", "--global", "user.email", "test@example.com"])
    subprocess.run(["git", "config", "--global", "user.name", "Test"])
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-fake")

    run_store = RunStore(_runs_db_path(tmp_path))
    run_store.start(
        "r1", "original task", "deepseek:deepseek-chat", 8, 2, True, ["git", "npm"], 1.5, False
    )
    run_store.close()

    checkpoint_manager = CheckpointManager(tmp_path)
    checkpoint_manager.snapshot(
        messages=[{"role": "user", "content": "original task"}],
        trigger="auto_after_tool_round",
        session_id="r1",
    )

    captured = {}

    def _fake_run_autonomous(registry, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(cli_module, "run_autonomous", _fake_run_autonomous)

    runner = CliRunner()
    result = runner.invoke(main, ["run", "--resume", "r1"])

    assert result.exit_code == 0, result.output
    assert captured["task"] == "original task"
    assert captured["model"] == "deepseek:deepseek-chat"
    assert captured["max_steps"] == 8
    assert captured["checkpoint_every"] == 2
    assert captured["allow_shell"] is True
    assert captured["shell_allowlist"] == ["git", "npm"]
    assert captured["max_cost"] == 1.5
    assert captured["dry_run"] is False
    assert captured["session_id"] == "r1"
    assert captured["resume_messages"] == [{"role": "user", "content": "original task"}]
    assert "Resuming run r1" in result.output


def test_runs_empty_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(main, ["runs"])

    assert result.exit_code == 0
    assert "No runs recorded yet." in result.output


def test_runs_lists_recorded_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run_store = RunStore(_runs_db_path(tmp_path))
    run_store.start("r1", "do something", "deepseek:deepseek-chat", 15, 1, False, None, None, False)
    run_store.finish("r1", status="completed", stop_reason="end_turn", memories_saved=1)
    run_store.close()

    runner = CliRunner()
    result = runner.invoke(main, ["runs"])

    assert result.exit_code == 0, result.output
    assert "r1" in result.output
    assert "completed" in result.output
    assert "end_turn" in result.output


# ---------------------------------------------------------------------------
# Provider Layer (Phase G): mazu models, mazu config
# ---------------------------------------------------------------------------


def test_models_lists_every_provider(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(main, ["models"])

    assert result.exit_code == 0, result.output
    assert "anthropic:claude-sonnet-5" in result.output
    assert "openai:gpt-5" in result.output
    assert "deepseek:deepseek-chat" in result.output
    assert "gemini:gemini-2.0-flash" in result.output


def test_config_list_empty(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(main, ["config", "list"])

    assert result.exit_code == 0
    assert "No config set." in result.output


def test_config_set_and_list(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()

    result = runner.invoke(main, ["config", "set", "default_model", "deepseek:deepseek-chat"])
    assert result.exit_code == 0, result.output
    assert "Set default_model = deepseek:deepseek-chat" in result.output

    result = runner.invoke(main, ["config", "list"])
    assert "default_model = deepseek:deepseek-chat" in result.output


def test_config_set_api_key_is_masked_in_output_and_list(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()

    result = runner.invoke(main, ["config", "set", "anthropic_api_key", "sk-ant-1234567890abcdef"])
    assert result.exit_code == 0, result.output
    assert "abcdef" not in result.output  # only the last 4 chars should ever show
    assert "cdef" in result.output

    result = runner.invoke(main, ["config", "list"])
    assert "sk-ant-1234567890abcdef" not in result.output
    assert "cdef" in result.output


def test_config_set_unknown_key_is_a_usage_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(main, ["config", "set", "bogus_key", "x"])

    assert result.exit_code != 0
    assert "Unknown config key" in result.output


def test_config_unset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    runner.invoke(main, ["config", "set", "default_model", "deepseek:deepseek-chat"])

    result = runner.invoke(main, ["config", "unset", "default_model"])
    assert result.exit_code == 0
    assert "Unset default_model." in result.output

    result = runner.invoke(main, ["config", "list"])
    assert "No config set." in result.output


def test_config_unset_missing_key_reports_cleanly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(main, ["config", "unset", "default_model"])

    assert result.exit_code == 0
    assert "was not set" in result.output


def test_config_set_default_model_affects_chat_without_explicit_model_flag(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MAZU_MODEL", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-fake")

    runner = CliRunner()
    runner.invoke(main, ["config", "set", "default_model", "deepseek:deepseek-chat"])

    captured = {}

    def _fake_run_chat_loop(registry, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(cli_module, "run_chat_loop", _fake_run_chat_loop)
    result = runner.invoke(main, ["chat"])

    assert result.exit_code == 0, result.output
    assert captured["model"] is None  # --model wasn't passed -- resolution happens downstream
    # The real proof this worked: ensure_api_key(None) didn't raise SystemExit, which
    # it would have if default_model() hadn't picked up deepseek from config and
    # instead fallen through to the hardcoded Anthropic default with no key set.


# ---------------------------------------------------------------------------
# Install & Onboarding (Phase H): mazu setup
# ---------------------------------------------------------------------------


def _git_ready(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    subprocess.run(["git", "config", "--global", "user.email", "test@example.com"])
    subprocess.run(["git", "config", "--global", "user.name", "Test"])


# Config-value assertions below go through mazu.config.list_config() rather than
# reading a guessed file path directly -- config_path() is redirected by the global
# autouse fixture in tests/conftest.py (an isolated tmp_path, not based on HOME), so
# list_config() is the only way to see exactly what a test actually wrote, matching
# how the production code itself reads it back.


def test_setup_saves_key_and_declines_verify_and_init(tmp_path, monkeypatch):
    from mazu.config import list_config

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)

    runner = CliRunner()
    # provider=deepseek, key=..., verify=n, default_model=n, init=n
    result = runner.invoke(main, ["setup"], input="deepseek\nsk-test-123\nn\nn\nn\n")

    assert result.exit_code == 0, result.output
    assert "Saved to" in result.output
    assert list_config()["deepseek_api_key"] == "sk-test-123"
    assert not (project / ".mazu").exists()  # declined init


def test_setup_sets_default_model_when_confirmed(tmp_path, monkeypatch):
    from mazu.config import list_config

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)

    runner = CliRunner()
    result = runner.invoke(main, ["setup"], input="anthropic\nsk-test-123\nn\ny\nn\n")

    assert result.exit_code == 0, result.output
    assert "default_model set to anthropic:claude-sonnet-5" in result.output
    assert list_config()["default_model"] == "anthropic:claude-sonnet-5"


def test_setup_declines_default_model(tmp_path, monkeypatch):
    from mazu.config import list_config

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)

    runner = CliRunner()
    result = runner.invoke(main, ["setup"], input="anthropic\nsk-test-123\nn\nn\nn\n")

    assert result.exit_code == 0, result.output
    assert "default_model" not in list_config()


def test_setup_initializes_project_when_confirmed(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    _git_ready(project, monkeypatch)

    runner = CliRunner()
    result = runner.invoke(main, ["setup"], input="deepseek\nsk-test-123\nn\nn\ny\n")

    assert result.exit_code == 0, result.output
    assert (project / ".mazu").exists()
    assert "Initialized Mazu project memory" in result.output


def test_setup_skips_init_prompt_when_already_initialized(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    (project / ".mazu").mkdir()
    monkeypatch.chdir(project)

    runner = CliRunner()
    # Only 4 answers needed (provider, key, verify, default_model) -- init must NOT
    # be prompted; if it were, this input sequence would be misapplied to the wrong
    # prompt and the command would hang/fail on missing input.
    result = runner.invoke(main, ["setup"], input="deepseek\nsk-test-123\nn\nn\n")

    assert result.exit_code == 0, result.output
    assert "Initialize Mazu in the current directory" not in result.output


def test_setup_live_verify_success_path(tmp_path, monkeypatch):
    from mazu.diagnostics import CheckResult

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)

    monkeypatch.setattr(
        cli_module,
        "check_live_api_key",
        lambda provider_name, model: CheckResult(f"{provider_name} (live)", "ok", "authenticated successfully"),
    )

    runner = CliRunner()
    result = runner.invoke(main, ["setup"], input="deepseek\nsk-test-123\ny\nn\nn\n")

    assert result.exit_code == 0, result.output
    assert "[OK] authenticated successfully" in result.output


def test_setup_live_verify_failure_path_still_keeps_the_key(tmp_path, monkeypatch):
    from mazu.config import list_config
    from mazu.diagnostics import CheckResult

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)

    monkeypatch.setattr(
        cli_module,
        "check_live_api_key",
        lambda provider_name, model: CheckResult(f"{provider_name} (live)", "fail", "key rejected: bad key"),
    )

    runner = CliRunner()
    result = runner.invoke(main, ["setup"], input="deepseek\nsk-test-123\ny\nn\nn\n")

    assert result.exit_code == 0, result.output
    assert "[FAIL] key rejected" in result.output
    assert "still saved" in result.output
    assert list_config()["deepseek_api_key"] == "sk-test-123"


def test_setup_offers_to_install_a_missing_provider_package(tmp_path, monkeypatch):
    """Real gap caught live: a fresh `pip install mazu` (no extras) + `mazu setup`
    choosing deepseek would save a real, valid key, then fail verification with an
    unrelated-looking "openai package isn't installed" error. Simulates a missing
    package via a fake module name (never actually uninstalls the real `openai`
    package this dev environment has) so the test doesn't depend on the local
    environment's installed packages either way.
    """
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setattr(
        cli_module, "_SETUP_PROVIDER_PACKAGE", {"deepseek": ("definitely_not_a_real_module_xyz", "openai")}
    )

    installed = {}

    def _fake_run(cmd, **kwargs):
        installed["cmd"] = cmd
        return type("R", (), {"returncode": 0})()

    monkeypatch.setattr("subprocess.run", _fake_run)

    runner = CliRunner()
    # provider=deepseek, install-now=y, key=..., verify=n, default_model=n, init=n
    result = runner.invoke(main, ["setup"], input="deepseek\ny\nsk-test-123\nn\nn\nn\n")

    assert result.exit_code == 0, result.output
    assert 'need the "openai" extra' in result.output
    assert installed["cmd"][-1] == "mazu[openai]"


def test_setup_skips_install_but_still_saves_the_key_when_declined(tmp_path, monkeypatch):
    from mazu.config import list_config

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setattr(
        cli_module, "_SETUP_PROVIDER_PACKAGE", {"deepseek": ("definitely_not_a_real_module_xyz", "openai")}
    )

    called = {"n": 0}
    monkeypatch.setattr("subprocess.run", lambda *a, **k: called.__setitem__("n", called["n"] + 1))

    runner = CliRunner()
    # provider=deepseek, install-now=n, key=..., verify=n, default_model=n, init=n
    result = runner.invoke(main, ["setup"], input="deepseek\nn\nsk-test-123\nn\nn\nn\n")

    assert result.exit_code == 0, result.output
    assert called["n"] == 0  # never ran pip install
    assert list_config()["deepseek_api_key"] == "sk-test-123"  # key still saved regardless


def test_setup_never_prompts_for_a_package_when_anthropic_is_already_covered(tmp_path, monkeypatch):
    """anthropic is a core dependency (installed unconditionally by `pip install
    mazu`), so it's deliberately absent from _SETUP_PROVIDER_PACKAGE -- this must
    never trigger an install prompt no matter what's actually importable.
    """
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)

    runner = CliRunner()
    result = runner.invoke(main, ["setup"], input="anthropic\nsk-test-123\nn\nn\nn\n")

    assert result.exit_code == 0, result.output
    assert "extra" not in result.output


def test_setup_help_documents_the_command():
    runner = CliRunner()
    result = runner.invoke(main, ["setup", "--help"])
    assert result.exit_code == 0
    assert "wizard" in result.output.lower()


# ---------------------------------------------------------------------------
# Terminal UI (Phase K): mazu ui
# ---------------------------------------------------------------------------


def test_ui_requires_initialized_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(main, ["ui"])

    assert result.exit_code == 0
    assert "mazu init" in result.output


def test_ui_launches_the_app_when_initialized(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".mazu").mkdir()

    captured = {}

    class _FakeApp:
        def __init__(self, root):
            captured["root"] = root

        def run(self):
            captured["ran"] = True

    monkeypatch.setattr("mazu.ui.app.MazuApp", _FakeApp)

    runner = CliRunner()
    result = runner.invoke(main, ["ui"])

    assert result.exit_code == 0, result.output
    assert captured["ran"] is True
    assert captured["root"] == tmp_path


def test_ui_reports_missing_extra_cleanly(tmp_path, monkeypatch):
    import builtins

    monkeypatch.chdir(tmp_path)
    (tmp_path / ".mazu").mkdir()

    real_import = builtins.__import__

    def _fake_import(name, *args, **kwargs):
        if name == "mazu.ui.app" or name.startswith("mazu.ui.app."):
            raise ImportError("No module named 'textual'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)

    runner = CliRunner()
    result = runner.invoke(main, ["ui"])

    assert result.exit_code == 0, result.output
    assert 'pip install "mazu[ui]"' in result.output


# ---------------------------------------------------------------------------
# Memory import: mazu memory import (#55)
# ---------------------------------------------------------------------------


def test_memory_import_normal_and_preserves_optional_fields(tmp_path, monkeypatch):
    import json

    monkeypatch.chdir(tmp_path)
    src = tmp_path / "memories.json"
    src.write_text(
        json.dumps(
            [
                {
                    "category": "convention",
                    "title": "Use pytest fixtures",
                    "body": "Redirect HOME and USERPROFILE in CLI tests.",
                    "pinned": True,
                    "file_paths": ["tests/test_cli.py", "mazu/cli.py"],
                    "tags": "testing,cli",
                },
                {
                    "category": "decision",
                    "title": "SQLite WAL storage",
                    "body": "Keep local project memory in .mazu/memory.db.",
                    "file_paths": "mazu/memory/store.py",
                },
            ]
        ),
        encoding="utf-8",
    )

    runner = CliRunner()
    result = runner.invoke(main, ["memory", "import", str(src)])
    assert result.exit_code == 0, result.output
    assert "Imported 2 memories, skipped 0 duplicates." in result.output

    store = MemoryStore(_memory_db_path(tmp_path))
    rows = store.all_active()
    store.close()
    by_title = {r["title"]: r for r in rows}
    assert set(by_title) == {"Use pytest fixtures", "SQLite WAL storage"}
    assert bool(by_title["Use pytest fixtures"]["pinned"]) is True
    assert by_title["Use pytest fixtures"]["file_paths"] == "tests/test_cli.py,mazu/cli.py"
    assert by_title["Use pytest fixtures"]["tags"] == "testing,cli"
    assert bool(by_title["SQLite WAL storage"]["pinned"]) is False
    assert by_title["SQLite WAL storage"]["file_paths"] == "mazu/memory/store.py"


def test_memory_import_skips_exact_duplicates_and_round_trips_list_json(tmp_path, monkeypatch):
    import json

    monkeypatch.chdir(tmp_path)
    payload = [
        {
            "category": "fact",
            "title": "Entry point",
            "body": "CLI lives in mazu/cli.py.",
        },
        {
            "category": "fact",
            "title": "Entry point",
            "body": "CLI lives in mazu/cli.py.",
        },
    ]
    src = tmp_path / "dups.json"
    src.write_text(json.dumps(payload), encoding="utf-8")

    runner = CliRunner()
    first = runner.invoke(main, ["memory", "import", str(src)])
    assert first.exit_code == 0, first.output
    assert "Imported 1 memory, skipped 1 duplicate." in first.output

    second = runner.invoke(main, ["memory", "import", str(src)])
    assert second.exit_code == 0, second.output
    assert "Imported 0 memories, skipped 2 duplicates." in second.output

    # Round-trip from `mazu memory list --json` envelope
    listed = runner.invoke(main, ["memory", "list", "--json"])
    assert listed.exit_code == 0, listed.output
    exported = tmp_path / "listed.json"
    exported.write_text(listed.output, encoding="utf-8")

    third = runner.invoke(main, ["memory", "import", str(exported)])
    assert third.exit_code == 0, third.output
    assert "Imported 0 memories, skipped 1 duplicate." in third.output

    store = MemoryStore(_memory_db_path(tmp_path))
    assert len(store.all_active()) == 1
    store.close()


def test_memory_import_dry_run_does_not_write_or_create_db(tmp_path, monkeypatch):
    import json

    monkeypatch.chdir(tmp_path)
    src = tmp_path / "memories.json"
    src.write_text(
        json.dumps(
            [
                {"category": "decision", "title": "A", "body": "Body A"},
                {"category": "decision", "title": "B", "body": "Body B"},
            ]
        ),
        encoding="utf-8",
    )

    runner = CliRunner()
    dry = runner.invoke(main, ["memory", "import", str(src), "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "2 would be added" in dry.output
    assert "0 skipped" in dry.output
    assert not _memory_db_path(tmp_path).exists()

    # Seed one existing row and verify --dry-run counts 1 added / 1 skipped without inserting
    store = MemoryStore(_memory_db_path(tmp_path))
    store.add(category="decision", title="A", body="Body A")
    store.close()

    dry_existing = runner.invoke(main, ["memory", "import", str(src), "--dry-run"])
    assert dry_existing.exit_code == 0, dry_existing.output
    assert "1 would be added" in dry_existing.output
    assert "1 skipped" in dry_existing.output

    store = MemoryStore(_memory_db_path(tmp_path))
    assert len(store.all_active()) == 1
    store.close()


def test_memory_import_global_store(tmp_path, monkeypatch):
    import json

    project_dir = tmp_path / "proj"
    project_dir.mkdir()
    monkeypatch.chdir(project_dir)

    src = project_dir / "prefs.json"
    src.write_text(
        json.dumps(
            [
                {
                    "category": "user_preference",
                    "title": "Concise diffs",
                    "body": "Prefer minimal diffs without unrelated formatting.",
                    "pinned": True,
                }
            ]
        ),
        encoding="utf-8",
    )

    runner = CliRunner()
    result = runner.invoke(main, ["memory", "import", str(src), "--global"])
    assert result.exit_code == 0, result.output
    assert "Imported 1 memory" in result.output
    assert not _memory_db_path(project_dir).exists()

    global_store = MemoryStore(tmp_path / ".mazu" / "global_memory.db")
    rows = global_store.all_active()
    global_store.close()
    assert len(rows) == 1
    assert rows[0]["title"] == "Concise diffs"
    assert bool(rows[0]["pinned"]) is True


@pytest.mark.parametrize(
    ("raw_content", "expected_msg"),
    [
        ("{not valid json", "Invalid JSON"),
        ('{"not": "an array"}', "expected a JSON array"),
        ("[123]", "Entry #1 must be a JSON object"),
        ('[{"category": "fact", "title": "Only title"}]', "missing required non-empty string field 'body'"),
        ('[{"category": "unknown_cat", "title": "T", "body": "B"}]', "invalid category"),
        ('[{"category": "fact", "title": "T", "body": "B", "pinned": "yes"}]', "'pinned' must be a boolean"),
    ],
)
def test_memory_import_rejects_malformed_json_and_invalid_schema(
    tmp_path, monkeypatch, raw_content, expected_msg
):
    monkeypatch.chdir(tmp_path)
    bad = tmp_path / "bad.json"
    bad.write_text(raw_content, encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(main, ["memory", "import", str(bad)])
    assert result.exit_code != 0
    assert expected_msg in result.output
    assert not _memory_db_path(tmp_path).exists()


def test_memory_import_preview_leaves_old_schema_untouched(tmp_path, monkeypatch):
    import sqlite3
    from contextlib import closing

    monkeypatch.chdir(tmp_path)
    db = _memory_db_path(tmp_path)
    db.parent.mkdir()
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE memories (id INTEGER, category TEXT, title TEXT, body TEXT, "
                     "superseded_by INTEGER, pinned INTEGER, created_at TEXT)")
        conn.execute("INSERT INTO memories VALUES (1, 'fact', 'A', 'B', NULL, 0, 'today')")
        conn.commit()
    before = db.read_bytes()
    src = tmp_path / "in.json"
    src.write_text('[{"category":"fact","title":"A","body":"B"}]', encoding="utf-8")
    result = CliRunner().invoke(main, ["memory", "import", str(src), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "0 would be added, 1 skipped" in result.output
    assert db.read_bytes() == before


def test_memory_import_keeps_archived_memories_inactive(tmp_path, monkeypatch):
    from contextlib import closing

    monkeypatch.chdir(tmp_path)
    src = tmp_path / "in.json"
    src.write_text('[{"category":"fact","title":"A","body":"B","archived":true}]', encoding="utf-8")
    result = CliRunner().invoke(main, ["memory", "import", str(src)])
    assert result.exit_code == 0, result.output
    with closing(MemoryStore(_memory_db_path(tmp_path))) as store:
        assert not store.all_active()
        assert [row["title"] for row in store.list_archived()] == ["A"]


def test_memory_import_rejects_unknown_envelope_version(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = tmp_path / "in.json"
    src.write_text('{"schema_version":999,"data":[]}', encoding="utf-8")
    result = CliRunner().invoke(main, ["memory", "import", str(src)])
    assert result.exit_code == 1
    assert "Unsupported" in result.output
    assert not _memory_db_path(tmp_path).exists()
