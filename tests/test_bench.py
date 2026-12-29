"""mazu bench: spec loading, statistics and the trial runner, using a fake agent that
writes the same bookkeeping (runs.db row, usage.db rows) a real `mazu run` would."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from mazu.bench.runner import load_results, run_suite, run_trial
from mazu.bench.spec import Config, Task, load_configs, load_suite
from mazu.bench.stats import format_report, summarize, wilson_interval
from mazu.runs.store import RunStore
from mazu.usage.store import UsageStore


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "src_repo"
    r.mkdir()
    for args in (["init", "-q"], ["config", "user.email", "t@t.com"], ["config", "user.name", "T"]):
        subprocess.run(["git", *args], cwd=r, check=True)
    (r / "value.txt").write_text("broken\n")
    subprocess.run(["git", "add", "-A"], cwd=r, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=r, check=True)
    return r


def _verify_cmd() -> str:
    return f'"{sys.executable}" -c "import sys; sys.exit(0 if open(\'value.txt\').read().strip()==\'fixed\' else 1)"'


def make_fake_agent(fix: bool, cost: float = 0.05, priced: bool = True):
    def fake(clone: Path, task: Task, config: Config, env: dict, timeout: int):

        home = Path(env["USERPROFILE"])
        assert home != Path.home(), "trial must not use the real home directory"
        if fix:
            (clone / "value.txt").write_text("fixed\n")
        (clone / ".mazu").mkdir(exist_ok=True)
        runs = RunStore(clone / ".mazu" / "runs.db")
        runs.start("run-1", task.prompt, config.model, 5, 1, True, None, None, False)
        runs.update_progress("run-1", 3)
        runs.finish("run-1", "completed", "done")
        runs.close()
        usage = UsageStore(home / ".mazu" / "usage.db")
        usage.log("run", "run-1", "anthropic", "m", 1000, 100, cost if priced else None, 400, 0)
        usage.close()
        return (0, "ok")
    return fake


def test_wilson_interval_bounds():
    assert wilson_interval(0, 0) == (0.0, 0.0)
    low, high = wilson_interval(5, 5)
    assert high == 1.0 and 0.5 < low < 1.0
    low, high = wilson_interval(3, 10)
    assert low < 0.3 < high


def test_load_suite_validates(tmp_path):
    good = tmp_path / "s.json"
    good.write_text(json.dumps([{"id": "a", "repo": "r", "prompt": "p", "verify_command": "v"}]))
    assert load_suite(good)[0].max_steps == 15
    dup = tmp_path / "d.json"
    dup.write_text(json.dumps([{"id": "a", "repo": "r", "prompt": "p", "verify_command": "v"}] * 2))
    with pytest.raises(ValueError, match="Duplicate"):
        load_suite(dup)
    missing = tmp_path / "m.json"
    missing.write_text(json.dumps([{"id": "a", "repo": "r", "prompt": "p"}]))
    with pytest.raises(ValueError, match="verify_command"):
        load_suite(missing)


def test_load_configs(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps([{"name": "base"}, {"name": "x", "model": "m", "extra_args": ["--a"], "env": {"K": 1}}]))
    configs = load_configs(p)
    assert configs[0].extra_args == () and configs[0].env == {}
    assert configs[1].extra_args == ("--a",) and configs[1].env == {"K": "1"}


@pytest.mark.parametrize("bad", [None, [], {}, {"name": " "}, {"name": ["invalid"]}])
def test_load_configs_requires_named_objects(tmp_path, bad):
    path = tmp_path / "configs.json"
    path.write_text(json.dumps([bad]))
    with pytest.raises(ValueError, match="Config entry 1"):
        load_configs(path)


@pytest.mark.parametrize(("field", "value"), [
    ("extra_args", "--verify"), ("extra_args", None), ("extra_args", ["--verify", 5]),
    ("env", []), ("env", None), ("env", "KEY=val"),
])
def test_load_configs_rejects_bad_optional_fields(tmp_path, field, value):
    path = tmp_path / "configs.json"
    path.write_text(json.dumps([{"name": "good"}, {"name": "bad", field: value}]))
    with pytest.raises(ValueError, match=f"bad.*{field}"):
        load_configs(path)


def test_trial_labels_do_not_become_paths(repo, tmp_path):
    task = Task("suite/task", str(repo), "fix it", _verify_cmd())
    result = run_trial(task, Config("team/model"), 0, tmp_path, run_agent=make_fake_agent(True))
    assert result["passed"], result
    assert result["task"] == "suite/task"
    assert result["config"] == "team/model"


def test_trial_passes_when_verify_passes_and_reads_cost(repo, tmp_path):
    task = Task("t", str(repo), "fix it", _verify_cmd())
    result = run_trial(task, Config("base"), 0, tmp_path, run_agent=make_fake_agent(True, 0.05))
    assert result["passed"] is True and result["error"] is None
    assert result["cost_usd"] == pytest.approx(0.05)
    assert result["steps"] == 3 and result["run_status"] == "completed"
    assert result["cache_read_tokens"] == 400 and result["has_unpriced_calls"] is False


def test_agent_claiming_success_does_not_count_if_verify_fails(repo, tmp_path):
    task = Task("t", str(repo), "fix it", _verify_cmd())
    result = run_trial(task, Config("base"), 0, tmp_path, run_agent=make_fake_agent(False))
    assert result["passed"] is False and result["run_status"] == "completed"


def test_source_repo_is_never_modified(repo, tmp_path):
    task = Task("t", str(repo), "fix it", _verify_cmd())
    run_trial(task, Config("base"), 0, tmp_path, run_agent=make_fake_agent(True))
    assert (repo / "value.txt").read_text() == "broken\n"


def test_unpriced_cost_is_flagged(repo, tmp_path):
    task = Task("t", str(repo), "fix it", _verify_cmd())
    result = run_trial(task, Config("base"), 0, tmp_path, run_agent=make_fake_agent(True, priced=False))
    assert result["has_unpriced_calls"] is True


def test_agent_crash_is_recorded_not_raised(repo, tmp_path):
    def boom(*a, **k):
        raise RuntimeError("provider exploded")
    task = Task("t", str(repo), "fix it", _verify_cmd())
    result = run_trial(task, Config("base"), 0, tmp_path, run_agent=boom)
    assert result["passed"] is False and "provider exploded" in result["error"]


def test_suite_interleaves_appends_and_resumes(repo, tmp_path):
    tasks = [Task("t1", str(repo), "p", _verify_cmd()), Task("t2", str(repo), "p", _verify_cmd())]
    configs = [Config("a"), Config("b")]
    out = tmp_path / "res" / "r.jsonl"
    seen = []
    run_suite(tasks, configs, 2, out, run_agent=make_fake_agent(True), on_result=lambda r: seen.append(r))
    assert len(seen) == 8
    assert [(r["repeat"], r["task"], r["config"]) for r in seen[:4]] == [
        (0, "t1", "a"), (0, "t1", "b"), (0, "t2", "a"), (0, "t2", "b")]
    again = run_suite(tasks, configs, 2, out, run_agent=make_fake_agent(True))
    assert again == [] and len(load_results(out)) == 8
    more = run_suite(tasks, configs, 3, out, run_agent=make_fake_agent(True))
    assert len(more) == 4


@pytest.mark.parametrize("ending", [b"", b"\n", b"\r\n"])
def test_resume_preserves_record_boundaries(repo, tmp_path, ending):
    out = tmp_path / "results.jsonl"
    task = Task("t1", str(repo), "p", _verify_cmd())
    first = {"task": "t1", "config": "a", "repeat": 0}
    original = json.dumps(first).encode() + ending
    out.write_bytes(original)

    assert run_suite([task], [Config("a")], 1, out, run_agent=make_fake_agent(True)) == []
    assert out.read_bytes() == original
    added = run_suite([task], [Config("a")], 3, out, run_agent=make_fake_agent(True), workers=2)
    assert len(added) == 2
    assert load_results(out) == [first, *added]
    assert len(out.read_bytes().splitlines()) == 3


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize(("old", "new"), [
    ("local:a", "local:b"), (None, "local:b"), ("local:a", None),
])
def test_resume_checks_model_before_scheduling_any_trials(tmp_path, monkeypatch, workers, old, new):
    calls = []

    def trial(task, config, repeat, *args):
        calls.append(config.model)
        return {"task": task.id, "config": config.name, "repeat": repeat, "passed": True}

    monkeypatch.setattr("mazu.bench.runner.run_trial", trial)
    path = tmp_path / "results.jsonl"
    tasks = [Task("t", ".", "p", "verify")]
    initial = [Config("baseline", old)]
    run_suite(tasks, initial, 1, path, workers=workers)
    assert load_results(path)[0]["model"] == old
    assert not run_suite(tasks, initial, 1, path, workers=workers)
    before = path.read_bytes()
    changed = [Config("other"), Config("baseline", new)]
    with pytest.raises(ValueError, match="baseline.*model.*different config name"):
        run_suite(tasks, changed, 2, path, workers=workers)
    assert calls == [old]
    assert path.read_bytes() == before
    assert len(run_suite(tasks, initial, 2, path, workers=workers)) == 1


def test_cli_refuses_unverifiable_legacy_model_without_running(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from mazu.cli import main

    suite = tmp_path / "suite.json"
    suite.write_text(json.dumps([{"id": "t", "repo": ".", "prompt": "p", "verify_command": "v"}]))
    configs = tmp_path / "configs.json"
    configs.write_text(json.dumps([{"name": "base", "model": "local:b"}]))
    out = tmp_path / "legacy.jsonl"
    out.write_text(json.dumps({"task": "t", "config": "base", "repeat": 0, "passed": True}))
    monkeypatch.setattr("mazu.bench.runner.run_trial", lambda *args: pytest.fail("scheduled trial"))
    result = CliRunner().invoke(main, [
        "bench", "run", "--suite", str(suite), "--configs", str(configs), "--out", str(out),
    ])
    assert result.exit_code == 1
    assert "Error:" in result.output and "fresh results file" in result.output


def test_suite_rejects_duplicate_config_names_before_starting(tmp_path):
    with pytest.raises(ValueError, match="unique name"):
        run_suite([], [Config("same", "a"), Config("same", "b")], 1, tmp_path / "out.jsonl")


def test_summary_and_report():
    rows = (
        [{"config": "a", "passed": True, "cost_usd": 0.1, "steps": 4}] * 3
        + [{"config": "a", "passed": False, "cost_usd": 0.3, "steps": 9, "has_unpriced_calls": True}]
        + [{"config": "b", "passed": False, "cost_usd": 0.2, "steps": 5, "error": "x"}]
    )
    by = {s.config: s for s in summarize(rows)}
    assert by["a"].passed == 3 and by["a"].pass_rate == 0.75
    assert by["a"].cost_per_solved == pytest.approx(0.6 / 3)
    assert by["b"].cost_per_solved is None and by["b"].errored == 1
    text = format_report(list(by.values()))
    assert "lower bound" in text and "n/a" in text and "Wilson" in text


def test_cli_report_and_validation(tmp_path):
    from click.testing import CliRunner

    from mazu.cli import main

    res = tmp_path / "r.jsonl"
    res.write_text(json.dumps({"task": "t", "config": "a", "repeat": 0, "passed": True, "cost_usd": 0.1, "steps": 3}) + "\n")
    out = CliRunner().invoke(main, ["bench", "report", str(res)])
    assert out.exit_code == 0 and "$/solved" in out.output and "a" in out.output

    bad = tmp_path / "bad.json"
    bad.write_text("[]")
    out = CliRunner().invoke(main, ["bench", "run", "--suite", str(bad), "--configs", str(bad)])
    assert out.exit_code != 0 and "non-empty" in out.output


def test_parallel_workers_record_every_trial_once_and_actually_overlap(repo, tmp_path):
    import threading
    import time

    lock = threading.Lock()
    state = {"now": 0, "peak": 0}
    inner = make_fake_agent(True)

    def slow_agent(clone, task, config, env, timeout):
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.4)
        try:
            return inner(clone, task, config, env, timeout)
        finally:
            with lock:
                state["now"] -= 1

    tasks = [Task(f"t{i}", str(repo), "p", _verify_cmd()) for i in range(4)]
    out = tmp_path / "par.jsonl"
    results = run_suite(tasks, [Config("a")], 2, out, run_agent=slow_agent, workers=4)

    keys = sorted((r["task"], r["repeat"]) for r in load_results(out))
    assert keys == sorted((f"t{i}", rep) for i in range(4) for rep in range(2))  # 8 distinct, none lost or doubled
    assert len(results) == 8 and all(r["passed"] for r in results)
    assert 2 <= state["peak"] <= 4  # really parallel, never more than the limit
    assert run_suite(tasks, [Config("a")], 2, out, run_agent=slow_agent, workers=4) == []  # still resumable


def test_a_trial_cannot_overwrite_the_real_global_git_identity(repo, tmp_path, monkeypatch):
    """Regression: the runner once pointed GIT_CONFIG_GLOBAL at the real ~/.gitconfig, so the project's
    own tests (which run `git config --global user.name Test`) rewrote the developer's real identity."""
    fake_home = tmp_path / "realhome"
    fake_home.mkdir()
    real_gitconfig = fake_home / ".gitconfig"
    real_gitconfig.write_text("[user]\n\tname = Real Person\n\temail = real@example.com\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.delenv("GIT_CONFIG_GLOBAL", raising=False)
    seen = {}

    def agent(clone, task, config, env, timeout):
        seen["identity_visible"] = subprocess.run(
            ["git", "config", "--global", "user.name"], cwd=clone, env=env, capture_output=True, text=True
        ).stdout.strip()
        subprocess.run(["git", "config", "--global", "user.name", "Polluted"], cwd=clone, env=env, check=True)
        return make_fake_agent(True)(clone, task, config, env, timeout)

    result = run_trial(Task("t", str(repo), "p", _verify_cmd()), Config("a"), 0, tmp_path, run_agent=agent)

    assert result["passed"]
    assert seen["identity_visible"] == "Real Person"  # the trial still gets the identity it needs for commits
    assert "Real Person" in real_gitconfig.read_text(encoding="utf-8")
    assert "Polluted" not in real_gitconfig.read_text(encoding="utf-8")
