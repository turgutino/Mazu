"""Unit tests for Mazu Mission / Goal Engine tools:
- update_mission_plan (live Task Tree persistence & validation)
- review_changes (independent Critic diff audit + usage logging)
- collect_delivery_summary (zero-API git diff stats)
- browser_inspect (URL validation, dry-run, graceful missing-Playwright handling)
"""

from pathlib import Path
import subprocess

from mazu.llm.types import AgentResponse
from mazu.tools import mission_tools
from mazu.tools.browser_tools import make_browser_tool
from mazu.usage.store import UsageStore


def _init_git(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=tmp_path, check=True)
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)


def test_update_mission_plan_persists_task_tree(tmp_path: Path):
    tools = {t.name: t for t in mission_tools.make_mission_tools(tmp_path)}
    res = tools["update_mission_plan"].handler({
        "goal": "Build login flow",
        "steps": [
            {"id": "1", "title": "Add auth route", "status": "done"},
            {"id": "2", "title": "Write tests", "status": "in_progress"},
            {"id": "3", "title": "Visual check", "status": "pending"},
        ],
    })
    assert not res.is_error
    assert "1/3 done" in res.content
    state = mission_tools.load_mission_state(tmp_path)
    assert state is not None
    assert state["goal"] == "Build login flow"
    assert len(state["steps"]) == 3
    assert state["steps"][0]["status"] == "done"


def test_review_changes_audits_git_diff_and_logs_usage(tmp_path: Path, monkeypatch):
    _init_git(tmp_path)
    (tmp_path / "app.py").write_text("x = 2\ny = 3\n", encoding="utf-8")
    usage = UsageStore(tmp_path / ".mazu" / "usage.db")

    monkeypatch.setattr(
        mission_tools,
        "run_turn",
        lambda messages, system, tools, model=None: AgentResponse(
            stop_reason="end_turn",
            content=[{"type": "text", "text": "VERDICT: PASS\n- app.py looks clean."}],
            usage={"input_tokens": 110, "output_tokens": 25},
        ),
    )

    tools = {
        t.name: t
        for t in mission_tools.make_mission_tools(
            tmp_path, model="deepseek:deepseek-flash", usage_store=usage, session_id="s-crit"
        )
    }
    res = tools["review_changes"].handler({"goal": "Update x and y"})
    assert not res.is_error
    assert "VERDICT: PASS" in res.content

    summary = usage.summary(session_id="s-crit")
    usage.close()
    assert summary["total_calls"] == 1
    assert summary["by_model"][0]["input_tokens"] == 110

    deliv = mission_tools.collect_delivery_summary(tmp_path)
    assert deliv is not None
    assert deliv["file_count"] == 1
    assert deliv["added"] == 2
    assert deliv["removed"] == 1


def test_browser_inspect_validates_url_and_dry_run(tmp_path: Path):
    tool = make_browser_tool(tmp_path, dry_run=True)
    assert tool.destructive is False
    bad = tool.handler({"url": "file:///etc/passwd"})
    assert bad.is_error

    ok = tool.handler({"url": "http://127.0.0.1:8765/", "viewport": "mobile"})
    assert not ok.is_error
    assert "[dry-run]" in ok.content
