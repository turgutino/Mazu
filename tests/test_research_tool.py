from pathlib import Path

from mazu.llm.types import AgentResponse
from mazu.tools import research_tool as research_module
from mazu.tools.research_tool import make_parallel_research_tool, make_research_tool
from mazu.usage.store import UsageStore


def test_research_codebase_runs_isolated_read_only_loop_and_logs_usage(tmp_path: Path, monkeypatch):
    (tmp_path / "app.py").write_text("def handle_login():\n    return 'ok'\n", encoding="utf-8")
    usage_store = UsageStore(tmp_path / "usage.db")
    captured_tools: list[set[str]] = []

    responses = iter([
        AgentResponse(
            content=[{
                "type": "tool_use", "id": "r1", "name": "search_files",
                "input": {"query": "handle_login"},
            }],
            stop_reason="tool_use",
            usage={"input_tokens": 100, "output_tokens": 20},
        ),
        AgentResponse(
            content=[{"type": "text", "text": "Found `handle_login` in `app.py:1`."}],
            stop_reason="end_turn",
            usage={"input_tokens": 150, "output_tokens": 30},
        ),
    ])

    def _fake_run_turn(messages, system, tools, model=None):
        captured_tools.append({t["name"] for t in tools})
        return next(responses)

    monkeypatch.setattr(research_module, "run_turn", _fake_run_turn)

    tool = make_research_tool(
        tmp_path, model="deepseek:deepseek-flash", usage_store=usage_store, session_id="s-res"
    )
    assert tool.destructive is False
    result = tool.handler({"question": "Where is login handled?"})

    assert not result.is_error
    assert "[research (deepseek:deepseek-chat)]" in result.content
    assert "app.py:1" in result.content
    # Strictly read-only, no recursive research_codebase, no destructive tools
    assert captured_tools[0] == {"read_file", "search_files", "list_dir", "glob_files", "code_outline"}

    summary = usage_store.summary(session_id="s-res")
    usage_store.close()
    assert summary["total_calls"] == 2
    assert summary["by_model"][0]["input_tokens"] == 250


def test_research_codebase_blocks_path_traversal_and_respects_dry_run(tmp_path: Path):
    tool = make_research_tool(tmp_path, dry_run=False)
    err = tool.handler({"question": "find secrets", "path": "../../etc"})
    assert err.is_error

    dry_tool = make_research_tool(tmp_path, dry_run=True)
    dry_res = dry_tool.handler({"question": "map routes"})
    assert not dry_res.is_error
    assert "[dry-run]" in dry_res.content


def test_parallel_research_runs_concurrently_and_logs_usage_safely(tmp_path: Path, monkeypatch):
    (tmp_path / "backend").mkdir()
    (tmp_path / "frontend").mkdir()
    (tmp_path / "backend" / "api.py").write_text("def get_user():\n    return 1\n", encoding="utf-8")
    (tmp_path / "frontend" / "ui.js").write_text("function render() {}\n", encoding="utf-8")

    usage_store = UsageStore(tmp_path / "usage.db")

    def _fake_run_turn(messages, system, tools, model=None):
        prompt = messages[0]["content"]
        if "backend" in prompt:
            return AgentResponse(
                content=[{"type": "text", "text": "Backend uses `backend/api.py:1`."}],
                stop_reason="end_turn",
                usage={"input_tokens": 80, "output_tokens": 15},
            )
        return AgentResponse(
            content=[{"type": "text", "text": "Frontend uses `frontend/ui.js:1`."}],
            stop_reason="end_turn",
            usage={"input_tokens": 90, "output_tokens": 20},
        )

    monkeypatch.setattr(research_module, "run_turn", _fake_run_turn)

    tool = make_parallel_research_tool(
        tmp_path, model="deepseek:deepseek-flash", usage_store=usage_store, session_id="s-par"
    )
    assert tool.destructive is False
    res = tool.handler({
        "tasks": [
            {"question": "Inspect backend API", "path": "backend"},
            {"question": "Inspect frontend UI", "path": "frontend"},
        ]
    })
    assert not res.is_error
    assert "[parallel_research (2 sub-agents" in res.content
    assert "### Task 1 [backend]" in res.content
    assert "backend/api.py:1" in res.content
    assert "### Task 2 [frontend]" in res.content
    assert "frontend/ui.js:1" in res.content

    # Usage from both worker threads was flushed safely on the caller thread.
    summary = usage_store.summary(session_id="s-par")
    usage_store.close()
    assert summary["total_calls"] == 2
    assert summary["by_model"][0]["input_tokens"] == 170


def test_parallel_research_enforces_max_tasks_and_dry_run(tmp_path: Path):
    tool = make_parallel_research_tool(tmp_path, dry_run=False)
    too_many = tool.handler({"tasks": [{"question": f"q{i}"} for i in range(5)]})
    assert too_many.is_error
    assert "At most 4" in too_many.content

    dry_tool = make_parallel_research_tool(tmp_path, dry_run=True)
    dry_res = dry_tool.handler({"tasks": [{"question": "a"}, {"question": "b"}]})
    assert not dry_res.is_error
    assert "[dry-run] Would run 2 parallel" in dry_res.content
