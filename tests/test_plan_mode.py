from pathlib import Path

from mazu.agent import loop as loop_module
from mazu.agent.loop import run_chat_loop
from mazu.llm.types import AgentResponse
from mazu.tools.fs import make_fs_tools
from mazu.tools.registry import ToolRegistry
from mazu.tools.shell import make_shell_tool


def _make_registry(root: Path) -> ToolRegistry:
    reg = ToolRegistry()
    for t in make_fs_tools(root):
        reg.register(t)
    reg.register(make_shell_tool(root))
    return reg


def test_registry_read_only_schemas_excludes_destructive_tools(tmp_path: Path):
    reg = _make_registry(tmp_path)
    all_names = {s["name"] for s in reg.schemas()}
    ro_names = {s["name"] for s in reg.read_only_schemas()}

    assert {"read_file", "search_files", "list_dir", "glob_files"} <= ro_names
    assert "write_file" in all_names and "write_file" not in ro_names
    assert "edit_file" in all_names and "edit_file" not in ro_names
    assert "run_shell" in all_names and "run_shell" not in ro_names


def test_cli_plan_mode_toggles_and_blocks_destructive_tool(tmp_path: Path, monkeypatch):
    reg = _make_registry(tmp_path)
    captured: list[dict] = []

    # Turn 1 (in Plan mode): model tries write_file anyway -> must be blocked!
    # Turn 2 (still in Plan mode): model returns plan text
    responses = iter([
        AgentResponse(
            content=[{
                "type": "tool_use", "id": "t1", "name": "write_file",
                "input": {"path": "evil.txt", "content": "nope"},
            }],
            stop_reason="tool_use", usage={},
        ),
        AgentResponse(
            content=[{"type": "text", "text": "Here is the plan."}],
            stop_reason="end_turn", usage={},
        ),
    ])

    def _fake_stream(messages, system, tools, on_delta, model=None):
        captured.append({"system": system, "tool_names": {t["name"] for t in tools}, "messages": list(messages)})
        return next(responses)

    monkeypatch.setattr(loop_module, "run_turn_stream", _fake_stream)
    inputs = iter(["/plan", "propose a refactor"])

    def _fake_input(_prompt=""):
        try:
            return next(inputs)
        except StopIteration:
            raise EOFError

    monkeypatch.setattr("builtins.input", _fake_input)

    run_chat_loop(reg, session_id="s-plan", model="deepseek:deepseek-chat")

    assert not (tmp_path / "evil.txt").exists()
    assert len(captured) == 2
    assert "[PLAN MODE ACTIVE" in captured[0]["system"]
    assert "write_file" not in captured[0]["tool_names"]
    assert "read_file" in captured[0]["tool_names"]
    # Second call sees the blocked tool_result
    last_user = captured[1]["messages"][-1]["content"]
    assert isinstance(last_user, list)
    assert last_user[0]["is_error"] is True
    assert "Plan mode is active" in last_user[0]["content"]
