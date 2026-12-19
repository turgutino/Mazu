from mazu.tools.base import ToolLoopGuard, truncate_tool_output


def test_truncate_tool_output_leaves_short_text_unchanged():
    text = "hello world\nline 2"
    assert truncate_tool_output(text, max_chars=100) == text


def test_truncate_tool_output_preserves_head_and_tail():
    head = "HEADER_START " + ("A" * 800)
    middle = "M" * 2000
    tail = ("Z" * 500) + " FINAL_TRACEBACK_ERROR"
    combined = head + middle + tail

    out = truncate_tool_output(combined, max_chars=1000)
    assert len(out) <= 1020
    assert out.startswith("HEADER_START")
    assert out.endswith("FINAL_TRACEBACK_ERROR")
    assert "truncated" in out


def test_loop_guard_enforces_max_rounds():
    guard = ToolLoopGuard(max_rounds=3)
    assert guard.next_round_allowed() is True
    assert guard.next_round_allowed() is True
    assert guard.next_round_allowed() is True
    assert guard.next_round_allowed() is False


def test_loop_guard_detects_repeated_identical_errors_and_resets_on_success():
    guard = ToolLoopGuard(repeated_error_threshold=3)
    inp = {"path": "a.py", "old_str": "missing", "new_str": "x"}

    out1 = guard.process_result("edit_file", inp, "old_str not found", True)
    out2 = guard.process_result("edit_file", inp, "old_str not found", True)
    out3 = guard.process_result("edit_file", inp, "old_str not found", True)

    assert "[loop guard:" not in out1
    assert "[loop guard:" not in out2
    assert "[loop guard: this exact tool call has failed 3 times in a row" in out3

    # A successful call resets the streak
    ok = guard.process_result("read_file", {"path": "a.py"}, "1\tx = 1", False)
    assert "[loop guard:" not in ok
    out4 = guard.process_result("edit_file", inp, "old_str not found", True)
    assert "[loop guard:" not in out4
