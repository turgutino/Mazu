from pathlib import Path

import pytest

from mazu.skills.manager import SkillManager


def test_run_handles_non_ascii_output_without_crashing(tmp_path: Path):
    """Regression test for a real bug found via live testing: a skill script that
    prints non-ASCII text (observed with a Turkish/Azerbaijani letter) used to crash
    the skill's own subprocess on Windows with UnicodeEncodeError, since its stdout
    defaulted to the console's legacy codepage rather than UTF-8. PYTHONIOENCODING is
    now set for every skill subprocess to prevent this at the source.
    """
    manager = SkillManager(tmp_path)
    code = (
        "def run(args):\n"
        f"    print(chr({0x1F600}))\n"
        f"    print(chr({305}))\n"
        "    return 'ok'\n"
    )
    manager.save("non_ascii_skill", "prints non-ASCII text", code)

    output, is_error = manager.run("non_ascii_skill", {})

    assert not is_error
    assert chr(0x1F600) in output
    assert chr(305) in output


def test_skill_name_path_traversal_blocked(tmp_path: Path):
    victim = tmp_path / ".mazu" / "victim"
    victim.mkdir(parents=True)
    (victim / "important.txt").write_text("keep", encoding="utf-8")

    manager = SkillManager(tmp_path)
    assert manager.delete("../victim") is False
    assert (victim / "important.txt").exists()
    assert manager.get_meta("../victim") is None
    assert manager.exists("../victim") is False
    out, is_err = manager.run("../victim", {})
    assert is_err is True
    assert "Invalid skill name" in out


def test_save_rejects_syntax_error_before_writing(tmp_path: Path):
    manager = SkillManager(tmp_path)
    bad_code = "def run(args):\n    return (\n"
    with pytest.raises(ValueError, match="Syntax error"):
        manager.save("broken_skill", "syntax error", bad_code)
    assert not manager.exists("broken_skill")


def test_run_tracks_success_failure_and_timeout_counts(tmp_path: Path):
    manager = SkillManager(tmp_path)
    manager.save("ok_skill", "succeeds", "def run(args):\n    return 'done'\n")
    manager.save("fail_skill", "fails", "def run(args):\n    raise RuntimeError('boom')\n")
    manager.save("slow_skill", "sleeps", "import time\ndef run(args):\n    time.sleep(5)\n    return 'x'\n")

    _, err_ok = manager.run("ok_skill", {})
    assert not err_ok
    meta_ok = manager.get_meta("ok_skill")
    assert meta_ok["usage_count"] == 1
    assert meta_ok["success_count"] == 1
    assert meta_ok["failure_count"] == 0
    assert meta_ok["last_outcome"] == "ok"

    _, err_fail = manager.run("fail_skill", {})
    assert err_fail
    meta_fail = manager.get_meta("fail_skill")
    assert meta_fail["usage_count"] == 1
    assert meta_fail["success_count"] == 0
    assert meta_fail["failure_count"] == 1
    assert meta_fail["last_outcome"] == "error"

    out_slow, err_slow = manager.run("slow_skill", {}, timeout=1)
    assert err_slow
    assert "timed out" in out_slow
    meta_slow = manager.get_meta("slow_skill")
    assert meta_slow["usage_count"] == 1
    assert meta_slow["failure_count"] == 1
    assert meta_slow["last_outcome"] == "error"
