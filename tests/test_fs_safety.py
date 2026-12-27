import os
from pathlib import Path

import pytest

from mazu.tools.fs import make_fs_tools


@pytest.fixture
def tools(tmp_path: Path) -> dict:
    return {t.name: t for t in make_fs_tools(tmp_path)}


def test_read_write_roundtrip(tools, tmp_path):
    tools["write_file"].handler({"path": "a.py", "content": "print('hi')"})
    result = tools["read_file"].handler({"path": "a.py"})
    assert "print('hi')" in result.content
    assert not result.is_error


def test_write_file_creates_intermediate_dirs(tools, tmp_path):
    result = tools["write_file"].handler({"path": "sub/dir/a.py", "content": "x"})
    assert not result.is_error
    assert (tmp_path / "sub" / "dir" / "a.py").exists()


def test_read_file_path_traversal_blocked(tools):
    result = tools["read_file"].handler({"path": "../../etc/passwd"})
    assert result.is_error


def test_write_file_path_traversal_blocked(tools, tmp_path):
    result = tools["write_file"].handler({"path": "../outside.py", "content": "x"})
    assert result.is_error
    assert not (tmp_path.parent / "outside.py").exists()


def test_write_file_absolute_path_outside_root_blocked(tools, tmp_path):
    # An absolute path elsewhere on disk, not just a relative "../" traversal --
    # exercises the same _safe_path boundary check via a different input shape.
    outside_root = str(tmp_path.parent / "some_other_dir" / "evil.py")
    result = tools["write_file"].handler({"path": outside_root, "content": "x"})
    assert result.is_error


def test_edit_file_requires_unique_match(tools):
    tools["write_file"].handler({"path": "a.py", "content": "x = 1\nx = 1\n"})
    result = tools["edit_file"].handler({"path": "a.py", "old_str": "x = 1", "new_str": "x = 2"})
    assert result.is_error
    assert "matches 2 times" in result.content


def test_edit_file_replaces_unique_match(tools):
    tools["write_file"].handler({"path": "a.py", "content": "x = 1\ny = 2\n"})
    result = tools["edit_file"].handler({"path": "a.py", "old_str": "x = 1", "new_str": "x = 99"})
    assert not result.is_error
    read_back = tools["read_file"].handler({"path": "a.py"})
    assert "x = 99" in read_back.content


def test_glob_files_symlink_escape_blocked(tools, tmp_path):
    outside = tmp_path.parent / "outside_target"
    outside.mkdir(exist_ok=True)
    (outside / "secret.txt").write_text("secret")

    link = tmp_path / "escape_link"
    try:
        os.symlink(outside, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation not permitted in this environment")

    result = tools["glob_files"].handler({"pattern": "escape_link/*"})
    assert "secret.txt" not in result.content


def test_list_dir_defaults_to_root(tools, tmp_path):
    tools["write_file"].handler({"path": "a.py", "content": "x"})
    result = tools["list_dir"].handler({})
    assert "a.py" in result.content


# ---------------------------------------------------------------------------
# dry-run mode (Phase E)
# ---------------------------------------------------------------------------


@pytest.fixture
def dry_run_tools(tmp_path: Path) -> dict:
    return {t.name: t for t in make_fs_tools(tmp_path, dry_run=True)}


def test_dry_run_write_file_does_not_touch_disk(dry_run_tools, tmp_path):
    result = dry_run_tools["write_file"].handler({"path": "a.py", "content": "print('hi')"})
    assert not result.is_error
    assert "[dry-run]" in result.content
    assert "Would write" in result.content
    assert not (tmp_path / "a.py").exists()


def test_dry_run_write_file_reports_correct_byte_count(dry_run_tools):
    result = dry_run_tools["write_file"].handler({"path": "a.py", "content": "hello"})
    assert "5 bytes" in result.content


def test_dry_run_edit_file_does_not_modify_the_real_file(tmp_path):
    # Seed a real file first using the non-dry-run tools, then switch to dry-run
    # tools pointed at the same directory to edit it.
    real_tools = {t.name: t for t in make_fs_tools(tmp_path)}
    real_tools["write_file"].handler({"path": "a.py", "content": "x = 1\n"})

    dry_tools = {t.name: t for t in make_fs_tools(tmp_path, dry_run=True)}
    result = dry_tools["edit_file"].handler({"path": "a.py", "old_str": "x = 1", "new_str": "x = 99"})

    assert not result.is_error
    assert "[dry-run]" in result.content
    assert "Would edit" in result.content
    assert real_tools["read_file"].handler({"path": "a.py"}).content.split("\t", 1)[1] == "x = 1"


def test_dry_run_edit_file_still_validates_old_str_uniqueness(tmp_path):
    real_tools = {t.name: t for t in make_fs_tools(tmp_path)}
    real_tools["write_file"].handler({"path": "a.py", "content": "x = 1\nx = 1\n"})

    dry_tools = {t.name: t for t in make_fs_tools(tmp_path, dry_run=True)}
    result = dry_tools["edit_file"].handler({"path": "a.py", "old_str": "x = 1", "new_str": "x = 2"})

    # A dry-run report must be trustworthy: a plan that would fail for real (an
    # ambiguous old_str match) must fail in the dry-run preview too, not silently
    # claim success.
    assert result.is_error
    assert "matches 2 times" in result.content


def test_dry_run_edit_file_reports_error_when_old_str_missing(tmp_path):
    real_tools = {t.name: t for t in make_fs_tools(tmp_path)}
    real_tools["write_file"].handler({"path": "a.py", "content": "x = 1\n"})

    dry_tools = {t.name: t for t in make_fs_tools(tmp_path, dry_run=True)}
    result = dry_tools["edit_file"].handler({"path": "a.py", "old_str": "not there", "new_str": "x"})
    assert result.is_error


def test_dry_run_read_file_still_reads_for_real(tmp_path):
    real_tools = {t.name: t for t in make_fs_tools(tmp_path)}
    real_tools["write_file"].handler({"path": "a.py", "content": "real content"})

    dry_tools = {t.name: t for t in make_fs_tools(tmp_path, dry_run=True)}
    result = dry_tools["read_file"].handler({"path": "a.py"})
    assert "real content" in result.content


def test_dry_run_list_dir_and_glob_still_work_for_real(tmp_path):
    real_tools = {t.name: t for t in make_fs_tools(tmp_path)}
    real_tools["write_file"].handler({"path": "a.py", "content": "x"})

    dry_tools = {t.name: t for t in make_fs_tools(tmp_path, dry_run=True)}
    assert "a.py" in dry_tools["list_dir"].handler({}).content
    assert "a.py" in dry_tools["glob_files"].handler({"pattern": "*.py"}).content


# ---------------------------------------------------------------------------
# read_file ranges/truncation, glob_files filtering, and search_files
# ---------------------------------------------------------------------------


def test_read_file_supports_line_range_and_truncates_large_files(tools, tmp_path):
    big = "\n".join(f"line_{i}" for i in range(1, 501))
    (tmp_path / "big.txt").write_text(big, encoding="utf-8")

    # Default read caps at 250 lines with clear continuation hint
    res_default = tools["read_file"].handler({"path": "big.txt"})
    assert not res_default.is_error
    assert "1\tline_1" in res_default.content
    assert "250\tline_250" in res_default.content
    assert "251\tline_251" not in res_default.content
    assert "showing lines 1-250 of 500" in res_default.content

    # Explicit range reads exact slice
    res_slice = tools["read_file"].handler({"path": "big.txt", "start_line": 401, "end_line": 405})
    assert not res_slice.is_error
    assert "401\tline_401" in res_slice.content
    assert "405\tline_405" in res_slice.content
    assert "406\tline_406" not in res_slice.content

    # Invalid range rejected cleanly
    assert tools["read_file"].handler({"path": "big.txt", "start_line": 0}).is_error
    assert tools["read_file"].handler({"path": "big.txt", "start_line": 10, "end_line": 5}).is_error
    assert tools["read_file"].handler({"path": "big.txt", "start_line": 999}).is_error


def test_glob_files_skips_ignored_dirs_and_truncates(tools, tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / ".venv" / "lib").mkdir(parents=True)
    (tmp_path / ".venv" / "lib" / "pkg.py").write_text("y = 2\n", encoding="utf-8")
    (tmp_path / "node_modules" / "dep").mkdir(parents=True)
    (tmp_path / "node_modules" / "dep" / "index.py").write_text("z = 3\n", encoding="utf-8")

    res = tools["glob_files"].handler({"pattern": "**/*.py"})
    assert not res.is_error
    assert "app.py" in res.content
    assert "pkg.py" not in res.content
    assert "node_modules" not in res.content

    # Truncation with max_results
    for i in range(5):
        (tmp_path / "src" / f"extra_{i}.py").write_text("pass\n", encoding="utf-8")
    res_cap = tools["glob_files"].handler({"pattern": "src/*.py", "max_results": 2})
    assert not res_cap.is_error
    assert "truncated: showing first 2 of 6 matches" in res_cap.content


def test_search_files_literal_regex_filters_and_safety(tools, tmp_path):
    assert tools["search_files"].destructive is False
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "alpha.py").write_text("def ComputeTotal(x):\n    return x * 2\n", encoding="utf-8")
    (tmp_path / "src" / "notes.md").write_text("computetotal is documented here\n", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "hidden.py").write_text("def ComputeTotal(): pass\n", encoding="utf-8")
    (tmp_path / "src" / "blob.bin").write_bytes(b"\x00\x01ComputeTotal\x00")

    # Case-insensitive literal search skips .venv and binary files
    res = tools["search_files"].handler({"query": "computetotal"})
    assert not res.is_error
    assert "alpha.py:1:" in res.content
    assert "notes.md:1:" in res.content
    assert "hidden.py" not in res.content
    assert "blob.bin" not in res.content

    # file_pattern + case_sensitive
    res_py = tools["search_files"].handler(
        {"query": "ComputeTotal", "file_pattern": "*.py", "case_sensitive": True}
    )
    assert "alpha.py:1:" in res_py.content
    assert "notes.md" not in res_py.content

    # Regex search & invalid regex error
    res_rx = tools["search_files"].handler({"query": r"return\s+x\s*\*\s*\d+", "is_regex": True})
    assert not res_rx.is_error
    assert "alpha.py:2:" in res_rx.content
    assert tools["search_files"].handler({"query": "[unclosed", "is_regex": True}).is_error

    # Path traversal blocked
    assert tools["search_files"].handler({"query": "root", "path": "../../etc"}).is_error


def test_edit_file_reports_line_range_and_whitespace_mismatch_hint(tools, tmp_path):
    (tmp_path / "demo.py").write_text("line1\n    def foo():\n        return 1\n", encoding="utf-8")

    # Indentation mismatch gives nearest-line hint
    miss = tools["edit_file"].handler({
        "path": "demo.py",
        "old_str": "def foo():\n    return 1",
        "new_str": "def foo():\n    return 2",
    })
    assert miss.is_error
    assert "old_str not found in file" in miss.content
    assert "near line 2" in miss.content

    # Exact match reports edited line range
    hit = tools["edit_file"].handler({
        "path": "demo.py",
        "old_str": "    def foo():\n        return 1",
        "new_str": "    def foo():\n        return 42",
    })
    assert not hit.is_error
    assert "Edited demo.py (lines 2-3)" in hit.content
