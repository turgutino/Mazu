"""Unit tests for code_outline (AST + JS/TS parser) and upgraded edit_file
(atomic multi-edit + pre-write Python SyntaxError guard).
"""

from mazu.tools.fs import make_fs_tools


def _tools(tmp_path, dry_run=False):
    return {t.name: t for t in make_fs_tools(tmp_path, dry_run=dry_run)}


def test_code_outline_python_ast_classes_methods_and_functions(tmp_path):
    (tmp_path / "sample.py").write_text(
        "class Engine:\n"
        "    def start(self, host, port=8080):\n"
        "        return host, port\n"
        "\n"
        "    async def stop(self):\n"
        "        pass\n"
        "\n"
        "def helper(x, *args, **kwargs):\n"
        "    return x\n",
        encoding="utf-8",
    )
    res = _tools(tmp_path)["code_outline"].handler({"path": "sample.py"})
    assert res.is_error is False
    assert "class Engine (L1-L6)" in res.content
    assert "  def start(self, host, port) (L2-L3)" in res.content
    assert "  async def stop(self) (L5-L6)" in res.content
    assert "def helper(x, *args, **kwargs) (L8-L9)" in res.content


def test_code_outline_javascript_functions_and_classes(tmp_path):
    (tmp_path / "app.js").write_text(
        "export class Store {\n"
        "  get() {}\n"
        "}\n"
        "export async function fetchData(id) {\n"
        "  return id;\n"
        "}\n"
        "const render = (el) => el;\n",
        encoding="utf-8",
    )
    res = _tools(tmp_path)["code_outline"].handler({"path": "app.js"})
    assert res.is_error is False
    assert "L1: class Store" in res.content
    assert "L4: function fetchData(id)" in res.content
    assert "L7: render" in res.content


def test_edit_file_multi_edit_applies_atomically(tmp_path):
    p = tmp_path / "calc.py"
    p.write_text("A = 1\nB = 2\nC = 3\n", encoding="utf-8")
    res = _tools(tmp_path)["edit_file"].handler({
        "path": "calc.py",
        "edits": [
            {"old_str": "A = 1", "new_str": "A = 10"},
            {"old_str": "C = 3", "new_str": "C = 30"},
        ],
    })
    assert res.is_error is False
    assert "2 edits" in res.content
    assert p.read_text(encoding="utf-8") == "A = 10\nB = 2\nC = 30\n"


def test_edit_file_multi_edit_rolls_back_all_if_second_fails(tmp_path):
    p = tmp_path / "calc.py"
    p.write_text("A = 1\nB = 2\n", encoding="utf-8")
    res = _tools(tmp_path)["edit_file"].handler({
        "path": "calc.py",
        "edits": [
            {"old_str": "A = 1", "new_str": "A = 999"},
            {"old_str": "DOES_NOT_EXIST", "new_str": "X"},
        ],
    })
    assert res.is_error is True
    # File must remain untouched on disk.
    assert p.read_text(encoding="utf-8") == "A = 1\nB = 2\n"


def test_edit_file_blocks_new_python_syntax_error_but_allows_fixing_broken_file(tmp_path):
    p = tmp_path / "mod.py"
    p.write_text("def greet():\n    return 'hi'\n", encoding="utf-8")

    # Introducing a syntax error into a valid .py file is rejected before write.
    bad = _tools(tmp_path)["edit_file"].handler({
        "path": "mod.py",
        "old_str": "def greet():",
        "new_str": "def greet(:",
    })
    assert bad.is_error is True
    assert "SyntaxError" in bad.content
    assert p.read_text(encoding="utf-8") == "def greet():\n    return 'hi'\n"

    # If a file is ALREADY broken on disk, incremental edits are still permitted.
    broken = tmp_path / "broken.py"
    broken.write_text("def a(:\n    pass\ndef b(:\n    pass\n", encoding="utf-8")
    step1 = _tools(tmp_path)["edit_file"].handler({
        "path": "broken.py",
        "old_str": "def a(:",
        "new_str": "def a():",
    })
    assert step1.is_error is False
    assert "def a():" in broken.read_text(encoding="utf-8")
