import ast
import fnmatch
import os
import re
import tempfile
from pathlib import Path

from mazu.tools.base import Tool, ToolResult

_IGNORED_DIRS = frozenset({
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    "dist",
    "build",
    ".next",
    ".nuxt",
})

DEFAULT_READ_MAX_LINES = 400
DEFAULT_READ_MAX_CHARS = 32_000
DEFAULT_GLOB_MAX_RESULTS = 200
DEFAULT_SEARCH_MAX_RESULTS = 50
_MAX_SEARCH_FILE_BYTES = 2 * 1024 * 1024
_MAX_SEARCH_LINE_CHARS = 240
_MAX_OUTLINE_SYMBOLS = 200

_GENERIC_OUTLINE_PATTERNS = (
    # JS / TS / JSX / TSX functions, classes, arrow functions
    re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?(class\s+[A-Za-z_$][\w$]*)"),
    re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(function\s*\*?\s+[A-Za-z_$][\w$]*\s*\([^)]*\))"),
    re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?\([^)]*\)\s*=>"),
    # Go / Rust
    re.compile(r"^\s*(func\s+(?:\([^)]*\)\s*)?[A-Za-z_][\w$]*\s*\([^)]*\))"),
    re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?(fn\s+[A-Za-z_][\w$]*\s*[<(])"),
    re.compile(r"^\s*(?:pub\s+)?(struct\s+[A-Za-z_][\w$]*|trait\s+[A-Za-z_][\w$]*|impl\s+[^{]+)"),
)


def _format_py_args(args: ast.arguments) -> str:
    names = [a.arg for a in args.posonlyargs] + [a.arg for a in args.args]
    if args.vararg:
        names.append(f"*{args.vararg.arg}")
    names.extend(a.arg for a in args.kwonlyargs)
    if args.kwarg:
        names.append(f"**{args.kwarg.arg}")
    sig = ", ".join(names)
    return sig if len(sig) <= 72 else sig[:69] + "..."


def _outline_python(text: str) -> tuple[list[str], str | None]:
    """Returns (symbol_lines, syntax_warning_or_none) using Python's stdlib ast."""
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return [], f"Python SyntaxError at line {exc.lineno}: {exc.msg}"

    lines: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            end = getattr(node, "end_lineno", node.lineno)
            lines.append(f"class {node.name} (L{node.lineno}-L{end})")
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    prefix = "async def" if isinstance(child, ast.AsyncFunctionDef) else "def"
                    cend = getattr(child, "end_lineno", child.lineno)
                    sig = _format_py_args(child.args)
                    lines.append(f"  {prefix} {child.name}({sig}) (L{child.lineno}-L{cend})")
                    if len(lines) >= _MAX_OUTLINE_SYMBOLS:
                        return lines, None
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            end = getattr(node, "end_lineno", node.lineno)
            sig = _format_py_args(node.args)
            lines.append(f"{prefix} {node.name}({sig}) (L{node.lineno}-L{end})")
        if len(lines) >= _MAX_OUTLINE_SYMBOLS:
            return lines, None
    return lines, None


def _outline_generic(text: str) -> list[str]:
    lines: list[str] = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        for pat in _GENERIC_OUTLINE_PATTERNS:
            m = pat.search(raw)
            if m:
                sig = m.group(1).strip()
                if len(sig) > 90:
                    sig = sig[:87] + "..."
                lines.append(f"L{line_no}: {sig}")
                break
        if len(lines) >= _MAX_OUTLINE_SYMBOLS:
            break
    return lines


def _check_python_syntax_guard(path: Path, old_text: str, new_text: str) -> str | None:
    """For .py files, blocks edits that introduce a SyntaxError into a previously valid file."""
    if path.suffix.lower() != ".py":
        return None
    try:
        ast.parse(new_text, filename=str(path))
        return None
    except SyntaxError as new_err:
        try:
            ast.parse(old_text, filename=str(path))
        except SyntaxError:
            # Original file was already syntactically broken; allow incremental repair.
            return None
        return (
            f"Refused to write {path.name}: edit introduces Python SyntaxError at "
            f"line {new_err.lineno}: {new_err.msg}"
        )


def _safe_path(root: Path, path: str) -> Path:
    resolved = (root / path).resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"path '{path}' escapes the project root")
    return resolved


def _is_binary_sample(sample: bytes) -> bool:
    return b"\x00" in sample


def _pattern_mentions_dir(pattern: str, dirname: str) -> bool:
    parts = [seg for seg in pattern.replace("\\", "/").split("/") if seg]
    return dirname in parts


def _atomic_write_text(path: Path, content: str) -> None:
    """Writes `content` to `path` crash-safely: if the process (or the machine) dies
    mid-write, the original file (if any) is left fully intact, and the new file is
    never left half-written at the real path. A plain `Path.write_text` is a stream
    of smaller writes with no such guarantee -- a crash partway through can leave a
    truncated or corrupted file with no way to tell it apart from a real one.

    Mechanism: write the full content to a temp file in the SAME directory as the
    target (same filesystem is required for the final rename to be atomic), flush
    and fsync it to disk, then `os.replace()` it onto the real path -- a single
    filesystem-level rename that either fully happens or fully doesn't, on both
    Windows and POSIX. There is no in-between state a crash can observe.
    """
    tmp_fd, tmp_path_str = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_path_str)
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def make_fs_tools(root: Path, dry_run: bool = False) -> list[Tool]:
    def read_file(input: dict) -> ToolResult:
        try:
            p = _safe_path(root, input["path"])
            if not p.exists():
                return ToolResult(f"File not found: {input['path']}", is_error=True)
            if p.is_dir():
                return ToolResult(f"Path is a directory, not a file: {input['path']}", is_error=True)
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            total_lines = len(lines)
            if total_lines == 0:
                return ToolResult("(empty file)")

            start_line = input.get("start_line")
            end_line = input.get("end_line")
            start = 1 if start_line is None else int(start_line)
            if start < 1:
                return ToolResult("start_line must be >= 1", is_error=True)
            if start > total_lines:
                return ToolResult(
                    f"start_line {start} is past end of file ({total_lines} lines)", is_error=True
                )
            if end_line is None:
                end = min(total_lines, start + DEFAULT_READ_MAX_LINES - 1)
            else:
                end = int(end_line)
                if end < start:
                    return ToolResult("end_line must be >= start_line", is_error=True)
                end = min(total_lines, end, start + DEFAULT_READ_MAX_LINES - 1)

            out_lines: list[str] = []
            char_count = 0
            last_shown = start - 1
            hit_char_cap = False
            for idx in range(start - 1, end):
                formatted = f"{idx + 1}\t{lines[idx]}"
                if out_lines and char_count + len(formatted) + 1 > DEFAULT_READ_MAX_CHARS:
                    hit_char_cap = True
                    break
                out_lines.append(formatted)
                char_count += len(formatted) + 1
                last_shown = idx + 1

            body = "\n".join(out_lines)
            truncated = (start > 1) or (last_shown < total_lines) or hit_char_cap
            if truncated and (last_shown < total_lines or hit_char_cap):
                body += (
                    f"\n[showing lines {start}-{last_shown} of {total_lines}; "
                    "pass start_line and end_line to read more]"
                )
            return ToolResult(body)
        except Exception as e:
            return ToolResult(str(e), is_error=True)

    def write_file(input: dict) -> ToolResult:
        try:
            p = _safe_path(root, input["path"])
            if dry_run:
                return ToolResult(f"[dry-run] Would write {len(input['content'])} bytes to {input['path']}")
            p.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(p, input["content"])
            return ToolResult(f"Wrote {len(input['content'])} bytes to {input['path']}")
        except Exception as e:
            return ToolResult(str(e), is_error=True)

    def edit_file(input: dict) -> ToolResult:
        try:
            p = _safe_path(root, input["path"])
            text = p.read_text(encoding="utf-8")

            # Support both single-edit (old_str/new_str) and atomic multi-edit (edits: [...]).
            raw_edits = input.get("edits")
            if raw_edits is not None:
                if not isinstance(raw_edits, list) or not raw_edits:
                    return ToolResult("edits must be a non-empty list of {old_str, new_str} objects", is_error=True)
                updated = text
                ranges: list[str] = []
                for idx_edit, item in enumerate(raw_edits, start=1):
                    if not isinstance(item, dict) or "old_str" not in item or "new_str" not in item:
                        return ToolResult(f"edits[{idx_edit}] must have old_str and new_str", is_error=True)
                    old_i, new_i = item["old_str"], item["new_str"]
                    cnt = updated.count(old_i)
                    if cnt == 0:
                        return ToolResult(f"edits[{idx_edit}]: old_str not found in file", is_error=True)
                    if cnt > 1:
                        return ToolResult(f"edits[{idx_edit}]: old_str matches {cnt} times; must be unique", is_error=True)
                    pos = updated.index(old_i)
                    s_line = updated[:pos].count("\n") + 1
                    e_line = s_line + new_i.count("\n")
                    ranges.append(f"L{s_line}-L{e_line}")
                    updated = updated.replace(old_i, new_i, 1)
                syntax_err = _check_python_syntax_guard(p, text, updated)
                if syntax_err is not None:
                    return ToolResult(syntax_err, is_error=True)
                if dry_run:
                    return ToolResult(f"[dry-run] Would apply {len(raw_edits)} edits to {input['path']}")
                _atomic_write_text(p, updated)
                return ToolResult(f"Edited {input['path']} ({len(raw_edits)} edits: {', '.join(ranges)})")

            old, new = input["old_str"], input["new_str"]
            count = text.count(old)
            if count == 0:
                hint = ""
                first_non_empty = next((ln.strip() for ln in old.splitlines() if ln.strip()), "")
                if first_non_empty:
                    for line_no, file_line in enumerate(text.splitlines(), start=1):
                        if first_non_empty in file_line.strip():
                            hint = (
                                f" (nearest match for first line near line {line_no} — "
                                "check indentation/whitespace or re-read with read_file)"
                            )
                            break
                return ToolResult(f"old_str not found in file{hint}", is_error=True)
            if count > 1:
                return ToolResult(
                    f"old_str matches {count} times; must be unique", is_error=True
                )
            idx = text.index(old)
            start_line = text[:idx].count("\n") + 1
            end_line = start_line + new.count("\n")
            updated = text.replace(old, new, 1)
            syntax_err = _check_python_syntax_guard(p, text, updated)
            if syntax_err is not None:
                return ToolResult(syntax_err, is_error=True)
            # Even in dry-run mode, the file is still read and old_str's match count
            # validated above -- this is what makes the dry-run report trustworthy
            # (a plan that would fail for real fails here too, not just in the
            # eventual real run) rather than an unconditional "sure, would work."
            if dry_run:
                return ToolResult(f"[dry-run] Would edit {input['path']} (replacing 1 occurrence)")
            _atomic_write_text(p, updated)
            return ToolResult(f"Edited {input['path']} (lines {start_line}-{end_line})")
        except Exception as e:
            return ToolResult(str(e), is_error=True)

    def code_outline(input: dict) -> ToolResult:
        try:
            p = _safe_path(root, input["path"])
            if not p.is_file():
                return ToolResult(f"Not a file: {input['path']}", is_error=True)
            text = p.read_text(encoding="utf-8", errors="replace")
            total_lines = len(text.splitlines())
            if p.suffix.lower() == ".py":
                symbols, warn = _outline_python(text)
                if warn:
                    fallback = _outline_generic(text)
                    header = f"{input['path']} ({total_lines} lines) — {warn}"
                    return ToolResult(header + ("\n" + "\n".join(fallback) if fallback else ""))
            else:
                symbols = _outline_generic(text)
            if not symbols:
                return ToolResult(f"{input['path']} ({total_lines} lines): (no top-level symbols found)")
            suffix = f"\n[truncated at {_MAX_OUTLINE_SYMBOLS} symbols]" if len(symbols) >= _MAX_OUTLINE_SYMBOLS else ""
            return ToolResult(f"{input['path']} ({total_lines} lines):\n" + "\n".join(symbols) + suffix)
        except Exception as e:
            return ToolResult(str(e), is_error=True)

    def list_dir(input: dict) -> ToolResult:
        try:
            p = _safe_path(root, input.get("path", "."))
            entries = sorted(
                x.name + ("/" if x.is_dir() else "") for x in p.iterdir()
            )
            return ToolResult("\n".join(entries) if entries else "(empty directory)")
        except Exception as e:
            return ToolResult(str(e), is_error=True)

    def glob_files(input: dict) -> ToolResult:
        try:
            pattern = input["pattern"]
            limit = min(max(int(input.get("max_results", DEFAULT_GLOB_MAX_RESULTS)), 1), 500)
            # root.glob() matches by path string, not resolved target -- a symlink
            # inside the project pointing outside it would otherwise let a pattern
            # like "escape_link/*" return files outside the sandbox. Resolve each
            # match and apply the same boundary check _safe_path uses elsewhere.
            matches = []
            for x in root.glob(pattern):
                resolved = x.resolve()
                if resolved != root and root not in resolved.parents:
                    continue
                rel = x.relative_to(root)
                if any(
                    part in _IGNORED_DIRS and not _pattern_mentions_dir(pattern, part)
                    for part in rel.parts[:-1]
                ):
                    continue
                matches.append(str(rel))
            matches.sort()
            if not matches:
                return ToolResult("(no matches)")
            if len(matches) > limit:
                shown = "\n".join(matches[:limit])
                return ToolResult(
                    f"{shown}\n[truncated: showing first {limit} of {len(matches)} matches; "
                    "narrow your pattern]"
                )
            return ToolResult("\n".join(matches))
        except Exception as e:
            return ToolResult(str(e), is_error=True)

    def search_files(input: dict) -> ToolResult:
        try:
            query = input["query"]
            if not isinstance(query, str) or not query:
                return ToolResult("query must be a non-empty string", is_error=True)
            base_path = input.get("path") or "."
            target = _safe_path(root, base_path)
            if not target.exists():
                return ToolResult(f"Path not found: {base_path}", is_error=True)
            file_pattern = input.get("file_pattern")
            is_regex = bool(input.get("is_regex", False))
            case_sensitive = bool(input.get("case_sensitive", False))
            limit = min(max(int(input.get("max_results", DEFAULT_SEARCH_MAX_RESULTS)), 1), 200)

            flags = 0 if case_sensitive else re.IGNORECASE
            try:
                regex = re.compile(query if is_regex else re.escape(query), flags)
            except re.error as e:
                return ToolResult(f"Invalid regex: {e}", is_error=True)

            hits: list[str] = []
            truncated = False

            def _scan_file(fp: Path) -> None:
                nonlocal truncated
                if truncated:
                    return
                try:
                    resolved = fp.resolve()
                    if resolved != root and root not in resolved.parents:
                        return
                    if fp.stat().st_size > _MAX_SEARCH_FILE_BYTES:
                        return
                    with fp.open("rb") as f:
                        sample = f.read(4096)
                        if _is_binary_sample(sample):
                            return
                    rel_str = str(fp.relative_to(root))
                    with fp.open("r", encoding="utf-8", errors="replace") as f:
                        for line_no, line in enumerate(f, start=1):
                            if regex.search(line):
                                text = line.rstrip("\r\n")
                                if len(text) > _MAX_SEARCH_LINE_CHARS:
                                    text = text[:_MAX_SEARCH_LINE_CHARS] + "..."
                                hits.append(f"{rel_str}:{line_no}: {text}")
                                if len(hits) >= limit:
                                    truncated = True
                                    return
                except OSError:
                    return

            if target.is_file():
                _scan_file(target)
            else:
                explicit_parts = set(Path(base_path).parts)
                for dirpath, dirnames, filenames in os.walk(target):
                    dirnames[:] = sorted(
                        d for d in dirnames
                        if d not in _IGNORED_DIRS or d in explicit_parts
                    )
                    for fname in sorted(filenames):
                        if file_pattern and not fnmatch.fnmatch(fname, file_pattern):
                            continue
                        _scan_file(Path(dirpath) / fname)
                        if truncated:
                            break
                    if truncated:
                        break

            if not hits:
                return ToolResult("(no matches)")
            out = "\n".join(hits)
            if truncated:
                out += (
                    f"\n[truncated: showing first {limit} matches; "
                    "narrow path or file_pattern]"
                )
            return ToolResult(out)
        except Exception as e:
            return ToolResult(str(e), is_error=True)

    return [
        Tool(
            name="read_file",
            description=(
                "Read a file's contents with line numbers. For large files, pass "
                "start_line and end_line (1-indexed, inclusive) to read specific ranges "
                "without filling context."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                },
                "required": ["path"],
            },
            handler=read_file,
        ),
        Tool(
            name="write_file",
            description="Create or overwrite a file with the given content.",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
            handler=write_file,
            destructive=True,
        ),
        Tool(
            name="edit_file",
            description=(
                "Replace an exact, unique occurrence of old_str with new_str in a file, "
                "or pass edits=[{old_str, new_str}, ...] to apply multiple atomic edits in one call. "
                "Automatically validates Python syntax before writing .py files."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_str": {"type": "string"},
                    "new_str": {"type": "string"},
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "old_str": {"type": "string"},
                                "new_str": {"type": "string"},
                            },
                            "required": ["old_str", "new_str"],
                        },
                    },
                },
                "required": ["path"],
            },
            handler=edit_file,
            destructive=True,
        ),
        Tool(
            name="code_outline",
            description=(
                "Return a compact structural outline (classes, methods, functions, and exact "
                "line ranges) of a source file without reading the whole file into context. "
                "Uses Python AST for .py files and a fast parser for JS/TS/Go/Rust."
            ),
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            handler=code_outline,
        ),
        Tool(
            name="list_dir",
            description="List files and directories at a path (default: project root).",
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}},
            },
            handler=list_dir,
        ),
        Tool(
            name="glob_files",
            description=(
                "Find files matching a glob pattern relative to the project root "
                "(automatically skips .git, .venv, node_modules, __pycache__)."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 500},
                },
                "required": ["pattern"],
            },
            handler=glob_files,
        ),
        Tool(
            name="search_files",
            description=(
                "Search file contents for a literal string or regex across the project "
                "(read-only, skips .git/.venv/node_modules and binary files). Prefer this "
                "over run_shell grep or reading many files to locate symbols or strings."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "path": {"type": "string"},
                    "file_pattern": {"type": "string"},
                    "is_regex": {"type": "boolean"},
                    "case_sensitive": {"type": "boolean"},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 200},
                },
                "required": ["query"],
            },
            handler=search_files,
        ),
    ]
