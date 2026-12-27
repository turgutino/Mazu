"""Real Browser Eye (`browser_inspect`) for Mazu using Playwright.

Lets Mazu open a webpage (including local dev servers on 127.0.0.1/localhost),
perform click/fill/wait interactions, collect JS console errors, uncaught page
exceptions, and failed HTTP requests (>=400), and save a real PNG screenshot to
`.mazu/screenshots/` that `mazu-web` renders live inside Chat and the Delivery
Package card.

Gracefully degrades with a clear install hint if `playwright` is not installed.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from mazu.tools.base import Tool, ToolResult

_VIEWPORTS = {
    "desktop": {"width": 1280, "height": 800},
    "mobile": {"width": 390, "height": 844},
}
_NAV_TIMEOUT_MS = 15_000


def _validate_browser_url(url: str) -> str | None:
    raw = (url or "").strip()
    if not raw:
        return "browser_inspect requires a non-empty 'url'."
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        return f"Only http:// and https:// URLs are allowed (got '{parsed.scheme or 'none'}')."
    if not parsed.hostname:
        return "URL is missing a hostname."
    return None


def make_browser_tool(root: Path, dry_run: bool = False) -> Tool:
    def browser_inspect(inp: dict) -> ToolResult:
        url = str(inp.get("url") or "").strip()
        err = _validate_browser_url(url)
        if err is not None:
            return ToolResult(err, is_error=True)

        viewport_name = str(inp.get("viewport") or "desktop").strip().lower()
        viewport = _VIEWPORTS.get(viewport_name, _VIEWPORTS["desktop"])
        actions = inp.get("actions") or []
        full_page = bool(inp.get("full_page", False))

        if dry_run:
            return ToolResult(
                f"[dry-run] Would inspect {url} ({viewport_name}) with {len(actions)} action(s) and capture screenshot."
            )

        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            return ToolResult(
                "Playwright is not installed in this environment. Install it with:\n"
                "  pip install playwright && playwright install chromium",
                is_error=True,
            )

        shots_dir = root / ".mazu" / "screenshots"
        shots_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        shot_name = f"shot_{ts}.png"
        shot_path = shots_dir / shot_name

        console_errors: list[str] = []
        page_errors: list[str] = []
        http_errors: list[str] = []
        title = ""
        body_snippet = ""

        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                context = browser.new_context(viewport=viewport)
                page = context.new_page()
                page.on(
                    "console",
                    lambda msg: console_errors.append(msg.text[:300]) if msg.type == "error" else None,
                )
                page.on("pageerror", lambda exc: page_errors.append(str(exc)[:300]))
                page.on(
                    "response",
                    lambda resp: http_errors.append(f"{resp.status} {resp.url}") if resp.status >= 400 else None,
                )

                page.goto(url, wait_until="networkidle", timeout=_NAV_TIMEOUT_MS)

                for act in actions[:10]:
                    if not isinstance(act, dict):
                        continue
                    kind = str(act.get("type") or "").strip().lower()
                    sel = str(act.get("selector") or "").strip()
                    if kind == "click" and sel:
                        page.locator(sel).first.click(timeout=5_000)
                    elif kind == "fill" and sel:
                        page.locator(sel).first.fill(str(act.get("value") or ""), timeout=5_000)
                    elif kind == "wait":
                        ms = min(max(int(act.get("ms", 500)), 50), 5_000)
                        page.wait_for_timeout(ms)

                title = (page.title() or "").strip()
                try:
                    body_snippet = (page.inner_text("body") or "").strip()[:1200]
                except Exception:
                    body_snippet = ""
                page.screenshot(path=str(shot_path), full_page=full_page)
                browser.close()
        except Exception as exc:
            return ToolResult(f"Browser inspect failed for {url}: {exc}", is_error=True)

        shot_size = shot_path.stat().st_size if shot_path.exists() else 0
        lines = [
            f"URL: {url} ({viewport['width']}x{viewport['height']})",
            f"Title: {title or '(untitled)'}",
            f"SCREENSHOT: {shot_name}",
            f"Screenshot saved ({shot_size} bytes) and automatically displayed inline in the chat UI for the user — do not re-verify the file with glob/shell.",
            f"Console errors: {len(console_errors)}",
            f"Page errors: {len(page_errors)}",
            f"HTTP >=400 errors: {len(http_errors)}",
        ]
        if console_errors:
            lines.append("Console error details:\n" + "\n".join(f"  - {e}" for e in console_errors[:8]))
        if page_errors:
            lines.append("Page error details:\n" + "\n".join(f"  - {e}" for e in page_errors[:8]))
        if http_errors:
            lines.append("HTTP error details:\n" + "\n".join(f"  - {e}" for e in http_errors[:8]))
        if body_snippet:
            lines.append(f"Visible text preview:\n{body_snippet}")
        return ToolResult("\n".join(lines))

    return Tool(
        name="browser_inspect",
        description=(
            "Open a URL (including localhost) in headless Chromium, run optional click/fill/wait "
            "actions, check console/page/HTTP errors, and capture a PNG screenshot."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "viewport": {"type": "string", "enum": ["desktop", "mobile"]},
                "full_page": {"type": "boolean"},
                "actions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "enum": ["click", "fill", "wait"]},
                            "selector": {"type": "string"},
                            "value": {"type": "string"},
                            "ms": {"type": "integer"},
                        },
                        "required": ["type"],
                    },
                },
            },
            "required": ["url"],
        },
        handler=browser_inspect,
        destructive=False,
    )
