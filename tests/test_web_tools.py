"""Unit tests for Mazu's read-only web_search and fetch_url tools (offline, mocked HTTP)."""

from pathlib import Path
import pytest

from mazu.agent.registry_factory import build_registry
from mazu.memory.store import MemoryStore
from mazu.skills.manager import SkillManager
import mazu.tools.web_tools as web_tools


@pytest.mark.parametrize("bad_url", [
    "",
    "file:///etc/passwd",
    "ftp://example.com/file.txt",
    "http://localhost:8765/api/config",
    "http://127.0.0.1:8765/",
    "http://[::1]/",
    "http://169.254.169.254/latest/meta-data/",
    "http://192.168.1.1/admin",
    "http://10.0.0.5/internal",
    "http://myservice.local/secret",
])
def test_ssrf_guard_blocks_non_public_and_non_http_urls(bad_url):
    err = web_tools._validate_public_url(bad_url)
    assert err is not None


def test_ssrf_guard_allows_public_ip():
    assert web_tools._validate_public_url("https://1.1.1.1/") is None


def test_ssrf_guard_allows_public_domain_behind_vpn_fake_ip_but_blocks_literal(monkeypatch):
    # Literal 198.18.x.x is still blocked, while a real public domain resolving
    # through Clash/Sing-box TUN fake-ip DNS (198.18.0.0/15 or 2001:2::/48) is allowed.
    assert web_tools._validate_public_url("http://198.18.0.70/") is not None
    monkeypatch.setattr(
        web_tools.socket,
        "getaddrinfo",
        lambda host, port: [(web_tools.socket.AF_INET, web_tools.socket.SOCK_STREAM, 6, "", ("198.18.0.70", 443))],
    )
    assert web_tools._validate_public_url("https://www.python.org/downloads/") is None


def test_html_to_text_strips_scripts_and_styles():
    raw = """
    <html>
      <head>
        <title>Python Docs &amp; Guide</title>
        <style>body { color: red; }</style>
        <script>alert('hidden');</script>
      </head>
      <body>
        <h1>Heading</h1>
        <p>First paragraph.</p>
        <pre>print("hi")</pre>
      </body>
    </html>
    """
    title, text = web_tools._html_to_text(raw)
    assert title == "Python Docs & Guide"
    assert "Heading" in text
    assert "First paragraph." in text
    assert 'print("hi")' in text
    assert "alert" not in text
    assert "color: red" not in text


def test_web_search_parses_ddg_html_and_unwraps_urls(monkeypatch):
    sample_html = """
    <div class="result">
      <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3%2F&amp;rut=abc">
        Python 3 Documentation
      </a>
      <a class="result__snippet">Official Python 3 reference and tutorial.</a>
    </div>
    <div class="result">
      <a class="result__a" href="https://flask.palletsprojects.com/">Flask Docs</a>
      <div class="result__snippet">Lightweight WSGI web framework.</div>
    </div>
    """
    monkeypatch.setattr(
        web_tools,
        "_http_get_text",
        lambda url, timeout=12.0: (url, "text/html; charset=utf-8", sample_html),
    )

    tools = {t.name: t for t in web_tools.make_web_tools()}
    res = tools["web_search"].handler({"query": "python docs", "max_results": 2})
    assert res.is_error is False
    assert "1. Python 3 Documentation" in res.content
    assert "URL: https://docs.python.org/3/" in res.content
    assert "Official Python 3 reference" in res.content
    assert "2. Flask Docs" in res.content
    assert "URL: https://flask.palletsprojects.com/" in res.content


def test_web_search_falls_back_to_lite_and_wikipedia(monkeypatch):
    def _fake_get(url, timeout=12.0):
        if "html.duckduckgo.com" in url:
            return url, "text/html", "<html><body>empty</body></html>"
        if "lite.duckduckgo.com" in url:
            return url, "text/html", "<html><body>empty</body></html>"
        return (
            url,
            "application/json",
            '["Python", ["Python (programming language)"], ["High-level language."], ["https://en.wikipedia.org/wiki/Python"]]',
        )

    monkeypatch.setattr(web_tools, "_http_get_text", _fake_get)
    tools = {t.name: t for t in web_tools.make_web_tools()}
    res = tools["web_search"].handler({"query": "Python"})
    assert res.is_error is False
    assert "Python (programming language)" in res.content
    assert "https://en.wikipedia.org/wiki/Python" in res.content


def test_fetch_url_extracts_html_and_truncates(monkeypatch):
    long_body = "<html><head><title>API Ref</title></head><body><p>" + ("hello " * 300) + "</p></body></html>"
    monkeypatch.setattr(
        web_tools,
        "_http_get_text",
        lambda url, timeout=12.0: ("https://example.com/api", "text/html; charset=utf-8", long_body),
    )

    tools = {t.name: t for t in web_tools.make_web_tools()}
    res = tools["fetch_url"].handler({"url": "https://example.com/api", "max_chars": 600})
    assert res.is_error is False
    assert "Title: API Ref" in res.content
    assert "URL: https://example.com/api" in res.content
    assert "[truncated at 600 chars]" in res.content


def test_fetch_url_rejects_localhost_without_network():
    tools = {t.name: t for t in web_tools.make_web_tools()}
    res = tools["fetch_url"].handler({"url": "http://127.0.0.1:8765/api/config"})
    assert res.is_error is True
    assert "Blocked" in res.content


def test_registry_includes_web_tools_as_read_only(tmp_path):
    mem = MemoryStore(tmp_path / "m.db")
    gmem = MemoryStore(tmp_path / "gm.db")
    sm = SkillManager(tmp_path / "skills")
    try:
        reg = build_registry(tmp_path, mem, gmem, sm, "s1")
        ro_names = {s["name"] for s in reg.read_only_schemas()}
        assert "web_search" in ro_names
        assert "fetch_url" in ro_names
        assert reg.get("web_search").destructive is False
        assert reg.get("fetch_url").destructive is False
    finally:
        mem.close()
        gmem.close()
