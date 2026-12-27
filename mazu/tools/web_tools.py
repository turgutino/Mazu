"""Read-only web search and URL fetch tools for Mazu.

Zero external dependencies (stdlib urllib + html.parser + ipaddress + socket) so
they work in every Mazu installation without paid search API keys.

Security:
- Only http:// and https:// URLs are permitted.
- Every target host (and every HTTP redirect target) is resolved and checked
  against loopback, private, link-local, multicast, and reserved IP ranges so
  the agent cannot probe localhost services (like mazu-web itself), LAN hosts,
  or cloud metadata endpoints.
- Downloads are strictly size-bounded (512 KB raw) and time-bounded (12s).
"""

from __future__ import annotations

import html
from html.parser import HTMLParser
import ipaddress
import json
import re
import socket
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote_plus, unquote, urljoin, urlparse
import urllib.request

from mazu.tools.base import Tool, ToolResult

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
_TIMEOUT_SECONDS = 12.0
_MAX_DOWNLOAD_BYTES = 512 * 1024
_DEFAULT_MAX_CHARS = 12_000
_HARD_MAX_CHARS = 24_000
_DDG_HTML_URL = "https://html.duckduckgo.com/html/?q="
_DDG_LITE_URL = "https://lite.duckduckgo.com/lite/?q="
_WIKI_OPENSEARCH_URL = "https://en.wikipedia.org/w/api.php?action=opensearch&format=json&limit={limit}&search={query}"

_BLOCKED_HOSTNAMES = {"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"}
# RFC 2544 (198.18.0.0/15) and RFC 5180 (2001:2::/48) are used by TUN VPNs
# (Clash, Mihomo, Sing-box, v2rayN) in fake-ip DNS mode when routing public
# internet domains. We still block literal IPs in these ranges, while allowing
# real public domain names that resolve through a local VPN fake-ip DNS.
_VPN_FAKE_IP_NETWORKS = (
    ipaddress.ip_network("198.18.0.0/15"),
    ipaddress.ip_network("2001:2::/48"),
)


def _is_vpn_fake_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return any(ip in net for net in _VPN_FAKE_IP_NETWORKS)


def _is_blocked_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _validate_public_url(url: str) -> str | None:
    """Returns None if `url` is a safe public http(s) URL, else an error reason."""
    raw = (url or "").strip()
    if not raw:
        return "URL must not be empty."
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        return f"Only http:// and https:// URLs are allowed (got '{parsed.scheme or 'none'}')."
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        return "URL is missing a hostname."
    if hostname in _BLOCKED_HOSTNAMES or hostname.endswith((".local", ".localhost", ".internal")):
        return f"Blocked: access to local/internal host '{hostname}' is not allowed."

    # Check literal IP first (fast path, no DNS needed).
    try:
        ipaddress.ip_address(hostname)
        if _is_blocked_ip(hostname):
            return f"Blocked: IP address '{hostname}' is private, loopback, or reserved."
        return None
    except ValueError:
        pass

    # Resolve DNS and verify every returned address is public.
    try:
        infos = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        return f"Could not resolve host '{hostname}': {exc}"
    if not infos:
        return f"Could not resolve host '{hostname}'."
    for info in infos:
        ip_str = info[4][0]
        if _is_blocked_ip(ip_str) and not _is_vpn_fake_ip(ip_str):
            return f"Blocked: host '{hostname}' resolves to non-public IP '{ip_str}'."
    return None


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validates every redirect target against SSRF rules before following."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urljoin(req.full_url, newurl)
        err = _validate_public_url(resolved)
        if err is not None:
            raise URLError(err)
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _http_get_text(url: str, timeout: float = _TIMEOUT_SECONDS) -> tuple[str, str, str]:
    """Fetches `url` safely and returns (final_url, content_type, decoded_text)."""
    err = _validate_public_url(url)
    if err is not None:
        raise ValueError(err)

    opener = urllib.request.build_opener(_SafeRedirectHandler())
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/json,text/plain;q=0.9,*/*;q=0.5",
            "Accept-Language": "en-US,en;q=0.9",
        },
        method="GET",
    )
    with opener.open(req, timeout=timeout) as resp:
        final_url = resp.geturl() or url
        content_type = (resp.headers.get("Content-Type") or "").lower()
        if any(
            bad in content_type
            for bad in ("image/", "audio/", "video/", "application/octet-stream", "application/zip", "application/pdf")
        ):
            raise ValueError(f"Unsupported binary content type: {content_type}")
        raw_bytes = resp.read(_MAX_DOWNLOAD_BYTES + 1)
        truncated_bytes = len(raw_bytes) > _MAX_DOWNLOAD_BYTES
        if truncated_bytes:
            raw_bytes = raw_bytes[:_MAX_DOWNLOAD_BYTES]
        charset = "utf-8"
        match = re.search(r"charset=([A-Za-z0-9_.-]+)", content_type)
        if match:
            charset = match.group(1)
        try:
            text = raw_bytes.decode(charset, errors="replace")
        except LookupError:
            text = raw_bytes.decode("utf-8", errors="replace")
        return final_url, content_type, text


class _TextExtractor(HTMLParser):
    _SKIP_TAGS = {"script", "style", "noscript", "svg", "iframe", "template"}
    _BLOCK_TAGS = {
        "p", "div", "section", "article", "main", "header", "footer",
        "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "pre", "blockquote", "br", "hr",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if t == "title":
            self._in_title = True
        elif t in self._BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if t == "title":
            self._in_title = False
        elif t in self._BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._in_title:
            self.title_parts.append(data)
            return
        self._chunks.append(data)


def _html_to_text(raw_html: str) -> tuple[str, str]:
    """Returns (title, cleaned_readable_text) from an HTML document."""
    parser = _TextExtractor()
    parser.feed(raw_html)
    parser.close()
    title = re.sub(r"\s+", " ", "".join(parser.title_parts)).strip()
    lines = []
    for raw_line in "".join(parser._chunks).splitlines():
        cleaned = re.sub(r"[ \t]+", " ", raw_line).strip()
        if cleaned:
            lines.append(cleaned)
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return title, text


def _unwrap_ddg_href(href: str) -> str:
    """Unwraps DuckDuckGo's `/l/?uddg=<encoded_url>` redirect links."""
    href = html.unescape((href or "").strip())
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if "duckduckgo.com" in (parsed.hostname or "") and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        if "uddg" in qs and qs["uddg"]:
            return unquote(qs["uddg"][0])
    return href


class _DDGResultParser(HTMLParser):
    """Parses DuckDuckGo HTML search results (title, url, snippet)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._in_link = False
        self._in_snippet = False
        self._cur_title: list[str] = []
        self._cur_href: str = ""
        self._cur_snippet: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        attr_map = dict(attrs)
        cls = attr_map.get("class", "")
        if tag == "a" and "result__a" in cls:
            self._in_link = True
            self._cur_title = []
            self._cur_href = _unwrap_ddg_href(attr_map.get("href", ""))
        elif tag in ("a", "div", "span") and "result__snippet" in cls:
            self._in_snippet = True
            self._cur_snippet = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_link:
            self._in_link = False
            title = re.sub(r"\s+", " ", "".join(self._cur_title)).strip()
            if title and self._cur_href:
                self.results.append({"title": title, "url": self._cur_href, "snippet": ""})
        elif self._in_snippet and tag in ("a", "div", "span"):
            self._in_snippet = False
            snippet = re.sub(r"\s+", " ", "".join(self._cur_snippet)).strip()
            if snippet and self.results and not self.results[-1]["snippet"]:
                self.results[-1]["snippet"] = snippet

    def handle_data(self, data: str) -> None:
        if self._in_link:
            self._cur_title.append(data)
        elif self._in_snippet:
            self._cur_snippet.append(data)


def _parse_ddg_results(raw_html: str, max_results: int) -> list[dict[str, str]]:
    parser = _DDGResultParser()
    parser.feed(raw_html)
    parser.close()
    return parser.results[:max_results]


class _DDGLiteParser(HTMLParser):
    """Parses DuckDuckGo Lite HTML results (`result-link` + `result-snippet`)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._in_link = False
        self._in_snippet = False
        self._cur_title: list[str] = []
        self._cur_href: str = ""
        self._cur_snippet: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        attr_map = dict(attrs)
        cls = attr_map.get("class", "")
        if tag == "a" and "result-link" in cls:
            self._in_link = True
            self._cur_title = []
            self._cur_href = _unwrap_ddg_href(attr_map.get("href", ""))
        elif tag == "td" and "result-snippet" in cls:
            self._in_snippet = True
            self._cur_snippet = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_link:
            self._in_link = False
            title = re.sub(r"\s+", " ", "".join(self._cur_title)).strip()
            if title and self._cur_href:
                self.results.append({"title": title, "url": self._cur_href, "snippet": ""})
        elif tag == "td" and self._in_snippet:
            self._in_snippet = False
            snippet = re.sub(r"\s+", " ", "".join(self._cur_snippet)).strip()
            if snippet and self.results and not self.results[-1]["snippet"]:
                self.results[-1]["snippet"] = snippet

    def handle_data(self, data: str) -> None:
        if self._in_link:
            self._cur_title.append(data)
        elif self._in_snippet:
            self._cur_snippet.append(data)


def _parse_ddg_lite_results(raw_html: str, max_results: int) -> list[dict[str, str]]:
    parser = _DDGLiteParser()
    parser.feed(raw_html)
    parser.close()
    return parser.results[:max_results]


def _parse_wiki_opensearch(raw_json: str, max_results: int) -> list[dict[str, str]]:
    try:
        data = json.loads(raw_json)
    except (ValueError, TypeError):
        return []
    if not isinstance(data, list) or len(data) < 4:
        return []
    titles, descriptions, urls = data[1], data[2], data[3]
    out: list[dict[str, str]] = []
    for title, desc, url in zip(titles, descriptions, urls):
        if title and url:
            out.append({"title": str(title), "url": str(url), "snippet": str(desc or "")})
        if len(out) >= max_results:
            break
    return out


def make_web_tools() -> list[Tool]:
    """Creates read-only `web_search` and `fetch_url` tools."""

    def web_search(inp: dict) -> ToolResult:
        query = str(inp.get("query") or "").strip()
        if not query:
            return ToolResult("web_search requires a non-empty 'query'.", is_error=True)
        try:
            max_results = int(inp.get("max_results", 5))
        except (TypeError, ValueError):
            max_results = 5
        max_results = max(1, min(10, max_results))

        results: list[dict[str, str]] = []
        last_error: str | None = None

        # Primary: DuckDuckGo HTML, fallback 1: DuckDuckGo Lite, fallback 2: Wikipedia OpenSearch JSON.
        attempts = [
            (f"{_DDG_HTML_URL}{quote_plus(query)}", _parse_ddg_results),
            (f"{_DDG_LITE_URL}{quote_plus(query)}", _parse_ddg_lite_results),
            (_WIKI_OPENSEARCH_URL.format(limit=max_results, query=quote_plus(query)), _parse_wiki_opensearch),
        ]
        for search_url, parser_fn in attempts:
            try:
                _, _, body = _http_get_text(search_url)
            except (ValueError, HTTPError, URLError, TimeoutError, OSError) as exc:
                last_error = str(exc)
                continue
            results = parser_fn(body, max_results)
            if results:
                break

        if not results:
            if last_error:
                return ToolResult(f"Web search failed: {last_error}", is_error=True)
            return ToolResult(f"No web results found for: {query}")

        lines = [f"Web search results for '{query}':"]
        for idx, item in enumerate(results, 1):
            lines.append(f"{idx}. {item['title']}")
            lines.append(f"   URL: {item['url']}")
            if item["snippet"]:
                lines.append(f"   {item['snippet']}")
        return ToolResult("\n".join(lines))

    def fetch_url(inp: dict) -> ToolResult:
        url = str(inp.get("url") or "").strip()
        if not url:
            return ToolResult("fetch_url requires a non-empty 'url'.", is_error=True)
        try:
            max_chars = int(inp.get("max_chars", _DEFAULT_MAX_CHARS))
        except (TypeError, ValueError):
            max_chars = _DEFAULT_MAX_CHARS
        max_chars = max(500, min(_HARD_MAX_CHARS, max_chars))

        try:
            final_url, content_type, body = _http_get_text(url)
        except (ValueError, HTTPError, URLError, TimeoutError, OSError) as exc:
            return ToolResult(f"Failed to fetch {url}: {exc}", is_error=True)

        if "html" in content_type or body.lstrip().lower().startswith(("<!doctype html", "<html")):
            title, text = _html_to_text(body)
        else:
            title, text = "", body.strip()

        truncated = len(text) > max_chars
        if truncated:
            text = text[:max_chars].rstrip() + f"\n\n[truncated at {max_chars} chars]"

        header = f"URL: {final_url}"
        if title:
            header = f"Title: {title}\n{header}"
        if not text:
            return ToolResult(f"{header}\n\n(No readable text extracted from page.)")
        return ToolResult(f"{header}\n\n{text}")

    return [
        Tool(
            name="web_search",
            description=(
                "Search the public web for up-to-date documentation, library APIs, error messages, "
                "or current facts. Returns a list of titles, URLs, and snippets. Read-only."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum results to return (1-10, default 5).",
                    },
                },
                "required": ["query"],
            },
            handler=web_search,
            destructive=False,
        ),
        Tool(
            name="fetch_url",
            description=(
                "Fetch a public http(s) webpage, documentation page, or raw text/JSON URL and return "
                "its cleaned readable text. Read-only; blocks local/private network addresses."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full http:// or https:// URL to fetch."},
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum characters to return (500-24000, default 12000).",
                    },
                },
                "required": ["url"],
            },
            handler=fetch_url,
            destructive=False,
        ),
    ]
