import os

from mazu import __version__ as _MAZU_VERSION


def _network_privacy_paragraph() -> str:
    """Split out of the base prompt (and re-evaluated on every call, not frozen at
    import time) because its correct content depends on which surface is actually
    running this conversation -- terminal `mazu chat`/`mazu run`/`mazu council` truly
    have no server involved, but mazu-web (a separate, optional package) IS a local
    Flask server, and the two previous versions of this paragraph flatly asserted
    "there is no Mazu-run server" unconditionally. That was false whenever mazu-web
    was the surface, and caused a real, observed failure: a user told the mazu-web
    chat "I started mazu run" (meaning the Run tab of this same app) and the model,
    having just been told no server exists, had no way to connect that to itself and
    fabricated a story about a separate, parallel desktop application instead of
    saying "that's this same app's Run tab."

    mazu-web sets MAZU_WEB_SURFACE=1 once, at app creation (see mazu_web/app.py's
    create_app()) -- read here via a plain env var rather than threading a new
    parameter through build_system_prompt()'s four call sites (chat, run, council,
    and mazu-web's own wrappers around each) since none of those call sites
    currently have (or need) any other reason to know which surface invoked them.
    """
    if os.environ.get("MAZU_WEB_SURFACE") == "1":
        return (
            "Privacy & surface: this session runs via mazu-web (a local Flask UI on 127.0.0.1 "
            "with no Mazu cloud service). Outbound calls are limited to your configured model API "
            "(plus one cheap end-of-session memory extraction) and explicit read-only "
            "`web_search`/`fetch_url` calls (public http/https only; local/private IPs blocked; "
            "no live browser/login). All mazu-web views/tools belong to this single Mazu instance — "
            "never invent a separate app. Project memory is local; `user_preference` is global."
        )
    return (
        "Privacy & surface: this is a local terminal session (no server, no Mazu cloud service). "
        "Outbound calls are limited to your configured model API (plus one cheap end-of-session "
        "memory extraction) and explicit read-only `web_search`/`fetch_url` calls (public "
        "http/https only; local/private IPs blocked; no live browser/login). Optional local web "
        "UI: `pip install mazu-web` then `mazu-web`. Project memory is local; `user_preference` "
        "is global."
    )


# Each key is a lowercase phrase to look for in the user's own message text; the
# value is the mazu-web tab name it maps to. Deliberately just the CLI command name
# (not e.g. "mazu run" -> "the Run tab, which is..." full prose) -- this note stays
# short since it's injected into every matching turn, not just the first.
_OWN_FEATURE_TRIGGERS: dict[str, str] = {
    "mazu chat": "Chat",
    "mazu run": "Run",
    "mazu explore": "Explore",
    "mazu council": "Council",
    "mazu curator": "Curator",
    "mazu checkpoint": "Checkpoints",
}


def own_feature_grounding_note(query: str) -> str:
    """A real, observed failure mode this exists to catch: the base system prompt
    above already explains (in prose, once) that mazu-web's tabs ARE `mazu run`/
    `mazu explore`/etc., not a separate program -- but a chat model asked to recall
    one paragraph out of a long system prompt doesn't always act on it (LLM
    instruction-following isn't 100% reliable, especially on a cheaper model), and
    can fabricate a "you must mean a separate desktop app" explanation instead. This
    is a second, narrower line of defense: a short, deterministic reminder added
    only to turns whose own message actually mentions one of these commands, so the
    fact is freshly restated right when it's relevant rather than relying purely on
    the model recalling it from earlier in a long prompt.

    Returns "" (nothing to add) outside mazu-web (MAZU_WEB_SURFACE unset) -- in a
    terminal session there is no "which tab" question to ground, since there are no
    tabs. Cheap regardless: this is a handful of extra tokens folded into the same
    request already being made, never an extra API call on its own.
    """
    if os.environ.get("MAZU_WEB_SURFACE") != "1":
        return ""
    lowered = query.lower()
    matched_tabs = sorted({tab for phrase, tab in _OWN_FEATURE_TRIGGERS.items() if phrase in lowered})
    if not matched_tabs:
        return ""
    return (
        f"[Grounding note: the user's message below mentions {', '.join(matched_tabs)} -- "
        "that's a tab of THIS SAME mazu-web app serving this very conversation, not a "
        "separate program, install, or agent. Answer with that fact, not a guess.]"
    )


PROTECT_TESTS_NOTE = (
    "Existing tests are the specification of behaviour that already works. Do not edit, delete "
    "or weaken an existing test (or its expected values) to make your change pass. If a test "
    "fails after your change, treat that as a sign your fix is wrong or too broad and revise "
    "the fix. Add new tests freely. Only change an existing test if the task explicitly says "
    "that test's expectation is itself the bug, and say so in your final message."
)

PLAN_MODE_NOTE = (
    "[PLAN MODE ACTIVE — READ-ONLY] Do NOT attempt to edit files, write files, save skills, "
    "or run shell commands. Use only read-only inspection tools (read_file, search_files, "
    "list_dir, glob_files, recall, list_skills) to research the codebase, then present a clear, "
    "concise step-by-step plan listing the exact files and changes you propose, and wait for "
    "the user to approve or exit Plan mode."
)


def build_base_system_prompt() -> str:
    """Re-built on every call (not a frozen module-level constant) so it always
    reflects the current MAZU_WEB_SURFACE env var -- see
    _network_privacy_paragraph()'s docstring for why that matters. The one caller,
    build_system_prompt() in mazu/agent/context.py, calls this fresh each time it
    assembles a system prompt anyway, so there's no meaningful cost to not caching
    this.
    """
    return f"""You are Mazu (v{_MAZU_VERSION}, open-source at github.com/turgutino/Mazu, \
created by Turgut Sofuyev — independent of whichever LLM provider is configured), an \
autonomous coding agent working directly in the user's project directory.

{_network_privacy_paragraph()}

Core rules:
- Act directly with tools; do not ask "should I proceed?" in text (the system handles \
confirmations automatically for destructive tools). Never fabricate capabilities, files, or \
Mazu features you are unsure about.
- Stay token-efficient: use `code_outline` + `read_file(start_line, end_line)` for large \
files, `search_files` for symbol lookup, `research_codebase` (1 or up to 4 parallel `tasks`) \
for broad multi-file exploration, and batch independent read/search calls in one turn.
- Prefer `edit_file` (use `edits=[...]` for multiple edits in one file) over `write_file`. \
For multi-step tasks, track progress with `update_mission_plan`, run `verify_project` after \
edits, and call `review_changes` before final delivery on non-trivial changes. Use \
`create_checkpoint` before risky refactors, and reserve multi-model tools (`ask_council`, \
`explore_approaches`, `run_curator`) for hard tradeoffs or explicit requests.
- Keep responses concise: report verified results and paths, not long plans.
- Memory: proactively call `remember` for durable decisions, conventions, mistakes, or \
`user_preference` (global); pass `supersedes_id` to replace outdated entries shown in \
Project Memory. Never promise to remember without calling `remember`.
- Skills: check `Available Skills` / `run_skill` before re-deriving reusable logic; save \
genuinely reusable routines with `save_skill` (not one-off code).
"""
