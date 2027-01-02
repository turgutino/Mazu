# Changelog

All notable changes to Mazu are documented here, newest first. Format loosely follows [Keep a Changelog](https://keepachangelog.com/); Mazu doesn't yet promise strict semver (see [ROADMAP.md](ROADMAP.md) for what "1.0" would mean) — treat version bumps as "a meaningful batch of work shipped," not a compatibility contract.

## Unreleased

- Add `mazu doctor --json` for machine-readable diagnostics and applied fixes, with `data.ok` reporting failures without changing the existing exit code (#54).

- Add `mazu memory import` to restore or share memories from a JSON file with schema validation, exact duplicate skipping, `--global`, and `--dry-run` (#55).

- Stage memory and skills during checkpoint rollback and recover interrupted swaps on startup (#43).

- Add `mazu memory export` command (Markdown and JSON, `--output`, `--global`, `--include-archived`) for portable memory backups (#50).

- Stream Gemini replies in chat and on the web while keeping thought summaries separate from visible text (#45).

- Keep Word tables under their original headings when extracting DOCX text (#12).
- Added links to starter issues and version notes, a setup question template, and a release checklist (#23).
- Added an offline checkpoint quick start and fixed repository links in the PyPI description (#17, #19).
- Reject negative `--keep` and `--keep-checkpoints` values before pruning snapshots (#6).
- Prevent cyclic memory replacements (#3), clear stale embeddings after edits (#4), and reject invalid consolidation thresholds and negative archive ages (#9).
- Fixed `mazu bench run` appending a new trial to the same line as the previous result when resuming a JSONL file without a final newline (#1).
- Validate benchmark argument lists and environment objects before running trials (#10) and keep task and config labels out of temporary paths (#11).
- Preserve other branches’ checkpoint data when rolling back the current branch (#7).
- List untracked files before asking for rollback confirmation (#14).

- Show linked memories in `mazu memory why` when they fit the context budget (#8).
- Stop benchmark resume before scheduling trials when a config name is reused with a different model (#2).

## 0.26.0 — Mission / Goal Engine, Browser Eye, Web Tools, SQLite Mini-KG & -51% Token Slim-Down (2026-12-27)

- **Mission / Goal Engine & Autonomous Queue:**
  - Added `update_mission_plan` (live structured Task Tree saved to `.mazu/mission_state.json`, zero API cost), `review_changes` (independent cheap-tier adversarial Critic auditing uncommitted git diffs with `VERDICT: PASS|NEEDS_FIX` and `critic` usage logging), and zero-API `collect_delivery_summary`.
  - Added `mazu/agent/mission_queue.py` (`MissionQueueStore` in `.mazu/mission_queue.db` + `MissionQueueRunner`) to execute queued goals sequentially in the background with pre-mission git checkpoints, Verify-and-Heal, live stdout log streaming, and `mark_reverted()` rollback tracking.
- **Playwright Browser Eye & Read-Only Web Tools:**
  - Added `browser_inspect` (`mazu/tools/browser_tools.py`): launches headless Chromium (desktop/mobile viewports, `click`/`fill`/`wait`), collects JS console errors, uncaught page exceptions, and HTTP >=400 errors, and saves PNG screenshots under `.mazu/screenshots/` (gracefully degrades if Playwright is not installed).
  - Added read-only `web_search` (DuckDuckGo HTML with DuckDuckGo Lite + Wikipedia OpenSearch fallbacks) and `fetch_url` (HTML-to-text extractor, 512KB/12s bounds, strict SSRF/private-IP/redirect guard with TUN VPN fake-ip DNS compatibility).
- **Verify-and-Heal, Plan Mode & Unified Orchestration:**
  - Added Verify-and-Heal in `mazu run` (`--verify`, `--test-command`, `--rollback-on-fail`) with pre-run baseline checkpoints, self-healing retries (up to 3), and post-rollback `mistake` memory persistence.
  - Added read-only **Plan Mode** (`/plan` in `mazu chat`, `ToolRegistry.read_only_schemas()`, execution-layer blocking of destructive tools).
  - Unified Checkpoints (`create_checkpoint`, `list_checkpoints`, `rollback_checkpoint`), Verification (`verify_project`), Council (`ask_council`), Explore (`explore_approaches`), and Curator (`run_curator`) directly as agent tools (`mazu/tools/orchestration_tools.py`, excluded from inner `explore` branches to prevent recursion).
- **Code Intelligence, Hardening & Cost Optimization (-51% Startup Overhead):**
  - Added AST-powered `code_outline` (Python `ast` + JS/TS/Go/Rust parser), atomic multi-edit (`edits: [...]`) + pre-write Python `SyntaxError` guard in `edit_file`, read-only `search_files` (grep), bounded `read_file` (250 lines / 16KB) & `glob_files`, and `ToolLoopGuard` (25-round cap, 3-repeat error guard, 16KB head/tail `truncate_tool_output`).
  - Added unified `research_codebase` supporting 1 or up to 4 concurrent read-only cheap-tier sub-agents (`tasks=[...]`) via `ThreadPoolExecutor` with thread-safe caller-side SQLite usage flushing.
  - Slimmed base system prompt (`prompts.py`) and tool schemas (`-39.5%` schema tokens; `-51%` combined fixed startup overhead), capped proactive compaction at `64,000` tokens, and added zero-API **Live Workspace Snapshot** (`mazu/agent/workspace_snapshot.py`).
- **Code-Grounded Memory & Zero-API SQLite Mini-KG:**
  - Added additive `file_paths` and `git_commit` columns to `MemoryStore` with automatic path+commit linking in `remember` and zero-API `[stale: <file> changed|deleted]` warnings in `retrieval.py`.
  - Added self-cleaning `memory_edges` table (`shares_file`, `supersedes`) with active-only 1-hop graph expansion (`[linked]`) strictly within `CONTEXT_CHAR_BUDGET` (`$0` extra API cost).
- **DeepSeek V4 & Safety/Reliability Hardening:**
  - Added real `reasoning_effort` + `reasoning_content` echo on tool-call turns, DeepSeek V4 pricing (Peak/Off-Peak/cache), `DeepSeekProvider.get_balance()`, and 1M context window entries (`deepseek-flash`, `deepseek-v4-pro`).
  - Hardened shell denylist backstop, `run_skill` confirmation gate in `mazu run`, `SkillManager` path-traversal & pre-write `compile()` checks + live outcome counters, Curator credential cache isolation, interrupted checkpoint restore auto-recovery + `fork()` lock, and UTC `UsageStore` timestamps + `clear()`.

## Unreleased

- **Added `mazu bench run --workers N`** to run trials in parallel (trials are independent, so only wall-clock time changes; results are still appended one line per trial and the run stays resumable).
- **Added `mazu run --protect-tests`** (off by default, experimental): appends a rule to the system prompt telling the agent not to edit, delete, or weaken existing tests to make its change pass. Added because the first benchmark baseline showed an agent rewriting an existing test to fit its own fix. A first small trial (19/25 versus 10/15) did not hold up in a confirmation run judged by a rule fixed in advance (`bench/analysis_plan.md`): 24/35 versus 25/35 on the real-bug suite and 24/27 versus 27/27 on the new injected-bug suite. It stays off by default.
- **Added `bench/mutation_bugs`**: 9 one-line bugs injected into Mazu's own code, each proved fair by `--check`, plus the results write-up `bench/RESULTS.md`.
- **Fixed:** `mazu bench` pointed each trial's git config at the developer's real `~/.gitconfig`, so the project's own tests running inside a trial (`git config --global user.name Test`) rewrote the real git identity. Each trial now gets its own copy.
- `bench/compare_configs.py`: permutation test (shuffled within tasks) for comparing two configs in a results file.

## 0.25.2 — Fixed `mazu bench` crashing on Python 3.11

- **Fixed:** `mazu bench` removed each trial's cloned repository with `shutil.rmtree(..., onexc=...)`, a parameter that only exists from Python 3.12. On Python 3.11, the project's minimum supported version, every trial crashed at cleanup. It now uses `onerror` on 3.11 and `onexc` on 3.12+ (`mazu/bench/runner.py`), checked on 3.11.4 and 3.13.5 against read-only git object files. This affected 0.25.0 and 0.25.1. Found by the project's CI, which runs 3.11.
- Test only: the Anthropic model-list test now builds its `ModelInfo` with `model_construct`, so newer SDK releases that add required fields no longer break it.

## 0.25.1 — Documentation rewritten to match the current code

- **Documentation rewritten to match the current code:** `README.md` (also the PyPI description), `ARCHITECTURE.md`, `ROADMAP.md`, `SECURITY.md`, `CONTRIBUTING.md`, the VS Code design note, and the promo script. The README now states the first benchmark baseline and lists known limitations plainly (shell denylist and allowlist are not a sandbox, `run_skill` is not gated in `mazu run`, `restore` is not atomic, memory is not verified). No code changes; the PyPI description is now the rewritten README.

## 0.25.0 — `mazu bench`, full-spend cost tracking, `mazu chat --max-cost`

This release also includes everything listed under 0.24.2 below (0.24.2 was never published to PyPI on its own).

- `mazu run --max-cost` now includes compaction and final memory-extraction spend in its run and shared-budget totals. Added `mazu chat --max-cost` to cap estimated spend across the full chat session.
- `mazu chat` now prints a final session total that includes compaction and memory-extraction calls, and labels the per-call running total as main-chat-only.
- **Added `mazu bench`** -- a way to measure Mazu itself instead of guessing. `mazu bench run --suite tasks.json --configs configs.json --repeats N` replays a fixed task suite under one or more named configs (model, extra `mazu run` flags, env overrides), each trial in a fresh `git clone` with a throwaway HOME (the real `~/.mazu` is never touched; API-key config is copied in), and judges pass/fail with the task's own `verify_command`, never the agent's claim of success. Cost is read from that trial's own usage rows, so it is exactly the spend of that trial; unpriced models are flagged as a cost lower bound. Results are an append-only JSONL file, so an interrupted suite resumes; configs are interleaved per task/repeat so provider drift hits all configs alike. `mazu bench report <file>` prints pass rate with a Wilson 95% interval, mean/sd cost and cost per solved task, and says plainly that overlapping intervals are not evidence of a difference. Motivation: published run-to-run variance in agent benchmarks is 2-6 points and token use varies up to 30x on identical tasks, so single-run before/after comparisons are noise. 11 new tests (`tests/test_bench.py`).
- Corrected the `gpt-5` / `gpt-5-mini` rates in `mazu/llm/pricing.py` to the published figures ($1.25/$10 and $0.25/$2).
- Fixed: a missing Anthropic API key no longer escapes as a raw SDK `TypeError`; it is mapped to `MazuAuthError` (see 0.24.2 notes).

## 0.24.2 — Fixed a Windows-crashing thread-safety race in provider client construction

- **Fixed (found live while building mazu-windows):** `mazu/llm/client.py`'s `_PROVIDERS` dict is a module-level singleton shared across every thread in a process — mazu-windows runs Chat/Run/Explore/Council/Curator/model-listing each on its own `QThread`, and mazu-web runs each chat/run/explore/council session on its own background thread too (`mazu_web/chat_session.py`/`task_session.py`), all calling into the same Provider instances. Every provider's `_get_client()` (`anthropic_provider.py`, `gemini_provider.py`, `openai_compatible.py` shared by OpenAI/DeepSeek/local) lazily built its SDK client with a plain check-then-act `if self._client is None: self._client = ...` — if two threads made their first call to the same provider at nearly the same moment, both could see `None` and both construct a client concurrently. Reproduced live as a native Windows crash (`0xc0000374`, heap corruption) with multiple threads stuck simultaneously inside `ssl.create_default_context()` during concurrent SDK client construction. Fixed with standard double-checked locking, factored once into `Provider._get_or_create_client()` (`mazu/llm/providers/base.py`) and reused by all four providers rather than reimplemented per-provider. After the first successful construction, later calls are unaffected (just a safe attribute read), so this only ever mattered for the very first call to a given provider — which is why it was intermittent rather than constant.
- 5 new regression tests (`tests/test_provider_client_thread_safety.py`) hammering each provider's `_get_client()` with 32 concurrent threads on a fresh instance, asserting exactly one client object is ever built.
- **Fixed:** a missing Anthropic API key no longer surfaces as a raw SDK `TypeError` ("Could not resolve authentication method") at request time, which nothing mapped -- UIs that only catch `MazuAPIError` (mazu-web chat, mazu-windows) could freeze instead of showing an error. `classify_sdk_error()` now maps exactly that error to `MazuAuthError`; any other `TypeError` still propagates unchanged. The client is still built with `api_key=None` so the SDK's other credential sources (e.g. `ANTHROPIC_AUTH_TOKEN`) keep working. 2 new tests (`tests/test_missing_api_key_error_mapping.py`).

## 0.24.1 — `mazu run --dry-run` no longer makes real memory/skill writes or a real billed call

- **Fixed (found live, via a dedicated CLI audit following the 0.24.0 mazu-web audit):** `--dry-run`'s own help text and report header ("nothing was actually changed") were contradicted by four real code paths that had no `dry_run` concept at all, unlike `write_file`/`edit_file`/`run_shell`, which already did:
  - `remember` (`mazu/tools/memory_tools.py`) made a real, permanent `memory.db` write.
  - `save_skill` (`mazu/tools/skill_tools.py`) wrote a real skill file to disk.
  - `run_skill` (marked `destructive=True`) **executed arbitrary previously-saved Python for real**.
  - The end-of-session memory extraction (`mazu/agent/session.py`'s `finalize_session`, called unconditionally from `mazu/agent/autonomous.py`'s `finally` block) made a real, billed LLM call and inserted its results, regardless of `--dry-run`.
  
  All four now respect `dry_run` (threaded through `mazu/agent/registry_factory.py`'s `build_registry()`, already the single seam `mazu run`/`mazu-web`'s Run tab both go through), reporting `[dry-run] Would ...` instead of acting, and `finalize_session(dry_run=True)` skips extraction entirely rather than making the call and discarding it. Verified live: a real dry-run task that called `remember` correctly logged `[dry-run] Would remember (this project): ...` in the action log, with `memory.db` confirmed empty afterward and "Memories saved: 0" in the report — before the fix, this same task would have written a real row.
- 7 new regression tests (`tests/test_dry_run_memory_and_skills.py`), including one exercising the exact `build_registry()` seam `mazu run` itself uses.

## 0.24.0 — Multi-modal chat, reasoning effort, live model discovery, and a decorative-UI audit across mazu-web

- **Added:** image and document input for chat. Anthropic/OpenAI/Gemini providers now convert image content blocks to their own native format (`mazu/llm/providers/*_provider.py`); a new `mazu/files/document_extract.py` extracts plain text from `.docx`/`.pdf`/`.xlsx`/`.pptx` (python-docx/pypdf/openpyxl/python-pptx, new optional `mazu[documents]` extra) so any provider can read an attached file uniformly, with no native per-provider document block needed. Wired end-to-end through `mazu-web`'s chat (attach button, size/type validation, extraction-before-send).
- **Added:** reasoning effort control (`low`/`medium`/`high`) for providers that support it — Anthropic (`thinking`/`output_config`), OpenAI's o-series/gpt-5 reasoning models, and Gemini's `ThinkingConfig`. `Provider.supports_reasoning_effort` (per-provider) and the new, finer-grained `Provider.supports_reasoning_effort_for(model_name)` (per-model, currently only OpenAI needs the distinction — a non-reasoning model like `gpt-4o` doesn't accept it) drive both real request behavior and `mazu-web`'s UI, which now disables the effort control instead of silently accepting a value the provider ignores.
- **Added:** live, real-API-backed model discovery — `Provider.list_models()` per provider, `mazu.llm.client.list_models(provider_name)`, surfaced in `mazu-web` as a live model picker (Chat's model chip, Explore's multi-model picker) instead of a single hardcoded default per provider.
- **Added:** best-effort vision-capability signal (`Provider.supports_vision_for(model_name)`) so `mazu-web`'s chat can warn before sending an image to a model that can't see it, instead of only surfacing the provider's own rejection after the fact.
- **Added:** `mazu/runs/detect_test_command.py` — best-effort, read-only detection of a project's test command (pytest/npm/go/cargo/maven/gradle markers, venv-aware), used to pre-fill Explore's optional "Test command" field as a suggestion, never auto-applied.
- **Fixed (found live):** a failed chat turn (e.g. an image sent to a model that can't accept it) used to permanently poison every later message in the same session with a repeated error — the just-appended user message was never rolled back from the in-memory context on failure. Both `mazu chat` and `mazu-web`'s chat now snapshot-and-restore the message list around a failed turn; the full original conversation (including the failed attempt) remains durably saved via `ChatStore` regardless.
- **Fixed (found live, Windows):** `run_shell` could hang indefinitely past its own configured timeout on a piped command (`a | b`) — `subprocess.run`'s timeout doesn't guarantee killing every stage of a pipeline on Windows. Replaced with `Popen` + explicit `communicate(timeout=...)` and a forceful whole-process-tree kill (`taskkill /F /T` on Windows, `killpg` on POSIX) on timeout.
- **Fixed:** `default_model` (and the other config-injected env vars) could go stale after an API key rotation in a long-running process (`mazu-web`) — `load_config()` only injected a value into `os.environ` if the var was empty, so a process that had already injected an old key never picked up a new one. Now tracks what it injected itself and refreshes it, while still deferring to a genuinely externally-set env var.
- **Fixed:** per-message and cumulative cost display no longer goes silent for a model with no pricing-table entry (`mazu/llm/pricing.py`) — both `mazu chat` and `mazu-web` now say "cost unknown for this model" instead of just omitting the cost figure, which used to look identical to a working, zero-cost estimate.
- **Fixed:** `Provider.list_models()` raised a raw SDK error (instead of a clean one) when called with no API key configured; now raises `MazuAuthError` up front, matching every other auth-related failure path.
- A decorative-UI audit across `mazu-web` found and fixed 11 real cases where a control implied backend behavior that didn't actually happen (or happened differently than shown): a session's model selector not applying until a brand-new chat; the reasoning-effort control staying "active" for providers/models that silently ignore it; `--max-cost` being silently unenforced (Run/Explore/Council/Curator alike) for any model missing pricing data, with no warning anywhere; a rejected API key still becoming the default model on `mazu-web`'s setup form; resuming a chat session reverting to its first-ever model instead of whichever one it was last using (fixed at the `mazu/chat/store.py` layer, so both `mazu chat --resume` and `mazu-web` benefit); `mazu doctor --live` never actually exercising Curator's separate API key; Memory's "pin" not being a true guarantee against the context injection's character budget (`build_context_block`/`explain_retrieval` now share one code path, so `mazu memory why` can never claim something is included when a real injection would have cut it); a rollback confirmation that didn't mention skills are wiped too; and light format validation on `council_models`/`council_lead` config values. See `mazu-web`'s own changes for the UI-facing half of each fix.
- Test suite grew to 1068 tests (from 970+), still zero API cost by default.

## 0.23.0 — Persistent chat history, cross-provider cache accounting fixes, and an experimental memory belief-shadow system

- **Added:** persistent chat history (`mazu/chat/store.py`'s `ChatStore`) — every `mazu chat` message is now saved to `.mazu/chat_history.db` independent of in-memory context compaction, backing `mazu chat --list`/`--resume` and mirrored in `mazu-web`'s own chat session.
- **Fixed:** a real cross-provider cost double-counting bug — OpenAI-compatible providers (OpenAI, DeepSeek) report `prompt_tokens` *inclusive* of cached tokens, unlike Anthropic's exclusive `input_tokens`; naively combining them with the discounted cache rate overcharged cached tokens twice. New `extract_cost_tokens()` (`mazu/llm/client.py`) is now the single source of truth for cost math, threaded through every real cost-logging call site (chat, run, council, curator, memory extraction, compaction).
- **Fixed (found live, real Anthropic API):** the previous flat `MAX_TOKENS = 4096` cap applied to every Anthropic model regardless of its real output capacity. Raising it naively above 21,333 broke Anthropic outright — `mazu run`/`mazu explore` call Anthropic exclusively through the non-streaming API, and the SDK refuses any non-streaming request whose `max_tokens` implies more than 10 minutes of possible generation. Replaced with a per-model table (`mazu/llm/capabilities.py`'s `MAX_OUTPUT_TOKENS`) kept safely under that ceiling.
- **Fixed (found live, real Gemini API):** Gemini's `usage_metadata.cached_content_token_count` was previously never read, so Gemini always looked like it never benefited from caching. Now surfaced, with a related cost-math fix: Gemini's `input_tokens` field shares Anthropic's field *name* but OpenAI's *inclusive* semantics, which would have double-counted cached tokens once exposed naively.
- **Fixed:** a real thread-safety race in `UsageStore`'s first-time schema migration — multiple `mazu explore` branches constructing a `UsageStore` against the same brand-new database file concurrently could both attempt the same `ALTER TABLE` and crash with "duplicate column name". Serialized via the same file-lock primitive checkpoints already use.
- **Added (experimental, observation-only):** a memory belief-shadow system — the first step toward Mazu eventually knowing when a remembered fact is no longer true. Two SHADOW-MODE logs (`.mazu/belief_shadow.db`), both read-only with respect to `memory.db`:
  - An auto-extraction shadow log: when a newly extracted memory is lexically close to (but not an exact/fuzzy duplicate of) an existing one, a cheap classifier judges the relationship (unrelated/duplicate/refinement/replacement/contradiction/temporary_state) and logs what it *would* do, bounded to 5 classifier calls per session/compaction event.
  - An explicit-action shadow log, at zero extra API cost: every real `remember`/`supersede` call the agent makes on its own is logged too — a supersede's relationship is already known from the agent's own action, so no classifier call is needed.
  - New `mazu memory-belief stats`/`review` commands for read-only inspection. Nothing is ever applied automatically; this exists purely to gather real evidence before any automatic memory correction is considered, and real observed decisions are still well below the sample size needed to evaluate that.
- Live-tested head-to-head across Anthropic, OpenAI, and DeepSeek (real, full generations on real coding tasks — not just authentication checks) via `mazu explore`, which is what surfaced the Anthropic and Gemini bugs above before they could ship silently broken.

## 0.22.0 — Mazu Curator: an autonomous, self-directed maintenance process for Mazu's own state

- **Added:** `mazu curator` — an opt-in, fully autonomous background process that reviews and maintains Mazu's own accumulated state on a project (memory, skills, run/checkpoint history, usage, config, council roster, action log) using its **own, completely separate API key**, never the main model's. If Curator isn't configured (`mazu curator setup`, or `mazu config set curator_api_key`/`curator_model`), it's **100% inert** — `mazu curator run` makes zero API calls and writes zero files, verified by a dedicated test.
- **Added:** `mazu curator setup|status|run|log|report|undo|enable|disable`. `run` supports `--area NAME` (repeatable), `--full` (ignore watermarks), `--dry-run` (preview, nothing applied), `--max-cost`, `--max-rounds`, `--verbose`, `--json`. Each invocation first does a **zero-API-cost eligibility sweep** per area (stale/duplicate counts for memory, failure rates for skills, etc.) and only spends money on areas with a real signal that are past their minimum re-check interval — a second `mazu curator run` moments later costs $0 and makes no API call, confirmed by test.
- **Four areas implemented**, each with its own restricted tool set and task prompt:
  - **memory** — archive stale/duplicate memories, edit/refine wording, pin/unpin, supersede outdated decisions.
  - **skills** — archive/rewrite failing skills (using real `run_skill` success/failure history already recorded in the action log — no new tracking mechanism needed), merge near-duplicates, improve descriptions.
  - **housekeeping** — read-only analysis of run history, abandoned git branches (checkpointed but never returned to), recurring tool-call patterns, and API spend, plus a hard-allowlisted `set_config` (only `default_model`/`router_suggestions`/`council_models`/`council_lead` — never any `*_api_key`, and never Curator's own `curator_*` keys, so a pass can't escalate its own authority).
  - **conflicts** — finds pairs of memories that are related-but-not-duplicate (a lexical-similarity band distinct from `mazu memory consolidate`'s exact-duplicate threshold) and judges each as a real contradiction, a refinement, or unrelated, resolving genuine contradictions via `supersede`/`edit`. Recorded in a new lightweight `memory_conflicts` table (two ids + a rationale) — deliberately not a graph database, per an earlier design discussion about keeping this local-first and dependency-free.
- **Hard, non-negotiable exclusions, enforced by construction, not just the system prompt:** Curator can never permanently delete anything (`CURATOR_FORBIDDEN_TOOLS` — `write_file`, `edit_file`, `run_shell`, `run_skill`, and `remember`, the last because it makes a real OpenAI-billed embedding call on *your* key when semantic memory is on — are asserted absent from every area's tool registry, checked by a dedicated test that treats this as the single most important test in the feature); never touches the user's actual project source; never `git push`s or publishes anything. Every mutating action is reversible (archive/supersede/edit, never delete) and logged with a required `rationale` plus a reversal hint to a permanent diary (`mazu curator log`/`report`), which `mazu curator undo <log_id>` can act on directly for memory/skill archive/pin actions.
- **Fixed (found and fixed as part of this work, not shipped broken):** `AnthropicProvider._get_client()` read its own `api_key_env` setting only to sanity-check it was ASCII, then constructed the SDK client with no `api_key=` argument at all — silently falling back to whatever `ANTHROPIC_API_KEY` happened to be, ignoring `api_key_env` entirely. This would have completely broken Curator's core promise (a separate key that's structurally isolated from the main one) — a Curator retargeted at its own env var would have silently kept billing the user's own key. One-line fix, covered by 5 new regression tests including the decisive proof: with only Curator's key set, `mazu chat` still correctly fails with "no API key found." Also fixed: `SkillManager.save()` used to reset `usage_count`/`created_at` to 0/now on every save, which would have destroyed a skill's own success-history evidence the instant Curator rewrote it to fix a bug — `save()` now merges over any existing `meta.json` instead of overwriting it.
- Council's model roster (previously pure hardcoded CLI defaults) can now be set persistently via `mazu config set council_models ...`/`council_lead ...`, read as the default the next time `mazu council` runs with no `--models`/`--lead` — the same mechanism Curator's `housekeeping` area uses to tune it based on real evidence.
- 110+ new tests across the feature (config isolation, client isolation, restricted-registry enforcement, orchestrator watermark/eligibility behavior, all four areas' stubbed end-to-end passes, skills meta-preservation, config allowlist enforcement, abandoned-branch detection against a real git repo, conflict pairing, a same-area concurrency-race regression test) — full suite green.
- **Fixed (found live, with real API keys across all three cloud providers — Anthropic, OpenAI, DeepSeek — not just stubbed tests):**
  - **A real cross-process race**: two concurrent `mazu curator run` invocations on the same area could both pass the eligibility/watermark check before either advanced it, both spending real money redundantly on the same work (never caused data loss — every mutation stays reversible regardless — but wasted real API calls). Fixed with the same `filelock`-backed `ReentrantFileLock` primitive `mazu/checkpoint/lock.py` already uses for the identical class of bug in checkpoints, held per-area across the whole eligibility-check-through-watermark-advance sequence. Reproduced live with two real concurrent processes before the fix (both did real paid work), and again after (only one does; the other cleanly reports "another curator process is already working on this area").
  - **A real, live-caught skill-corruption bug**: when the skills area's `write_skill` tool received a complete standalone script (including its own `if __name__ == "__main__":` guard) instead of just the `def run(...)` function body — a real DeepSeek response did exactly this while fixing a genuine typo bug in a test skill — `SkillManager.save()` wrapped it a second time in `SKILL_TEMPLATE`, producing a file where the guard appears twice. Both copies executed on every invocation: the first correctly answered from real stdin, the second then re-read (now-exhausted) stdin, got `{}`, and crashed — so a skill with an entirely correct logical fix was still broken on every real call. `SkillManager.save()` now rejects `code` containing `__name__ == "__main__"` with a clear error instead of silently producing this. Reproduced live (confirmed the corrupted skill crashed on real execution), fixed, then reproduced the exact same live scenario again — the model self-corrected on the next attempt and the resulting skill genuinely ran correctly (`10` for `double(5)`, no error). This fix also protects the main chat/run agent's own `save_skill` tool, which shares the same `SkillManager.save()` path.
  - **A real diary mis-attribution bug**: `make_curator_memory_tools`/`make_curator_config_tools` each hardcoded their own module-level `area` string ("memory"/"config") into every `curator_log` entry they wrote, regardless of which orchestrator area actually invoked them. Both factories are deliberately reused by other areas (memory's tools by `conflicts`, so a real contradiction can actually be resolved via edit/supersede/archive and not just recorded; config's tools always run under `housekeeping`) — so a real resolution made during a `conflicts` pass, or a real config change made during a `housekeeping` pass, was silently logged under the wrong area. Caught live: a genuine `supersede_memory` call resolving a real AWS-vs-GCP contradiction during a `conflicts` pass showed up under `mazu curator log --area memory` instead of `--area conflicts`, and was invisible to (undercounted in) that run's own "N decision(s)" summary. Both factories now take the calling area explicitly as a parameter instead of hardcoding it; the run-level `mazu curator report`/`status` also now says `completed_with_errors` (a new, related fix) instead of always `completed` when an area genuinely errors, so a real API/tool failure is visible at a glance instead of buried in one area's `skipped_reason`. Reproduced live before the fix (real mis-tagged entry), reproduced the same live scenario again after (new entries correctly tagged `conflicts`, none leaked into `memory`).
- **Live-verified end-to-end** across a full day of real-API testing (all three cloud providers, ~$0.50 total real spend): messy/realistic 20+ item memory and skill datasets, 10+ sequential runs with no crashes or state corruption, real concurrent-process races (before and after the fix above, including a real CLI process racing a real `mazu-web`-triggered run against the same project — the file lock serializes correctly across both interfaces, not just within one), a real tiny `--max-cost` budget cutoff (confirmed the run completes cleanly rather than crashing mid-round), a real `--max-rounds` cutoff (same), non-ASCII content end to end (Azerbaijani/Turkish/Russian + emoji memories archived, listed, and unarchived with content byte-for-byte intact), an unknown provider name and a nonexistent model name against a real provider endpoint (both fail with a clear message, no crash), a real abandoned git branch (created via real `git`/checkpoint operations, correctly detected and correctly *not* over-flagged when too recent), and a direct adversarial attempt (bypassing the model entirely) to make `set_config` accept `curator_api_key`/`curator_model`/any `*_api_key` — rejected at the code level in every case, real config untouched. Also live-verified through `mazu-web`'s actual browser UI (real button clicks, not just API calls): toggling enable/disable, running each area via its checkbox, setting/unsetting `curator_*` config keys through the Config tab's own form, and streaming a real run to completion.
- **Fixed (found live via mazu-web specifically):** every numeric request-body field across the web API (`max_cost`, `max_steps`, `max_rounds`, `checkpoint_every`, `keep_checkpoints`, `approaches`, `threshold`, `days`) reached a bare `int()`/`float()` call — several of them *inside* a background-task factory lambda passed to `_start_task` — so a non-numeric value (e.g. a malformed client request) surfaced as a generic Flask 500 HTML page instead of a clean error. Never crashed the server or left the shared busy-lock stuck (`_start_task` already releases it on any factory exception), but confusing for an API caller. All eight call sites (`/api/run`, `/api/explore`, `/api/council`, `/api/curator/run`, `/api/memory/stale/archive`, `/api/memory/consolidate`, `/api/checkpoints/prune`) now validate through one shared helper, returning a clean `400 {"error": "<field> must be a number"}` instead. Reproduced live before and after the fix on three of the endpoints.
- **Fixed:** `record_conflict` (the `conflicts` area's tool) never validated that the two memory ids it was given actually existed. `find_related_memory_pairs`, its own read-only companion tool, only ever surfaces pairs of genuinely existing active memories, so a well-behaved model following the intended workflow can't trigger this in practice — but nothing structurally stopped a stray or hallucinated id from being recorded, which would have left `memory_conflicts` with a dangling reference that could confuse a later `resolve_conflict` or `mazu curator conflicts` listing. Now validated up front, same pattern the memory area's `supersede_memory` already uses.
- One real, non-bug observation from live testing worth knowing: a cheaper/weaker configured model (`openai:gpt-4o-mini`) once made a semantically questionable `supersede_skill` call (merging two unrelated skills) — the *system* behaved correctly throughout (reversible, logged with rationale, undoable), but Curator's decision quality is only as good as whatever model it's pointed at; a stronger model is worth the small extra cost for anything beyond the cheapest maintenance passes.

### Memory staleness detection: `mazu memory stale` / `mazu memory unarchive`

- **Added:** `mazu memory stale [--days N] [--global]` lists active memories that haven't been retrieved into a real session's context in at least `--days` days (default 30) — a candidate list for a human to review, not an automatic judgment that something is wrong. Pinned memories and the most-recent 3 `mistake`-category memories are never flagged, since `build_context_block()` always injects both regardless of query relevance, so their `last_used_at` is never a meaningful staleness signal. A memory younger than `--days` is never flagged even if never retrieved — it simply hasn't had a fair chance yet.
- **Added:** `mazu memory stale --auto` archives every listed candidate immediately instead of just printing them, for hands-off cleanup. Archiving is **reversible, not a delete** — a new `archived` column (separate from the existing `superseded_by`) marks a memory as retired due to staleness with no specific replacement; archived memories are excluded from `search()`/`list`/context injection/`pinned()`/`all_active()` exactly like superseded ones, but can be restored with the new `mazu memory unarchive <id>` command. `mazu memory forget <id>` (a real, permanent delete) is unaffected and still available for anyone who wants outright removal instead.
- **Added:** `mazu memory stats` now reports an `archived` count alongside `active`/`superseded`/`pinned`.
- This intentionally supports both workflows the user asked for: **manual** (`mazu memory stale` lists candidates, nothing changes until you act — `unarchive`, `forget`, or leave as-is) and **auto** (`mazu memory stale --auto` archives on the spot). Neither path ever performs an irreversible delete on its own — archiving was chosen specifically because staleness is a heuristic guess, not a certainty, and a heuristic should never be allowed to permanently destroy data.
- New `archived` column + migration, `MemoryStore.archive()`/`unarchive()`, `mazu/memory/staleness.py` (`find_stale_candidates`/`apply_archival`), and the two new CLI commands (9 dedicated staleness tests + 6 new store tests + 9 new CLI tests), live-verified against a real scratch project end-to-end (`stale` list → `stale --auto` archive → `stats` reflecting the archived count → `unarchive` restoring it → `list` showing it active again).

## 0.21.2 — `mazu setup` offers to install a missing provider package before asking for the key

- **Fixed:** a real gap caught via live testing on a fresh `pip install mazu` (no extras) -- choosing `deepseek`/`openai`/`gemini` in `mazu setup` saved a real, valid key, then immediately failed live verification with an unrelated-looking "The openai package isn't installed" error. The key itself was never the problem; the wizard just never checked for the provider's client library before asking for the key. `mazu setup` now checks whether the provider's client library is importable right after picking a provider, *before* prompting for the key, and offers to `pip install mazu[<extra>]` on the spot if it's missing. `anthropic` is unaffected (it's a core dependency, installed unconditionally). Declining the install still saves the key -- setup doesn't block on it, just can't verify until the package is there.

## 0.21.1 — Fix `mazu doctor` false "no API key set" for keys saved via `mazu setup`/`config set`

- **Fixed:** a real bug caught via live testing on a fresh install -- `mazu doctor` (and `mazu doctor --live`) reported "no provider has a key set" and FAILed even immediately after `mazu chat` had just worked correctly against a key saved via `mazu setup`. Root cause: `ensure_api_key()`/`default_model()` (every real code path) call `load_config()` first, which injects any `mazu config set`/`mazu setup`-saved key from `~/.mazu/config.toml` into the environment (only if the env var isn't already set) -- but `check_api_keys()` (doctor's underlying check) never called `load_config()`, so it only ever saw literal environment variables, never config-file-stored keys. `mazu doctor` now calls `load_config()` first too, matching every other real resolution path.

## 0.21.0 — `mazu explore --auto-models`: fill --models from the router's own history

- **Added:** `mazu explore TASK --approaches N --auto-models` -- picks the N models to compare automatically instead of requiring `--models` to be typed out by hand. Ranks candidates by this project's own router history for the task's (locally classified) type -- same win-rate-desc/cost-asc ordering `mazu router stats` already prints -- and tops up any remaining slots with one model per other available provider (detected the same way `mazu run`'s default-model auto-detection already works). Mutually exclusive with `--models`; fails with a clear error (not a silently repeated model) if fewer than N distinct models can be found, telling you to add provider keys, build more history first, or fall back to `--models`.
- This is the router closing its own loop one step further: `mazu explore` produces the history, `mazu router stats`/the passive `mazu run`/`mazu chat` suggestions surface it, and now `--auto-models` lets a *later* `mazu explore` comparison consume that same history to decide what to compare next, without the user needing to remember or retype which models have done well here before.
- **Fixed (caught by this addendum's own tests before shipping):** the first draft of the provider-topping-up logic double-prefixed the provider name (`deepseek:deepseek:deepseek-chat`) because `_PROVIDER_DEFAULT_MODELS`'s values already include the `provider:` prefix -- caught immediately by `test_cli_auto_models_wires_the_picked_list_into_run_explore` before this ever reached a real run.

## 0.20.0 — Learning model router: suggestions from your own project's `mazu explore` history

- **Added:** every `mazu explore` branch outcome (model, a local zero-cost task-type classification, cost via the existing `UsageStore`, and whether `--test-command` passed) is now persisted to the project's `.mazu/runs.db` instead of being discarded once the report prints. Two new nullable columns (`explore_group_id`, `test_passed`) added via the same additive-migration pattern as the existing lineage columns — raw facts only, never a stored "won" boolean, so ranking stays recomputable rather than frozen into history.
- **Added:** `mazu run`/`mazu chat`, when called with no `--model` and at least 3 matching data points exist in this project's history for a task of the same (locally classified) type, print a passive, clearly-labeled suggestion — e.g. `[router] DeepSeek has won most bug-fix explorations here (2/2, avg $0.0045) — consider --model deepseek:deepseek-chat.` followed by an explicit "never applied automatically" line. The suggestion is **only ever printed** — `model=None` is never reassigned anywhere in the router code path, and this is covered by a dedicated regression test that captures the real kwarg passed into `run_autonomous` and asserts it stays `None` even with strong seeded history pointing elsewhere.
- **Added:** `mazu router stats [--task-type ...] [--json]` — shows win rate, test-pass rate, and average cost per model, so the data behind any suggestion is always inspectable, never a black box.
- **Added:** `mazu config set router_suggestions false` to silence the suggestion print entirely (e.g. for scripting/CI use).
- Task-type classification (`bugfix`/`feature`/`refactor`/`test`/`docs`/`general`) is a deliberately simple, local, English-only keyword heuristic — not an LLM call, so a plain `mazu run`/`mazu chat` never pays extra latency or cost just to maybe print a suggestion. Project-scoped only, matching `RunStore`'s existing scope — never cross-project.
- **Live-verified** against real Anthropic and DeepSeek keys: ran multiple real `mazu explore` sessions against a scratch project, confirmed `mazu router stats` showed correct win-rate/cost aggregation matching `mazu runs`/`mazu usage` for the same session ids, and confirmed a plain `mazu run` (no `--model`) against matching history printed a real, correctly-labeled suggestion without altering which model actually ran.
- **Fixed (caught during live verification, not shipped broken):** each `mazu explore` branch runs in its own isolated `git worktree` with its own `.mazu/runs.db`, but router suggestions/stats are read from the *origin* project's own `.mazu/runs.db` — which never saw those rows, so `mazu router stats` silently showed "no history" even right after a real, successful explore run. Fixed by mirroring a summary row (including real final step/checkpoint counts, not just schema defaults) back into the origin project's `RunStore` after each explore run completes.

## 0.19.0 — `mazu explore`: parallel branch exploration, plus a real cross-process checkpoint race fixed

- **Added:** `mazu explore TASK --approaches N --models a,b,...` — forks N branches from one checkpoint into real, isolated `git worktree`s and runs the same task on each with a different model in parallel, then prints a ranked comparison (by test pass/fail if `--test-command` is given, otherwise by estimated cost). Nothing is ever auto-merged or auto-adopted — every branch's `cd <worktree>` (and, if you want it back in the main repo, `git worktree remove ... && git checkout ...`) is printed for you to run yourself. Strictly opt-in: never triggered by `mazu run`/`mazu chat`. `--allow-shell` is forced on for every branch (an unattended parallel branch can't answer an interactive confirmation prompt) and this is disclosed loudly every run, not buried in a flag. `--approaches` is hard-capped at 5 so a typo can't turn into an accidental large bill; `--max-cost` is shared across all branches via the same thread-safe tracker `mazu council` already uses, so one expensive branch can cut its siblings short.
- **Live-verified** against real Anthropic, DeepSeek, and OpenAI keys: real parallel 2-way and 3-way runs, each branch's file changes confirmed correct and isolated from the others and from the original working tree, `--test-command` correctly ran `pytest` per branch and ranked a passing branch above a cheaper failing one, and a tiny `--max-cost` correctly cut both branches short. One real bug found and fixed during this verification: a brand-new project with no checkpoint yet had nothing for `explore` to fork from — it now auto-creates a baseline checkpoint instead of requiring a separate manual step first.
- **Fixed:** a real cross-process race in checkpoint creation, caught live via CI (not just reasoned about) — two concurrent `mazu` processes committing to the same project could each read a stale index state and produce colliding or lost checkpoints. Two hand-rolled lock implementations (OS byte-range locks, then a directory+PID-staleness scheme) both looked correct and passed most local runs but were proven unreliable under real contention through extensive reproduction; replaced with `filelock`, the same small, widely-used library pip/virtualenv/tox rely on. Verified with 40/40 clean runs of a real two-process stress test.

## 0.18.0 — Local model support (LM Studio, Ollama, any OpenAI-compatible server)

- **Added:** a fifth provider, `local:<model-name>` — points Mazu at any OpenAI-compatible chat completions server running on your own machine (LM Studio, Ollama, llama.cpp's server), with no API key, no cloud egress, and no per-token cost. Reuses the same `openai` package as the `openai`/`deepseek` providers, so no new install extra is needed. Ollama-style multi-colon model tags work unchanged (`local:llama3.1:8b`).
- **Added:** `mazu config set local_base_url <url>` (and the `MAZU_LOCAL_BASE_URL` env var, which wins over the config value) to point at something other than LM Studio's default `http://localhost:1234/v1` — e.g. Ollama's `http://localhost:11434/v1`.
- **Added:** a new `requires_api_key` attribute on the `Provider` base class, so `config.ensure_api_key()` can skip its mandatory-key check for a provider that genuinely needs none, without hardcoding any provider name.
- `local` is deliberately excluded from provider auto-detection — a reachable local server is never enough on its own to make Mazu silently switch to it; it must always be chosen explicitly via `--model`, `MAZU_MODEL`, or `mazu config set default_model`.
- Live-verified end-to-end against a real running LM Studio instance (`qwen/qwen3.5-9b`): `mazu run --model local:qwen/qwen3.5-9b "..."` completed a full autonomous tool-use round-trip (file creation, checkpointing) with no auth errors.
- Context window and pricing correctly show as unknown (`?`) in `mazu models` for local models — genuinely unknowable for an arbitrary user-loaded model, not fabricated as `$0`.

## 0.17.0 — Detect long-running server commands before they block `run_shell`

- **Added:** `run_shell` now recognizes commands that start a long-running dev server/process that never exits on its own (`flask run`, `npm run dev`/`start`, `yarn dev`/`start`, bare `vite`, `next dev`, `uvicorn`/`gunicorn`, `python -m http.server`, `manage.py runserver`, `rails server`) and refuses to run them, returning an immediate, clear message instead of blocking for the full timeout. Found via a real live session: the model tried `python app.py` to "test" a Flask site it had just built, which blocked until the user manually interrupted the whole `mazu chat` process with Ctrl+C.
- **Added:** for the common case that motivated this — a bare `python <file>.py` invocation, which gives no hint on the command line itself about what the script does — `run_shell` also peeks at the target script's own source for well-known server-starting calls (`app.run(`, `.run(host=`, `.run(debug=`, `serve_forever(`, `uvicorn.run(`) before running it. Deliberately narrow signatures (not a bare `.run(` search) to avoid false-positiving on legitimate scripts that happen to call `subprocess.run(...)` or similar.
- Compound commands (`cd sub && python app.py`) and scripts with extra arguments are intentionally not source-inspected — an accepted false negative, since reliably parsing an arbitrary shell command for its target file isn't worth the complexity; these still fall through to the existing timeout behavior, unchanged from before.

## 0.16.2 — Fix Windows subprocess crashes on non-ASCII output

- **Fixed:** a real bug found via live testing, observed twice independently (once with an emoji in a generated print statement, once with a Turkish/Azerbaijani letter in a saved skill) — on Windows, a subprocess spawned by `run_shell` or a saved skill defaults to the console's legacy codepage for its own stdout, not UTF-8, so printing non-ASCII text crashed the *subprocess itself* with `UnicodeEncodeError`. The model would then have to notice and fix this in an extra round, wasting a step and tokens every time. Both `mazu/tools/shell.py::run_shell` and `mazu/skills/manager.py::SkillManager.run` now set `PYTHONIOENCODING=utf-8`/`PYTHONUTF8=1` for the subprocess environment, and capture stdout/stderr with explicit `encoding="utf-8", errors="replace"` (previously relied on `text=True`'s locale-dependent decoding).

## 0.16.1 — Fix misleading `mazu timeline` message

- **Fixed:** a real bug found via live testing (a real `mazu run --allow-shell` session), not a hypothetical one — `mazu timeline` printed "(first checkpoint — nothing to compare against)" for *any* checkpoint with no changed files, even when it had a real parent and that round simply didn't touch any tracked file (e.g. a read-only/inspection-only tool round). Now distinguishes "true root, nothing to diff against" from "a real predecessor exists, but nothing changed this round" — confirmed live: an 8-checkpoint autonomous run showed steps 7 and 8 as false "first checkpoints" before this fix.

## 0.16.0 — Machine-readable output (`--json`)

- **Added:** `--json` on the five read-oriented commands ROADMAP's Phase M names as what an integration would actually call: `mazu timeline`, `mazu memory list`, `mazu log`/`mazu log show`, `mazu runs`, `mazu models`. Every payload is wrapped in a versioned envelope (`{"schema_version": 1, "mazu_version": ..., "data": ...}`) via a new small `mazu/output.py` module, so a consumer can check compatibility instead of silently misparsing a future change.
- **Added:** `mazu runs --json` is the first time the run-lineage columns added for branching checkpoints (`origin_checkpoint_id`, `parent_run_id`, `branch_name`) become visible through the CLI in any form — the text output never printed them.
- **Fixed (caught during implementation, not shipped):** the initial plan assumed `mazu memory list`'s underlying query never selects the `embedding` column; it does (`SELECT *`). Explicitly excluded it from `--json` output rather than leaking an internal representation detail, verified live before merging.
- **Note:** structured (non-`--stat`) diff data for `mazu checkpoint diff`/`compare`/`preview_rollback` remains deliberately deferred — a separate, later piece of work per ROADMAP's own scoping.

## 0.15.0 — Cost-efficiency hardening + crash-safe writes

- **Added:** multi-breakpoint Anthropic prompt caching — the tool schema list and the last message of the conversation now get `cache_control` breakpoints too, not just the system prompt. Live-verified against a real multi-step `mazu run`: after the first step, each subsequent step showed only ~2 fresh input tokens with 3,900+ read from cache, instead of re-processing the whole growing tool/message set every step. `run_forced_tool` (used by memory extraction and context compaction) also gained system-prompt caching, which it was previously missing entirely.
- **Added:** `openai:gpt-4o`, `openai:gpt-4o-mini`, and `gemini:gemini-2.0-flash` to the pricing table — `--max-cost`, `mazu usage`, and `mazu models` were previously silently blind to these models (best-effort rates, flagged for verification against provider docs).
- **Added:** `mazu council --max-cost <usd>` — a thread-safe shared spend cap across all council members (previously council mode had zero cost guardrail of any kind, unlike `mazu run`). When the budget is exhausted, members stop taking further rounds and the lead synthesis call is skipped with a clear message instead of firing a full-price call over budget. Always-on `[cost]` line now shown at the start of every council run, regardless of whether `--max-cost` is set.
- **Added:** crash-safe (atomic) writes for `write_file`/`edit_file` — both now write to a temp file in the same directory, fsync it, then atomically rename it onto the real path. If the process or machine dies mid-write, the original file is left fully intact rather than truncated or corrupted.
- **Fixed:** a real bug found via live testing — council members that answered a question directly without ever using a tool (the common case for simple questions) skipped the cost-tracking check entirely, silently letting `--max-cost` do nothing for that member. The check now runs for every round unconditionally; only the decision to take another round is gated by budget exhaustion.

## 0.14.0 — Branching checkpoints

- **Added:** `mazu run --from-checkpoint <id> --branch <name> "<task>"` — forks a new, divergent line of execution from any existing checkpoint (git branch + `memory.db` + `.mazu/skills/` restored onto it, brand-new run/session id) and runs a task on it. Unlike `--resume`, this is not a continuation: the origin branch's later checkpoints are left completely untouched. Built on `CheckpointManager.branch_from()` (existing, git-only) plus a new `fork()` that adds the state restore, reusing `restore()`'s own logic rather than duplicating it.
- **Added:** `mazu checkpoint compare-branches <run_id_a> <run_id_b>` — status/steps/stop-reason/memories-saved/estimated-cost for two runs side by side, plus a real diff between their final checkpointed states and their common ancestor checkpoint (if the two share one).
- **Fixed:** three places that silently assumed checkpoint history was one linear chain, which only breaks once a divergent branch actually exists — caught and fixed as part of this addition rather than discovered later: `mazu checkpoint prune` could delete a divergent branch's only checkpoints just because the main line produced more newer ones in the meantime; `mazu timeline` diffed a checkpoint against whichever entry happened to sit next to it in the flat index instead of its real git parent; a no-argument `mazu rollback` could target a checkpoint actually made on a different branch. All three are fixed via two new additive index-entry fields (`branch`, `parent_checkpoint_id`) that older checkpoints simply lack — existing single-branch projects see byte-identical output.

## 0.13.1 — Launch readiness

- **Added:** this file.
- **Added:** `ROADMAP.md` Phase M (plan only, not implemented) — `--json` output for the read-oriented commands, and structured (not just `--stat`) checkpoint diffs. Surfaced by the VS Code extension design doc (0.12.1) as a real prerequisite for any editor integration.
- **Changed:** README — status badges, an "alpha, but usable" line, real screenshots of `mazu ui`, and an expanded Safety model section covering the shell allowlist, `--dry-run`, and config-key masking added since it was last written.

## 0.13.0 — Terminal UI

- **Added:** `mazu ui` — an interactive, full-screen terminal UI (built with [Textual](https://github.com/Textualize/textual), optional `mazu[ui]` extra) over the same data `mazu timeline`/`mazu memory list`/`mazu log` expose. Three tabs: Checkpoints (`r` to roll back), Memory (`p` to pin/unpin), Action Log (select a session to drill into its tool calls). Every mutation goes through the same store methods the CLI commands already use.

## 0.12.2 — Demo walkthrough

- **Added:** [docs/demo.md](docs/demo.md) — a real, reproducible walkthrough of the scenario checkpoints and memory exist for: an agent makes a plausible mistake, `mazu timeline`/`checkpoint diff`/`log show` find and explain it, `mazu rollback` undoes exactly that checkpoint, and a `mistake`-category memory makes sure it isn't repeated.

## 0.12.1 — VS Code/Cursor extension design doc

- **Added:** [docs/vscode-extension-design.md](docs/vscode-extension-design.md) — a design-only document for a possible future editor extension. Not implemented; the extension would be a separate project. Identified a real prerequisite: Mazu has no machine-readable output today (see 0.13.x's Phase M plan below).

## 0.12.0 — Onboarding

- **Added:** `mazu doctor --fix` — auto-fixes what's safely fixable without a value only the user has (a missing `.gitignore` entry, an uninitialized git repo).
- **Added:** `mazu setup` — a guided first-run wizard: pick a provider, paste an API key (persisted to `~/.mazu/config.toml`, masked wherever it's shown), optionally verify it live, optionally set it as `default_model`, optionally initialize the current directory.

## 0.11.0 — Provider layer (2/3)

- **Added:** `mazu models` — a capability table (real streaming support, tool use, approximate context window, approximate pricing) across every known provider/model, backed by `mazu/llm/capabilities.py`.
- **Added:** `mazu config set/list/unset` — persistent settings in `~/.mazu/config.toml` (`default_model`, per-provider API keys), generalized from a single hardcoded Anthropic-only field. Environment variables always take priority.
- **Deferred (documented, not silently dropped):** real streaming for Gemini. The `google-genai` SDK's docs/source don't confirm whether function-call parts arrive fragmented, whole, or only in the final chunk during a stream; guessing wrong risks silently mishandling tool calls. Needs a live Gemini key with real quota to verify first.

## 0.10.0 — Resumable runs

- **Added:** a formal run-id system (`RunStore`, `.mazu/runs.db`) — `mazu runs` lists every `mazu run` invocation with its config, status, and stop reason.
- **Added:** `mazu run --resume <run_id>` — continues a run that stopped short (hit `--max-steps`, `--max-cost`, or was interrupted) from its last checkpoint's conversation state, reusing the original task/model/options.
- **Added:** a structured end-of-run report (files changed, checkpoints created, memories saved, tool errors) printed at the end of every `mazu run`, fresh or resumed.

## 0.9.0 — Safer execution

- **Added:** `mazu run --dry-run` — runs the full task loop for real, but `write_file`/`edit_file`/`run_shell` report what they'd do instead of touching disk or a shell. Read-only tools still run for real.
- **Added:** `--shell-allowlist` (both `mazu chat` and `mazu run`) — restricts shell commands to a named set of programs, opt-in and additive to the existing denylist (which always applies on top, regardless).
- **Changed:** denylist block messages now say *why* a command was blocked ("elevates privileges via sudo") instead of a generic "matches the safety denylist."

## 0.8.0 — Agent action log

- **Added:** a persistent log of every tool call an agent session makes — tool name, input, outcome (ok/error/blocked/declined/unknown_tool), output summary, changed file — in `.mazu/action_log.db`. `mazu log` lists recent sessions; `mazu log show <session_id>` shows the full detail.

## 0.7.0 — Memory UX

- **Added:** `mazu memory why "<query>"` — shows exactly which memories would be retrieved for a query and why (BM25/semantic score, or the always-on `pinned`/recent-`mistake` floor), reusing the real selection logic rather than approximating it.
- **Added:** `mazu memory pin/unpin`, `mazu memory edit`, `mazu memory supersede`, `mazu memory stats`.
- **Added:** `retrieval_count`/`last_used_at` tracking per memory, shown in `mazu memory list`.

## 0.6.0 — Checkpoint UX (part 2)

- **Added:** `mazu checkpoint inspect <id> --memory/--conversation` — reads a checkpoint's frozen snapshot directly, without restoring it.
- **Added:** `mazu checkpoint compare <id1> <id2>` — diffs two checkpoints directly, not either against the current state.
- **Added:** `mazu branch-from <id> <branch-name>` — creates a git branch at a checkpoint's commit; non-destructive, doesn't touch the current branch or working tree.

## 0.5.1 — Phase A: identity & cleanup

- **Changed:** README repositioned around Mazu's actual pitch ("a local memory and checkpoint layer for coding agents," not a Cursor/Claude Code clone).
- **Added:** [ARCHITECTURE.md](ARCHITECTURE.md) — the system-design detail split out of README.

## 0.5.0 — Checkpoint UX (part 1)

- **Added:** `mazu timeline`, `mazu checkpoint show <id>`, `mazu checkpoint diff <id>` — see checkpoint history and what changed without a raw `git log`.

## 0.4.0 — Semantic memory search

- **Added:** optional semantic memory search (`MAZU_SEMANTIC_MEMORY=1`) — blends BM25 keyword ranking with embedding cosine similarity (50/50) so a memory phrased very differently from the current task can still surface. Opt-in; off by default.

## 0.3.0

- **Added:** Gemini provider (`gemini:*` models).
- **Added:** `mazu doctor` — diagnoses common setup problems (Python/git availability, which provider keys are configured, project readiness), with an optional `--live` real-API-call check.
- **Added:** `mazu memory consolidate` — finds near-duplicate memories and merges them (marks superseded, deletes nothing) via fuzzy title/body similarity.
- **Fixed:** missing-API-key error message showed bash `export` syntax even on Windows.

## 0.2.0

- **Added:** live cost display during `mazu chat`/`mazu run`, plus persistent `mazu usage` (cross-project spend tracking, approximate pricing table).
- **Added:** real-time token-by-token streaming in `mazu chat`.
- **Added:** context compaction in `mazu run` for long-running autonomous tasks.
- **Added:** pytest test suite + GitHub Actions CI (Python 3.11–3.13, Linux/Windows/macOS).
- **Added:** CONTRIBUTING.md, SECURITY.md, `mazu --version`, `mazu checkpoint list`.

## 0.1.2

- **Changed:** strengthened the system prompt — identity, version, and capability/privacy disclosure.

## 0.1.1

- **Fixed:** a crash when the `openai` package wasn't installed but an `openai:*`/`deepseek:*` model was requested.

## 0.1.0

- Initial release: multi-provider chat/autonomous-run loop (Anthropic, OpenAI, DeepSeek), project-scoped persistent memory (`.mazu/memory.db`), and checkpoint/rollback (`mazu checkpoint`, `mazu rollback`) built on git.
