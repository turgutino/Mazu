---
title: Mazu CLI command reference
description: Find commands for interactive chat, unattended tasks, checkpoint inspection, project memory and usage reporting.
---

# Common commands

Use `mazu --help` and `mazu COMMAND --help` with your installed version. Examples assume a [disposable project](index.md).

| Goal | Command | What to expect |
| --- | --- | --- |
| Check installation | `mazu --version` | Installed version |
| Diagnose configuration | `mazu doctor [--json]` | Local checks, optional `--live` and `--fix`; JSON callers use `data.ok` since diagnostic failures still exit 0 |
| Start a session | `mazu chat` | Interactive prompt using the configured model |
| Inspect a planned change | `mazu run "Explain hello.py" --dry-run` | Model calls still happen and may cost money |
| Inspect project memory | `mazu memory list` | Active project records |
| Explain retrieval | `mazu memory why "database"` | Candidates and inclusion decisions |
| Save project state | `mazu checkpoint` | Git commit and project snapshot |
| Review history | `mazu timeline` | Checkpoint IDs and summaries |
| Inspect changes | `mazu checkpoint diff` | Changes since the latest checkpoint |
| Review spending | `mazu usage` | Recorded estimates |
| Summarize existing results | `mazu bench report results.jsonl` | [Benchmark report](benchmarks.md) |

Before using destructive operations, read [memory and rollback](guides/memory-and-rollback.md). The [full command tables](https://github.com/turgutino/Mazu#commands) cover branching, skills, routing and session management.
