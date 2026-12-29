---
title: Mazu CLI quick start — create your first Git checkpoint
description: Install Mazu with Python, inspect a file change and restore it from a Git checkpoint without a provider key.
---

# Your first checkpoint

Mazu is a terminal coding agent that stores project decisions in SQLite and snapshots them alongside code. This exercise takes a file through a change and a rollback. After installation, it runs locally without an API key.

## Install in a fresh environment

Use Python 3.11 or newer and Git with a configured commit name and email. Activate a virtual environment, then run the following from a directory **outside an existing repository**.

```bash
python -m pip install "mazu[openai]"
mazu --version
mkdir mazu-demo
cd mazu-demo
mazu init
```

Mazu initializes Git and creates `.mazu/`. The `openai` extra supplies the client used for local servers, DeepSeek and OpenAI. For Anthropic alone, the base package is sufficient. For Gemini, install `mazu[gemini]`.

## Make a reversible change

```bash
python -c "from pathlib import Path; Path('hello.py').write_text('print(42)')"
mazu checkpoint
python -c "from pathlib import Path; Path('hello.py').write_text('print(0)')"
mazu checkpoint diff
```

The checkpoint prints an ID such as `cp_000001`. The diff should list `hello.py` with one insertion and one deletion. If Git reports an unknown author, configure a repository-local identity with `git config user.name` and `git config user.email`, each followed by your value, then retry the checkpoint.

**Check your working directory before restoring.** Rollback discards later changes and can delete untracked files. Only confirm in the disposable project.

```bash
mazu rollback
python hello.py
```

Answer `y` at the prompt. You should see `42`. Answering `n` keeps the edited file.

## Next steps

- [Connect Ollama or LM Studio](guides/local-models.md) for local inference.
- [Set up DeepSeek](guides/deepseek.md) and see what the cost limit covers.
- [Save a decision and inspect memory](guides/memory-and-rollback.md) across sessions.
- [Follow a failed test through recovery](demo.md) or [look up a command](commands.md).

Mazu is alpha software. The shell filter does not isolate code, and a skill runs with your permissions. See the [safety model](https://github.com/turgutino/Mazu#safety-model) before running unattended tasks.
