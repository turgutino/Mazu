---
title: Set up DeepSeek in Mazu and track session costs
description: Configure DeepSeek from the terminal, run a first chat and understand Mazu's estimated spending limits.
---

# DeepSeek and cost limits

Start in the [demo project](../index.md) with `mazu[openai]` installed. Mazu uses the OpenAI-compatible client for DeepSeek. DeepSeek receives your prompt and any project context included in the request.

```bash
mazu setup
mazu doctor
```

Choose DeepSeek and paste the key into the hidden prompt. The wizard stores it in `~/.mazu/config.toml`. You can decline its optional live verification call. An existing `DEEPSEEK_API_KEY` environment variable takes priority over the saved key. Keep keys out of screenshots, prompts and Git.

## First chat

The next command uses a hosted model. Sending a prompt can incur charges.

```bash
mazu chat --model deepseek:deepseek-chat --max-cost 0.50
```

Ask “What does hello.py print? Read the file without making changes.” Check the answer against `python hello.py`. After the session, run `mazu usage` to inspect recorded usage.

## Understand the limit

Mazu checks estimated spend after calls. A single call can exceed the limit, and a model without known pricing cannot enforce it. `--dry-run` previews actions but can still make real model calls. Use your provider's billing controls for a hard budget.

If authentication fails, check the selected provider and whether an older environment variable overrides the saved key. If the client is missing, reinstall the extra with the same Python environment you use for Mazu.

Continue with [persistent memory](memory-and-rollback.md) or [local models](local-models.md).
