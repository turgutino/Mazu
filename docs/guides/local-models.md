---
title: Use Ollama or LM Studio with the Mazu coding agent
description: Connect the Mazu CLI to a local OpenAI-compatible server, select a model and troubleshoot endpoint or tool errors.
---

# Connect a local model

Complete the [installation](../index.md) first. Start your model server, load a model that supports tool calls and use the exact model ID advertised by that server. Mazu does not start a server or download model weights.

## Ollama

With [Ollama's OpenAI-compatible API](https://docs.ollama.com/openai) running locally, list installed models. The example assumes the name `qwen2.5-coder:7b` appears in your list. Replace it if yours differs.

```bash
ollama list
mazu config set local_base_url http://localhost:11434/v1
mazu chat --model local:qwen2.5-coder:7b
```

The first colon selects Mazu's local provider. The rest, including the size tag, goes to the server.

## LM Studio

Start the [local API server](https://lmstudio.ai/docs/developer/openai-compat) with a model loaded. Mazu defaults to `http://localhost:1234/v1`. If you previously configured Ollama, clear the saved override to return to this default. Replace `MODEL_ID` with the model identifier in LM Studio.

```bash
mazu config unset local_base_url
mazu chat --model local:MODEL_ID
```

## Check the connection

Ask “Read hello.py and tell me what it prints without changing it.” In the restored [demo project](../index.md), the expected answer is `42`. Check the file read in the session. A correct guess alone does not demonstrate tool support.

| Symptom | What to check |
| --- | --- |
| Connection refused | Confirm the server is running and compare its host and port with the configured URL. |
| Unknown model | Copy the full ID, including any tag, and keep the `local:` prefix. |
| Plain text instead of a tool call | Check the model and server's tool support and chat template. |
| Requests still go to the previous server | `MAZU_LOCAL_BASE_URL` overrides `local_base_url`, which persists across projects. |

The provider sends prompts and context to the configured address. Use a loopback address and locally hosted weights for local inference. A remote URL or cloud-backed model may transmit data elsewhere. See [memory and rollback](memory-and-rollback.md) for what is stored on disk.
