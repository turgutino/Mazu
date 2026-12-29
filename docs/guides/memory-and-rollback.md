---
title: Inspect persistent memory and roll back a Mazu checkpoint
description: Trace which project decisions Mazu retrieved and compare checkpoint contents before restoring code and memory.
---

# Remember a decision and inspect a rollback

Start a [local](local-models.md) or [hosted](deepseek.md) chat in a disposable project. Ask “Remember that integration tests in this project use PostgreSQL.” Wait for confirmation that a project decision was saved. Type `/checkpoint` in chat and note its ID.

## Check what persisted

In a terminal in the same project, run the following.

```bash
mazu memory list
mazu memory why "integration tests"
mazu timeline
```

The first command lists active project memories. The second explains which memories fit the retrieval budget for the query. Storage does not guarantee selection for every prompt. Open a fresh chat and ask which database to use for integration tests.

## Inspect before restoring

Replace the sample ID with the one you recorded. These two commands inspect the checkpoint without restoring it.

```bash
mazu checkpoint inspect cp_000001 --memory
mazu checkpoint diff cp_000001
```

The first reads the saved memory snapshot. The second compares the working tree with the checkpoint. Review the changed files and any untracked files. Copy anything valuable outside the repository first.

Exit active sessions before running `mazu rollback cp_000001`. Answer `n` to cancel. Confirming can reset tracked work, remove untracked files and replace project memory and skills. It cannot undo external effects such as a sent request. A Git checkpoint is not an independent backup.

See the [worked example](../demo.md) and [command reference](../commands.md).
