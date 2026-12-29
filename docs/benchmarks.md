---
title: Read and reproduce Mazu coding-agent benchmarks
description: Inspect pass rates and cost per solved task, validate the historical bug suite locally and separate repeated trials from distinct bugs.
---

# Reading Mazu benchmarks

The [published baseline](https://github.com/turgutino/Mazu/blob/main/bench/RESULTS.md) reports **25 successes in 35 trials** across five historical bugs. That is seven attempts per bug with the same model. The 95% Wilson interval for the trial pass rate was 55–84%. These data come from a single repository. They do not establish a ranking against other agents.

## Validate the fixtures

From a full Mazu source checkout with [development dependencies](https://github.com/turgutino/Mazu/blob/main/CONTRIBUTING.md#setup) installed, use a fresh output directory.

```bash
python bench/mazu_history/build_suite.py --out ./bench-work/mazu-history --check
```

The check tests whether each historical bug fails its hidden test before the fix and passes afterward. It does not call a model. A shallow clone may lack the required commits.

## Review results

If you already have a results file, run `mazu bench report results.jsonl`. Compare pass rates, confidence intervals, error counts and cost per solved task. Check for unpriced calls before interpreting costs.

Running a [new suite](https://github.com/turgutino/Mazu#benchmarking-your-own-changes) makes real model calls and executes verification commands. Only use trusted fixtures. Start a fresh results file when a model, flags, environment or task definition changes.
