# Contributing to Mazu

Thanks for considering a contribution. Mazu is a small, early-stage project maintained by one person. Reading [ARCHITECTURE.md](ARCHITECTURE.md) first gives you a map of the code and of the places where its guarantees are weakest.

## Find a first task

Browse [open good first issues](https://github.com/turgutino/Mazu/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22). Check for an assignee, recent comments and linked pull requests before starting. Leave a short comment describing what you plan to try. If the list is empty, see [ROADMAP.md](ROADMAP.md) and discuss an idea in an issue.

## Setup

```bash
git clone https://github.com/turgutino/Mazu.git
cd Mazu
pip install -e ".[dev,openai,gemini,ui,documents]"
```

`dev` pulls in `pytest`. `openai` is needed to exercise the `openai:`, `deepseek:`, and `local:` provider paths (they share one implementation, since DeepSeek's API is OpenAI-compatible). `gemini`, `ui`, and `documents` are the other optional extras; CI installs all of them.

## Running the tests

Start with the tests closest to your change. For example, to check benchmark configuration loading or Word document extraction, run the corresponding command from the repository root.

```bash
python -m pytest tests/test_bench.py -k load_configs
python -m pytest tests/test_document_extract.py -k docx
```

Run the full suite before submitting a pull request.

```bash
pytest
```

The suite (about 1,100 tests) runs with **zero API cost**: every model call is mocked. If you add behavior that talks to a provider, mock the SDK call the way the existing tests do (see `tests/test_provider_routing.py` and `tests/test_streaming.py`) instead of requiring a real key.

CI (`.github/workflows/ci.yml`) runs the suite on Linux, Windows, and macOS across Python 3.11–3.13 for pushes and pull requests to `main`.

- Cover at least 80% of changed executable lines in `mazu/` with tests. CI measures this on Ubuntu with Python 3.12.
- Fix Ruff lint findings on changed lines and run `ruff format` on new Python files.
- Bandit compares `mazu/` against the base commit for new medium or high severity findings. Gitleaks scans incoming commits, including intermediate commits.
- CI builds the source distribution and wheel, checks their metadata, then installs the wheel in a clean environment and runs `pip check` and `mazu --help`.

**Do not point tests at your real home directory.** Tests that run `git config --global` or write under `~/.mazu` must redirect `HOME` and `USERPROFILE` to a temporary directory first, as the existing fixtures do.

## Before opening a PR

- **Add or update tests for anything you change.** A PR that changes behavior without a corresponding test is unlikely to be merged as-is.
- **Run `pytest` locally** and make sure it is green before pushing.
- **Keep changes focused.** One bug fix or one feature per PR.
- **Be precise about what is verified.** If you touch a provider (`mazu/llm/providers/`), say what you checked against the installed SDK's real types and what you assumed from documentation; the project has been wrong before by trusting docs alone.
- **Back claims about the agent with a measurement.** If you change how the agent behaves (prompts, loop logic, memory, context handling) and say it improves results or cost, show it with `mazu bench`: same suite, same model, several repeats, and report the interval. Single before/after runs are noise at this scale; the report tells you when intervals overlap.
- **Update the docs you affect:** the README's command tables, `CHANGELOG.md` (an entry under the unreleased heading), and `ARCHITECTURE.md` if you add a module or change where something is gated.

## Measuring a change

```bash
python bench/mazu_history/build_suite.py --out ./bench-work/mazu-history --check   # free, no model calls
mazu bench run --suite bench-work/mazu-history/suite.json --configs configs.json --repeats 3 --out results.jsonl
mazu bench report results.jsonl
```

`mazu bench run` makes real, billed model calls (the README has a configs example). Keep result files and `bench-work/` out of commits; both are gitignored.

## Reporting bugs

For installation or model configuration help, [ask a question](https://github.com/turgutino/Mazu/issues/new?template=question.md). For reproducible bugs, [file a bug report](https://github.com/turgutino/Mazu/issues/new?template=bug_report.md) with what you ran, what you expected, what happened, and your OS, Python version, Mazu version and provider.

Remove tokens, private paths and project content from any logs or `mazu doctor` output before posting. For security issues, follow [SECURITY.md](SECURITY.md) instead of opening a public issue.

## Release notes for maintainers

For each release, move the relevant [Unreleased entries](CHANGELOG.md#unreleased) under a dated version heading. Use that section for the GitHub release notes.

- Summarize behavior changes, changed defaults and any migration steps.
- List known limitations, including provider or platform requirements.
- Sync changed commands, safety guidance and cost limits in the [Simplified Chinese](README.zh-CN.md) and [Japanese](README.ja.md) quick starts. Test the examples and update the English source revision in both files.
- Link to the version heading in the [changelog](https://github.com/turgutino/Mazu/blob/main/CHANGELOG.md) and the matching [PyPI release](https://pypi.org/project/mazu/#history).
- Include the upgrade and verification commands below. Replace `X.Y.Z` with the published version and preserve any extras required by the installation.

```bash
python -m pip install --upgrade "mazu==X.Y.Z"
mazu --version
```

## Scope

Mazu favors a readable core over broad feature coverage. For something substantial (a new subsystem, dependency, or provider), open an issue to discuss the approach before investing in an implementation. [ROADMAP.md](ROADMAP.md) lists what is being worked on and the known gaps, which are good places to start.

## Documentation

Edit the Markdown under [docs/](docs/index.md) and keep its relative links usable on GitHub. To preview with search and navigation, install the docs dependencies in a separate virtual environment and run from the repository root:

```bash
python -m pip install -r docs/requirements.txt
python -m mkdocs build --strict
python -m mkdocs serve
```

Check the local URL printed by MkDocs. The production base URL in `mkdocs.yml` is the project path `/Mazu/`. Before publishing, verify the Pages source and target branch with the repository owner. The generated `site/` directory includes the search index and sitemap and should stay out of source commits.
