# Incidents

Dated stories behind rules in [AGENTS.md](../AGENTS.md): what happened, and where the rule it produced lives now. Newest first; add a story here and link it in one line from its rule. `scripts/tests/test-agents-md-links.sh` fails a dated block over 1,000 characters added to AGENTS.md.

## 2026-09-21 — `master` red for five merges: a seventh private engine classifier (#1341)

The rule it produced: the tree-wide (Tier 0) guards run on every change that is not docs-only, whatever it touches ([CONTRIBUTING.md → "Running the repo's tests"](../CONTRIBUTING.md#running-the-repos-tests); AGENTS.md → "Adding a model").

⚠️ **This is how `master` went red for five merges (2026-09-21).** Community PR #1341 touched only `scripts/lib/litellm-emit.sh`; the litellm-area guards passed; it added `prov = "hosted_vllm" if engine.startswith("vllm") else "openai"` — the **seventh** private engine classifier, which is the exact thing `scripts/lib/engine-kind.sh` and its guard exist to prevent (#1282). Nothing in the diff pointed at a guard called `engine-kind`. **Merging someone else's PR raises this bar rather than lowering it:** a contributor writes to the conventions visible from their diff, and the tree-wide ones are invisible from inside one file. Fixed in #1372.

## 2026-08-04 — a stale `MODEL=` claim in AGENTS.md gave a wrong support answer (#873)

The rule it fixed: serving tests resolve the model from the endpoint ([QUALITY_TEST.md → "The serving test scripts"](QUALITY_TEST.md#the-serving-test-scripts), "Model resolution"). "This paragraph" below is that one, as it stood in AGENTS.md.

> *This paragraph used to read "`verify-*`/`bench.sh` default `MODEL=qwen3.6-27b-autoround` — against any other served model that's a silent HTTP 404." That stopped being true when #372 landed autodetect, and the stale wording caused a wrong support answer on [#873](https://github.com/noonghunna/club-3090/issues/873) (a contributor was told his bench run would 404 when it would have auto-resolved). Verified against all ten scripts 2026-08-04.*
