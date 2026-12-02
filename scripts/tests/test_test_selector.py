#!/usr/bin/env python3
"""Unit tests for scripts/lib/test_selector.py, the --changed selector behind
scripts/run-tests.sh. Run by test-pytest-modules.sh (never standalone):

    python3 -m pytest scripts/tests/test_test_selector.py -q

The rule tests run against the REAL scripts/tests index with its real tier
headers, so a selection that only works against a mock cannot pass, and every
selection is bounded on both sides (more than the floor, fewer than the suite).
The git-layer tests build a throwaway repo; nothing here writes to the checkout.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "lib"))

import test_selector as ts  # noqa: E402

INDEX = ts.load_index(REPO)
PYMODS = ts.load_pymodules(REPO)
FLOOR = set(ts.floor(INDEX))
CATALOG = set(ts.by_tiers(INDEX, ("catalog",)))
T = "scripts/tests/"


def pick(*changes: ts.Change) -> ts.Selection:
    return ts.select(list(changes), INDEX, PYMODS)


def rules(sel: ts.Selection) -> dict[str, str]:
    return {path: rule for path, rule, _ in sel.explain}


PIN_DIFF = """\
diff --git a/scripts/lib/profiles/engines/vllm-stable.yml b/scripts/lib/profiles/engines/vllm-stable.yml
--- a/scripts/lib/profiles/engines/vllm-stable.yml
+++ b/scripts/lib/profiles/engines/vllm-stable.yml
@@ -3 +3 @@
-display_name: vLLM stable v0.34.0 (overlay-free)
+display_name: vLLM stable v0.35.0 (overlay-free)
@@ -27 +27 @@
-  spec: vllm/vllm-openai:v0.34.0
+  spec: vllm/vllm-openai:v0.35.0
"""


# ── the index the rules run against ─────────────────────────────────────────
def test_index_is_the_real_suite():
    assert len(INDEX) >= 300, "the index should be the real scripts/tests suite"
    assert all(e.tier in ts.TIERS for e in INDEX.values()), \
        [t for t, e in INDEX.items() if e.tier not in ts.TIERS]
    assert 20 <= len(FLOOR) <= 60, f"tree-wide floor has {len(FLOOR)} tests"
    assert T + "test-engine-kind-resolver.sh" in FLOOR
    assert T + "test-test-tiers.sh" in FLOOR
    # the two slow tree-greppers left the floor (they cost 249 s + 80 s serially)
    assert T + "test-bench-capture.sh" not in FLOOR
    assert T + "test-litellm-sync.sh" not in FLOOR


def test_static_lists_name_real_files():
    """Ratchet: a stale name in any of the selector's tables fails here."""
    named = (list(ts.DOC_GUARDS) + list(ts.PIN_GUARDS) + [ts.COCKPIT_FACTS_GUARD, ts.PYTEST_RUNNER]
             + [t for ts_ in ts.ROOT_DOC_READERS.values() for t in ts_])
    assert [n for n in named if n not in INDEX] == []
    assert [d for d in ts.ROOT_DOC_READERS if not (REPO / d).is_file()] == []
    assert [p for p in ts.CATALOG_CORE if not (REPO / p).is_file()] == []
    assert [p for p in ts.TOOL_PKGS if not (REPO / "tools" / p / "tests").is_dir()] == []
    assert [p for p in ts.NOT_A_REFERENCE if not (REPO / p).is_file()] == []


# ── headers ─────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("text,tier,lane,nprob", [
    ("#!/usr/bin/env bash\n# c3-test-tier: unit\n", "unit", None, 0),
    ("#!/usr/bin/env bash\n# c3-test-tier: catalog\n# c3-test-lane: serial-net\n", "catalog", "serial-net", 0),
    ("#!/usr/bin/env bash\n# c3-test-tier: unit\n# c3-test-lane: serial-results\n", "unit", "serial-results", 0),
    ("#!/usr/bin/env bash\necho hi\n", None, None, 1),
    ("#!/usr/bin/env bash\n# c3-test-tier: unti\n", None, None, 1),
    ("#!/usr/bin/env bash\n# c3-test-tier: unit\n# c3-test-tier: catalog\n", None, None, 1),
    ("#!/usr/bin/env bash\n# c3-test-tier: unit\n# c3-test-lane: serial\n", "unit", None, 1),
    ("#!/usr/bin/env bash\n" + "#\n" * ts.HEADER_LINES + "# c3-test-tier: unit\n", None, None, 1),
])
def test_parse_headers(text, tier, lane, nprob):
    got = ts.parse_headers(text)
    assert (got[0], got[1], len(got[2])) == (tier, lane, nprob)


def test_broken_header_is_run_not_dropped():
    idx = dict(INDEX)
    idx[T + "test-zz-broken.sh"] = ts.Entry(T + "test-zz-broken.sh", None, None, ("missing",), "")
    assert T + "test-zz-broken.sh" in ts.by_tiers(idx, ("tree-wide",))


# ── the plan's selector controls ────────────────────────────────────────────
def test_single_script_edit_gets_floor_and_its_own_tests():
    """#1341: a one-file litellm-emit.sh change must still run the engine-kind guard."""
    sel = pick(ts.Change("scripts/lib/litellm-emit.sh"))
    assert T + "test-engine-kind-resolver.sh" in sel.tests        # via the floor
    assert T + "test-deprecate-slug.sh" in sel.tests              # names litellm-emit.sh in code
    assert ts.PYTEST_RUNNER not in sel.tests                      # this module names it only as data
    assert FLOOR <= set(sel.tests)
    assert len(FLOOR) < len(sel.tests) < len(INDEX) // 4
    assert sel.tools == []
    assert rules(sel)["scripts/lib/litellm-emit.sh"] == "script"


def test_stem_match():
    sel = pick(ts.Change("scripts/lib/litellm_sync.py"))
    assert T + "test-litellm-sync.sh" in sel.tests               # test-*litellm-sync*


def test_doc_only_edit_runs_doc_guards_only():
    sel = pick(ts.Change("docs/QUANTIZATION.md"))
    assert set(sel.tests) == set(ts.DOC_GUARDS)
    assert T + "test-engine-kind-resolver.sh" not in sel.tests   # docs skip the floor


def test_doc_reverse_ref_by_path():
    sel = pick(ts.Change("docs/UPSTREAM.md"))
    assert T + "test-image-pins-view.sh" in sel.tests            # reads docs/UPSTREAM.md
    assert not (FLOOR & set(sel.tests) - set(ts.DOC_GUARDS))


def test_benchmarks_md_skips_the_slow_test_that_only_prints_its_name():
    sel = pick(ts.Change("BENCHMARKS.md"))
    assert T + "test-switch-explain.sh" in sel.tests
    assert T + "test-bench-capture.sh" not in sel.tests          # 249 s, mentions it in a string


def test_pin_bump_includes_literal_pin_fixtures_and_pin_guards():
    sel = pick(ts.Change("scripts/lib/profiles/engines/vllm-stable.yml", PIN_DIFF))
    assert rules(sel)["scripts/lib/profiles/engines/vllm-stable.yml"] == "pin-bump"
    assert T + "test-launch-compat.sh" in sel.tests              # asserts the literal v0.34.0
    assert set(ts.PIN_GUARDS) <= set(sel.tests)
    for skipped in ("test-submit-bench.sh", "test-bench-capture.sh"):   # bench-area: sample text
        assert T + skipped not in sel.tests
    assert not CATALOG <= set(sel.tests), "a pin-only diff must not pull the whole catalog tier"
    assert len(sel.tests) < len(INDEX) // 3


def test_old_pins_extraction():
    assert ts.old_pins(PIN_DIFF) == ["v0.34.0"]
    dig = "sha256:" + "a" * 64
    assert ts.old_pins(f"-    image: ${{LLAMACPP_IMAGE:-ghcr.io/ggml-org/llama.cpp@{dig}}}\n") == [dig]
    assert ts.old_pins("-    image: lmsysorg/sglang:latest\n") == ["lmsysorg/sglang:latest"]


def test_engine_profile_with_non_pin_lines_is_also_catalog():
    diff = PIN_DIFF + "@@ -40 +40 @@\n-  - dense\n+  - dense-new\n"
    sel = pick(ts.Change("scripts/lib/profiles/engines/vllm-stable.yml", diff))
    assert rules(sel)["scripts/lib/profiles/engines/vllm-stable.yml"] == "pin-bump+catalog"
    assert CATALOG <= set(sel.tests)


def test_compose_image_only_is_pin_bump_else_catalog():
    c = "models/qwen3.6-27b/vllm/compose/dual/autoround-int4/fp8-mtp.yml"
    img = ("@@ -60 +60 @@\n-    image: ${VLLM_IMAGE:-vllm/vllm-openai:v0.34.0}\n"
           "+    image: ${VLLM_IMAGE:-vllm/vllm-openai:v0.35.0}\n")
    assert rules(pick(ts.Change(c, img)))[c] == "pin-bump"
    flags = "@@ -70 +70 @@\n-      --max-num-seqs 2\n+      --max-num-seqs 4\n"
    sel = pick(ts.Change(c, flags))
    assert rules(sel)[c] == "catalog-data"
    assert CATALOG <= set(sel.tests) and FLOOR <= set(sel.tests)


def test_tools_test_console_runs_only_its_suite():
    sel = pick(ts.Change("tools/test-console/club3090_test_console/runner.py"))
    assert sel.tools == ["test-console"]
    assert FLOOR <= set(sel.tests)
    assert set(sel.tests) == FLOOR                                # no bash suites beyond the floor


def test_tools_tui_core_runs_its_consumers():
    sel = pick(ts.Change("tools/tui-core/club3090_tui_core/registry.py"))
    assert sorted(sel.tools) == sorted(["tui-core", "test-console", "serve-cockpit"])


def test_cockpit_data_py_rides_with_the_facts_guard():
    sel = pick(ts.Change("tools/serve-cockpit/club3090_cockpit/data.py"))
    assert sel.tools == ["serve-cockpit"]
    assert ts.COCKPIT_FACTS_GUARD in sel.tests


def test_unrelated_edits_never_pull_the_cockpit_suite():
    for p in ("scripts/switch.sh", "docs/FAQ.md", "scripts/lib/profiles/registry.yaml",
              "models/qwen3.6-27b/README.md"):
        assert "serve-cockpit" not in pick(ts.Change(p)).tools, p


def test_core_catalog_edit_runs_catalog_and_floor():
    sel = pick(ts.Change("scripts/lib/profiles/compat.py"))
    assert rules(sel)["scripts/lib/profiles/compat.py"] == "catalog-core"
    assert CATALOG <= set(sel.tests) and FLOOR <= set(sel.tests)
    assert len(sel.tests) < len(INDEX)


def test_unmapped_code_path_never_empty():
    # built at run time: spelled out, this module itself would be a reverse reference
    sel = pick(ts.Change("scripts/lib/" + "zz" + "_nothing_names_this.py"))
    assert set(sel.tests) == FLOOR and FLOOR
    wf = ".github/workflows/" + "zz" + "_ci.yml"
    sel = pick(ts.Change(wf))
    assert rules(sel)[wf] == "unmapped"
    assert set(sel.tests) == FLOOR


def test_no_changes_runs_the_floor():
    sel = pick()
    assert set(sel.tests) == FLOOR
    assert "no changes" in sel.explain[-1][1]


def test_changed_and_deleted_tests():
    sel = pick(ts.Change(T + "test-weights-remove.sh"))
    assert T + "test-weights-remove.sh" in sel.tests
    sel = pick(ts.Change(T + "test-gone-forever.sh", deleted=True))
    assert T + "test-gone-forever.sh" not in sel.tests


def test_pytest_module_maps_to_its_single_runner():
    sel = pick(ts.Change(T + "test_promote.py"))
    assert ts.PYTEST_RUNNER in sel.tests
    sel = pick(ts.Change("scripts/lib/test_selector.py"))
    assert ts.PYTEST_RUNNER in sel.tests                         # stem: test_*test_selector*.py


def test_fixture_change_selects_its_users():
    sel = pick(ts.Change(T + "fixtures/loopback-admission-stub"))
    assert T + "test-concurrency-probe.sh" in sel.tests


# ── git layer ───────────────────────────────────────────────────────────────
def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True,
                          text=True).stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "r"
    r.mkdir()
    _git(r, "init", "-q", "-b", "master")
    _git(r, "config", "user.email", "t@example.invalid")
    _git(r, "config", "user.name", "t")
    (r / "a.sh").write_text("a\n")
    (r / "b.sh").write_text("b\n")
    (r / "old.sh").write_text("o\n")
    _git(r, "add", "-A")
    _git(r, "commit", "-qm", "base")
    _git(r, "checkout", "-qb", "work")
    (r / "a.sh").write_text("a2\n")
    _git(r, "commit", "-qam", "committed change")
    return r


def test_git_changes_union(repo: Path):
    (repo / "b.sh").write_text("b2\n")                            # uncommitted
    (repo / "new dir").mkdir()
    (repo / "new dir" / "c.py").write_text("c\n")                 # untracked, in a new dir
    _git(repo, "mv", "old.sh", "renamed.sh")                      # staged rename
    got = {c.path: c.deleted for c in ts.git_changes(repo, "master")}
    assert got == {"a.sh": False, "b.sh": False, "new dir/c.py": False,
                   "renamed.sh": False, "old.sh": True}


def test_git_committed_rename_lists_both_paths(repo: Path):
    _git(repo, "mv", "old.sh", "moved.sh")
    _git(repo, "commit", "-qm", "rename")
    got = {c.path: c.deleted for c in ts.git_changes(repo, "master")}
    assert got == {"a.sh": False, "moved.sh": False, "old.sh": True}


def test_new_or_deleted_engine_profile_is_catalog_shaped():
    for ch in (ts.Change("scripts/lib/profiles/engines/brand-new.yml"),
               ts.Change("scripts/lib/profiles/engines/vllm-stable.yml", "-id: vllm-stable\n", deleted=True)):
        assert ts.classify(ch) == "pin-bump+catalog"


def test_git_unknown_base_is_an_error(repo: Path):
    with pytest.raises(ts.SelectorError, match="unknown base ref"):
        ts.git_changes(repo, "no-such-branch")


def test_git_no_merge_base_is_an_error(repo: Path):
    _git(repo, "checkout", "-q", "--orphan", "island")
    _git(repo, "commit", "-qm", "unrelated")
    with pytest.raises(ts.SelectorError, match="no merge base"):
        ts.git_changes(repo, "master")


def test_cli_exit_codes(tmp_path: Path):
    def run(*a):
        return subprocess.run([sys.executable, str(REPO / "scripts/lib/test_selector.py"), *a],
                              capture_output=True, text=True)
    assert run("--changed", "no-such-ref-anywhere").returncode == 2
    assert run("--tiers", "bogus").returncode == 2
    assert run("--tools-only", "bogus").returncode == 2
    r = run("--tiers", "tree-wide")
    assert r.returncode == 0 and len(r.stdout.splitlines()) == len(FLOOR)
    assert run("--check-headers").returncode == 0
