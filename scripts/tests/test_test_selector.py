#!/usr/bin/env python3
"""Unit tests for scripts/lib/test_selector.py, the --changed selector behind
scripts/run-tests.sh. Run by test-pytest-modules.sh (never standalone):

    python3 -m pytest scripts/tests/test_test_selector.py -q

The rule tests run against the REAL scripts/tests index with its real tier
headers, so a selection that only works against a mock cannot pass, and every
selection is bounded on both sides (more than the floor, fewer than the suite).
The pin cases read the live pin from the engine profile at run time: this file
holds no real pin string, so a pin bump neither breaks it nor shows up in
engine-pin-bump.sh's fixture report. The git-layer tests build a throwaway repo;
nothing here writes to the checkout.
"""

from __future__ import annotations

import io
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "lib"))

import test_selector as ts  # noqa: E402

CORPUS = ts.load_corpus(REPO)
INDEX = CORPUS.index
FLOOR = set(ts.floor(INDEX))
CATALOG = set(ts.by_tiers(INDEX, ("catalog",)))
T = "scripts/tests/"
VLLM_STABLE = "scripts/lib/profiles/engines/vllm-stable.yml"


def pick(*changes: ts.Change) -> ts.Selection:
    return ts.select(list(changes), CORPUS)


def rules(sel: ts.Selection) -> dict[str, str]:
    return {path: rule for path, rule, _ in sel.explain}


def live_pin() -> tuple[str, str]:
    """(image repo, tag) of vllm-stable's spec, read now."""
    m = re.search(r"^\s*spec:\s*(\S+):(\S+)\s*$", (REPO / VLLM_STABLE).read_text(encoding="utf-8"), re.M)
    assert m, "vllm-stable.yml has no `spec: <repo>:<tag>` line"
    return m.group(1), m.group(2)


def pin_diff(repo: str, old: str, new: str) -> str:
    return (f"@@ -3 +3 @@\n-display_name: vLLM stable {old} (overlay-free)\n"
            f"+display_name: vLLM stable {new} (overlay-free)\n"
            f"@@ -27 +27 @@\n-  spec: {repo}:{old}\n+  spec: {repo}:{new}\n")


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
    assert CORPUS.code and all(CORPUS.tooltests.values()), "the code / tools-test corpora are empty"


def test_static_lists_name_real_files():
    """Ratchet (also enforced, tree-wide, by test-test-tiers.sh)."""
    named = (list(ts.DOC_GUARDS) + list(ts.PIN_GUARDS) + [ts.COCKPIT_FACTS_GUARD, ts.PYTEST_RUNNER]
             + list(ts.PROSE_GUARDS) + list(ts.PROSE_READERS)
             + [t for ts_ in ts.ROOT_DOC_READERS.values() for t in ts_]
             + [t for ts_ in ts.CODE_READERS.values() for t in ts_])
    assert [n for n in named if n not in INDEX] == []
    assert [p for p in ts.CODE_READERS if not (REPO / p).is_file()] == []
    assert [d for d in ts.ROOT_DOC_READERS if not (REPO / d).is_file()] == []
    assert [p for p in ts.CATALOG_CORE if not (REPO / p).is_file()] == []
    assert [p for p in ts.TOOL_PKGS if not (REPO / "tools" / p / "tests").is_dir()] == []
    assert [p for p in ts.NOT_A_REFERENCE if not (REPO / p).is_file()] == []


def test_this_file_holds_no_live_pin():
    repo, tag = live_pin()
    assert tag not in Path(__file__).read_text(encoding="utf-8")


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


# ── the selector controls ───────────────────────────────────────────────────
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


def test_doc_read_by_a_pytest_module_selects_the_pytest_runner():
    sel = pick(ts.Change("docs/DUAL_CARD.md"))                    # test_export_pr.py copies it
    assert ts.PYTEST_RUNNER in sel.tests


def test_doc_in_a_copied_directory():
    """A test that copies a whole tree reads every file in it (synthetic index)."""
    idx = {T + "test-zz-copier.sh": ts.Entry(T + "test-zz-copier.sh", "unit", None, (),
                                             'cp -r "$ROOT/docs/engines" "$T/docs/"\n')}
    sel = ts.select([ts.Change("docs/engines/ZZ.md")], ts.Corpus(idx))
    assert T + "test-zz-copier.sh" in sel.tests
    idx = {T + "test-zz-reader.sh": ts.Entry(T + "test-zz-reader.sh", "unit", None, (),
                                             'sys.path.insert(0, "docs/engines")\n')}
    sel = ts.select([ts.Change("docs/engines/ZZ.md")], ts.Corpus(idx))
    assert T + "test-zz-reader.sh" not in sel.tests               # not a copy: not a reader


def test_doc_under_scripts_keeps_the_floor():
    """test-studio-derig greps scripts/ and services/ with no file filter."""
    for p in ("scripts/lib/profiles/launch-knobs.md", "services/litellm/README-zz.md"):
        sel = pick(ts.Change(p))
        assert rules(sel)[p] == "docs+floor" and FLOOR <= set(sel.tests), p
        assert T + "test-studio-derig.sh" in sel.tests


def test_pr_templates_are_program_input_not_docs():
    p = ".github/PULL_REQUEST_TEMPLATE/slug.md"                  # export_pr.py fills PR_BODY.md from it
    sel = pick(ts.Change(p))
    assert rules(sel)[p] == "unmapped (via export_pr.py)"        # followed to the code that fills it
    assert ts.PYTEST_RUNNER in sel.tests                         # test_export_pr.py copies the dir
    assert T + "test-export-apply.sh" in sel.tests               # cp -r .github/PULL_REQUEST_TEMPLATE
    assert FLOOR <= set(sel.tests)


def test_a_copied_directory_never_hides_the_code_that_uses_a_file():
    """The copiers of a directory read a file in it, but the file's real reader is the code
    that names it: filling bench-row.md's placeholder is submit-bench.sh's job."""
    sel = pick(ts.Change(".github/PULL_REQUEST_TEMPLATE/bench-row.md"))
    assert T + "test-submit-bench.sh" in sel.tests
    assert T + "test-export-apply.sh" in sel.tests               # the copiers still ride along
    for tool in ("omp", "pi"):
        sel = pick(ts.Change(f"services/{tool}/extensions/tps-meter.ts"))   # *-setup.sh installs it
        assert T + f"test-{tool}-setup.sh" in sel.tests, tool
    sel = pick(ts.Change("scripts/lib/studio-models.tsv"))       # gpu-mode.sh reads the manifest
    assert any(t.startswith(T + "test-gpu-mode") for t in sel.tests)


# Every directory copy the rule is meant to see, as (test, a file inside the copied tree). A
# refactor of a site (a multi-line tuple, a "$ROOT"/docs spelling) that the per-line copy rule
# can no longer read turns this red, instead of quietly dropping those tests from selections.
KNOWN_COPY_SITES = (
    ("test-catalog-attach.sh", ".github/PULL_REQUEST_TEMPLATE/slug.md"),
    ("test-catalog-register-compose-path.sh", ".github/PULL_REQUEST_TEMPLATE/slug.md"),
    ("test-export-apply.sh", ".github/PULL_REQUEST_TEMPLATE/slug.md"),
    ("test_export_pr.py", ".github/PULL_REQUEST_TEMPLATE/slug.md"),
    ("test_export_pr.py", "scripts/lib/studio-models.tsv"),
    ("test-catalog-prune.sh", "models/qwen3.6-27b/README.md"),
    ("test-catalog-update-list.sh", "models/qwen3.6-27b/README.md"),
    ("test-catalog-update-profiles.sh", "models/qwen3.6-27b/README.md"),
    ("test-deprecate-slug.sh", "services/litellm/config.yaml"),
    ("test-setup-saved-settings.sh", "models/qwen3.6-27b/vllm/compose/single/autoround-int4/minimal.yml"),
)


@pytest.mark.parametrize("test,inside", KNOWN_COPY_SITES)
def test_known_copy_sites_are_still_seen(test, inside):
    assert (REPO / inside).is_file(), f"{inside} is gone: pick another file in that tree"
    code = CORPUS.pymods.get(T + test) if test.endswith(".py") else INDEX[T + test].code
    hits = sum(len(p.findall(code)) for p in ts._dir_ref_patterns(inside))
    assert hits > 0, f"the copy rule no longer sees {test}'s copy of the tree holding {inside}"


def test_benchmarks_md_skips_the_slow_test_that_only_prints_its_name():
    sel = pick(ts.Change("BENCHMARKS.md"))
    assert T + "test-switch-explain.sh" in sel.tests
    assert T + "test-benchmarks-new-rows.sh" in sel.tests        # parses the real file's tables
    assert T + "test-bench-capture.sh" not in sel.tests          # 249 s, mentions it in a string


@pytest.mark.parametrize("path", ["scripts/lib/profiles/deriver.py", "scripts/lib/profiles/compat.py",
                                  "scripts/lib/profiles/model_facts.py"])
def test_model_facts_readers_select_its_test(path):
    assert T + "test-check-model-facts.sh" in pick(ts.Change(path)).tests


def test_pin_bump_selects_every_test_holding_the_live_pin():
    repo, tag = live_pin()
    sel = pick(ts.Change(VLLM_STABLE, pin_diff(repo, tag, "v9.9.9-zz")))
    assert rules(sel)[VLLM_STABLE] == "pin-bump"
    assert set(ts.PIN_GUARDS) <= set(sel.tests)
    holders = [t for t, e in INDEX.items() if tag in e.code
               and not set(Path(t).name[5:-3].split("-")) & ts.PIN_LOOKUP_SKIP_TOKENS]
    assert holders, f"no test holds the live pin {tag}: the literal lookup is untested"
    assert set(holders) <= set(sel.tests)
    assert not CATALOG <= set(sel.tests), "a pin-only diff must not pull the whole catalog tier"
    assert len(sel.tests) < len(INDEX) // 3


def test_pin_lookup_on_a_synthetic_index():
    idx = {T + "test-zz-launch-compat.sh": ts.Entry(T + "test-zz-launch-compat.sh", "catalog", None, (),
                                                    'assert_contains "$out" "zzrepo/engine:v7.7.7-zz"\n'),
           T + "test-zz-bench-thing.sh": ts.Entry(T + "test-zz-bench-thing.sh", "unit", None, (),
                                                  'echo zzrepo/engine:v7.7.7-zz\n')}
    pym = {T + "test_zz_pins.py": 'assert out == "zzrepo/engine:v7.7.7-zz"\n'}
    c = ts.Corpus(idx, pym)
    diff = "-  spec: zzrepo/engine:v7.7.7-zz\n+  spec: zzrepo/engine:v7.7.8-zz\n"
    hits, py = ts.pin_literal_hits(ts.old_pins(diff), c)
    assert hits == [T + "test-zz-launch-compat.sh"]                # the bench-area hit is skipped
    assert py, "a pytest module asserting the old pin must select test-pytest-modules.sh"


def test_old_pins_extraction():
    diff = pin_diff("zzrepo/engine", "v7.7.7-zz", "v7.7.8-zz")
    assert ts.old_pins(diff) == ["v7.7.7-zz"]
    dig = "sha256:" + "a" * 64
    assert ts.old_pins(f"-    image: ${{LLAMACPP_IMAGE:-zzrepo/llama@{dig}}}\n") == [dig]
    assert ts.old_pins("-    image: zzrepo/sglang:latest\n") == ["zzrepo/sglang:latest"]


def test_engine_profile_with_non_pin_lines_is_also_catalog():
    repo, tag = live_pin()
    diff = pin_diff(repo, tag, "v9.9.9-zz") + "@@ -40 +40 @@\n-  - dense\n+  - dense-new\n"
    sel = pick(ts.Change(VLLM_STABLE, diff))
    assert rules(sel)[VLLM_STABLE] == "pin-bump+catalog"
    assert CATALOG <= set(sel.tests)


def test_compose_image_only_is_pin_bump_else_catalog():
    c = "models/qwen3.6-27b/vllm/compose/dual/autoround-int4/fp8-mtp.yml"
    img = ("@@ -60 +60 @@\n-    image: ${VLLM_IMAGE:-zzrepo/engine:v7.7.7-zz}\n"
           "+    image: ${VLLM_IMAGE:-zzrepo/engine:v7.7.8-zz}\n")
    assert rules(pick(ts.Change(c, img)))[c] == "pin-bump"
    flags = "@@ -70 +70 @@\n-      --max-num-seqs 2\n+      --max-num-seqs 4\n"
    sel = pick(ts.Change(c, flags))
    assert rules(sel)[c] == "catalog-data"
    assert CATALOG <= set(sel.tests) and FLOOR <= set(sel.tests)


def test_tools_test_console_runs_only_its_suite():
    sel = pick(ts.Change("tools/test-console/club3090_test_console/runner.py"))
    assert sel.tools == ["test-console"]
    assert FLOOR <= set(sel.tests)


def test_tools_tui_core_runs_its_consumers():
    sel = pick(ts.Change("tools/tui-core/club3090_tui_core/registry.py"))
    assert sorted(sel.tools) == sorted(["tui-core", "test-console", "serve-cockpit"])


def test_tools_edit_also_runs_the_bash_guards_that_read_it():
    sel = pick(ts.Change("tools/tui-core/club3090_tui_core/detect.py"))
    assert T + "test-engine-port-set-drift.sh" in sel.tests
    assert T + "test-catalog-detectability.sh" in sel.tests
    sel = pick(ts.Change("tools/serve-cockpit/club3090_cockpit/services.py"))
    assert T + "test-engine-cache.sh" in sel.tests and sel.tools == ["serve-cockpit"]


def test_cockpit_data_py_rides_with_the_facts_guard():
    sel = pick(ts.Change("tools/serve-cockpit/club3090_cockpit/data.py"))
    assert sel.tools == ["serve-cockpit"]
    assert ts.COCKPIT_FACTS_GUARD in sel.tests


def test_no_tools_drops_the_tools_lane_and_keeps_its_bash_guards(monkeypatch):
    # CI's scripts-only jobs pass --no-tools: a cockpit edit (here data.py, #2378's shape) selects
    # the cockpit suite, which only tools-tests' venv can run.
    monkeypatch.setattr(ts, "git_changes", lambda root, base: [
        ts.Change("tools/serve-cockpit/club3090_cockpit/data.py")])
    # emit() binds sys.stdout as a default at import, so capsys never sees it: hand it a buffer.
    buf, emit = io.StringIO(), ts.emit
    monkeypatch.setattr(ts, "emit", lambda *a, **k: emit(*a, **{**k, "out": buf}))

    def lanes(*extra):
        buf.seek(0)
        buf.truncate()
        assert ts.main(["--changed", "origin/master", *extra]) == 0
        return [line.split("\t") for line in buf.getvalue().splitlines() if line]
    full = lanes()
    assert ["tools", "tools/serve-cockpit/tests"] in full           # positive control
    without = lanes("--no-tools")
    assert not [ln for ln in without if ln[0] == "tools"]
    assert without == [ln for ln in full if ln[0] != "tools"]     # every bash test stays
    assert ts.COCKPIT_FACTS_GUARD in {ln[1] for ln in without}


def test_no_tools_contradicts_asking_for_the_tools_suites(capsys):
    assert ts.main(["--tiers", "tree-wide", "--include-tools", "--no-tools"]) == 2
    assert ts.main(["--tools-only", "--no-tools"]) == 2
    assert "contradicts" in capsys.readouterr().err


def test_unrelated_edits_never_pull_the_cockpit_suite():
    for p in ("scripts/switch.sh", "docs/FAQ.md", "scripts/lib/profiles/registry.yaml",
              "models/qwen3.6-27b/README.md", "scripts/lib/club-config.sh"):
        assert "serve-cockpit" not in pick(ts.Change(p)).tools, p


def test_code_tested_only_in_a_tools_suite_selects_that_suite():
    for p in ("scripts/lib/profiles/bootlog_solve.py", "scripts/lib/profiles/hf_search.py"):
        sel = pick(ts.Change(p))
        assert "serve-cockpit" in sel.tools, p
        assert "tools/serve-cockpit/tests" in rules(sel)[p], rules(sel)[p]


def test_code_without_tests_reaches_its_importers_tests():
    for p in ("scripts/lib/profiles/compose_header.py", "scripts/lib/profiles/core_layout.py",
              "scripts/lib/profiles/catalog_list.py", "scripts/lib/profiles/unregister_engine.py",
              "scripts/lib/qengine-log.sh"):
        assert not ts.stem_matches(p, CORPUS)[0] and not ts.reverse_refs(p, CORPUS)[0], \
            f"{p} has direct tests now: pick another example"
        sel = pick(ts.Change(p))
        assert "(via " in rules(sel)[p], (p, rules(sel)[p])
        assert len(set(sel.tests) - FLOOR) > 0 or ts.PYTEST_RUNNER in sel.tests, p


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
               ts.Change(VLLM_STABLE, "-id: vllm-stable\n", deleted=True)):
        assert ts.classify(ch) == "pin-bump+catalog"


def test_git_unknown_base_is_an_error(repo: Path):
    with pytest.raises(ts.SelectorError, match="unknown base ref"):
        ts.git_changes(repo, "no-such-branch")


def test_git_no_merge_base_is_an_error(repo: Path):
    _git(repo, "checkout", "-q", "--orphan", "island")
    _git(repo, "commit", "-qm", "unrelated")
    with pytest.raises(ts.SelectorError, match="no merge base"):
        ts.git_changes(repo, "master")


def test_cli_exit_codes_and_tier_exclusion(tmp_path: Path):
    def run(*a):
        return subprocess.run([sys.executable, str(REPO / "scripts/lib/test_selector.py"), *a],
                              capture_output=True, text=True)
    assert run("--changed", "no-such-ref-anywhere").returncode == 2
    assert run("--tiers", "bogus").returncode == 2
    assert run("--tools-only", "bogus").returncode == 2
    assert run("--tiers", "all", "--exclude-tiers", "bogus").returncode == 2
    r = run("--tiers", "tree-wide")
    assert r.returncode == 0 and len(r.stdout.splitlines()) == len(FLOOR)
    allt = run("--tiers", "all").stdout.splitlines()
    off = run("--tiers", "all", "--exclude-tiers", "docker-image,network").stdout.splitlines()
    dropped = {line.split("\t")[1] for line in allt} - {line.split("\t")[1] for line in off}
    assert dropped and all(INDEX[t].tier in ("docker-image", "network") for t in dropped)
    assert run("--check-headers").returncode == 0


# ── prose-only changes ──────────────────────────────────────────────────────
ZED_COMPOSE = "models/zed-1b/vllm/compose/single/int4/base.yml"
ZED_COMPOSE_TEXT = """\
# ===========================================================================
# Profile (at-a-glance):
#   Model:     Zed-1B (INT4)
#   Topology:  Single 3090
#   Drafter:   MTP n=2
#   KV:        fp8
#   Vision:    no (text only: an image part is answered
#              with a placeholder)
#   Max ctx:   262K
#   Status:    🐣 Incubating
#   Caveats:   upstream calls this a preview: tested on
#              one machine
#   Best for:  testing
# ---------------------------------------------------------------------------
# CPU-Offload-Host-RAM-GB: 30
# Zed-Future-Knob: 3
#
# Free text about the slug, wrapped
# over two lines.
services:
  zed:
    image: zzrepo/engine:v1.2.3-zz   # the pinned image
    environment:
      - FOO=${FOO:-1}       # what FOO does
      # - BAR=1
      # a note about the knobs
    entrypoint:
      - /bin/sh
      - -c
      - |
        # a shell comment is script text
        exec serve
"""
ZED_PROFILE = "scripts/lib/profiles/engines/zed.yml"
ZED_PROFILE_TEXT = """\
id: zed
# A comment about zed's lineage
families:
  - zedfam              # the zed family, a preview upstream
  # pin-current: v1.2.3-zz (booted 2026-01-01)
effort:
  evidence: >-
    The template renders
    reasoning_effort as given.
  maps: {max: xhigh}
  notes: "a one-line note"
  status_note: null
  description: Plain words here
  manual_note: 2026-01-01
  delta: 'it''s ours'
script: |
  # not a comment: script text
  run
"""
REGISTRY = "scripts/lib/profiles/registry.yaml"
REGISTRY_TEXT = """\
# generated header
entries:
  zed/one:
    compose_path: models/zed-1b/vllm/compose/single/int4/base.yml
    status_note: "Zed on one card (a preview)"
"""


def _edit(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, old
    return text.replace(old, new)


@pytest.mark.parametrize("path,text,old,new", [
    (ZED_COMPOSE, ZED_COMPOSE_TEXT, "tested on\n#              one machine",
     "tested on\n#              two machines, now wrapped\n#              over three lines"),
    (ZED_COMPOSE, ZED_COMPOSE_TEXT, "upstream calls this a preview", "no longer a preview"),
    (ZED_COMPOSE, ZED_COMPOSE_TEXT, "(text only: an image part is answered", "(text only; images are answered"),
    (ZED_COMPOSE, ZED_COMPOSE_TEXT, "Free text about the slug", "Other free text about it"),
    (ZED_COMPOSE, ZED_COMPOSE_TEXT, "# the pinned image", "# the pinned image, digest below"),
    (ZED_COMPOSE, ZED_COMPOSE_TEXT, "# what FOO does", "# FOO turns on zed"),
    (ZED_COMPOSE, ZED_COMPOSE_TEXT, "# a note about the knobs", "# another note"),
    (ZED_COMPOSE, ZED_COMPOSE_TEXT, "# Free text about the slug, wrapped", "# Since 2026-01-01: free text"),
    (ZED_PROFILE, ZED_PROFILE_TEXT, "# A comment about", "# Another comment about"),
    (ZED_PROFILE, ZED_PROFILE_TEXT, "# the zed family, a preview upstream", "# the zed family"),
    (ZED_PROFILE, ZED_PROFILE_TEXT, "    reasoning_effort as given.", "    reasoning_effort\n    as given, in two lines."),
    (ZED_PROFILE, ZED_PROFILE_TEXT, '"a one-line note"', '"another note: with \\"quotes\\""'),
    (ZED_PROFILE, ZED_PROFILE_TEXT, "Plain words here", "Other plain words"),
    (ZED_PROFILE, ZED_PROFILE_TEXT, "'it''s ours'", "'it''s ours, still'"),
    (REGISTRY, REGISTRY_TEXT, "(a preview)", "(no longer a preview)"),
])
def test_prose_edits_are_prose_only(path, text, old, new):
    ch = ts.Change(path, before=text, after=_edit(text, old, new))
    assert ts.classify(ch) == "prose"


@pytest.mark.parametrize("path,text,old,new", [
    (ZED_COMPOSE, ZED_COMPOSE_TEXT, "🐣 Incubating", "🧪 Experimental"),            # Status is parsed
    (ZED_COMPOSE, ZED_COMPOSE_TEXT, "RAM-GB: 30", "RAM-GB: 32"),                    # a directive
    (ZED_COMPOSE, ZED_COMPOSE_TEXT, "Zed-Future-Knob: 3", "Zed-Future-Knob: 4"),    # one no list names
    (ZED_COMPOSE, ZED_COMPOSE_TEXT, "#   Caveats:", "#   Caveat:"),                  # a prose field's key
    (ZED_COMPOSE, ZED_COMPOSE_TEXT, "MTP n=2", "MTP n=3"),                          # a field with readers
    (ZED_COMPOSE, ZED_COMPOSE_TEXT, "# Free text about the slug, wrapped", "# Status: free text"),  # a read key
    (ZED_COMPOSE, ZED_COMPOSE_TEXT, "Knob: 3\n#\n", "Knob: 3\n"),                   # joins free text to it
    (ZED_COMPOSE, ZED_COMPOSE_TEXT, "# - BAR=1", "# - BAR=2"),                      # commented-out config
    (ZED_COMPOSE, ZED_COMPOSE_TEXT, "# a shell comment is script text", "# changed"),  # block scalar text
    (ZED_COMPOSE, ZED_COMPOSE_TEXT, "${FOO:-1}", "${FOO:-2}"),
    (ZED_COMPOSE, ZED_COMPOSE_TEXT, "v1.2.3-zz", "v1.2.4-zz"),
    (ZED_COMPOSE, ZED_COMPOSE_TEXT, "# -------------------------------------------"
     "--------------------------------\n", ""),                                      # the schema's bound
    (ZED_PROFILE, ZED_PROFILE_TEXT, "pin-current: v1.2.3-zz", "pin-current: v1.2.4-zz"),
    (ZED_PROFILE, ZED_PROFILE_TEXT, "status_note: null", "status_note: now words"),  # null is not a string
    (ZED_PROFILE, ZED_PROFILE_TEXT, "manual_note: 2026-01-01", "manual_note: 2026-01-02"),  # a date
    (ZED_PROFILE, ZED_PROFILE_TEXT, "{max: xhigh}", "{max: high}"),
    (ZED_PROFILE, ZED_PROFILE_TEXT, "# not a comment: script text", "# changed"),
    (ZED_PROFILE, ZED_PROFILE_TEXT, "- zedfam ", "- zedfam2"),
    (ZED_PROFILE, ZED_PROFILE_TEXT, '"a one-line note"', '"an open quote'),         # unreadable
    (REGISTRY, REGISTRY_TEXT, "# generated header", "# edited header"),            # generated comments
])
def test_data_edits_are_never_prose(path, text, old, new):
    ch = ts.Change(path, before=text, after=_edit(text, old, new))
    assert ts.classify(ch) != "prose"


def test_prose_needs_both_sides_and_a_catalog_path():
    after = _edit(ZED_COMPOSE_TEXT, "# what FOO does", "# FOO turns on zed")
    assert ts.classify(ts.Change(ZED_COMPOSE, before=None, after=after)) != "prose"      # a new file
    assert ts.classify(ts.Change(ZED_COMPOSE, before=ZED_COMPOSE_TEXT, after=ZED_COMPOSE_TEXT)) != "prose"
    for elsewhere in ("services/zed/docker-compose.yml", ".github/workflows/zed.yml"):
        assert ts.classify(ts.Change(elsewhere, before=ZED_COMPOSE_TEXT, after=after)) != "prose"


def test_prose_selection_is_bounded():
    c = "models/qwen3.6-27b/vllm/compose/dual/autoround-int4/fp8-mtp.yml"
    text = (REPO / c).read_text(encoding="utf-8")
    after = ts.mutate_prose(c, text)
    assert after is not None and after != text
    sel = pick(ts.Change(c, before=text, after=after))
    assert rules(sel)[c] == "prose"
    got = set(sel.tests)
    assert FLOOR | set(ts.PROSE_GUARDS) | set(ts.PROSE_READERS) | set(ts.DOC_GUARDS) <= got
    assert not CATALOG <= got and len(got) < len(FLOOR | CATALOG)


def _catalog_yaml() -> list[str]:
    out = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z", "models", "scripts/lib/profiles"],
                         capture_output=True, text=True, encoding="utf-8", check=True).stdout
    return [p for p in out.split("\0") if p and ts.in_prose_scope(p)]


def _without_prose(o):
    if isinstance(o, dict):
        return {k: ("<prose>" if k in ts.PROSE_KEYS and isinstance(v, str) else _without_prose(v))
                for k, v in o.items()}
    if isinstance(o, list):
        return [_without_prose(x) for x in o]
    return o


def test_mutating_every_prose_span_in_the_catalog_changes_no_data():
    """The scanner never calls data prose: rot13 every prose span of every shipped
    catalog YAML and the data view, the parsed YAML apart from prose keys, and the
    registry's canonical form all stay the same."""
    yaml = pytest.importorskip("yaml")      # CI installs PyYAML (ci.yml), so it runs there
    files = _catalog_yaml()
    assert len(files) > 300
    mutated = 0
    for p in files:
        text = (REPO / p).read_text(encoding="utf-8")
        new = ts.mutate_prose(p, text)
        if new is None or new == text:
            continue
        mutated += 1
        assert ts.data_view(p, new) == ts.data_view(p, text), p
        assert _without_prose(yaml.safe_load(new)) == _without_prose(yaml.safe_load(text)), p
        assert ts.classify(ts.Change(p, before=text, after=new)) == "prose", p
    assert mutated > 300
    sys.path.insert(0, str(REPO))
    from scripts.lib.profiles import compose_registry as cr
    new = ts.mutate_prose(REGISTRY, (REPO / REGISTRY).read_text(encoding="utf-8"))
    assert cr.dump_registry_yaml(cr.parse_registry_text(new)) == new


def test_git_changes_carry_both_sides_of_catalog_yaml(tmp_path: Path):
    r = tmp_path / "r"
    (r / "models/zed-1b/vllm/compose/single/int4").mkdir(parents=True)
    _git(r, "init", "-q", "-b", "master")
    _git(r, "config", "user.email", "t@example.invalid")
    _git(r, "config", "user.name", "t")
    (r / ZED_COMPOSE).write_text(ZED_COMPOSE_TEXT, encoding="utf-8")
    _git(r, "add", "-A")
    _git(r, "commit", "-qm", "base")
    _git(r, "checkout", "-qb", "work")
    (r / ZED_COMPOSE).write_text(_edit(ZED_COMPOSE_TEXT, "# what FOO does", "# FOO turns on zed"),
                                 encoding="utf-8")
    new = "models/zed-1b/vllm/compose/single/int4/mtp.yml"
    (r / new).write_text(ZED_COMPOSE_TEXT, encoding="utf-8")            # untracked: no base side
    got = {c.path: c for c in ts.git_changes(r, "master")}
    assert ts.classify(got[ZED_COMPOSE]) == "prose"
    assert got[new].before is None and ts.classify(got[new]) == "catalog-data"
