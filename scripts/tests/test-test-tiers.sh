#!/usr/bin/env bash
# c3-test-tier: tree-wide
# test-test-tiers — every scripts/tests/test-*.sh declares the tier it runs in.
#
# scripts/run-tests.sh picks tests by tier (--tier0 / --catalog / --offline / --all)
# and by change (--changed <base>, via scripts/lib/test_selector.py). Both read one
# header in the first lines of each test:
#
#     # c3-test-tier: tree-wide | catalog | unit | docker-image | network
#     # c3-test-lane: serial-net | serial-tree | serial-results   (optional: see run-tests.sh)
#
# A test with no header, a typo'd tier or two headers is still RUN by every mode
# (the selector never drops a test it cannot classify), but it fails here, so CI
# classification is strict from the first day. A typo'd lane would silently run a
# fixed-port test in parallel, so lanes are checked too.
#
# The tree-wide tier replaces the old Tier-0 one-liner in AGENTS.md, which found
# its guards by grepping for `grep -rn|grep -rE|grep -rl` plus six named ones.
# That discovery was automatic; a hand-set header is not, and a hand-kept list
# of these guards had already drifted once (10 missing by 2026-09-28). So the old
# rule still applies here: a test that greps the tree, or one of the six, must be
# tagged tree-wide unless it is listed in SLOW_TREE_GREPPERS below.
#
# It also holds the selector's own tables (the doc guards, the pin guards, the
# root-doc readers ...) to files that exist, since the selector skips a name it
# cannot find rather than failing.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
export PYTHONDONTWRITEBYTECODE=1   # importing the selector must not leave a __pycache__ in the tree
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

python3 - <<'PY'
import re, sys
from pathlib import Path
sys.path.insert(0, "scripts/lib")
import test_selector as ts
from test_selector import parse_headers

# The closed set, pinned here rather than read from the selector: widening it is a
# decision, and this is where it has to be made on purpose.
TIERS = ("tree-wide", "catalog", "unit", "docker-image", "network")

# Tree-grepping tests deliberately NOT in the tree-wide tier, because they are slow
# and grep the tree only incidentally. Each entry must still exist, still match the
# old discovery rule and still be tagged something else, or it is stale and fails.
SLOW_TREE_GREPPERS = {
    "test-bench-capture.sh": "249 s of fake-server bench runs; one internal compose grep",
    "test-litellm-sync.sh": "80 s of gateway renders; one internal compose grep",
}
# The old Tier-0 rule (`grep -rn|-rE|-rl`), widened to every recursive spelling:
# -r / -R inside any flag cluster (-rqE, -nR ...), --recursive, and find | xargs grep
# or find -exec grep.
OLD_DISCOVERY = re.compile(
    r"\bgrep\s+(?:-[A-Za-z]*[rR][A-Za-z]*|--recursive|--dereference-recursive)\b"
    r"|\bfind\b[^\n]*(?:\|\s*xargs\b[^\n]*\bgrep\b|-exec\s+(?:command\s+)?grep\b)")
OLD_NAMED = {f"test-{n}.sh" for n in ("script-permissions", "locale-utf8", "numeric-locale",
                                     "no-bare-grep", "config-single-parser", "tests-never-launch")}
GLOSS = ("tree-wide = a whole-tree invariant, seconds; catalog = reads the shipped catalog "
         "(registry, composes, profiles); unit = one script against stubs/fixtures; "
         "docker-image = needs pulled images; network = needs the internet")

bad = []
if tuple(ts.TIERS) != TIERS:
    bad.append(f"scripts/lib/test_selector.py's TIERS {ts.TIERS} differ from the closed set {TIERS}")
# every test file, subdirectories included: a test that runs outside run-tests.sh still
# says what it needs
tests = sorted(Path("scripts/tests").rglob("test-*.sh"))
# The selector indexes scripts/tests/test-*.sh only, so a test one level down is run by
# nothing unless its directory is a deliberate exception. Each entry must still hold a test.
UNINDEXED_DIRS = {
    "tier2": "needs a real GPU and a model; run by hand (see its header)",
}
for t in tests:
    sub = t.parent.relative_to("scripts/tests").as_posix()
    if sub != "." and sub not in UNINDEXED_DIRS:
        bad.append(f"{t}: run-tests.sh never runs a test in scripts/tests/{sub}/ -- move it up to "
                   f"scripts/tests/, or add '{sub}' to UNINDEXED_DIRS in test-test-tiers.sh with the reason")
for d in sorted(UNINDEXED_DIRS):
    if not list(Path("scripts/tests", d).glob("test-*.sh")):
        bad.append(f"UNINDEXED_DIRS: scripts/tests/{d}/ holds no test any more -- remove the stale entry")
tiers = {}
for t in tests:
    text = t.read_text(encoding="utf-8", errors="replace")
    tier, lane, problems = parse_headers(text)
    tiers[str(t)] = tier
    if problems and tier is None:
        want = "tree-wide" if (OLD_DISCOVERY.search(text) or t.name in OLD_NAMED) else "unit"
        how = ("add as line 2" if "missing" in problems[0] else
               "keep exactly one line" if "headers" in problems[0] else "make it")
        bad.append(f"{t}: {'; '.join(problems)}\n"
                   f"     {how}:  # c3-test-tier: {want}\n"
                   f"     (one of: {' | '.join(TIERS)} -- {GLOSS})")
    elif problems:   # a lane defect: a typo'd lane would run a fixed-port test in parallel
        bad.append(f"{t}: {'; '.join(problems)}")

discovered = [t for t in tests
              if OLD_DISCOVERY.search(t.read_text(encoding="utf-8", errors="replace")) or t.name in OLD_NAMED]
for t in discovered:
    if tiers.get(str(t)) not in (None, "tree-wide") and t.name not in SLOW_TREE_GREPPERS:
        bad.append(f"{t}: greps the tree (the old Tier-0 rule) but is tagged '{tiers[str(t)]}'\n"
                   f"     tag it '# c3-test-tier: tree-wide', or add it to SLOW_TREE_GREPPERS in "
                   f"test-test-tiers.sh with the reason")
for name, why in sorted(SLOW_TREE_GREPPERS.items()):
    p = Path("scripts/tests") / name
    if not p.exists():
        bad.append(f"SLOW_TREE_GREPPERS: {name} no longer exists -- remove the stale entry")
    elif not OLD_DISCOVERY.search(p.read_text(encoding="utf-8", errors="replace")):
        bad.append(f"SLOW_TREE_GREPPERS: {name} no longer greps the tree -- remove the stale entry")
    elif tiers.get(str(p)) == "tree-wide":
        bad.append(f"SLOW_TREE_GREPPERS: {name} is tagged tree-wide now -- remove the stale entry")

# The selector's own tables name tests and paths, and select() drops a name it
# cannot find, so a deleted or renamed test would quietly fall out of its rule
# (a doc edit losing its doc guard). Every entry must exist; checked here because
# this tier runs on every change, including the one that deletes the test.
table_files = (list(ts.DOC_GUARDS) + list(ts.PIN_GUARDS) + [ts.COCKPIT_FACTS_GUARD, ts.PYTEST_RUNNER]
               + list(ts.PROSE_GUARDS) + list(ts.PROSE_READERS)
               + [t for v in ts.ROOT_DOC_READERS.values() for t in v] + list(ts.NOT_A_REFERENCE)
               + list(ts.ROOT_DOC_READERS) + list(ts.CATALOG_CORE)
               + list(ts.CODE_READERS) + [t for v in ts.CODE_READERS.values() for t in v])
table_dirs = [f"tools/{p}/tests" for p in ts.TOOL_PKGS]
for f in table_files:
    if not Path(f).is_file():
        bad.append(f"scripts/lib/test_selector.py names {f}, which does not exist -- update the table")
for d in table_dirs:
    if not Path(d).is_dir():
        bad.append(f"scripts/lib/test_selector.py names {d}, which does not exist -- update TOOL_PKGS")

# Refuse a vacuous pass.
if len(tests) < 100:
    bad.append(f"only {len(tests)} scripts/tests/test-*.sh found -- the glob is pointed at the wrong tree")
if len(discovered) < 20:
    bad.append(f"only {len(discovered)} tree-grepping tests discovered -- the discovery rule is broken")
n_floor = sum(1 for v in tiers.values() if v == "tree-wide")

if bad:
    print("FAIL: test tier headers", file=sys.stderr)
    for b in bad:
        print(f"  ✗ {b}", file=sys.stderr)
    sys.exit(1)
counts = {k: sum(1 for v in tiers.values() if v == k) for k in TIERS}
print(f"  ✓ {len(tests)} tests carry exactly one valid tier header: "
      + ", ".join(f"{k} {n}" for k, n in counts.items()))
print(f"  ✓ {len(discovered)} tests match the old Tier-0 rule: {len(discovered) - len(SLOW_TREE_GREPPERS)} "
      f"tagged tree-wide, {len(SLOW_TREE_GREPPERS)} listed slow; the tree-wide tier holds {n_floor}")
print(f"  ✓ the selector's {len(table_files) + len(table_dirs)} named tests and paths all exist")
print("PASS: test-test-tiers")
PY
