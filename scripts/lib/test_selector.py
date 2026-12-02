#!/usr/bin/env python3
"""Pick the scripts/tests a change needs, from tier headers and the diff (stdlib only).

Backs `scripts/run-tests.sh`. Every `scripts/tests/test-*.sh` declares one tier in
its first lines, and may declare a lane:

    # c3-test-tier: tree-wide | catalog | unit | docker-image | network
    # c3-test-lane: serial-net        (binds a FIXED port: one at a time, beside the pool)
    # c3-test-lane: serial-tree       (rewrites a tracked file and restores it: runs alone)
    # c3-test-lane: serial-results    (writes results/quality/ and deletes what appeared there:
                                       one at a time with its lane, beside the pool)

Tiers (the closed set test-test-tiers.sh enforces):
  tree-wide     a property of the whole tree (no private classifier, every script
                +x, every awk under LC_NUMERIC=C ...). Fast. Runs on EVERY non-doc change.
  catalog       reads the shipped catalog: registry.yaml, the composes under
                models/, the engine/model/hardware profiles, the card pages.
  unit          one script's logic against stubs and fixtures.
  docker-image  needs a docker daemon AND pulled images for its verdict.
  network       needs the internet.

`--changed <base>` maps each changed path to a rule (`--explain` prints
`path -> rule -> tests`). The floor: every change that is not docs-only runs the
whole tree-wide tier, because those guards hold conventions no single file names
(#1341 went red on master by tripping one from a one-file diff).

Output: one `<lane>\t<path>` line per selection. Lanes: `parallel`, `serial-net`,
`serial-tree`, `serial-results`, `tools` (path is a tools/<pkg>/tests pytest suite). Exit 2 on a selection error
(unknown base ref, no merge base) -- never a silent empty or full selection.
"""
from __future__ import annotations

import argparse
import fnmatch
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

TIERS = ("tree-wide", "catalog", "unit", "docker-image", "network")
LANES = ("serial-net", "serial-tree", "serial-results")
HEADER_LINES = 40          # headers must sit in the file's first HEADER_LINES lines
TIER_RE = re.compile(r"^#\s*c3-test-tier:\s*(.*?)\s*$")
LANE_RE = re.compile(r"^#\s*c3-test-lane:\s*(.*?)\s*$")

TESTS_DIR = "scripts/tests"
PYTEST_RUNNER = "scripts/tests/test-pytest-modules.sh"   # the ONLY runner of test_*.py

# tools/ packages with their own pytest suite. tui-core is imported by both others.
TOOL_PKGS = ("tui-core", "test-console", "serve-cockpit")
TOOL_CONSUMERS = {"tui-core": TOOL_PKGS, "test-console": ("test-console",),
                  "serve-cockpit": ("serve-cockpit",)}

# ── static test lists. Every name here must exist (test_test_selector.py ratchet). ──
# Guards whose subject is documentation itself.
DOC_GUARDS = (
    "scripts/tests/test-docs-slug-tables.sh",
    "scripts/tests/test-docs-slugs-resolve.sh",
    "scripts/tests/test-docs-local-layer.sh",
)
# Root-level docs: their basenames are too common to reverse-reference (a test
# printing "BENCHMARKS.md row" does not read BENCHMARKS.md), so their readers
# are named here.
ROOT_DOC_READERS = {
    "AGENTS.md": ("scripts/tests/test-quality-passthrough.sh",),
    "BENCHMARKS.md": ("scripts/tests/test-switch-explain.sh",
                      "scripts/tests/test-submit-bench.sh"),
}
# An engine pin moved.
PIN_GUARDS = (
    "scripts/tests/test-engine-lineage.sh",
    "scripts/tests/test-compose-image-drift.sh",
    "scripts/tests/test-engine-config-reads.sh",
    "scripts/tests/test-patch-attribution.sh",
    "scripts/tests/test-switch-registry-parity.sh",
    "scripts/tests/test-launch-registry-parity.sh",
)
# Literal-old-pin hits in these areas use the pin as sample text, not resolver
# output: the same skip engine-pin-bump.sh's hand-attention report implies.
PIN_LOOKUP_SKIP_TOKENS = frozenset({"comfyui", "openwebui", "omp", "pi", "studio", "soak", "bench"})
# compose_facts is shared with the cockpit; its parity guard rides along with c3 edits.
COCKPIT_FACTS_GUARD = "scripts/tests/test-compose-facts-shared.sh"

# ── path rules ──────────────────────────────────────────────────────────────
CATALOG_CORE = frozenset({
    "scripts/lib/profiles/compose_registry.py",
    "scripts/lib/profiles/compat.py",
    "scripts/lib/profiles/registry.yaml",
    "scripts/lib/profiles/catalog_rules.py",
    "scripts/lib/profiles/export_pr.py",
})
ENGINE_PROFILE_GLOB = "scripts/lib/profiles/engines/*.yml"
PIN_DATA_GLOBS = ("scripts/lib/profiles/engine-config-reads.json",
                  "scripts/lib/profiles/engine-flags/*.json")
COMPOSE_RE = re.compile(r"^models/.+/compose/.+\.ya?ml$")
# Lines an engine-profile pin bump touches; any other changed line is catalog-shaped.
ENGINE_PIN_LINE_RE = re.compile(
    r"^\s*(spec:|display_name:|#\s*pin-(current|earlier):|base_version:|source_ref:)")
IMAGE_LINE_RE = re.compile(r"^\s*image:")
COMMENT_LINE_RE = re.compile(r"^\s*(#.*)?$")
GENERIC_BASENAMES = frozenset({"__init__.py", "conftest.py", "README.md", "config.yaml",
                               "docker-compose.yml", "pyproject.toml"})
GENERIC_TAGS = frozenset({"latest", "main", "master", "nightly", "stable", "dev"})
IMAGE_REF_RE = re.compile(r"[A-Za-z0-9][\w.\-]*(?:/[\w.\-]+)+(?::[\w.\-]+)?(?:@sha256:[0-9a-f]{64})?")
DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}")


class SelectorError(Exception):
    """A selection that must not proceed (exit 2)."""


@dataclass(frozen=True)
class Entry:
    path: str                  # repo-relative
    tier: str | None           # None = missing/invalid header (reported, never dropped)
    lane: str | None
    problems: tuple[str, ...]  # header defects test-test-tiers.sh reports
    code: str                  # file text with comment-only lines removed


@dataclass(frozen=True)
class Change:
    path: str
    diff: str = ""             # `git diff -U0` text for this path ("" = new/untracked/unknown)
    deleted: bool = False


@dataclass
class Selection:
    tests: list[str] = field(default_factory=list)      # scripts/tests/test-*.sh
    tools: list[str] = field(default_factory=list)      # tool package names
    explain: list[tuple[str, str, list[str]]] = field(default_factory=list)

    def add(self, tests=(), tools=()):
        for t in tests:
            if t not in self.tests:
                self.tests.append(t)
        for p in tools:
            if p not in self.tools:
                self.tools.append(p)


# ── test index ──────────────────────────────────────────────────────────────
def parse_headers(text: str) -> tuple[str | None, str | None, tuple[str, ...]]:
    tiers, lanes, problems = [], [], []
    for line in text.splitlines()[:HEADER_LINES]:
        m = TIER_RE.match(line)
        if m:
            tiers.append(m.group(1))
        m = LANE_RE.match(line)
        if m:
            lanes.append(m.group(1))
    tier = lane = None
    if not tiers:
        problems.append("missing '# c3-test-tier:' header")
    elif len(tiers) > 1:
        problems.append(f"{len(tiers)} '# c3-test-tier:' headers (want exactly one)")
    elif tiers[0] not in TIERS:
        problems.append(f"unknown tier '{tiers[0]}' (want one of: {' | '.join(TIERS)})")
    else:
        tier = tiers[0]
    if len(lanes) > 1:
        problems.append(f"{len(lanes)} '# c3-test-lane:' headers (want at most one)")
    elif lanes and lanes[0] not in LANES:
        problems.append(f"unknown lane '{lanes[0]}' (want: {' | '.join(LANES)})")
    elif lanes:
        lane = lanes[0]
    return tier, lane, tuple(problems)


def strip_comments(text: str) -> str:
    return "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))


def load_index(root: Path) -> dict[str, Entry]:
    index = {}
    for p in sorted((root / TESTS_DIR).glob("test-*.sh")):
        text = p.read_text(encoding="utf-8", errors="replace")
        tier, lane, problems = parse_headers(text)
        rel = p.relative_to(root).as_posix()
        index[rel] = Entry(rel, tier, lane, problems, strip_comments(text))
    return index


def load_pymodules(root: Path) -> dict[str, str]:
    """scripts/tests/test_*.py -> comment-stripped text (all run by test-pytest-modules.sh)."""
    return {p.relative_to(root).as_posix(): strip_comments(p.read_text(encoding="utf-8", errors="replace"))
            for p in sorted((root / TESTS_DIR).glob("test_*.py"))}


def by_tiers(index: dict[str, Entry], tiers) -> list[str]:
    """Tests in `tiers`, plus every test with a broken header: a test nobody can
    classify is RUN (and test-test-tiers.sh fails on it), never silently dropped."""
    return [t for t, i in index.items() if i.tier in tiers or i.tier is None]


def floor(index):
    return by_tiers(index, ("tree-wide",))


# ── matching helpers ────────────────────────────────────────────────────────
def _stem_variants(path: str) -> set[str]:
    stem = Path(path).name.split(".")[0]
    return {stem, stem.replace("_", "-"), stem.replace("-", "_")} - {""}


def stem_matches(path: str, index, pymods) -> tuple[list[str], bool]:
    """`test-*<stem>*.sh` by name (and whether any `test_*<stem>*.py` matched).
    Stems under 4 characters must match a whole dash-separated name token."""
    hits, py_hit = [], False
    for stem in _stem_variants(path):
        dashed = stem.replace("_", "-")
        for t in index:
            name = Path(t).name[len("test-"):-len(".sh")]
            if (len(dashed) >= 4 and dashed in name) or dashed in name.split("-"):
                hits.append(t)
        for m in pymods:
            name = Path(m).name[len("test_"):-len(".py")]
            if (len(stem) >= 4 and stem.replace("-", "_") in name) or stem in name.split("_"):
                py_hit = True
    return sorted(set(hits)), py_hit


def _ref_patterns(path: str) -> list[re.Pattern]:
    """How a test names `path` in code: its repo path, its path below scripts/ or
    tools/, its basename (unless generic), and for a .py its dotted module."""
    pats = {re.escape(path)}
    parts = path.split("/")
    if parts[0] in ("scripts", "tools") and len(parts) > 1:
        pats.add(r"(?<![\w.-])" + re.escape("/".join(parts[1:])))
        name = parts[-1]
        if name not in GENERIC_BASENAMES:
            pats.add(r"(?<![\w.-])" + re.escape(name) + r"(?![\w-])")
        if name.endswith(".py"):
            mod = path[:-3].replace("/", ".")
            pats.add(re.escape(mod) + r"\b")
            pats.add(r"\b(?:from|import)\s+" + re.escape(Path(name).stem) + r"\b")
    return [re.compile(p) for p in pats]


# This selector's own unit tests name dozens of repo paths as test DATA; counting
# them as references would add test-pytest-modules.sh to every one of those edits.
# A change to the selector still reaches them by stem (test_*test_selector*.py).
NOT_A_REFERENCE = frozenset({"scripts/tests/test_test_selector.py"})


def reverse_refs(path: str, index, pymods) -> tuple[list[str], bool]:
    """Tests whose CODE (comment lines dropped) names `path`; True if a test_*.py does."""
    pats = _ref_patterns(path)
    hits = [t for t, i in index.items() if t != path and any(p.search(i.code) for p in pats)]
    py_hit = any(any(p.search(code) for p in pats) for m, code in pymods.items()
                 if m != path and m not in NOT_A_REFERENCE)
    return hits, py_hit


def _changed_lines(diff: str) -> list[str]:
    out = []
    for line in diff.splitlines():
        if line.startswith(("+++", "---", "@@", "diff ", "index ")):
            continue
        if line[:1] in "+-":
            out.append(line[1:])
    return out


def compose_pin_only(diff: str) -> bool:
    lines = _changed_lines(diff)
    return bool(lines) and any(IMAGE_LINE_RE.match(l) for l in lines) and all(
        IMAGE_LINE_RE.match(l) or COMMENT_LINE_RE.match(l) for l in lines)


def engine_profile_pin_only(diff: str) -> bool:
    lines = _changed_lines(diff)
    return bool(lines) and all(ENGINE_PIN_LINE_RE.match(l) or not l.strip() for l in lines)


def old_pins(diff: str) -> list[str]:
    """The strings engine-pin-bump.sh greps for: the OLD tag (or digest) of every
    image reference on a removed line; the full reference when the tag is generic."""
    found = []
    for line in diff.splitlines():
        if not line.startswith("-") or line.startswith("---"):
            continue
        body = line[1:]
        for d in DIGEST_RE.findall(body):
            found.append(d)
        for ref in IMAGE_REF_RE.findall(DIGEST_RE.sub("", body)):
            if ":" not in ref.rsplit("/", 1)[-1]:
                continue
            tag = ref.rsplit(":", 1)[1]
            found.append(ref if (tag in GENERIC_TAGS or len(tag) < 4) else tag)
    return list(dict.fromkeys(found))


def pin_literal_hits(pins, index) -> list[str]:
    hits = []
    for t, info in index.items():
        tokens = set(Path(t).name[len("test-"):-len(".sh")].split("-"))
        if tokens & PIN_LOOKUP_SKIP_TOKENS:
            continue
        if any(pin in info.code for pin in pins):
            hits.append(t)
    return hits


def is_doc(path: str) -> bool:
    return path.startswith("docs/") or path.endswith(".md")


# ── the rule table ──────────────────────────────────────────────────────────
def classify(ch: Change) -> str:
    p = ch.path
    if p.startswith(TESTS_DIR + "/"):
        name = Path(p).name
        if fnmatch.fnmatch(name, "test-*.sh") and p.count("/") == 2:
            return "test-itself"
        if fnmatch.fnmatch(name, "test_*.py") and p.count("/") == 2:
            return "pytest-module"
        return "test-helper"
    if is_doc(p):
        return "docs"
    parts = p.split("/")
    if parts[0] == "tools" and len(parts) > 2 and parts[1] in TOOL_PKGS:
        return "tools-package"
    if p in CATALOG_CORE:
        return "catalog-core"
    if fnmatch.fnmatch(p, ENGINE_PROFILE_GLOB):
        # only pin lines changed -> a pin bump; a new, deleted or reshaped profile is catalog-shaped
        return "pin-bump" if engine_profile_pin_only(ch.diff) else "pin-bump+catalog"
    if any(fnmatch.fnmatch(p, g) for g in PIN_DATA_GLOBS):
        return "pin-bump"
    if COMPOSE_RE.match(p) and compose_pin_only(ch.diff):
        return "pin-bump"
    if parts[0] == "models" or (p.startswith("scripts/lib/profiles/")
                                and p.endswith((".yml", ".yaml", ".json"))):
        return "catalog-data"
    if (parts[0] in ("scripts", "tools")) and p.endswith((".sh", ".py")):
        return "script"
    return "unmapped"


def select(changes: list[Change], index: dict[str, Entry], pymods: dict[str, str]) -> Selection:
    sel = Selection()
    code_change = False
    for ch in changes:
        rule = classify(ch)
        picked: list[str] = []
        tools: list[str] = []
        py = False

        def stem_and_refs():
            nonlocal py
            s, py_s = stem_matches(ch.path, index, pymods)
            r, py_r = reverse_refs(ch.path, index, pymods)
            py = py or py_s or py_r
            return s + r

        if rule == "test-itself":
            picked = [ch.path] if (ch.path in index and not ch.deleted) else []
        elif rule == "pytest-module":
            py = True
        elif rule == "test-helper":      # fixtures/, lib-*: the tests that name them
            picked, py = reverse_refs(ch.path, index, pymods)
            rel = ch.path[len(TESTS_DIR) + 1:]
            picked += [t for t, i in index.items() if rel in i.code]
            py = py or any(rel in c for c in pymods.values())
        elif rule == "docs":
            picked = list(DOC_GUARDS)
            if "/" in ch.path:
                picked += [t for t, i in index.items() if ch.path in i.code]
            picked += list(ROOT_DOC_READERS.get(ch.path, ()))
        elif rule == "tools-package":
            pkg = ch.path.split("/")[1]
            tools = list(TOOL_CONSUMERS[pkg])
            if pkg == "serve-cockpit" and Path(ch.path).name in ("data.py", "compose_facts.py"):
                picked = [COCKPIT_FACTS_GUARD]
        elif rule == "catalog-core":
            picked = by_tiers(index, ("catalog",)) + stem_and_refs()
        elif rule in ("pin-bump", "pin-bump+catalog"):
            picked = list(PIN_GUARDS) + pin_literal_hits(old_pins(ch.diff), index)
            if rule == "pin-bump+catalog":
                picked += by_tiers(index, ("catalog",))
            picked += reverse_refs(ch.path, index, pymods)[0]
        elif rule == "catalog-data":
            picked = by_tiers(index, ("catalog",)) + reverse_refs(ch.path, index, pymods)[0]
        else:  # script, unmapped
            picked = stem_and_refs()
        if py:
            picked.append(PYTEST_RUNNER)
        if rule != "docs":
            code_change = True
        picked = [t for t in dict.fromkeys(picked) if t in index]
        sel.add(picked, tools)
        sel.explain.append((ch.path, rule, picked + [f"tools/{p}/tests" for p in tools]))
    if code_change or not changes:
        fl = floor(index)
        sel.add(fl)
        why = "tree-wide floor (every non-doc change)" if changes else \
            "no changes vs base: the tree-wide floor only"
        sel.explain.append(("*", why, fl))
    return sel


# ── git layer ───────────────────────────────────────────────────────────────
def _git(root: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise SelectorError(f"git {' '.join(args)} failed: {r.stderr.strip() or r.returncode}")
    return r.stdout


def git_changes(root: Path, base: str) -> list[Change]:
    try:
        _git(root, "rev-parse", "--verify", "--quiet", f"{base}^{{commit}}")
    except SelectorError:
        raise SelectorError(f"unknown base ref '{base}' -- fetch it first (git fetch origin) "
                            "or pass a ref that exists here") from None
    try:
        mb = _git(root, "merge-base", base, "HEAD").strip()
    except SelectorError:
        mb = ""
    if not mb:   # an empty merge base must never stand in for HEAD
        hint = " (this is a shallow clone: git fetch --unshallow)" if \
            _git(root, "rev-parse", "--is-shallow-repository").strip() == "true" else ""
        raise SelectorError(f"no merge base between '{base}' and HEAD{hint}")
    paths: dict[str, None] = {}
    # --no-renames: a committed rename must list the old path too (deleted), not only the new one
    for p in _git(root, "diff", "--name-only", "--no-renames", "-z", f"{base}...HEAD").split("\0"):
        if p:
            paths[p] = None
    entries = _git(root, "status", "--porcelain=v1", "-z", "-uall").split("\0")
    i = 0
    while i < len(entries):
        e = entries[i]
        i += 1
        if len(e) < 4:
            continue
        xy, p = e[:2], e[3:]
        paths[p] = None
        if "R" in xy or "C" in xy:      # rename/copy: the next field is the source path
            if i < len(entries) and entries[i]:
                paths[entries[i]] = None
            i += 1
    changes = []
    for p in paths:
        exists = (root / p).exists()
        diff = _git(root, "diff", "-U0", mb, "--", p) if (p.endswith((".yml", ".yaml", ".json"))) else ""
        changes.append(Change(p, diff, deleted=not exists))
    return changes


# ── CLI ─────────────────────────────────────────────────────────────────────
def lane_of(index, test):
    return index[test].lane or "parallel"


def emit(index, tests, tools, out=sys.stdout):
    for t in tests:
        out.write(f"{lane_of(index, t)}\t{t}\n")
    for p in tools:
        out.write(f"tools\ttools/{p}/tests\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--tiers", help="comma list of tiers to list (or 'all')")
    g.add_argument("--changed", metavar="BASE", help="select for paths changed since BASE")
    g.add_argument("--tools-only", nargs="?", const="all", metavar="PKG",
                   help="list only the tools/ pytest suites (all, or one package)")
    g.add_argument("--check-headers", action="store_true",
                   help="print every header defect; exit 1 if any")
    ap.add_argument("--include-tools", action="store_true", help="add all tools/ suites")
    ap.add_argument("--explain", action="store_true", help="with --changed: path -> rule -> tests on stderr")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    a = ap.parse_args(argv)
    root = Path(a.root)
    index = load_index(root)
    if not index:
        print(f"test_selector: no {TESTS_DIR}/test-*.sh under {root}", file=sys.stderr)
        return 2

    if a.check_headers:
        bad = [(t, i.problems) for t, i in index.items() if i.problems]
        for t, probs in bad:
            for pr in probs:
                print(f"{t}: {pr}")
        return 1 if bad else 0

    broken = [t for t, i in index.items() if i.problems]
    for t in broken:
        print(f"test_selector: WARNING {t}: {'; '.join(index[t].problems)} -- run anyway; "
              "test-test-tiers.sh fails on it", file=sys.stderr)

    tools: list[str] = list(TOOL_PKGS) if a.include_tools else []
    if a.tools_only is not None:
        if a.tools_only != "all" and a.tools_only not in TOOL_PKGS:
            print(f"test_selector: unknown tools package '{a.tools_only}' "
                  f"(want one of: {' '.join(TOOL_PKGS)})", file=sys.stderr)
            return 2
        emit(index, [], list(TOOL_PKGS) if a.tools_only == "all" else [a.tools_only])
        return 0
    if a.tiers:
        want = TIERS if a.tiers == "all" else tuple(a.tiers.split(","))
        unknown = [t for t in want if t not in TIERS]
        if unknown:
            print(f"test_selector: unknown tier(s) {unknown}", file=sys.stderr)
            return 2
        emit(index, by_tiers(index, want), tools)
        return 0

    try:
        changes = git_changes(root, a.changed)
    except SelectorError as e:
        print(f"test_selector: {e}", file=sys.stderr)
        return 2
    sel = select(changes, index, load_pymodules(root))
    for p in tools:
        sel.add((), [p])
    if a.explain:
        for path, rule, picked in sel.explain:
            shown = ", ".join(Path(t).name if t.endswith(".sh") else t for t in picked) or "(none)"
            if path == "*":
                shown = f"{len(picked)} tree-wide tests"
            print(f"  {path} -> {rule} -> {shown}", file=sys.stderr)
        print(f"  = {len(sel.tests)} tests" + (f" + tools: {', '.join(sel.tools)}" if sel.tools else ""),
              file=sys.stderr)
    emit(index, sel.tests, sel.tools)
    return 0


if __name__ == "__main__":
    sys.exit(main())
