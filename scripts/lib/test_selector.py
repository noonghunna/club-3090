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
(#1341 went red on master by tripping one from a one-file diff). A catalog YAML
changed only in prose (see prose_only) keeps the floor but not the catalog tier.

Output: one `<lane>\t<path>` line per selection. Lanes: `parallel`, `serial-net`,
`serial-tree`, `serial-results`, `tools` (path is a tools/<pkg>/tests pytest suite).
Exit 2 on a selection error (unknown base ref, no merge base) -- never a silent empty
or full selection.
"""
from __future__ import annotations

import argparse
import fnmatch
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

# ── static test lists. Every name here must exist (test-test-tiers.sh checks). ──
# Guards whose subject is documentation itself. One entry per guard; add new ones here.
DOC_GUARDS = (
    "scripts/tests/test-docs-slug-tables.sh",
    "scripts/tests/test-docs-slugs-resolve.sh",
    "scripts/tests/test-docs-local-layer.sh",
    "scripts/tests/test-agents-md-links.sh",
)
# Root-level docs: their basenames are too common to reverse-reference (a test
# printing "BENCHMARKS.md row" does not read BENCHMARKS.md), so their readers
# are named here.
ROOT_DOC_READERS = {
    "AGENTS.md": ("scripts/tests/test-quality-passthrough.sh",),
    "BENCHMARKS.md": ("scripts/tests/test-switch-explain.sh",
                      "scripts/tests/test-submit-bench.sh",
                      "scripts/tests/test-benchmarks-new-rows.sh"),
}
# Code a test reaches only through another module, so no name or stem leads to it:
# the model-facts check imports deriver.py and compat.py via model_facts.py. Also the
# repo's hooks: the git hooks install-hooks.sh copies, the Claude Code guard and the
# settings and .gitignore lines that wire it, all held by test-claude-hooks.sh.
CODE_READERS = {
    "scripts/lib/profiles/deriver.py": ("scripts/tests/test-check-model-facts.sh",),
    "scripts/lib/profiles/compat.py": ("scripts/tests/test-check-model-facts.sh",),
    "scripts/lib/profiles/model_facts.py": ("scripts/tests/test-check-model-facts.sh",),
    "scripts/install-hooks.sh": ("scripts/tests/test-claude-hooks.sh",),
    "scripts/lib/git-hooks/pre-push.py": ("scripts/tests/test-claude-hooks.sh",),
    "scripts/lib/git-hooks/commit-msg.py": ("scripts/tests/test-claude-hooks.sh",),
    "scripts/lib/claude-hook-repo-guard.py": ("scripts/tests/test-claude-hooks.sh",),
    ".claude/settings.json": ("scripts/tests/test-claude-hooks.sh",),
    ".gitignore": ("scripts/tests/test-claude-hooks.sh",),
}
# A prose-only change (see prose_only): the guards of FORM, which a prose edit can break
# without touching data (a stray quote, a dropped schema line, a non-canonical registry).
PROSE_GUARDS = (
    "scripts/tests/test-registry-yaml-roundtrip.sh",   # registry.yaml stays canonical
    "scripts/tests/test-compose-status-drift.sh",      # the header's Status still parses
    "scripts/tests/test-compose-registry-disk.sh",
    "scripts/tests/test-profiles-compat.sh",           # every profile still loads, strictly
)
# Tests that read catalog prose itself. Measured, not guessed: every prose span in the
# catalog rot13'd (scripts/maintenance/prose-readers-probe.sh), then today's selection
# run; these are the tests that went red. Re-run the probe when a test starts reading
# prose. A reader missed here still runs on master, where CI runs everything.
PROSE_READERS = (
    "scripts/tests/test-bench-capture.sh",   # the moecache composes document LLAMA_ARG_LOG_VERBOSITY=4
    "scripts/tests/test-catalog-attach.sh",  # a copied compose keeps its sibling's Caveats text
)
# An engine pin moved.
PIN_GUARDS = (
    "scripts/tests/test-engine-lineage.sh",
    "scripts/tests/test-compose-image-drift.sh",
    "scripts/tests/test-engine-config-reads-check.sh",
    "scripts/tests/test-engine-config-reads.sh",
    "scripts/tests/test-engine-flags-snapshot.sh",
    "scripts/tests/test-patch-attribution.sh",
    "scripts/tests/test-patches-on-image.sh",   # docker-image tier: --offline (CI) leaves it out
    "scripts/tests/test-switch-registry-parity.sh",
    "scripts/tests/test-launch-registry-parity.sh",
)
# Literal-old-pin hits in these areas use the pin as sample text, not resolver
# output: the same skip engine-pin-bump.sh's hand-attention report implies.
PIN_LOOKUP_SKIP_TOKENS = frozenset({"comfyui", "openwebui", "omp", "pi", "studio", "soak", "bench"})
# compose_facts is shared with the cockpit; its parity guard rides along with c3 edits.
COCKPIT_FACTS_GUARD = "scripts/tests/test-compose-facts-shared.sh"
# Files that name repo paths as DATA, not as code they run: this selector (its
# tables) and its own unit tests (their fixtures). Counting them as references would
# select their tests for every path they mention. A change to either still reaches
# its tests by stem (test_*test_selector*.py).
NOT_A_REFERENCE = frozenset({"scripts/tests/test_test_selector.py", "scripts/lib/test_selector.py"})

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
# .github/ holds inputs that programs parse (export_pr.py and submit-bench.sh fill PR
# bodies from the PR templates), so a change there is code here, not docs.
NOT_DOC_PREFIXES = (".github/",)
# Tree-wide guards grep these trees with no file filter (test-studio-derig greps
# scripts/ and services/), so a doc under them keeps the floor.
FLOOR_DOC_PREFIXES = ("scripts/", "services/")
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

# ── prose-only changes ──────────────────────────────────────────────────────
# A catalog YAML (a compose, registry.yaml, a profile) whose every changed byte is
# PROSE: comments, the text of the keys below, and the compose header fields no code
# parses. prose_segments() marks those spans; data_view() is the file without them.
# When base and head have the same data view the change is prose-only: it gets
# PROSE_GUARDS + PROSE_READERS + the tests that name the file, not the catalog tier.
# Whatever the scanner can't read with certainty (a quote still open at the end of a
# line) has no view, and no view never counts as prose: today's rule applies.
PROSE_KEYS = frozenset({"status_note", "manual_note", "evidence", "description", "notes", "delta"})
# Compose comment lines shaped `# Key: value` (compose_header.py's field shape). Code
# reads these keys' values (compose_registry, the report and quality tools, health.sh,
# kv-calc.py), so their lines and the lines continuing them are DATA. So is every
# directive: a key that is one hyphenated token (CPU-Offload-*, Requires-*, Tensor-parallel,
# Engine-profile, Strata-PLE-*, ...), which compose-meta.sh, the preflight and the
# offload / arch drift guards parse.
DATA_HEADER_KEYS = frozenset({"Profile (at-a-glance)", "Status", "Quality", "Drafter", "KV", "Sampling",
                              "Placement", "Provenance"})
DIRECTIVE_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.]*(?:-[A-Za-z0-9_.]+)+$")
# Schema fields whose values only people read: the key stays in the data view (so a
# dropped or renamed field is not prose), the value is prose. Any OTHER key-shaped line
# is a sentence holding a colon ("Since 2026-08-29: ..."), prose key and all; there are
# hundreds. Whether a test reads one is measured, not assumed: the probe rot13s those
# lines whole, keys included.
PROSE_HEADER_FIELDS = frozenset({"Model", "Topology", "Vision", "Max ctx", "Genesis", "Engine",
                                 "Caveats", "Best for"})
HEADER_KEY_RE = re.compile(r"^#(\s{0,4})([A-Za-z][A-Za-z0-9 ._()/-]*?):(\s|$)")
HEADER_RULE_RE = re.compile(r"^#\s*[-=]{3,}")             # `# ----` / `# ====`: the schema's bounds
PIN_COMMENT_RE = re.compile(r"^\s*#\s*pin-(current|earlier):")   # lineage_pin.py, strata_pin_bump.py
# An indented comment in a compose body that is commented-out config, not prose.
COMMENTED_DATA_RE = re.compile(r"^\s+#\s*(-\s|[\w.-]+:(\s|$)|[A-Z_][A-Z0-9_]*=)")
YAML_KEY_RE = re.compile(r"^(\s*)(?:-\s+)?([A-Za-z_][\w.-]*)\s*:(?:\s+(.*))?$")
BLOCK_SCALAR_RE = re.compile(r"^[|>][-+0-9]*$")
DASH_BLOCK_RE = re.compile(r"^(\s*)-\s+[|>][-+0-9]*$")
DQ_SCALAR_RE = re.compile(r'^"(?:[^"\\]|\\.)*"$')
SQ_SCALAR_RE = re.compile(r"^'(?:[^']|'')*'$")
# A plain value YAML reads as something other than a string is data, even under a prose key.
YAML_SPECIAL_RE = re.compile(r"^(?:~|null|Null|NULL|true|True|TRUE|false|False|FALSE|yes|Yes|YES|no|No|NO|"
                             r"on|On|ON|off|Off|OFF|[-+]?(?:\.?[0-9][0-9_]*(?:\.[0-9_]*)?(?:[eE][-+]?[0-9]+)?|\.inf|\.nan))$")
# registry.yaml is generated: its emitter writes the comments too, so editing one is a
# change of form (migrate_registry_to_yaml.py --check fails), not prose.
GENERATED_COMMENTS = frozenset({"scripts/lib/profiles/registry.yaml"})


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
    before: str | None = None  # base and head text of a catalog YAML (None = absent/unknown):
    after: str | None = None   # what prose_only() compares


@dataclass
class Corpus:
    """What a selection reads: the bash tests, the pytest modules, and (for the
    lookups that follow code to its tests elsewhere) the non-test code under
    scripts/ and tools/, and the tools packages' own tests."""
    index: dict[str, Entry]
    pymods: dict[str, str] = field(default_factory=dict)
    code: dict[str, str] = field(default_factory=dict)            # importer candidates
    tooltests: dict[str, dict[str, str]] = field(default_factory=dict)   # pkg -> file -> text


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


# ── loading ─────────────────────────────────────────────────────────────────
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


def _read(p: Path) -> str:
    return strip_comments(p.read_text(encoding="utf-8", errors="replace"))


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
    return {p.relative_to(root).as_posix(): _read(p) for p in sorted((root / TESTS_DIR).glob("test_*.py"))}


def load_code(root: Path) -> dict[str, str]:
    """Non-test code that can import or source a changed file: scripts/** and the
    tools/ files outside the three tools packages (whose importers are their own suites)."""
    out = {}
    for pat in ("scripts/**/*.sh", "scripts/**/*.py", "tools/**/*.py", "tools/**/*.sh"):
        for p in root.glob(pat):
            rel = p.relative_to(root).as_posix()
            parts = rel.split("/")
            if rel.startswith(TESTS_DIR + "/") or ".venv" in parts or rel in NOT_A_REFERENCE \
                    or (parts[0] == "tools" and len(parts) > 1 and parts[1] in TOOL_PKGS):
                continue
            out[rel] = _read(p)
    return out


def load_tooltests(root: Path) -> dict[str, dict[str, str]]:
    return {pkg: {p.relative_to(root).as_posix(): _read(p)
                  for p in sorted((root / "tools" / pkg / "tests").glob("*.py"))}
            for pkg in TOOL_PKGS}


def load_corpus(root: Path) -> Corpus:
    return Corpus(load_index(root), load_pymodules(root), load_code(root), load_tooltests(root))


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


def stem_matches(path: str, c: Corpus) -> tuple[list[str], bool]:
    """`test-*<stem>*.sh` by name (and whether any `test_*<stem>*.py` matched).
    Stems under 4 characters must match a whole dash-separated name token."""
    hits, py_hit = [], False
    for stem in _stem_variants(path):
        dashed = stem.replace("_", "-")
        for t in c.index:
            name = Path(t).name[len("test-"):-len(".sh")]
            if (len(dashed) >= 4 and dashed in name) or dashed in name.split("-"):
                hits.append(t)
        for m in c.pymods:
            name = Path(m).name[len("test_"):-len(".py")]
            if (len(stem) >= 4 and stem.replace("-", "_") in name) or stem in name.split("_"):
                py_hit = True
    return sorted(set(hits)), py_hit


def _ref_patterns(path: str) -> list[re.Pattern]:
    """How code names `path`: its repo path, its path below scripts/ or tools/, its
    basename (unless generic), and for a .py its dotted module."""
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


# A line that copies a whole directory into a fixture tree.
_COPY_CONTEXT = r"\bcp\s+-[A-Za-z]*[rRa]|copytree|copy_trees|_COPY_TREES|\brsync\b"


def _dir_ref_patterns(path: str) -> list[re.Pattern]:
    """A directory holding `path`, copied whole into a fixture tree: `cp -r docs "$T/"`,
    `_COPY_TREES = (".github/PULL_REQUEST_TEMPLATE",)`. The directory name, on a line
    that copies, followed by a quote, a space, a bracket, a comma, the end, or a slash
    then one of those (`docs/*`). A test that copies a tree reads the files in it."""
    parts = path.split("/")[:-1]
    # the copy's SOURCE: a repo-relative path, bare or under the test's root variable --
    # not a destination such as "$T/docs/" or "$r/.github/"
    src = r"(?:(?<=[\s\"'(=,\[])|(?<=ROOT/)|(?<=ROOT}/)|(?<=_DIR/)|(?<=_DIR}/)|(?<=REPO/)|(?<=REPO}/))"
    return [re.compile(r"^(?=[^\n]*(?:" + _COPY_CONTEXT + r"))[^\n]*" + src + re.escape("/".join(parts[:i]))
                       + r"(?=$|[\"'\s)\],]|/[\"'\s*)\],])", re.M)
            for i in range(1, len(parts) + 1)]


def _named_in(pats, texts: dict[str, str], skip=()) -> list[str]:
    return [k for k, t in texts.items() if k not in skip and any(p.search(t) for p in pats)]


def _refs(pats, path: str, c: Corpus) -> tuple[list[str], bool]:
    hits = _named_in(pats, {t: e.code for t, e in c.index.items()}, skip=(path,))
    py_hit = bool(_named_in(pats, c.pymods, skip=(path, *NOT_A_REFERENCE)))
    return hits, py_hit


def reverse_refs(path: str, c: Corpus) -> tuple[list[str], bool]:
    """Tests whose CODE (comment lines dropped) names `path`; True if a test_*.py does."""
    return _refs(_ref_patterns(path), path, c)


def reverse_refs_dirs(path: str, c: Corpus) -> tuple[list[str], bool]:
    """Tests that copy a directory holding `path` whole (see _dir_ref_patterns)."""
    return _refs(_dir_ref_patterns(path), path, c)


def importers(path: str, c: Corpus) -> list[str]:
    """Non-test code that names `path` (imports it, sources it, loads it by path)."""
    return _named_in(_ref_patterns(path), c.code, skip=(path,))


def tool_suites_naming(path: str, c: Corpus) -> list[str]:
    pats = _ref_patterns(path)
    return [pkg for pkg, files in c.tooltests.items() if _named_in(pats, files)]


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


def pin_literal_hits(pins, c: Corpus) -> tuple[list[str], bool]:
    """Tests that assert an old pin literally: the bash tests (outside the areas that
    only use a pin as sample text) and the pytest modules (-> test-pytest-modules.sh)."""
    if not pins:
        return [], False
    hits = []
    for t, info in c.index.items():
        tokens = set(Path(t).name[len("test-"):-len(".sh")].split("-"))
        if tokens & PIN_LOOKUP_SKIP_TOKENS:
            continue
        if any(pin in info.code for pin in pins):
            hits.append(t)
    py = any(any(pin in code for pin in pins) for m, code in c.pymods.items() if m not in NOT_A_REFERENCE)
    return hits, py


def _comment_start(line: str) -> int | None:
    """Column of the comment's `#` (len(line) when there is none), or None when a quote
    is still open at the end of the line: a multi-line scalar this scanner won't read."""
    q, i, n = None, 0, len(line)
    while i < n:
        ch = line[i]
        if q == '"':
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                q = None
        elif q == "'":
            if ch == "'":
                if line[i + 1:i + 2] == "'":
                    i += 2
                    continue
                q = None
        elif ch in "\"'" and (i == 0 or line[i - 1] in " \t[{,:"):
            q = ch
        elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
            return i
        i += 1
    return None if q else n


def prose_segments(path: str, text: str) -> list[tuple[int, int, int]] | None:
    """(line index, start, end) of every prose span in a catalog YAML, or None when
    the file can't be read with certainty."""
    compose = bool(COMPOSE_RE.match(path))
    segs: list[tuple[int, int, int]] = []
    block_parent, block_prose = None, False   # an open block scalar: its parent's indent
    field = None                              # compose header: None (free text) | prose | data
    for i, line in enumerate(text.split("\n")):
        stripped = line.strip()
        ind = len(line) - len(line.lstrip(" "))
        if block_parent is not None:
            if not stripped or ind > block_parent:
                if stripped and block_prose:
                    segs.append((i, ind, len(line)))
                continue
            block_parent = None
        if not stripped:
            continue
        if stripped.startswith("#"):
            if not compose:
                if path not in GENERATED_COMMENTS and not PIN_COMMENT_RE.match(line):
                    segs.append((i, 0, len(line)))
                continue
            if line[:1] != "#":                       # indented: a comment in the YAML body
                field = None
                if not COMMENTED_DATA_RE.match(line):
                    segs.append((i, 0, len(line)))
                continue
            if not stripped[1:].strip() or HEADER_RULE_RE.match(line):
                field = None                          # a bare `#` or a rule ends a field
                continue
            m = HEADER_KEY_RE.match(line)
            if m:
                key = m.group(2)
                if key in DATA_HEADER_KEYS or DIRECTIVE_KEY_RE.match(key):
                    field = "data"
                    continue
                field = "prose"
                if key not in PROSE_HEADER_FIELDS:
                    segs.append((i, 0, len(line)))            # a sentence holding a colon
                elif m.end() < len(line):
                    segs.append((i, m.end(), len(line)))      # a schema field's value
                continue
            if field != "data":                       # a continuation, or free text
                segs.append((i, 0, len(line)))
            continue
        field = None                                  # a data line ends any header field
        cut = _comment_start(line)
        if cut is None:
            return None
        if cut < len(line) and path not in GENERATED_COMMENTS:
            segs.append((i, cut, len(line)))
        content = line[:cut].rstrip()
        m = YAML_KEY_RE.match(content)
        if m:
            key, val = m.group(2), (m.group(3) or "").strip()
            if BLOCK_SCALAR_RE.match(val):
                block_parent, block_prose = m.start(2), key in PROSE_KEYS
            elif key in PROSE_KEYS and val:
                start = m.start(3)
                if DQ_SCALAR_RE.match(val) or SQ_SCALAR_RE.match(val):
                    segs.append((i, start + 1, start + len(val) - 1))
                elif (val[0].isalpha() or not val[0].isascii()) and not YAML_SPECIAL_RE.match(val):
                    segs.append((i, start, start + len(val)))   # a one-line plain string
            continue
        d = DASH_BLOCK_RE.match(content)
        if d:
            block_parent, block_prose = len(d.group(1)), False
    return segs


def data_view(path: str, text: str) -> list[str] | None:
    """The file without its prose spans, blank lines dropped; None when unreadable."""
    segs = prose_segments(path, text)
    if segs is None:
        return None
    lines = text.split("\n")
    for i, a, b in sorted(segs, key=lambda s: (s[0], -s[1])):
        lines[i] = lines[i][:a] + lines[i][b:]
    return [ln.rstrip() for ln in lines if ln.strip() and ln.strip() != "#"]


_ROT = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
                     "NOPQRSTUVWXYZABCDEFGHIJKLMnopqrstuvwxyzabcdefghijklm")
_ESCAPE_RE = re.compile(r"\\(?:x[0-9A-Fa-f]{2}|u[0-9A-Fa-f]{4}|U[0-9A-Fa-f]{8}|.)")


def mutate_prose(path: str, text: str) -> str | None:
    """rot13 every prose span (escapes kept, so a quoted value stays valid): what
    scripts/maintenance/prose-readers-probe.sh applies to find the tests reading prose."""
    segs = prose_segments(path, text)
    if segs is None:
        return None
    lines = text.split("\n")
    for i, a, b in segs:
        span, out, k = lines[i][a:b], [], 0
        for m in _ESCAPE_RE.finditer(span):
            out += [span[k:m.start()].translate(_ROT), m.group(0)]
            k = m.end()
        lines[i] = lines[i][:a] + "".join(out) + span[k:].translate(_ROT) + lines[i][b:]
    return "\n".join(lines)


def prose_only(ch: Change) -> bool:
    """Base and head differ, and only in prose (both texts known, both readable)."""
    if ch.before is None or ch.after is None or ch.before == ch.after:
        return False
    if not ch.path.endswith((".yml", ".yaml")):
        return False
    a, b = data_view(ch.path, ch.before), data_view(ch.path, ch.after)
    return a is not None and a == b


def in_prose_scope(path: str) -> bool:
    """Catalog YAML: the composes and model files under models/, the registry and the
    profiles under scripts/lib/profiles/."""
    return path.endswith((".yml", ".yaml")) and path.startswith(("models/", "scripts/lib/profiles/"))


def is_doc(path: str) -> bool:
    if path.startswith(NOT_DOC_PREFIXES):
        return False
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
        return "docs+floor" if p.startswith(FLOOR_DOC_PREFIXES) else "docs"
    parts = p.split("/")
    if parts[0] == "tools" and len(parts) > 2 and parts[1] in TOOL_PKGS:
        return "tools-package"
    if in_prose_scope(p) and prose_only(ch):
        return "prose"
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


def _select_one(ch: Change, rule: str, c: Corpus) -> tuple[str, list[str], list[str], bool]:
    """-> (rule as explained, tests, tools packages, whether test-pytest-modules.sh is needed)"""
    idx = c.index
    p = ch.path
    if rule == "test-itself":
        return rule, ([p] if (p in idx and not ch.deleted) else []), [], False
    if rule == "pytest-module":
        return rule, [], [], True
    if rule == "test-helper":      # fixtures/, lib-*: the tests that name them
        picked, py = reverse_refs(p, c)
        rel = p[len(TESTS_DIR) + 1:]
        picked += [t for t, i in idx.items() if rel in i.code]
        return rule, picked, [], py or any(rel in code for code in c.pymods.values())
    if rule in ("docs", "docs+floor"):
        picked = list(DOC_GUARDS)
        # a doc with a directory: tests that name its path, or copy a directory holding it
        # (under scripts/ or services/ the floor already covers the whole-tree readers, and
        # the trees copied there are code: scripts/lib, not its docs)
        pats = ([re.compile(re.escape(p))] if "/" in p else []) + \
            (_dir_ref_patterns(p) if rule == "docs" else [])
        picked += _named_in(pats, {t: e.code for t, e in idx.items()})
        py = bool(_named_in(pats, c.pymods, skip=NOT_A_REFERENCE))
        picked += list(ROOT_DOC_READERS.get(p, ()))
        return rule, picked, [], py
    if rule == "tools-package":
        pkg = p.split("/")[1]
        picked, py = reverse_refs(p, c)          # bash guards that read this file
        if pkg == "serve-cockpit" and Path(p).name in ("data.py", "compose_facts.py"):
            picked.append(COCKPIT_FACTS_GUARD)
        return rule, picked, list(TOOL_CONSUMERS[pkg]), py
    if rule in ("pin-bump", "pin-bump+catalog"):
        hits, py = pin_literal_hits(old_pins(ch.diff), c)
        picked = list(PIN_GUARDS) + hits
        if rule == "pin-bump+catalog":
            picked += by_tiers(idx, ("catalog",))
        refs, py_r = reverse_refs(p, c)
        return rule, picked + refs, [], py or py_r
    if rule == "prose":
        refs, py = reverse_refs(p, c)
        return rule, list(DOC_GUARDS) + list(PROSE_GUARDS) + list(PROSE_READERS) + refs, [], py
    if rule == "catalog-data":
        refs, py = reverse_refs(p, c)
        return rule, by_tiers(idx, ("catalog",)) + refs, [], py
    # script, catalog-core, unmapped: stem + name matches (a stem says little for a
    # non-code file such as a PR template: `slug.md` is not test-*slug*)
    is_code = p.endswith((".sh", ".py"))
    s, py_s = stem_matches(p, c) if (rule != "unmapped" or is_code) else ([], False)
    r, py_r = reverse_refs(p, c)
    picked, py, tools = s + r, py_s or py_r, []
    # Tests that copy a directory holding the file are readers too, but they don't say
    # the file is tested: they must not stand in for the tests of the code that USES it.
    copiers, py_copy = (reverse_refs_dirs(p, c) if rule == "unmapped" else ([], False))
    if rule == "catalog-core":
        picked = by_tiers(idx, ("catalog",)) + picked
    elif (rule == "unmapped" and not is_code) or (not picked and not py):
        # A non-code file (a template, a manifest, an extension a setup script copies) is
        # always followed to the code that names it; code is followed only when nothing
        # tests it directly: to the tools/ suites that name it, and through the code that
        # imports or sources it (one level).
        tools = tool_suites_naming(p, c) if is_code or rule != "unmapped" else []
        via = importers(p, c)
        for g in via:
            s, py_s = stem_matches(g, c)
            r, py_r = reverse_refs(g, c)
            picked += s + r
            py = py or py_s or py_r
        if via or tools:
            rule += " (via " + ", ".join([Path(g).name for g in via] + [f"tools/{t}/tests" for t in tools]) + ")"
    return rule, picked + copiers, tools, py or py_copy


def select(changes: list[Change], c: Corpus) -> Selection:
    sel = Selection()
    code_change = False
    for ch in changes:
        base_rule = classify(ch)
        rule, picked, tools, py = _select_one(ch, base_rule, c)
        picked = list(picked) + list(CODE_READERS.get(ch.path, ()))
        if py:
            picked.append(PYTEST_RUNNER)
        if base_rule != "docs":
            code_change = True
        picked = [t for t in dict.fromkeys(picked) if t in c.index]
        sel.add(picked, tools)
        sel.explain.append((ch.path, rule, picked + [f"tools/{p}/tests" for p in tools]))
    if code_change or not changes:
        fl = floor(c.index)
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
        before = after = None
        if exists and in_prose_scope(p):
            try:                                    # a file new since the base has no before
                before = _git(root, "show", f"{mb}:{p}")
            except SelectorError:
                before = None
            after = (root / p).read_text(encoding="utf-8", errors="replace")
        changes.append(Change(p, diff, deleted=not exists, before=before, after=after))
    return changes


# ── CLI ─────────────────────────────────────────────────────────────────────
def lane_of(index, test):
    return index[test].lane or "parallel"


def emit(index, tests, tools, exclude=(), out=sys.stdout, extra=()):
    """`extra`: tests named with --with, emitted after the selection whatever --exclude-tiers says, once each."""
    seen = set()
    for t in tests:
        if index[t].tier in exclude:
            continue
        seen.add(t)
        out.write(f"{lane_of(index, t)}\t{t}\n")
    for t in extra:
        if t not in seen:
            seen.add(t)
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
    ap.add_argument("--no-tools", action="store_true",
                    help="leave the tools/ suites out, whatever the change selects (CI's scripts-only "
                         "jobs: tools-tests runs them in the venv they need)")
    ap.add_argument("--exclude-tiers", default="", metavar="T,T",
                    help="drop tests of these tiers from the output (e.g. docker-image,network)")
    ap.add_argument("--explain", action="store_true", help="with --changed: path -> rule -> tests on stderr")
    ap.add_argument("--with", dest="with_tests", default="", metavar="NAME,NAME",
                    help="also list these tests (scripts/tests/<NAME>.sh), whatever --exclude-tiers drops")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    a = ap.parse_args(argv)
    root = Path(a.root)
    index = load_index(root)
    if not index:
        print(f"test_selector: no {TESTS_DIR}/test-*.sh under {root}", file=sys.stderr)
        return 2
    if a.no_tools and (a.include_tools or a.tools_only is not None):
        print("test_selector: --no-tools contradicts --include-tools / --tools-only", file=sys.stderr)
        return 2
    exclude = tuple(t for t in a.exclude_tiers.split(",") if t)
    if [t for t in exclude if t not in TIERS]:
        print(f"test_selector: unknown tier(s) in --exclude-tiers: {a.exclude_tiers}", file=sys.stderr)
        return 2

    extra = []
    for name in (n.strip() for n in a.with_tests.split(",") if n.strip()):
        key = f"{TESTS_DIR}/{name if name.endswith('.sh') else name + '.sh'}"
        if key not in index:
            print(f"test_selector: --with names no test {key}", file=sys.stderr)
            return 2
        extra.append(key)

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
        emit(index, by_tiers(index, want), tools, exclude, extra=extra)
        return 0

    try:
        changes = git_changes(root, a.changed)
    except SelectorError as e:
        print(f"test_selector: {e}", file=sys.stderr)
        return 2
    corpus = Corpus(index, load_pymodules(root), load_code(root), load_tooltests(root))
    sel = select(changes, corpus)
    for p in tools:
        sel.add((), [p])
    dropped_tools: list[str] = []
    if a.no_tools:
        dropped_tools, sel.tools = sel.tools, []
    if a.explain:
        for path, rule, picked in sel.explain:
            shown = ", ".join(Path(t).name if t.endswith(".sh") else t for t in picked) or "(none)"
            if path == "*":
                shown = f"{len(picked)} tree-wide tests"
            print(f"  {path} -> {rule} -> {shown}", file=sys.stderr)
        dropped = [t for t in sel.tests if index[t].tier in exclude]
        print(f"  = {len(sel.tests) - len(dropped)} tests" + (f" + tools: {', '.join(sel.tools)}" if sel.tools else "")
              + (f" ({len(dropped)} {'/'.join(exclude)} tests left out: {', '.join(Path(t).name for t in dropped)})"
                 if dropped else "")
              + (f" (--no-tools left out tools: {', '.join(dropped_tools)})" if dropped_tools else ""),
              file=sys.stderr)
    emit(index, sel.tests, sel.tools, exclude, extra=extra)
    return 0


if __name__ == "__main__":
    sys.exit(main())
