#!/usr/bin/env bash
# c3-test-tier: tree-wide
# test-agents-md-links — references into AGENTS.md still land, and AGENTS.md stays a rule book.
#
# AGENTS.md (CLAUDE.md is a symlink to it) is the guide every agent reads first, and the rest
# of the tree points into it by section title: docs ("AGENTS.md → "Engine image pinning""),
# compose headers, code comments, a user-facing catalog-rule message (catalog_rules.py's
# DOC_HEADER), patches.yml justifications. None of those is a link a renderer would flag, so
# renaming or moving a section leaves them dangling without a sound. This guard holds:
#
#   1. INBOUND: every reference to an AGENTS.md / CLAUDE.md section, anywhere in the tracked
#      tree, names a heading or a bold label (**Status enum**, **Default rule**) that exists.
#      Recognised shapes, after joining a line with the next one (comments wrap mid-title):
#        AGENTS.md "Title"   AGENTS.md → "Title"   [`CLAUDE.md`](../CLAUDE.md) → "Title"
#        AGENTS.md → Title"  (unquoted after an arrow, up to the closing quote/paren/stop)
#      plus ALIASES below: unquoted phrases that sit next to the file name ("AGENTS.md
#      upstream-first"). An alias fails when nothing uses it any more, and when its target
#      section is gone. Write new references in the quoted form; it needs no alias.
#      A title matches a heading or label equal to it or starting with it (then a non-word
#      character), compared without markdown, case or trailing punctuation.
#      Also: every `AGENTS.md#anchor` link in the tree, and every quoted title AGENTS.md
#      points at in itself ("Adding a model" below). CHANGELOGs, *.history.md and
#      docs/UPSTREAM_ARCHIVE.md are history, written against the titles of their day: not scanned.
#   2. OUTBOUND: AGENTS.md's own links land: `(#anchor)`, `(docs/X.md)` exists,
#      `(docs/X.md#anchor)` names a heading there, and `[..](docs/X.md) → "Title"` names a
#      heading or bold label there. Slimming AGENTS.md turns sections into one-line stubs that
#      point at other docs, so these links are what is left of the moved text.
#   3. STRUCTURE: no dated block longer than 10 lines. AGENTS.md writes a paragraph per
#      physical line, so a line count would never fire; a block counts as 10 lines at 1,000
#      characters (10 lines of 100 columns). A block is a paragraph, a list item or a quote,
#      outside code fences and tables; "dated" means it carries a YYYY-MM-DD date. That is the
#      shape of an incident story ("this is how master went red on …"), and those belong in
#      docs/INCIDENTS.md behind a one-line link, not in the file every session loads.
#      GRANDFATHERED blocks are a ratchet: each entry fails once its block is gone or short.
#   4. CLAUDE.md is a symlink to AGENTS.md in git's index (mode 120000), so a reference to
#      either name means the same file.
#
# The real tree is checked first. Then self-tests, on edited copies of the real AGENTS.md: a
# renamed heading, a renamed bold label, a renamed alias target, a broken anchor, a planted
# dated story, a wrong outbound title, a stale grandfathered entry and an unused alias must each
# fail with the expected message. Positive control: named references of each recognised
# shape must be among those extracted, so an empty regex cannot pass.
set -euo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
export PYTHONDONTWRITEBYTECODE=1
export LC_NUMERIC=C
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

mode="$(git ls-files -s -- CLAUDE.md | cut -d' ' -f1)"
target="$(git cat-file -p :CLAUDE.md 2>/dev/null || true)"
if [[ "$mode" != "120000" || "$target" != "AGENTS.md" ]]; then
  echo "FAIL: test-agents-md-links — CLAUDE.md must be a symlink to AGENTS.md in git (mode '$mode', target '$target')" >&2
  exit 1
fi

python3 - "$ROOT_DIR" <<'PY'
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

root = Path(sys.argv[1])
SELF = "scripts/tests/test-agents-md-links.sh"

# Unquoted phrases that name an AGENTS.md section when they sit within WINDOW characters of the
# file name. phrase -> the title it stands for. Each must still match a reference somewhere,
# and each target must still resolve; a stale entry fails. Where they are used today:
#   engine-image-pinning policy   the SGLang EAGLE-3 composes and two SGLang patch notes
#   upstream-first / upstream first   patches.yml criticality notes; the engine-proposal form
#   file-encoding rule   club3090-env.sh     precedence   launch.sh and switch.sh (image-pin arm)
#   Status enum   serve-cockpit's data.py    bench protocol   bench.sh's canonical sampler
# (Kept in comments: a file named on a code line reads, to the test runner's selector, as a
# file this test covers.)
ALIASES = {
    "engine-image-pinning policy": "Engine image pinning",
    "upstream-first": "Engine patch provenance — upstream first",
    "upstream first": "Engine patch provenance — upstream first",
    "file-encoding rule": "File encoding",
    "precedence": "Precedence",
    "Status enum": "Status enum",
    "bench protocol": "Bench protocol",
}
WINDOW = 80

# Dated blocks over the limit that predate this guard: (opening words, why it is here).
# Each must still match a dated block over the limit, or it is stale and fails. Empty since
# the long sections moved out of AGENTS.md; a new long story goes to docs/INCIDENTS.md instead.
GRANDFATHERED = {}
BLOCK_LIMIT = 1000          # characters: 10 lines of 100 columns

DATE = re.compile(r"\b20\d\d-[01]\d-[0-3]\d\b")
FENCE = re.compile(r"^\s*(```|~~~)")
TOKEN = re.compile(r"(?<![\w/.-])(?:AGENTS|CLAUDE)\.md(?![\w-])")
# what may sit between the file name and the title: closing backticks/brackets/bold, a link
# target, an arrow, a few spaces. A wide gap is a column of a table or an argument list
# (`need AGENTS.md      "profiles-local"` checks for a word), not a reference.
CONNECT = r"[`*\]]*(?:\([^)\s]*\))?[`*]*,?[ \t]{0,3}(?P<arrow>→|->)?[ \t]{0,3}"
QUOTED = re.compile(CONNECT + r"[\"“](?P<title>[^\"”\n]{2,100}?)[\"”]")
UNQUOTED = re.compile(CONNECT + r"(?P<title>[A-Z][^\"“”'`()\[\]\n.;,]{1,60}?)(?=\s*(?:[\"'`).;,]|$))")
ANCHOR_IN = re.compile(r"(?<![\w/.-])(?:\.\./)*(?:AGENTS|CLAUDE)\.md#(?P<anchor>[\w-]+)")
SELF_REF = re.compile(r"[\"“](?P<title>[^\"”\n]{2,80})[\"”]\s+(?:section\s+)?(?:below|above)\b")
LINK = re.compile(r"\]\((?P<target>[^)\s]+)\)")
OUT_TITLE = re.compile(r"\]\((?P<path>(?!https?:)[^)#\s]+\.md)\)" + r"[`*]*\s*(?:→|->)?\s*[\"“](?P<title>[^\"”\n]{2,100}?)[\"”]")
COMMENT_LEAD = re.compile(r"^\s*(?:#+|//+|--|\*|>|;)?\s*")


# ── markdown helpers ─────────────────────────────────────────────────────────
def rendered(t):
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)
    return t.replace("`", "").replace("**", "").replace("__", "").strip()


def norm(t):
    t = rendered(t)
    t = re.sub(r"^[^\w\"'“(]+", "", t)          # leading emoji / symbols
    t = re.sub(r"^\d+\.\s+", "", t)              # a leading "1. "
    t = t.rstrip(" .:;,")
    return re.sub(r"\s+", " ", t).casefold()


def prose_lines(text):
    """(line number, line) outside code fences."""
    fence = False
    for n, line in enumerate(text.split("\n"), 1):
        if FENCE.match(line):
            fence = not fence
            continue
        if not fence:
            yield n, line


def headings(text):
    out = []
    for _, line in prose_lines(text):
        m = re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", line)
        if m:
            out.append(m.group(2))
    return out


def labels(text):
    return [m.group(1) for _, line in prose_lines(text) for m in re.finditer(r"\*\*(.+?)\*\*", line)]


def slug(heading):
    t = rendered(heading).lower()
    t = "".join(c for c in t if c in " -_" or unicodedata.category(c)[0] in "LNM")
    return t.replace(" ", "-")


def anchors(text):
    seen, out = {}, set()
    for h in headings(text):
        s = slug(h)
        n = seen.get(s, 0)
        out.add(s if n == 0 else f"{s}-{n}")
        seen[s] = n + 1
    return out


def resolves(title, text):
    want = norm(title)
    if not want:
        return False
    for cand in headings(text) + labels(text):
        have = norm(cand)
        if have == want or (have.startswith(want) and not have[len(want)].isalnum()):
            return True
    return False


# ── the tree ─────────────────────────────────────────────────────────────────
def tracked():
    out = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True).stdout
    for rel in out.decode("utf-8", "surrogateescape").split("\0"):
        if not rel or rel in ("AGENTS.md", "CLAUDE.md", SELF):
            continue
        name = rel.rsplit("/", 1)[-1]
        if name == "CHANGELOG.md" or name.endswith(".history.md") or rel == "docs/UPSTREAM_ARCHIVE.md":
            continue                              # history: titles as they were then
        p = root / rel
        if p.is_symlink() or not p.is_file() or p.stat().st_size > 5_000_000:
            continue
        try:
            yield rel, p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue


def references(files):
    """[(file, line, title, how)] — every section reference into AGENTS.md / CLAUDE.md."""
    refs = []
    for rel, text in files:
        if "AGENTS.md" not in text and "CLAUDE.md" not in text:
            continue
        lines = text.split("\n")
        for i, line in enumerate(lines):
            for m in ANCHOR_IN.finditer(line):
                refs.append((rel, i + 1, "#" + m.group("anchor"), "anchor"))
            if not TOKEN.search(line):
                continue
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            joined = line + (" " + COMMENT_LEAD.sub("", nxt, count=1) if nxt.strip() else "")
            found = set()
            for t in TOKEN.finditer(line):
                after = joined[t.end():]
                first = len(line) - t.end()              # how much of `after` is still this line
                wrap = lambda end: "~wrapped" if end > first else ""
                m = QUOTED.match(after)
                # a quote straight after the name closes a string literal ("AGENTS.md": …), not a title
                if m and re.search(r"[ \t]|→|->", after[:m.start("title")]):
                    found.add((m.group("title"), "quoted" + wrap(m.end("title"))))
                else:
                    m = UNQUOTED.match(after)
                    if m and m.group("arrow"):
                        found.add((m.group("title").strip(), "arrow" + wrap(m.end("title"))))
                lo = max(0, t.start() - WINDOW)
                near = joined[lo:t.end() + WINDOW]
                for phrase, target in ALIASES.items():
                    a = re.search(r"(?<![\w-])" + re.escape(phrase) + r"(?![\w-])", near, re.I)
                    if a:
                        found.add((target, "alias:" + phrase + ("~wrapped" if lo + a.start() >= len(line) else "")))
            best = {}                                  # one entry per title: quoted/arrow over alias
            for title, how in sorted(found, key=lambda th: th[1].startswith("alias")):
                best.setdefault(title, how)
            refs += [(rel, i + 1, title, how) for title, how in sorted(best.items())]
    return refs


def blocks(text):
    """(first line, block text) for paragraphs, list items and quotes outside fences and tables."""
    out, cur, start = [], [], 0
    def flush():
        if cur:
            out.append((start, "\n".join(cur)))
        cur.clear()
    fence = False
    for n, line in enumerate(text.split("\n"), 1):
        s = line.strip()
        if FENCE.match(line):
            flush(); fence = not fence; continue
        if fence or not s or s.startswith("#") or s.startswith("|"):
            flush(); continue
        if re.match(r"\s*(?:[-*+]|\d+\.)\s", line) or len(s) > 300 or (cur and len(cur[-1].strip()) > 300):
            flush()
        if not cur:
            start = n
        cur.append(line)
    flush()
    return out


# ── the checks ───────────────────────────────────────────────────────────────
def check(agents, refs, aliases=ALIASES, grandfathered=GRANDFATHERED):
    """Problems, one string each. Pure: the self-tests call it on edited copies."""
    bad = []
    own = anchors(agents)
    for rel, n, title, how in refs:
        if how == "anchor":
            if title[1:] not in own:
                bad.append(f"{rel}:{n}: links AGENTS.md{title}, and no AGENTS.md heading has that anchor")
        elif not resolves(title, agents):
            bad.append(f"{rel}:{n}: points at AGENTS.md section \"{title}\" ({how}), which no AGENTS.md "
                       f"heading or bold label matches any more")
    used = {how.split(":", 1)[1].split("~")[0] for _, _, _, how in refs if how.startswith("alias:")}
    for phrase, target in aliases.items():
        if phrase not in used:
            bad.append(f"ALIASES: \"{phrase}\" matches no reference any more — remove it from {SELF}")
        if not resolves(target, agents):
            bad.append(f"ALIASES: \"{phrase}\" stands for AGENTS.md \"{target}\", which no heading or label matches")
    for n, line in prose_lines(agents):
        for m in SELF_REF.finditer(line):
            if not resolves(m.group("title"), agents):
                bad.append(f"AGENTS.md:{n}: says \"{m.group('title')}\" is above/below, and no heading or label matches")
        for m in LINK.finditer(line):
            tgt = m.group("target")
            if re.match(r"^[a-z]+:", tgt):
                continue
            path, _, frag = tgt.partition("#")
            if not path:
                if frag not in own:
                    bad.append(f"AGENTS.md:{n}: links #{frag}, and no heading has that anchor")
                continue
            p = root / path
            if not p.exists():
                bad.append(f"AGENTS.md:{n}: links {path}, which does not exist")
            elif frag and p.suffix == ".md" and frag not in anchors(p.read_text(encoding="utf-8")):
                bad.append(f"AGENTS.md:{n}: links {path}#{frag}, and no heading there has that anchor")
        for m in OUT_TITLE.finditer(line):
            p = root / m.group("path")
            if p.is_file() and not resolves(m.group("title"), p.read_text(encoding="utf-8")):
                bad.append(f"AGENTS.md:{n}: points at {m.group('path')} → \"{m.group('title')}\", and no heading "
                           f"or bold label there matches")
    flagged = {}
    for n, text in blocks(agents):
        if DATE.search(text) and len(text) > BLOCK_LIMIT:
            flagged[n] = text.strip()
    for prefix, why in grandfathered.items():
        if not any(t.startswith(prefix) for t in flagged.values()):
            bad.append(f"GRANDFATHERED: \"{prefix}…\" ({why}) is no longer a dated block over {BLOCK_LIMIT} "
                       f"characters — remove the entry from {SELF}")
    for n, text in sorted(flagged.items()):
        if not any(text.startswith(p) for p in grandfathered):
            bad.append(f"AGENTS.md:{n}: a dated block of {len(text)} characters (over {BLOCK_LIMIT}, about 10 lines). "
                       f"Move the story to docs/INCIDENTS.md and leave a one-line link, or cut it below the limit")
    return bad


files = list(tracked())
refs = references(files)
agents = (root / "AGENTS.md").read_text(encoding="utf-8")

# ── the real tree first, so a real break reads as itself ─────────────────────
problems = check(agents, refs)
if problems:
    print("FAIL: test-agents-md-links", file=sys.stderr)
    for p in problems:
        print(f"  ✗ {p}", file=sys.stderr)
    sys.exit(1)


# ── self-tests: each planted violation must fail with its message ────────────
n_self = 0


def expect(label, text, needle, **kw):
    global n_self
    n_self += 1
    got = check(text, refs, **kw)
    if not any(needle in b for b in got):
        print(f"FAIL: test-agents-md-links self-test '{label}': no problem containing {needle!r}; got {got[:5]}",
              file=sys.stderr)
        sys.exit(1)


def edited(old, new):
    if agents.count(old) != 1:
        print(f"FAIL: test-agents-md-links self-test fixture: {old!r} occurs {agents.count(old)} times in AGENTS.md "
              f"(update the self-test to a line that exists)", file=sys.stderr)
        sys.exit(1)
    return agents.replace(old, new)


expect("renamed heading", edited("### Engine image pinning\n", "### Engine image pins\n"),
       "points at AGENTS.md section \"Engine image pinning\"")
expect("renamed bold label", edited("**Status enum**", "**Status values**"),
       "points at AGENTS.md section \"Status enum\"")
expect("alias target gone", edited("#### Engine patch provenance — upstream first\n", "#### Engine patches\n"),
       "ALIASES: \"upstream-first\" stands for")
expect("broken anchor", edited("### Tests\n", "### Test scripts\n"), "links #tests, and no heading")
expect("unused alias", agents, "ALIASES: \"no such phrase\" matches no reference",
       aliases={**ALIASES, "no such phrase": "Tests"})
expect("stale grandfathered entry", agents, "GRANDFATHERED: \"No such block",
       grandfathered={**GRANDFATHERED, "No such block": "self-test"})
story = ("⚠️ **This is how a release went out broken (2026-12-01).** " + "A long incident narrative. " * 40).strip()
expect("planted dated story", edited("### Hooks / verification\n", f"### Hooks / verification\n\n{story}\n\n"),
       "a dated block of")
out = next((m for _, l in prose_lines(agents) for m in OUT_TITLE.finditer(l)), None)
if out is None:
    print("FAIL: test-agents-md-links self-test: AGENTS.md has no `[..](doc.md) → \"Title\"` reference to edit",
          file=sys.stderr)
    sys.exit(1)
expect("outbound title", edited(out.group(0), out.group(0).replace(out.group("title"), "No such section here")),
       f"points at {out.group('path')} → \"No such section here\"")
for heading, want in [("Compose layout — `<model>/<engine>/compose/<topology>/<quant>/<serving>.yml`",
                       "compose-layout--modelenginecomposetopologyquantservingyml"),
                      ("Engine patch provenance — upstream first", "engine-patch-provenance--upstream-first"),
                      ("serve-cockpit (c3)", "serve-cockpit-c3")]:
    n_self += 1
    if slug(heading) != want:
        print(f"FAIL: test-agents-md-links self-test slug({heading!r}) = {slug(heading)!r}, want {want!r}", file=sys.stderr)
        sys.exit(1)

n_self += 1
lit = references([("x.py", 'READERS = {"AGENTS.md": ("scripts/tests/a.sh",)}\nsee AGENTS.md "Tests" here')])
if lit != [("x.py", 2, "Tests", "quoted")]:
    print(f"FAIL: test-agents-md-links self-test 'string literal': extracted {lit}", file=sys.stderr)
    sys.exit(1)

# ── positive control: each recognised shape was actually extracted ───────────
# Counted by shape, not by naming the files that carry them: a test that names a file
# reads, to the test runner's selector, as that file's own test.
shapes = {
    "a quoted title": sum(1 for r in refs if r[3].startswith("quoted")),
    "a quoted title that wraps onto the next comment line": sum(1 for r in refs if r[3] == "quoted~wrapped"),
    "an unquoted title after an arrow": sum(1 for r in refs if r[3].startswith("arrow")),
    "an alias": sum(1 for r in refs if r[3].startswith("alias:")),
    "an alias on the next line": sum(1 for r in refs if r[3].startswith("alias:") and r[3].endswith("~wrapped")),
    "the Status enum label": sum(1 for r in refs if r[2] == "Status enum"),
}
missing = [k for k, v in shapes.items() if v == 0]
if missing or len(refs) < 20 or len({r[0] for r in refs}) < 12:
    print(f"FAIL: test-agents-md-links positive control: no reference extracted for {missing}, or only "
          f"{len(refs)} references in {len({r[0] for r in refs})} files — the extraction is broken", file=sys.stderr)
    sys.exit(1)

n_links = sum(len(LINK.findall(l)) for _, l in prose_lines(agents))
n_blocks = sum(1 for _, t in blocks(agents) if DATE.search(t))
print(f"test-agents-md-links: ok — {len(refs)} references from {len({r[0] for r in refs})} files "
      f"({sum(1 for r in refs if r[3].startswith('alias'))} via aliases) resolve; {n_links} AGENTS.md links land; "
      f"{n_blocks} dated blocks, {len(GRANDFATHERED)} over {BLOCK_LIMIT} characters grandfathered; {n_self} self-tests pass")
PY
