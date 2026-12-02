#!/usr/bin/env bash
# c3-test-tier: unit
# test-benchmarks-new-rows — the structural lint for BENCHMARKS.md rows a change
# adds (scripts/lib/benchmarks_new_rows.py). Two modes:
#
#   bash scripts/tests/test-benchmarks-new-rows.sh --range <base>..<head>
#       lint THIS repo's BENCHMARKS.md rows added in that range (CI: the PR's
#       origin/master...HEAD, a push's <before>..<sha>; the pre-push hook:
#       <remote sha>..<local sha>). Exit 1 on a finding.
#
#   bash scripts/tests/test-benchmarks-new-rows.sh
#       the self-test (below), then — when run-tests.sh --changed <base> exported
#       C3_CHANGED_BASE — this repo's rows added in <base>...HEAD (committed only).
#       The self-test is offline, in a throwaway git repo: the real BENCHMARKS.md
#       parses into as many tables as it has header+separator pairs (nothing
#       silently skipped); a bad row in the FIRST of two commits fails the
#       two-commit range; '—' / 'not given' in VRAM passes, an empty one fails;
#       a bad date fails; a leading-empty-cell header (`| | A | B |`) is a
#       3-column table whose rows are checked.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)

# Force Python's UTF-8 mode (PEP 540) before the first python3 call (#779).
# Guarded by test-locale-utf8.sh; exported so children inherit it.
export PYTHONUTF8="${PYTHONUTF8:-1}"

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
LINT="$ROOT_DIR/scripts/lib/benchmarks_new_rows.py"

if [[ "${1:-}" == "--range" ]]; then
  [[ -n "${2:-}" ]] || { echo "usage: $0 --range <base>..<head>" >&2; exit 2; }
  exec python3 "$LINT" --repo "$ROOT_DIR" --range "$2"
fi
if [[ $# -gt 0 ]]; then
  echo "usage: $0 [--range <base>..<head>]" >&2
  exit 2
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
FAIL=0
pass() { echo "  ✓ $1"; }
fail() { echo "  ✗ $1"; FAIL=1; }

echo "test-benchmarks-new-rows"

# 1. Positive control on the real file: the parser finds every table an independent
#    count finds (a `|` line followed by a separator line, outside code fences).
python3 - "$ROOT_DIR/BENCHMARKS.md" "$ROOT_DIR/scripts/lib" <<'PY' || FAIL=1
import re, sys
sys.path.insert(0, sys.argv[2])
import benchmarks_new_rows as b
lines = open(sys.argv[1], encoding="utf-8").read().split("\n")
tables, _ = b.parse_tables(lines)
sep = re.compile(r"^\s*\|[\s:|-]*-[\s:|-]*$")
fence, want = False, 0
for i, l in enumerate(lines):
    if re.match(r"^\s*(```|~~~)", l):
        fence = not fence
    elif not fence and i and sep.match(l) and lines[i - 1].lstrip().startswith("|"):
        want += 1
shapes = {tuple(t.header) for t in tables}
empty_first = [t for t in tables if t.header and t.header[0] == ""]
if len(tables) != want or not tables:
    print(f"  ✗ BENCHMARKS.md: parser found {len(tables)} tables, the independent count {want}")
    sys.exit(1)
print(f"  ✓ BENCHMARKS.md: {len(tables)} tables, {len(shapes)} header shapes, "
      f"{sum(len(t.rows) for t in tables)} rows — every header+separator pair parsed")
for t in empty_first:
    print(f"  ✓ leading-empty-cell header at line {t.header_line}: {len(t.header)} columns, "
          f"{len(t.rows)} rows")
PY

# 2. A throwaway repo with the real file as its base.
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
g() { git -C "$TMP/r" -c user.name=c3-test -c user.email=c3-test@example.invalid \
        -c commit.gpgsign=false "$@" >/dev/null; }
mkdir -p "$TMP/r"
g init -q
cat > "$TMP/r/BENCHMARKS.md" <<'MD'
# Benchmarks

| Compose | Rig | Narr / Code TPS | Peak VRAM | Date | Notes |
|---|---|---|---|---|---|
| `a.yml` | 1x 3090 | 50 / 60 | 22 GB | 2026-11-01 | base row |

| | Model A | Model B |
|---|---|---|
| Weights | int4 | int8 |

```
| this | is | not | a | table row |
```
MD
g add BENCHMARKS.md; g commit -q -m base
BASE="$(git -C "$TMP/r" rev-parse HEAD)"

lint() { # <expected rc> <label> <range> [must-contain]
  local out rc
  out="$(python3 "$LINT" --repo "$TMP/r" --range "$3" 2>&1)"; rc=$?
  if [[ "$rc" != "$1" ]]; then
    fail "$2: rc=$rc, want $1"; printf '%s\n' "$out" | sed 's/^/      /'; return
  fi
  if [[ -n "${4:-}" && "$out" != *"$4"* ]]; then
    fail "$2: no '$4' in:"; printf '%s\n' "$out" | sed 's/^/      /'; return
  fi
  pass "$2 (rc=$rc)"
}
add_after() { # <line regex> <new line> — insert after the first match, then commit
  python3 - "$TMP/r/BENCHMARKS.md" "$1" "$2" <<'PY'
import re, sys
p, pat, new = sys.argv[1], sys.argv[2], sys.argv[3]
lines = open(p, encoding="utf-8").read().split("\n")
i = next(n for n, l in enumerate(lines) if re.search(pat, l))
lines.insert(i + 1, new)
open(p, "w", encoding="utf-8").write("\n".join(lines))
PY
  g commit -q -am "$3"
}

# commit 1: a 5-cell row in a 6-column table; commit 2: a good row in the other table.
add_after 'base row' '| `b.yml` | 1x 3090 | 51 / 61 | 22 GB | 2026-11-02 |' "bad row"
add_after '^\| Weights' '| KV | fp8 | bf16 |' "good row"
lint 1 "a bad row in the first of two commits fails the range" "$BASE..HEAD" "5 cells, but the header at line 3 has 6"
lint 0 "the last commit alone would have passed (why the range is the whole push)" "HEAD~1..HEAD"
lint 1 "the three-dot form reads the same range" "$BASE...HEAD" "5 cells"

reset_to_base() { g reset -q --hard "$BASE"; }
reset_to_base
add_after 'base row' '| `c.yml` | 1x 3090 | 52 / 62 | — | 2026-11-03 | vram — |' "dash"
add_after 'c.yml' '| `d.yml` | 1x 3090 | 52 / 62 | not given | 2026-11-03 (reported) | vram not given |' "ng"
lint 0 "'—' and 'not given' in Peak VRAM pass" "$BASE..HEAD" "2 table row(s) checked"
reset_to_base
add_after 'base row' '| `e.yml` | 1x 3090 | 52 / 62 |  | 2026-11-03 | empty vram |' "empty"
lint 1 "an empty Peak VRAM fails" "$BASE..HEAD" "'Peak VRAM' is empty"
reset_to_base
add_after 'base row' '| `f.yml` | 1x 3090 | 52 / 62 | 22 GB | 2026-13-40 | bad date |' "date"
lint 1 "a date that is not a calendar date fails" "$BASE..HEAD" "not a YYYY-MM-DD date"
reset_to_base
add_after '^\| Weights' '| KV | fp8 |' "short"
lint 1 "a row under the leading-empty-cell header is checked (2 cells vs 3)" "$BASE..HEAD" "2 cells, but the header at line 7 has 3"
reset_to_base
add_after 'not \| a \| table' '| still | in | the | fence |' "fence"
lint 0 "a line inside a code fence is not a table row" "$BASE..HEAD"
reset_to_base
add_after '^# Benchmarks' '| orphan | row |' "orphan"
lint 1 "a | line in no table fails" "$BASE..HEAD" "no header + separator"

# 3. Under `run-tests.sh --changed <base>`: this branch's own added rows.
if [[ -n "${C3_CHANGED_BASE:-}" ]]; then
  if out="$(python3 "$LINT" --repo "$ROOT_DIR" --range "${C3_CHANGED_BASE}...HEAD" 2>&1)"; then
    pass "this branch's rows (${C3_CHANGED_BASE}...HEAD): $(printf '%s\n' "$out" | head -n 1 | sed 's/^benchmarks-new-rows: //')"
  else
    fail "this branch's rows (${C3_CHANGED_BASE}...HEAD):"; printf '%s\n' "$out" | sed 's/^/      /'
  fi
fi

if [[ "$FAIL" -ne 0 ]]; then
  echo "test-benchmarks-new-rows: FAIL"
  exit 1
fi
echo "test-benchmarks-new-rows: ok"
