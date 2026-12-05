#!/usr/bin/env bash
# prose-readers-probe.sh — measure which tests read catalog PROSE, for test_selector.PROSE_READERS.
#
#   bash scripts/maintenance/prose-readers-probe.sh [-j N] [--keep] [--tests "T1 T2 ..."]
#
# The selector gives a prose-only change (comments, status_note / manual_note / evidence /
# ..., the compose header fields no code parses) the tree-wide floor, the doc and form
# guards, the tests that name the file and PROSE_READERS, not the catalog tier. This
# probe finds PROSE_READERS by measurement:
#   1. two throwaway worktrees of HEAD (committed work only): one to mutate, one clean;
#      the scanner comes from this checkout, so a changed scanner is probed before commit;
#   2. rot13 every span test_selector.prose_segments() calls prose, in every catalog YAML
#      (models/ and scripts/lib/profiles/), checking each file's data view is unchanged;
#   3. check the mutated tree still loads: every YAML parses, registry.yaml is canonical
#      (a broken tree would fail every catalog test and the list would mean nothing);
#   4. run the offline suite on the mutated tree, then each failure on the clean one.
# A test red on the mutated tree and green on the clean one reads prose. The probe prints
# them; copy them into PROSE_READERS. `--tests` runs only the named tests instead of the
# suite: after narrowing what counts as prose, re-checking the current readers is enough
# (fewer spans mutated can only turn a reader green, never a new test red). A rot13 keeps quoting, escapes and length, so it
# can't find guards of FORM: those are PROSE_GUARDS, listed by hand.
set -euo pipefail
export PYTHONUTF8="${PYTHONUTF8:-1}"
export LC_NUMERIC=C

jobs=12 keep=0 only=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        -j) jobs="$2"; shift 2 ;;
        --keep) keep=1; shift ;;
        --tests) only="$2"; shift 2 ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "prose-readers-probe: unknown argument '$1'" >&2; exit 2 ;;
    esac
done

root="$(git rev-parse --show-toplevel)"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/prose-probe.XXXXXX")"
mut="$tmp/mutated" clean="$tmp/clean"
cleanup() {
    if [[ "$keep" == 1 ]]; then echo "kept: $tmp"; return; fi
    git -C "$root" worktree remove --force "$mut" >/dev/null 2>&1 || true
    git -C "$root" worktree remove --force "$clean" >/dev/null 2>&1 || true
    rm -rf "$tmp"
}
trap cleanup EXIT
git -C "$root" worktree add --quiet --detach "$mut" HEAD
git -C "$root" worktree add --quiet --detach "$clean" HEAD

echo "[probe] rot13 of every prose span in $(git -C "$root" rev-parse --short HEAD)"
python3 - "$mut" "$root" <<'PY'
import subprocess, sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(Path(sys.argv[2]) / "scripts/lib"))   # the scanner being probed
import test_selector as ts
files = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "models", "scripts/lib/profiles"],
                       capture_output=True, text=True, encoding="utf-8", check=True).stdout.split("\0")
done = unread = 0
for rel in files:
    if not rel or not ts.in_prose_scope(rel):
        continue
    p = root / rel
    text = p.read_text(encoding="utf-8")
    new = ts.mutate_prose(rel, text)
    if new is None:
        unread += 1
        continue
    if ts.data_view(rel, new) != ts.data_view(rel, text):
        sys.exit(f"[probe] FAIL: the mutation changed the data view of {rel}")
    if new != text:
        p.write_text(new, encoding="utf-8")
        done += 1
print(f"[probe] mutated {done} files; {unread} the scanner can't read (left as they are)")
try:
    import yaml
except ImportError:
    sys.exit("[probe] FAIL: PyYAML is needed to check the mutated tree still loads")
bad = []
for rel in files:
    if rel and ts.in_prose_scope(rel):
        try:
            yaml.safe_load((root / rel).read_text(encoding="utf-8"))
        except yaml.YAMLError as e:
            bad.append(f"{rel}: {str(e).splitlines()[0]}")
if bad:
    sys.exit("[probe] FAIL: the mutated tree doesn't load:\n  " + "\n  ".join(bad[:20]))
PY
python3 "$mut/scripts/lib/profiles/migrate_registry_to_yaml.py" --check >/dev/null \
    || { echo "[probe] FAIL: the mutated registry.yaml is not canonical" >&2; exit 1; }
if [[ -n "$only" ]]; then what="the named tests"; else what="the offline suite (-j $jobs)"; fi
echo "[probe] the mutated tree loads; running $what there"

log="$tmp/mutated-run.log"
failed=()
if [[ -n "$only" ]]; then
    for t in $only; do
        ( cd "$mut" && bash "$t" ) >"$tmp/mutated-$(basename "$t").log" 2>&1 || failed+=("$t")
    done
else
    ( cd "$mut" && bash scripts/run-tests.sh --offline -j "$jobs" --log-dir "$tmp/runs" ) >"$log" 2>&1 || true
    # A test whose input is scrambled may end on a "skipped" line and exit 0, or leave no
    # result: either would read as "doesn't read prose". Neither may pass unnoticed.
    command grep -E '^== run-tests' "$log" \
        || { echo "[probe] FAIL: run-tests printed no summary (see $log)" >&2; keep=1; exit 1; }
    results=("$tmp"/runs/*/*.result)
    want="$(cd "$mut" && bash scripts/run-tests.sh --offline --list 2>/dev/null | command grep -c .)"
    if [[ "${#results[@]}" != "$want" ]]; then
        echo "[probe] FAIL: ${#results[@]} results for $want selected tests: a test left no result" >&2
        keep=1; exit 1
    fi
    mapfile -t failed < <(awk -F'\t' '$1 == "FAIL" || ($1 == "PASS" && $5 == "says skipped") {print $4}' \
        "${results[@]}" | sort -u)
fi
echo "[probe] ${#failed[@]} red (or skipped) on the mutated tree; re-running each on the clean one"
readers=()
for t in "${failed[@]}"; do
    if ( cd "$clean" && bash "$t" ) >"$tmp/clean-$(basename "$t").log" 2>&1 \
        && last="$(tail -n 1 "$tmp/clean-$(basename "$t").log")" \
        && ! command grep -qiE '(^|[^a-z])skipped([^a-z]|$)' <<<"$last"; then
        readers+=("$t")
    else
        echo "[probe]   also red on the clean tree (not a prose reader): $t"
    fi
done
echo "[probe] ${#readers[@]} prose readers:"
for t in "${readers[@]}"; do printf '    "%s",\n' "$t"; done
