#!/usr/bin/env bash
# c3-test-tier: unit
# Guard: scripts/ci/lint_changed.py, CI's lint-changed job. It must fail a change only for
# findings the change ADDS, counted per (rule, message), so:
#   1. a second occurrence of a rule a file already has is new (counts, not set membership);
#   2. every finding in a new file is new;
#   3. a rename with an edit that adds nothing is neutral, and so is a removed finding;
#   4. a linter that crashes or prints no JSON is an error (exit 2), never a clean run;
#   5. an unknown base is an error; HEAD == merge base lints nothing and passes;
#   6. a `line N` inside a message (ruff F811) does not make a pure line shift new, while a
#      second occurrence still counts; SC2148 (no shebang) is not counted on a sourced
#      scripts/lib/*.sh, and is counted anywhere else; a symlink is not linted.
# Real ruff/shellcheck are not needed here (CI installs pinned ones): stub linters report
# one finding per `LINT:<rule>:<message>` line in a file, in each tool's JSON shape, and log
# what they were given, which is the positive control that both sides were really linted.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
export PYTHONDONTWRITEBYTECODE=1
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
LC="$ROOT/scripts/ci/lint_changed.py"
FAILS=0
ok()  { echo "  ✓ $1"; }
bad() { echo "  ✗ $1" >&2; FAILS=$((FAILS + 1)); }
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t

cat >"$T/stub-lint" <<'PY'
#!/usr/bin/env python3
import json, os, re, sys
args = sys.argv[1:]
ruff = bool(args) and args[0] == "check"
files = [a for a in args if a.endswith((".py", ".sh"))]
with open(os.environ["STUB_LOG"], "a", encoding="utf-8") as log:
    log.write(("ruff " if ruff else "shellcheck ") + os.getcwd().rsplit("/", 1)[-1] + " " + " ".join(files) + "\n")
found = []
for f in files:
    text = open(f, encoding="utf-8").read()
    if "LINT-CRASH" in text:
        print("internal error", file=sys.stderr); sys.exit(3)
    for m in re.finditer(r"LINT:([A-Z]*\d+):(.+)", text):
        found.append((f, m.group(1), m.group(2).strip()))
    if not ruff and f.endswith(".sh") and not text.startswith("#!"):
        found.append((f, "SC2148", "Tips depend on target shell and yours is unknown. Add a shebang"))
if os.environ.get("STUB_GARBAGE"):
    print("not json"); sys.exit(0)
if ruff:
    print(json.dumps([{"filename": os.path.abspath(f), "code": c, "message": msg} for f, c, msg in found]))
    sys.exit(0)
print(json.dumps({"comments": [{"file": f, "code": int(c.lstrip("SC")), "level": "error", "message": msg}
                               for f, c, msg in found]}))
sys.exit(1 if found else 0)
PY
chmod +x "$T/stub-lint"
export LINT_RUFF="$T/stub-lint" LINT_SHELLCHECK="$T/stub-lint" STUB_LOG="$T/stub.log"

R="$T/repo"; git init -q -b master "$R"
mkdir -p "$R/scripts/lib"
printf '#!/usr/bin/env bash\n# LINT:SC2068:Double quote array expansions\necho a\n' >"$R/scripts/a.sh"
printf '# LINT:E722:Do not use bare except\nx = 1\n' >"$R/scripts/lib/b.py"
printf '#!/usr/bin/env bash\n# LINT:SC2086:Double quote to prevent globbing\necho old\n' >"$R/scripts/old.sh"
echo docs >"$R/README.md"
git -C "$R" add -A && git -C "$R" commit -q -m base
BASE="$(git -C "$R" rev-parse HEAD)"

branch() { git -C "$R" checkout -q -B "$1" "$BASE"; }
commit() { git -C "$R" add -A && git -C "$R" commit -q -m "$1"; }
lint() { : >"$STUB_LOG"; python3 "$LC" --root "$R" --base "$BASE" "$@" 2>&1; }
expect() {  # <want rc> <fixed string> <label>
  local out rc
  out="$(lint)"; rc=$?
  if [[ "$rc" == "$1" ]] && command grep -qF -- "$2" <<<"$out"; then ok "$3"
  else bad "$3 (rc=$rc, want $1 and '$2'): $out"; fi
}

# 1. a repeated rule: one SC2068 before, two after
branch repeat
printf '# LINT:SC2068:Double quote array expansions\n' >>"$R/scripts/a.sh"; commit repeat
expect 1 "scripts/a.sh: SC2068 Double quote array expansions (merge base 1 → HEAD 2)" "a second occurrence of an existing rule is new"
command grep -q '^shellcheck base scripts/a.sh' "$STUB_LOG" && command grep -q '^shellcheck head scripts/a.sh' "$STUB_LOG" \
  && ok "positive control: both the merge base and HEAD copies were linted" || bad "a side was not linted: $(cat "$STUB_LOG")"

# 2. a new file: everything in it is new
branch newfile
printf 'import os\n# LINT:F401:`os` imported but unused\n' >"$R/scripts/lib/new.py"; commit newfile
expect 1 "scripts/lib/new.py: F401" "a finding in a new file is new"

# 3. neutral: a rename with an edit, a modified file whose findings don't grow, a removed one, a doc
branch neutral
git -C "$R" mv scripts/old.sh scripts/moved.sh
printf 'echo moved\n' >>"$R/scripts/moved.sh"
printf 'y = 2\n' >>"$R/scripts/lib/b.py"
printf '#!/usr/bin/env bash\necho a\n' >"$R/scripts/a.sh"
echo more >>"$R/README.md"; commit neutral
expect 0 "lint-changed: no new findings" "a rename, an unchanged count and a removed finding add nothing"
command grep -q 'base .*scripts/moved.sh' "$STUB_LOG" \
  && ok "positive control: the rename's base copy was linted under its new name" || bad "rename base not linted: $(cat "$STUB_LOG")"
out="$(lint)"; command grep -qF "1 .py and 2 .sh file(s) changed" <<<"$out" \
  && ok "positive control: the three code files were picked up, the doc was not" || bad "wrong file set: $out"

# 4. linters that can't give a verdict
branch crash
printf '# LINT-CRASH\n' >>"$R/scripts/a.sh"; commit crash
expect 2 "shellcheck exited 3" "a crashing linter is an error, not a pass"
branch garbage
printf 'z = 3\n' >>"$R/scripts/lib/b.py"; commit garbage
out="$(STUB_GARBAGE=1 lint)"; rc=$?
[[ $rc == 2 ]] && command grep -qF "ruff printed no JSON" <<<"$out" \
  && ok "linter output that isn't JSON is an error" || bad "garbage output: rc=$rc $out"
out="$(LINT_RUFF="$T/no-such-ruff" lint)"; rc=$?
[[ $rc == 2 ]] && command grep -qF "ruff is not installed" <<<"$out" \
  && ok "a missing linter is an error" || bad "missing linter: rc=$rc $out"

# 5. refs
branch same
out="$(lint)"; rc=$?
[[ $rc == 0 ]] && command grep -qF "nothing to lint" <<<"$out" && ok "HEAD at the merge base lints nothing" || bad "same: rc=$rc $out"
out="$(python3 "$LC" --root "$R" --base no-such-ref 2>&1)"; rc=$?
[[ $rc == 2 ]] && command grep -qF "unknown base" <<<"$out" && ok "an unknown base is an error" || bad "unknown base: rc=$rc $out"

# 6. line references, sourced libs, symlinks
branch lineshift
printf '# LINT:F811:Redefinition of unused `x` from line 5\n' >"$R/scripts/lib/c.py"; commit c
BASE_SAVED="$BASE"; BASE="$(git -C "$R" rev-parse HEAD)"   # c.py: one F811 (line 5) at this base
printf '# a new first line\n# another\n# LINT:F811:Redefinition of unused `x` from line 7\n' >"$R/scripts/lib/c.py"
commit shifted
expect 0 "lint-changed: no new findings" "a message's line number moving with the code is not a new finding"
printf '# LINT:F811:Redefinition of unused `x` from line 9\n' >>"$R/scripts/lib/c.py"; commit second
expect 1 'F811 Redefinition of unused `x` from line N (merge base 1 → HEAD 2)' "a second F811 still counts once the line is normalised"
BASE="$BASE_SAVED"
branch libs
printf 'helper() { echo hi; }\n' >"$R/scripts/lib/helper.sh"; commit lib
expect 0 "lint-changed: no new findings" "a sourced scripts/lib/*.sh without a shebang is not an SC2148 finding"
command grep -q 'scripts/lib/helper.sh' "$STUB_LOG" && ok "positive control: the lib was still linted" || bad "lib not linted: $(cat "$STUB_LOG")"
printf 'echo no shebang\n' >"$R/scripts/run-me.sh"; commit runme
expect 1 "scripts/run-me.sh: SC2148" "a script outside scripts/lib/ without a shebang is still SC2148"
branch symlink
ln -s a.sh "$R/scripts/link.sh"; commit link
out="$(lint)"; rc=$?
[[ $rc == 0 ]] && ! command grep -q 'link.sh' "$STUB_LOG" && ok "a symlink is not linted" || bad "symlink: rc=$rc log=$(cat "$STUB_LOG") $out"

if (( FAILS )); then echo "test-ci-lint-changed: FAILED ($FAILS)" >&2; exit 1; fi
echo "test-ci-lint-changed: ok"
