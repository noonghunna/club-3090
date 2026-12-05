#!/usr/bin/env bash
# c3-test-tier: unit
# test-claude-hooks — the repo's own hooks, end to end, in throwaway repos:
#
#   scripts/lib/claude-hook-repo-guard.py  the Claude Code PreToolUse guard (+ opt-in Stop check)
#   .claude/settings.json                  the wiring, run exactly as Claude Code runs it
#   scripts/install-hooks.sh               installs / uninstalls the git hooks
#   scripts/lib/git-hooks/pre-push.py      master rules, message scan, linter + runner calls
#   scripts/lib/git-hooks/commit-msg.py    session links / trailers at commit time
#
# Every blocked case is matched by an allowed one, and the allowed ones check the hook
# really looked (the runner and linter stubs record their argv; a real push moves the
# remote, a blocked one leaves it). Nothing here touches this clone's hooks or pushes
# anywhere but a bare repo under $TMP; the stub runner means the real suite never runs
# inside the hook this test exercises.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)

# Force Python's UTF-8 mode (PEP 540) before the first python3 call (#779).
export PYTHONUTF8="${PYTHONUTF8:-1}"

# Once the hooks are installed this test runs INSIDE a pre-push hook (via run-tests.sh):
# drop what git exports to hooks, and read no user or system git config.
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR GIT_OBJECT_DIRECTORY \
  GIT_ALTERNATE_OBJECT_DIRECTORIES GIT_PREFIX GIT_QUARANTINE_PATH
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
unset CLUB3090_ALLOW_DIRECT_MASTER CLUB3090_PREPUSH_EXTRA_CANONICAL CLUB3090_CLAUDE_STOP_TIER0 CLAUDE_PROJECT_DIR

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
GUARD="$ROOT_DIR/scripts/lib/claude-hook-repo-guard.py"
HOOK_SRC="$ROOT_DIR/scripts/lib/git-hooks"
INSTALLER="$ROOT_DIR/scripts/install-hooks.sh"
SETTINGS="$ROOT_DIR/.claude/settings.json"
CANON_URL="git@github.com:noonghunna/club-3090.git"
ZERO=0000000000000000000000000000000000000000

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
FAIL=0
pass() { echo "  ✓ $1"; }
fail() { echo "  ✗ $1"; FAIL=1; }
has() { [[ "$1" == *"$2"* ]]; }

echo "test-claude-hooks"

# ── 1. the guard: every rule blocks, and the look-alikes stay allowed ──────
echo "-- claude-hook-repo-guard.py"
python3 - "$GUARD" <<'PY' || FAIL=1
import json, subprocess, sys
guard = sys.argv[1]
BLOCK = [  # (command, word the reason must carry)
    ("cat ~/.config/club-3090/secrets.env", "secrets.env"),
    ('head -n 3 "$HOME/.config/club-3090/secrets.env"', "secrets.env"),
    ("tail secrets.env", "secrets.env"),
    ("less ./secrets.env", "secrets.env"),
    ("command grep HF_TOKEN ~/.config/club-3090/secrets.env", "secrets.env"),
    ("cat < ~/.config/club-3090/secrets.env", "secrets.env"),
    ("cat ~/.config/club-3090/secrets.*", "secrets.env"),
    ("cat ~/.config/club-3090/*.env", "secrets.env"),
    ("x=$(cat secrets.env); echo done", "secrets.env"),
    ("bash scripts/settings.sh show --show-secrets", "--show-secrets"),
    ('curl -sS -H "Authorization: Bearer $HF_TOKEN" https://example.invalid/api', "Bearer"),
    ("bash -c 'curl -H \"Authorization: Bearer $T\" http://localhost:4000/v1/models'", "Bearer"),
    ("bash scripts/quality-test.sh --progress | tail -20", "quality-test.sh"),
    ("bash scripts/rebench-full.sh 2>&1 | grep tok/s", "rebench-full.sh"),
    ("./scripts/soak-test.sh | head", "soak-test.sh"),
    ("timeout 3600 bash scripts/verify-stress.sh |& tail -5", "verify-stress.sh"),
    ("bash scripts/report.sh --full | tail", "report.sh"),
    ("cd repo && bash scripts/quality-test.sh | sed 's/a/b/' | tail -3", "quality-test.sh"),
    ("(bash scripts/soak-test.sh) | tail", "soak-test.sh"),
    ("{ bash scripts/quality-test.sh; } 2>&1 | tail", "quality-test.sh"),
]
ALLOW = [
    "curl -H @- https://example.invalid/api <<'EOF'\nAuthorization: Bearer abc\nEOF",
    "git commit -F - <<'EOF'\ndocs: explain the guard\n\ncat secrets.env | tail is what it stops\nEOF",
    "printf 'Authorization: Bearer %s\\n' \"$T\" | curl -H @- https://example.invalid/api",
    'curl -H @- https://example.invalid/api <<<"Authorization: Bearer $T"',
    "command grep -n 'secrets\\.env' scripts/settings.sh",
    "command grep -n -- '--show-secrets' scripts/settings.sh",
    "command grep -n quality-test.sh AGENTS.md | head",
    "cat scripts/quality-test.sh | head -40",
    "bash scripts/quality-test.sh --progress > q.log 2>&1; tail -50 q.log",
    "bash scripts/quality-test.sh 2>&1 | tee q.log | tail -3",
    "bash scripts/report.sh | tail",
    "bash scripts/quality-test.sh --help | head",
    "bash scripts/settings.sh show",
    'git commit -m "docs: never cat secrets.env"',
    "echo '# cat secrets.env'",
    "git stash && git checkout -b feat/x && git switch master",
    "tail -n 5 logs/* | command grep -i bearer",
    "git log -S --show-secrets --oneline",
    "git log -G --show-secrets --oneline",
    "python3 tool.py -e --show-secrets",
    "bash -n scripts/quality-test.sh | head",
    "{ echo ${HOME}; bash scripts/quality-test.sh; } > q.log 2>&1; tail q.log",
]

def run(stdin: bytes):
    return subprocess.run([sys.executable, "-I", guard], input=stdin, capture_output=True)

def bash(cmd):
    return run(json.dumps({"tool_name": "Bash", "tool_input": {"command": cmd}}).encode())

bad = 0
for cmd, word in BLOCK:
    r = bash(cmd)
    err = r.stderr.decode()
    if r.returncode != 2 or word not in err:
        bad += 1
        print(f"  ✗ not blocked (rc {r.returncode}): {cmd!r} {err.strip()[:120]}")
for cmd in ALLOW:
    r = bash(cmd)
    if r.returncode != 0:
        bad += 1
        print(f"  ✗ blocked (rc {r.returncode}): {cmd!r} {r.stderr.decode().strip()[:120]}")
if not bad:
    print(f"  ✓ {len(BLOCK)} commands blocked with their reason, {len(ALLOW)} look-alikes allowed")
# Fail OPEN: bad input never blocks (2) a contributor's command.
for label, stdin, want in (("not JSON", b"{oops", 1), ("not Bash", b'{"tool_name":"Edit","tool_input":{}}', 0),
                           ("no command", b'{"tool_name":"Bash","tool_input":{"command":7}}', 0),
                           ("bad UTF-8", b'{"tool_name":"Bash","tool_input":{"command":"ls \xff"}}', 0)):
    r = run(stdin)
    if r.returncode != want:
        bad += 1
        print(f"  ✗ {label}: rc {r.returncode}, want {want}")
if not bad:
    print("  ✓ malformed input fails open (an internal error exits 1, a non-blocking hook error)")
sys.exit(1 if bad else 0)
PY

# ── 2. the wiring, run the way Claude Code runs it ─────────────────────────
echo "-- .claude/settings.json + .gitignore"
hook_cmd() {  # <event> -> the command string settings.json gives that event
  python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["hooks"][sys.argv[2]][0]["hooks"][0]["command"])' \
    "$SETTINGS" "$1"
}
PRE_CMD="$(hook_cmd PreToolUse)" || PRE_CMD=""
STOP_CMD="$(hook_cmd Stop)" || STOP_CMD=""
matcher="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["hooks"]["PreToolUse"][0]["matcher"])' "$SETTINGS")"
[[ "$matcher" == Bash ]] && pass "PreToolUse is matched to Bash" || fail "PreToolUse matcher is '$matcher'"
blocked_json='{"tool_name":"Bash","tool_input":{"command":"cat secrets.env"}}'
rc=0; CLAUDE_PROJECT_DIR="$ROOT_DIR" bash -c "$PRE_CMD" <<<"$blocked_json" >/dev/null 2>&1 || rc=$?
[[ $rc -eq 2 ]] && pass "the PreToolUse command blocks (exit 2) via \$CLAUDE_PROJECT_DIR" \
  || fail "the PreToolUse command exited $rc on a blocked command (want 2)"
rc=0; CLAUDE_PROJECT_DIR="$TMP/no-such-checkout" bash -c "$PRE_CMD" <<<"$blocked_json" >/dev/null 2>&1 || rc=$?
[[ $rc -eq 0 ]] && pass "a checkout without the guard allows (python3's own exit 2 never reaches Claude Code)" \
  || fail "PreToolUse with no guard file exited $rc (want 0)"
if git -C "$ROOT_DIR" check-ignore -q --no-index .claude/settings.json; then
  fail ".gitignore ignores .claude/settings.json"
elif git -C "$ROOT_DIR" check-ignore -q --no-index .claude/settings.local.json &&
     git -C "$ROOT_DIR" check-ignore -q --no-index .claude/worktrees/x; then
  pass ".gitignore tracks .claude/settings.json only (settings.local.json, worktrees/ stay ignored)"
else
  fail ".gitignore no longer ignores the rest of .claude/"
fi

# The Stop check, in a throwaway repo with a stub runner that records each call.
S="$TMP/stop"
mkdir -p "$S/scripts/lib"
git -C "$S" init -q -b master
cp "$GUARD" "$S/scripts/lib/"
cat > "$S/scripts/run-tests.sh" <<'SH'
#!/usr/bin/env bash
echo "run-tests $*" >> "$STUB_LOG"
echo "stub tier0 output"
exit "${STUB_RC:-0}"
SH
git -C "$S" add -A && git -C "$S" -c user.name=t -c user.email=t@example.invalid commit -qm base
export STUB_LOG="$TMP/stop-calls.log"
: > "$STUB_LOG"
stop() {  # <stdin json> -> rc
  local rc=0
  CLAUDE_PROJECT_DIR="$S" bash -c "$STOP_CMD" <<<"$1" >"$TMP/stop.out" 2>&1 || rc=$?
  echo "$rc"
}
n_calls() { wc -l < "$STUB_LOG" | tr -d ' '; }
rc="$(stop '{}')"
[[ $rc -eq 0 && "$(n_calls)" -eq 0 ]] && pass "Stop is off unless CLUB3090_CLAUDE_STOP_TIER0=1 (no run)" \
  || fail "Stop without opt-in: rc $rc, $(n_calls) runs"
export CLUB3090_CLAUDE_STOP_TIER0=1
rc1="$(stop '{}')"; rc2="$(stop '{}')"
[[ $rc1 -eq 0 && $rc2 -eq 0 && "$(n_calls)" -eq 1 ]] && has "$(cat "$STUB_LOG")" "run-tests --tier0" \
  && pass "opt-in Stop runs run-tests.sh --tier0 once, then the unchanged tree is cached" \
  || fail "opt-in Stop: rc $rc1/$rc2, $(n_calls) runs: $(cat "$STUB_LOG")"
echo "edit" > "$S/new-file.txt"
rc="$(STUB_RC=1 stop '{}')"
[[ $rc -eq 2 && "$(n_calls)" -eq 2 ]] && has "$(cat "$TMP/stop.out")" "stub tier0 output" \
  && pass "a changed tree re-runs it; red Tier 0 sends Claude back (exit 2, output attached)" \
  || fail "Stop after an edit with a red runner: rc $rc, $(n_calls) runs"
rc="$(STUB_RC=1 stop '{"stop_hook_active": true}')"
[[ $rc -eq 0 && "$(n_calls)" -eq 2 ]] && pass "stop_hook_active: lets Claude stop without re-running (no loop)" \
  || fail "stop_hook_active: rc $rc, $(n_calls) runs"
unset CLUB3090_CLAUDE_STOP_TIER0

# ── 3. install-hooks.sh: core.hooksPath from a worktree, foreign hooks ─────
echo "-- install-hooks.sh"
seed_installer() {  # <repo dir>: give a throwaway repo the installer and hook sources
  mkdir -p "$1/scripts/lib/git-hooks"
  cp "$INSTALLER" "$1/scripts/"
  cp "$HOOK_SRC"/*.py "$1/scripts/lib/git-hooks/"
}
under_tmp() {  # <installer> -> 0 when it would write under $TMP
  local d; d="$(bash "$1" --where)" || return 1
  [[ "$d" == "$TMP"/* ]] || { echo "  ✗ refusing: $1 resolves its hooks dir to $d, outside the test dir"; return 1; }
}
H="$TMP/hp"
mkdir -p "$H" "$TMP/hp-hooks"
git -C "$H" init -q -b master
git -C "$H" config core.hooksPath "$TMP/hp-hooks"
seed_installer "$H"
git -C "$H" add -A && git -C "$H" -c user.name=t -c user.email=t@example.invalid commit -qm base
git -C "$H" worktree add -q "$TMP/hp-wt" -b wt 2>/dev/null
printf '#!/bin/sh\necho foreign commit-msg\n' > "$TMP/hp-hooks/commit-msg"
printf '#!/bin/sh\necho foreign pre-commit\n' > "$TMP/hp-hooks/pre-commit"
chmod +x "$TMP/hp-hooks/commit-msg" "$TMP/hp-hooks/pre-commit"
foreign_sum="$(cat "$TMP/hp-hooks/commit-msg" "$TMP/hp-hooks/pre-commit" | cksum)"
WT_INSTALL="$TMP/hp-wt/scripts/install-hooks.sh"
if under_tmp "$WT_INSTALL"; then
  [[ "$(bash "$WT_INSTALL" --where)" == "$TMP/hp-hooks" ]] && pass "from a worktree, --where is the configured core.hooksPath" \
    || fail "--where from a worktree: $(bash "$WT_INSTALL" --where)"
  rc=0; bash "$WT_INSTALL" >"$TMP/inst.out" 2>&1 || rc=$?
  [[ $rc -ne 0 && ! -e "$TMP/hp-hooks/pre-push" ]] && has "$(cat "$TMP/inst.out")" "commit-msg" \
    && pass "a foreign commit-msg hook: refused, nothing written" \
    || fail "install over a foreign hook: rc $rc, pre-push written: $([[ -e "$TMP/hp-hooks/pre-push" ]] && echo yes || echo no)"
  rc=0; bash "$WT_INSTALL" --force >/dev/null 2>&1 || rc=$?
  [[ $rc -eq 0 && -x "$TMP/hp-hooks/pre-push" && -x "$TMP/hp-hooks/commit-msg" && -e "$TMP/hp-hooks/commit-msg.pre-club3090" ]] \
    && pass "--force installs both into core.hooksPath and keeps the foreign one as commit-msg.pre-club3090" \
    || fail "--force: rc $rc"
  rc=0; bash "$WT_INSTALL" >/dev/null 2>&1 || rc=$?
  [[ $rc -eq 0 ]] && pass "re-running updates its own hooks without --force" || fail "re-install of its own hooks: rc $rc"
  printf '#!/bin/sh\necho second foreign\n' > "$TMP/hp-hooks/pre-push.tmp"
  mv "$TMP/hp-hooks/pre-push.tmp" "$TMP/hp-hooks/commit-msg"
  bash "$WT_INSTALL" --force >/dev/null 2>&1
  first_sum="$(cksum < "$TMP/hp-hooks/commit-msg.pre-club3090")"
  [[ "$first_sum" == "$(printf '#!/bin/sh\necho foreign commit-msg\n' | cksum)" && -e "$TMP/hp-hooks/commit-msg.pre-club3090.1" ]] \
    && pass "a second --force keeps the first backup and writes commit-msg.pre-club3090.1" \
    || fail "second --force: $(ls "$TMP/hp-hooks" | tr '\n' ' ')"
  rm -f "$TMP/hp-hooks/commit-msg.pre-club3090.1"
  where="$(GIT_DIR="$TMP/stop/.git" GIT_CONFIG_PARAMETERS="'core.hookspath'='$TMP/elsewhere'" bash "$WT_INSTALL" --where)"
  [[ "$where" == "$TMP/hp-hooks" ]] && pass "--where ignores an inherited GIT_DIR and a git -c core.hooksPath" \
    || fail "--where under GIT_DIR / GIT_CONFIG_PARAMETERS: $where"
  bash "$WT_INSTALL" --uninstall >/dev/null 2>&1
  after_sum="$(cat "$TMP/hp-hooks/commit-msg.pre-club3090" "$TMP/hp-hooks/pre-commit" 2>/dev/null | cksum)"
  [[ ! -e "$TMP/hp-hooks/pre-push" && ! -e "$TMP/hp-hooks/commit-msg" && "$after_sum" == "$foreign_sum" ]] \
    && pass "--uninstall removes only its hooks; the foreign hooks are byte-identical" \
    || fail "--uninstall: left $(ls "$TMP/hp-hooks" | tr '\n' ' ')"
  rc=0; bash "$WT_INSTALL" --bogus >/dev/null 2>&1 || rc=$?
  [[ $rc -eq 2 && ! -e "$TMP/hp-hooks/pre-push" ]] && pass "an unknown argument exits 2 and writes nothing" \
    || fail "unknown argument: rc $rc"
else
  fail "install-hooks.sh --where did not resolve under \$TMP; skipped the install cases"
fi

# ── 4. pre-push + commit-msg in a throwaway clone of a "canonical" bare repo ─
echo "-- pre-push / commit-msg"
W="$TMP/w"
g() { git -C "$W" "$@"; }
mkdir -p "$W"
git init -q --bare -b master "$TMP/canon.git"
git init -q --bare -b master "$TMP/fork.git"
g init -q -b master
g config user.name c3-test; g config user.email c3-test@example.invalid; g config commit.gpgsign false
seed_installer "$W"
mkdir -p "$W/docs" "$W/scripts/tests" "$W/scripts/lib/profiles" "$W/models/m/compose"
cat > "$W/scripts/run-tests.sh" <<'SH'
#!/usr/bin/env bash
echo "run-tests $*" >> "$STUB_LOG"
echo "env GIT_DIR=${GIT_DIR-unset} GIT_INDEX_FILE=${GIT_INDEX_FILE-unset} GIT_WORK_TREE=${GIT_WORK_TREE-unset} GIT_CONFIG_PARAMETERS=${GIT_CONFIG_PARAMETERS-unset}" >> "$STUB_LOG"
exit "${STUB_RUNNER_RC:-0}"
SH
cat > "$W/scripts/tests/test-benchmarks-new-rows.sh" <<'SH'
#!/usr/bin/env bash
echo "lint $*" >> "$STUB_LOG"
echo "env GIT_DIR=${GIT_DIR-unset} GIT_INDEX_FILE=${GIT_INDEX_FILE-unset} GIT_WORK_TREE=${GIT_WORK_TREE-unset} GIT_CONFIG_PARAMETERS=${GIT_CONFIG_PARAMETERS-unset}" >> "$STUB_LOG"
exit 0
SH
printf '# Guide\n\ntext\n' > "$W/docs/guide.md"
printf '# Old\n' > "$W/docs/old.md"
printf '# Changelog\n' > "$W/CHANGELOG.md"
printf '# m\n' > "$W/models/m/CHANGELOG.md"
printf '| a | b |\n|---|---|\n| 1 | 2 |\n' > "$W/BENCHMARKS.md"
printf '#!/usr/bin/env bash\n# header comment\nset -euo pipefail\necho hello\n' > "$W/scripts/x.sh"
printf '#!/usr/bin/env bash\necho y\n' > "$W/scripts/y.sh"
printf '# Status: experimental\nservices:\n  s:\n    image: x:1\n' > "$W/models/m/compose/c.yml"
printf '# registry\nentries:\n  a:\n    status: production\n' > "$W/scripts/lib/profiles/registry.yaml"
g add -A && g commit -qm base
B="$(g rev-parse HEAD)"
g remote add origin "$TMP/canon.git"
g remote add fork "$TMP/fork.git"
g push -q origin master && g push -q fork master && g branch -q -u origin/master master
under_tmp "$W/scripts/install-hooks.sh" && bash "$W/scripts/install-hooks.sh" >/dev/null || fail "install into the throwaway clone"
HOOKS_DIR="$(bash "$W/scripts/install-hooks.sh" --where)"
export STUB_LOG="$TMP/pp-calls.log"

mk() {  # <message> <shell snippet run in $W> -> sha of a commit on top of $B (HEAD unchanged)
  local cur; cur="$(g rev-parse HEAD)"
  g checkout -q --detach "$B"
  (cd "$W" && eval "$2")
  g add -A && g commit -q --no-verify -m "$1"
  g rev-parse HEAD
  g checkout -q --detach "$cur"
}
pp() {  # <want rc> <label> <remote ref> <remote sha> <local sha> [url]: run the INSTALLED hook
  local want="$1" label="$2" rref="$3" rsha="$4" lsha="$5" url="${6:-$CANON_URL}" rc=0
  : > "$STUB_LOG"
  (cd "$W" && printf 'refs/heads/x %s %s %s\n' "$lsha" "$rref" "$rsha" | "$HOOKS_DIR/pre-push" origin "$url") \
    >"$TMP/pp.out" 2>&1 || rc=$?
  if [[ $rc -eq $want ]]; then pass "$label"; else fail "$label (rc $rc, want $want): $(tail -5 "$TMP/pp.out")"; fi
}
c_docs="$(mk 'docs: edit' 'printf "more\n" >> docs/guide.md; printf "# New\n" > docs/new.md; printf "x\n" >> models/m/CHANGELOG.md')"
c_docs2="$(mk 'docs: other edit' 'printf "other\n" >> docs/guide.md')"
c_comment="$(mk 'chore: comments' 'sed -i "s/# header comment/# reworded header/" scripts/x.sh; sed -i "1a # second comment" models/m/compose/c.yml')"
c_changelog="$(mk 'docs: changelog' 'printf "entry\n" >> CHANGELOG.md')"
c_bench="$(mk 'bench: row' 'printf "| 3 | 4 |\n" >> BENCHMARKS.md')"
c_code="$(mk 'scripts: change' 'sed -i "s/echo hello/echo bye/" scripts/x.sh')"
c_registry="$(mk 'registry: note' 'sed -i "s/# registry/# registry, reworded/" scripts/lib/profiles/registry.yaml')"
c_mode="$(mk 'scripts: exec bit' 'chmod +x scripts/y.sh')"
c_delete="$(mk 'docs: drop old' 'git rm -q docs/old.md')"
c_binary="$(mk 'docs: image' 'printf "\x89PNG\r\n\x1a\n\x00\x00" > docs/img.png')"
c_rename_doc="$(mk 'docs: rename' 'git mv docs/old.md docs/older.md')"
c_rename_in="$(mk 'docs: move a script into docs' 'git mv scripts/y.sh docs/y.md')"
c_symlink="$(mk 'docs: link' 'ln -s ../README.md docs/link.md')"
M=refs/heads/master

pp 1 "master non-fast-forward (+master / --force / --force-with-lease all hand git this) blocked, doc-only" \
  $M "$c_docs" "$c_docs2"
pp 1 "master with an unfetched remote sha (merge-base exit 128) blocked" \
  $M 1234567890abcdef1234567890abcdef12345678 "$c_docs"
has "$(cat "$TMP/pp.out")" "exit 128" && pass "  ...and the reason names exit 128" || fail "unfetched-sha reason: $(cat "$TMP/pp.out")"
pp 1 "creating master (remote sha all zeros) blocked" $M "$ZERO" "$c_docs"
has "$(cat "$TMP/pp.out")" "creating master" && pass "  ...as a create, not as a failed ancestry check" || fail "zero-sha reason: $(cat "$TMP/pp.out")"
pp 0 "master fast-forward: docs/*.md + models/*/CHANGELOG.md allowed" $M "$B" "$c_docs"
[[ "$(command grep -c '^run-tests ' "$STUB_LOG")" -eq 1 ]] && command grep -qx "run-tests --tier0" "$STUB_LOG" \
  && pass "  ...and the runner ran once, as run-tests.sh --tier0" \
  || fail "runner not called (once, as --tier0) on an allowed push: $(cat "$STUB_LOG")"
pp 0 "master fast-forward: comment-only lines in a compose and a script allowed" $M "$B" "$c_comment"
pp 1 "master fast-forward: root CHANGELOG.md blocked" $M "$B" "$c_changelog"
pp 0 "master fast-forward: BENCHMARKS.md allowed" $M "$B" "$c_bench"
command grep -qx "lint --range $B..$c_bench" "$STUB_LOG" && pass "  ...and the new-row linter got exactly --range <remote sha>..<local sha>" \
  || fail "linter call: $(cat "$STUB_LOG")"
pp 1 "master fast-forward: a non-comment line in scripts/x.sh blocked" $M "$B" "$c_code"
CLUB3090_ALLOW_DIRECT_MASTER=1 pp 0 "  ...allowed with CLUB3090_ALLOW_DIRECT_MASTER=1" $M "$B" "$c_code"
pp 1 "master fast-forward: comment-only registry.yaml blocked" $M "$B" "$c_registry"
pp 1 "master fast-forward: a mode change blocked" $M "$B" "$c_mode"
! has "$(cat "$TMP/pp.out")" "--amend" && pass "  ...without the commit-message hint (it isn't a message problem)" \
  || fail "master-rule block printed the --amend hint"
for c in "$c_delete" "$c_binary" "$c_rename_doc"; do
  pp 0 "master fast-forward in the doc set allowed: $(g log -1 --format=%s "$c")" $M "$B" "$c"
done
for c in "$c_rename_in" "$c_symlink"; do
  pp 1 "master fast-forward blocked: $(g log -1 --format=%s "$c")" $M "$B" "$c"
done
has "$(cat "$TMP/pp.out")" "120000" && pass "  ...the symlink by its mode" || fail "symlink reason: $(cat "$TMP/pp.out")"
pp 0 "master to a non-canonical fork URL is unaffected" $M "$B" "$c_code" "https://github.com/someone/club-3090-fork.git"
pp 0 "feat/x non-fast-forward on the canonical repo allowed" refs/heads/feat/x "$c_docs" "$c_code"
has "$(cat "$TMP/pp.out")" "no pushed ref is HEAD" && pass "  ...and it notes the runner tested the working tree, not the pushed commit" \
  || fail "no HEAD note: $(cat "$TMP/pp.out")"
pp 0 "a deleted ref is skipped" refs/heads/feat/x "$c_docs" "$ZERO"
mv "$W/scripts/run-tests.sh" "$TMP/run-tests.sh.aside"
pp 0 "no scripts/run-tests.sh: the runner is skipped with a warning" refs/heads/feat/x "$ZERO" "$c_docs"
has "$(cat "$TMP/pp.out")" "no scripts/run-tests.sh" && pass "  ...and the warning says so" || fail "no warning: $(cat "$TMP/pp.out")"
mv "$TMP/run-tests.sh.aside" "$W/scripts/run-tests.sh"
STUB_RUNNER_RC=1 pp 1 "a failing runner blocks the push" refs/heads/feat/x "$ZERO" "$c_docs"
has "$(cat "$TMP/pp.out")" "run-tests.sh --tier0\` failed (exit 1)" && pass "  ...and the message names run-tests.sh --tier0" \
  || fail "failing-runner message: $(cat "$TMP/pp.out")"
# --tier0 needs no base, so a clone without origin/master still runs it.
om="$(g rev-parse origin/master)"
g update-ref -d refs/remotes/origin/master
pp 0 "no origin/master: the push still goes through" refs/heads/feat/x "$ZERO" "$c_docs"
command grep -qx "run-tests --tier0" "$STUB_LOG" && pass "  ...and the runner still ran as run-tests.sh --tier0" \
  || fail "runner without origin/master: $(cat "$STUB_LOG"; cat "$TMP/pp.out")"
g update-ref refs/remotes/origin/master "$om"

# Session trailers: commit-msg at commit time, pre-push on a new branch.
SESSION_MSG="$(printf 'fix: thing\n\nClaude-Session: https://claude.ai/code/session_x')"
g checkout -q -b feat/y "$B"
printf 'z\n' >> "$W/docs/guide.md"; g add -A
head_before="$(g rev-parse HEAD)"
if g commit -q -m "$SESSION_MSG" >"$TMP/cm.out" 2>&1; then
  fail "commit-msg let a Claude-Session: trailer through"
else
  [[ "$(g rev-parse HEAD)" == "$head_before" ]] && has "$(cat "$TMP/cm.out")" "Claude-Session" \
    && pass "commit-msg rejects a Claude-Session: trailer at commit time (HEAD unchanged)" \
    || fail "commit-msg: $(cat "$TMP/cm.out")"
fi
g commit -q -m "docs: plain message" && pass "commit-msg allows a clean message" || fail "commit-msg blocked a clean message"
g commit -q --no-verify --allow-empty -m "$SESSION_MSG"
c_session="$(g rev-parse HEAD)"
pp 1 "pre-push rejects a Claude-Session: trailer on a new branch (remote sha all zeros)" refs/heads/feat/y "$ZERO" "$c_session"
g push -q --no-verify fork feat/y
pp 0 "a trailer already on a remote-tracking ref only warns" refs/heads/feat/y "$ZERO" "$c_session"
has "$(cat "$TMP/pp.out")" "warning" && pass "  ...and the warning names it" || fail "no warning: $(cat "$TMP/pp.out")"
pp 1 "on the canonical master the same published trailer blocks" $M "$B" "$c_session"
has "$(cat "$TMP/pp.out")" "--amend" && pass "  ...with the commit-message hint" || fail "no --amend hint: $(cat "$TMP/pp.out")"
for i in 1 2 3 4 5 6 7; do g commit -q --no-verify --allow-empty -m "$SESSION_MSG $i"; done
g push -q --no-verify fork feat/y
pp 0 "eight published trailers on a feature branch: warnings only" refs/heads/feat/y "$ZERO" "$(g rev-parse HEAD)"
[[ "$(command grep -c 'warning: commit' "$TMP/pp.out")" -eq 5 ]] && has "$(cat "$TMP/pp.out")" "and 3 more" \
  && pass "  ...five lines, then '...and 3 more'" || fail "warning summary: $(cat "$TMP/pp.out")"

# End to end: real pushes to a local bare repo marked canonical (the additive seam).
export CLUB3090_PREPUSH_EXTRA_CANONICAL="$TMP/canon.git"
canon_master() { git -C "$TMP/canon.git" rev-parse master; }
g checkout -q master
g reset -q --hard "$c_docs2"
for spelling in "origin +master" "--force origin master" "--force-with-lease origin master"; do
  g push -q origin master 2>/dev/null   # a fast-forward of docs: allowed, moves canon to c_docs2
  g reset -q --hard "$c_docs"           # a sibling: pushing it rewrites master
  rc=0; g push $spelling >"$TMP/e2e.out" 2>&1 || rc=$?
  [[ $rc -ne 0 && "$(canon_master)" == "$c_docs2" ]] && has "$(cat "$TMP/e2e.out")" "not a fast-forward" \
    && pass "e2e: git push $spelling (doc-only rewrite) blocked, remote unchanged" \
    || fail "e2e: git push $spelling: rc $rc, remote master $(canon_master)"
  g reset -q --hard "$c_docs2"
done
g reset -q --hard "$c_docs2" && g cherry-pick --no-commit "$c_code" >/dev/null && g commit -q -m "scripts: change"
rc=0; g push >"$TMP/e2e.out" 2>&1 || rc=$?
[[ $rc -ne 0 && "$(canon_master)" == "$c_docs2" && "$(g rev-parse master)" != "$c_docs2" ]] \
  && has "$(cat "$TMP/e2e.out")" "scripts/x.sh: changes lines that are not comments" && pass "e2e: a bare git push from master carrying a non-doc change blocked" \
  || fail "e2e: bare git push: rc $rc, remote master $(canon_master): $(tail -3 "$TMP/e2e.out")"
rc=0; g push -q fork master >"$TMP/e2e.out" 2>&1 || rc=$?
[[ $rc -eq 0 && "$(git -C "$TMP/fork.git" rev-parse master)" == "$(g rev-parse master)" ]] \
  && pass "e2e: the same master pushed to a non-canonical remote goes through" \
  || fail "e2e: push to the fork: rc $rc: $(tail -3 "$TMP/e2e.out")"
g checkout -q -b feat/my-pr "$B"
g cherry-pick "$c_docs" >/dev/null && g push -q origin feat/my-pr 2>/dev/null
pr_before="$(git -C "$TMP/canon.git" rev-parse feat/my-pr)"
g reset -q --hard "$B" && g cherry-pick "$c_code" >/dev/null
rc=0; g push -q --force-with-lease origin feat/my-pr >"$TMP/e2e.out" 2>&1 || rc=$?
! g merge-base --is-ancestor "$pr_before" HEAD && [[ $rc -eq 0 && "$(git -C "$TMP/canon.git" rev-parse feat/my-pr)" == "$(g rev-parse HEAD)" ]] \
  && pass "e2e: git push --force-with-lease origin feat/my-pr goes through" \
  || fail "e2e: force-with-lease on a feature branch: rc $rc: $(tail -3 "$TMP/e2e.out")"
unset CLUB3090_PREPUSH_EXTRA_CANONICAL
# A push from a worktree: git exports GIT_DIR & co. to the hook, and a suite that runs git
# in throwaway repos would commit into the pushed branch if the hook passed them on.
g worktree add -q "$TMP/w-wt" -b wt-push "$B"
printf '| 5 | 6 |\n' >> "$TMP/w-wt/BENCHMARKS.md"
git -C "$TMP/w-wt" commit -qam "bench: row from a worktree"
: > "$STUB_LOG"
rc=0; git -C "$TMP/w-wt" -c c3test.key=1 push -q fork wt-push >"$TMP/e2e.out" 2>&1 || rc=$?
n_env="$(command grep -c '^env ' "$STUB_LOG")"
n_clean="$(command grep -cx 'env GIT_DIR=unset GIT_INDEX_FILE=unset GIT_WORK_TREE=unset GIT_CONFIG_PARAMETERS=unset' "$STUB_LOG")"
[[ $rc -eq 0 && $n_env -eq 2 && $n_clean -eq 2 ]] \
  && pass "e2e from a worktree under git -c: the runner and linter get no GIT_DIR / GIT_INDEX_FILE / GIT_WORK_TREE / GIT_CONFIG_PARAMETERS" \
  || fail "e2e from a worktree: rc $rc, env seen by the stubs: $(command grep '^env ' "$STUB_LOG" | tr '\n' ';')"

# A bare repo: the master rules still apply; only the linter and the runner need a tree.
git init -q --bare -b master "$TMP/bare.git"
g push -q --no-verify "$TMP/bare.git" "$B:refs/heads/b" "$c_docs:refs/heads/d" "$c_code:refs/heads/c"
bare_pp() {  # <want rc> <label> <local sha>
  local rc=0
  (cd "$TMP/bare.git" && printf 'refs/heads/x %s refs/heads/master %s\n' "$3" "$B" | "$HOOKS_DIR/pre-push" origin "$CANON_URL") \
    >"$TMP/pp.out" 2>&1 || rc=$?
  [[ $rc -eq $1 ]] && pass "$2" || fail "$2 (rc $rc, want $1): $(tail -3 "$TMP/pp.out")"
}
bare_pp 1 "a bare repo: a non-doc master push is still blocked" "$c_code"
bare_pp 0 "a bare repo: a doc-only master push goes through, lint and runner skipped" "$c_docs"
has "$(cat "$TMP/pp.out")" "a bare repo" && pass "  ...and it says what it skipped" || fail "bare note: $(cat "$TMP/pp.out")"

# ── 5. the classifiers, table-driven ───────────────────────────────────────
echo "-- comment-only classifier + canonical URL"
python3 - "$HOOK_SRC/pre-push.py" "$ROOT_DIR" <<'PY' || FAIL=1
import importlib.util, sys
spec = importlib.util.spec_from_file_location("prepush", sys.argv[1])
pp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pp)
SH = "#!/usr/bin/env bash\nset -e\n# note\ncat <<'EOF'\nbody\nEOF\nrun --a \\\n  --b\n"
YML = "# head\nservices:\n  s:\n    command: |\n      echo a\n    image: x\n"
PY_ = '#!/usr/bin/env python3\n"""Doc."""\nimport os  # why\n# note\nx = 1\n'
CASES = [  # (path, old, new, comment-only?)
    ("a.sh", SH, SH.replace("# note", "# reworded note\n\n# another"), True),
    ("a.sh", SH, SH.replace("#!/usr/bin/env bash", "#!/bin/sh"), False),
    ("a.sh", SH, SH.replace("body\n", "body\n# looks like a comment, is heredoc data\n"), False),
    ("a.sh", SH, SH.replace("run --a \\\n", "run --a \\\n# ends the command early\n"), False),
    ("a.sh", 'echo "a\nb"\n', 'echo "a\n# inside a string\nb"\n', False),
    ("a.sh", SH, SH.replace("cat <<'EOF'", "cat <<'EOF' # trailing"), False),  # a code line changed
    ("a.sh", "cat <<EOF\nx\n", "cat <<EOF\nx\n# c\n", False),
    ("c.yml", YML, YML.replace("# head", "# head\n# more"), True),
    ("c.yml", YML, YML.replace("echo a\n", "echo a\n      # data in a block scalar\n"), False),
    ("c.yml", YML, YML.replace("image: x", "image: y"), False),
    ("a.py", PY_, PY_.replace("# note", "# changed note"), True),
    ("a.py", PY_, PY_.replace("# why", "# because"), True),
    ("a.py", PY_, PY_.replace('"""Doc."""', '"""Doc, edited."""'), False),
    ("a.py", PY_, PY_.replace("#!/usr/bin/env python3", "#!/usr/bin/env python3\n# -*- coding: latin-1 -*-"), False),
    ("a.json", "{}\n", "{} \n", False),
    # delimiters that aren't identifiers: the body is still heredoc data
    ("a.sh", "cat <<!\nbody\n!\n", "cat <<!\nbody\n# NEW\n!\n", False),
    ("a.sh", "cat <<1\nbody\n1\n", "cat <<1\nbody\n# NEW\n1\n", False),
    ("a.sh", "cat <<%%\nbody\n%%\n", "cat <<%%\nbody\n# NEW\n%%\n", False),
    ("a.sh", "cat <<$X\nbody\n", "cat <<$X\nbody\n# NEW\n", False),   # unreadable delimiter
    # quotes nested in "$( )": the # line is string data
    ("a.sh", 'x="$(printf "%s" "a\nb")"\n', 'x="$(printf "%s" "a\n# NEW\nb")"\n', False),
    # a line break YAML / Python see and split("\n") doesn't
    ("c.yml", YML, "# c\revil: 1\n" + YML, False),
    ("c.yml", YML, "# c\x85evil: 1\n" + YML, False),
    ("c.yml", YML, "# c\u2028evil: 1\n" + YML, False),
    ("a.py", PY_, PY_.replace("# note", "# note\rimport sys"), False),
]
# A real script that used to fail closed on a pure header-comment add.
real = open(f"{sys.argv[2]}/scripts/lib/capture.sh", encoding="utf-8").read()
first, _, rest = real.partition("\n")
CASES.append(("capture.sh", real, f"{first}\n# an added header comment\n{rest}", True))
bad = 0
for path, old, new, want in CASES:
    got = pp.comment_only(path, old.encode(), new.encode()) is None
    if got != want:
        bad += 1
        print(f"  ✗ {path}: comment-only={got}, want {want}: {new[:200]!r}")
URLS = {
    "https://github.com/noonghunna/club-3090": True,
    "https://github.com/noonghunna/club-3090.git": True,
    "https://github.com/NoongHunna/Club-3090/": True,
    "git@github.com:noonghunna/club-3090.git": True,
    "git@github.com:noonghunna/club-3090": True,
    "ssh://git@github.com/noonghunna/club-3090.git": True,
    "ssh://git@github.com:22/noonghunna/club-3090": True,
    "ssh://git@ssh.github.com:443/noonghunna/club-3090.git": True,
    "ssh://git@ssh.github.com:443/noonghunna/club-3090": True,
    "https://token@github.com/noonghunna/club-3090.git": True,
    "https://github.com/someone/club-3090.git": False,
    "git@github.com:noonghunna/club-3090-fork.git": False,
    "https://gitlab.com/noonghunna/club-3090.git": False,
    "/srv/git/club-3090.git": False,
}
for url, want in URLS.items():
    if pp.is_canonical(url) != want:
        bad += 1
        print(f"  ✗ is_canonical({url!r}) != {want}")
if not bad:
    print(f"  ✓ {len(CASES)} comment-only cases (heredoc / block-scalar / string / continuation / "
          f"shebang / coding / docstring / odd line breaks / a real script) and {len(URLS)} remote "
          "URL spellings classified")
sys.exit(1 if bad else 0)
PY

echo
if [[ $FAIL -eq 0 ]]; then
  echo "test-claude-hooks: PASS"
else
  echo "test-claude-hooks: FAIL"
  exit 1
fi
