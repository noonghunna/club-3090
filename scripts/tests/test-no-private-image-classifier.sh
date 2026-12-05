#!/usr/bin/env bash
# c3-test-tier: tree-wide
# test-no-private-image-classifier — no script decides an engine family by
# regexing a compose `image:` line (#1247, #1282).
#
# preflight_compose_deps once asked "is this llama.cpp?" with
#
#     image:.*(ggml-org/llama\.cpp|ikawrakow/ik-llama|beellama)
#
# which did not know our own forks, so 30 slugs skipped the GGUF / drafter
# existence check and crash-looped instead of naming the missing file. The
# classification now lives in scripts/lib/engine-kind.sh. test-engine-kind-resolver
# greps for the PYTHON shape of a private classifier (`startswith("vllm")`); this
# guard holds the bash image-regex shape.
#
# It was arm 3 of test-preflight-engine-detection.sh, which takes over a minute
# because its other arms run preflight against every llama.cpp-family slug. A
# tree-wide guard has to be cheap enough to run on every change, so it lives here.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

FAIL=0
ok()  { echo "  ✓ $1"; }
bad() { echo "  ✗ $1" >&2; FAIL=1; }

PATTERN='image:\.\*\('
scan() {  # <dir> -> every non-comment hit outside the tests and the canonical resolver
  command grep -rnE "$PATTERN" "$1" --include='*.sh' 2>/dev/null \
    | command grep -v '/scripts/tests/' \
    | command grep -v '/scripts/lib/engine-kind.sh' \
    | command grep -vE ':[0-9]+:[[:space:]]*#' || true
}

# Refuse a vacuous pass: the scan must cover real scripts, and the pattern must
# match the shape it exists to catch.
n_scripts="$(find "${ROOT_DIR}/scripts" -name '*.sh' -not -path '*/scripts/tests/*' | wc -l)"
(( n_scripts > 50 )) || bad "only ${n_scripts} scripts under scripts/ — the scan is pointed at the wrong tree"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/scripts"
printf '%s\n' "if command grep -qE 'image:.*(ggml-org/llama\\.cpp|beellama)' \"\$f\"; then kind=llamacpp; fi" \
  > "$TMP/scripts/planted.sh"
[[ -n "$(scan "$TMP")" ]] || bad "the pattern no longer matches the classifier shape it guards against"

priv="$(scan "${ROOT_DIR}/scripts")"
if [[ -n "$priv" ]]; then
  bad "a private image-based engine classifier is back — put the arms in engine-kind.sh"
  printf '     %s\n' "$priv" >&2
else
  ok "no script regexes a compose image: line to decide an engine family (${n_scripts} scripts scanned)"
fi

(( FAIL )) && { echo "test-no-private-image-classifier: FAIL" >&2; exit 1; }
echo "test-no-private-image-classifier: ok"
