#!/usr/bin/env bash
# list-image-pins.sh — audit which container images each club-3090 compose pins,
# what patches each compose mounts, and which composes share a pin.
#
# Engine-agnostic — works for vLLM, llama.cpp, SGLang, Luce, xtransformers, or
# any engine whose composes use `image: <repo>:<tag>`. Output groups composes
# by `<repo>:<tag>` so you can see at a glance:
#   - which composes share a pin (= safe to bump together)
#   - which patches each compose adds (= migration cost per compose)
#   - which engines have pin-drift (multiple tags of the same repo)
#
# Usage:
#   bash scripts/maintenance/list-image-pins.sh                # default: club-3090 root auto-detected
#   REPO=/path/to/club-3090 bash scripts/maintenance/list-image-pins.sh
#   bash scripts/maintenance/list-image-pins.sh --filter vllm  # only show vllm/* repos
#   bash scripts/maintenance/list-image-pins.sh --pins         # each engine's pin + rollback, from its profile
#   bash scripts/maintenance/list-image-pins.sh --pins --history   # ... and every earlier pin
#   bash scripts/maintenance/list-image-pins.sh --pins --all   # ... and the archived engines too
#
# --pins prints a markdown table from scripts/lib/profiles/engines/*.yml: install.spec (what the launchers
# inject), the `# pin-current:` line beside it and the first `# pin-earlier:` entry (the rollback). That is
# where a pin lives; docs/UPSTREAM.md's Pinned images table says why, and a bump never edits it.
# Retired engines (engines/_archived/, no live slug) are left out unless --all is given.
#
# When to run:
#   - Before bumping an engine pin (see docs/NIGHTLY_BUMP_RUNBOOK.md)
#   - After landing a new compose, to verify it joined an existing pin not a new one
#   - Periodically to surface accumulated pin sprawl across engines

set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
FILTER=""
PINS=0
HISTORY=0
ALL=0

while [ $# -gt 0 ]; do
  case "$1" in
    --filter) FILTER="$2"; shift 2 ;;
    --filter=*) FILTER="${1#--filter=}"; shift ;;
    --pins) PINS=1; shift ;;
    --history) HISTORY=1; shift ;;
    --all) ALL=1; shift ;;
    -h|--help) sed -n '2,28p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [ ! -d "$REPO/models" ]; then
  echo "error: $REPO does not look like a club-3090 repo (no models/ dir)" >&2
  exit 1
fi

# --pins: one row per engine profile that installs a docker image. The pin- lines are optional (a profile
# without them shows "—"); --filter matches the engine id or the image.
if [ "$PINS" = 1 ]; then
  # first top-level `;`-separated entry of a pin-earlier list (entries may hold `;` inside parentheses)
  first_entry() { awk '{ d = 0; for (i = 1; i <= length($0); i++) { c = substr($0, i, 1)
    if (c == "(") d++; else if (c == ")") d--; else if (c == ";" && d == 0) { print substr($0, 1, i - 1); exit } }
    print }'; }
  pin_line() { command grep -m1 -E "^[[:space:]]+# pin-$1:" "$2" | sed -E "s/^[[:space:]]+# pin-$1:[[:space:]]*//" || true; }
  echo "| Engine | Image (\`install.spec\`) | Current pin (\`# pin-current:\`) | Rollback (first \`# pin-earlier:\`) |"
  echo "|---|---|---|---|"
  hist=""
  shopt -s nullglob
  profiles=( "$REPO"/scripts/lib/profiles/engines/*.yml )
  [ "$ALL" = 1 ] && profiles+=( "$REPO"/scripts/lib/profiles/engines/_archived/*.yml )
  for f in "${profiles[@]}"; do
    id="$(basename "$f" .yml)"; tag=""
    [[ "$f" == */_archived/* ]] && tag=" (archived)"
    command grep -qE '^[[:space:]]+method:[[:space:]]+docker_image' "$f" || continue   # pip installs carry no image
    spec="$(command grep -m1 -E '^[[:space:]]+spec:[[:space:]]+' "$f" | sed -E 's/^[[:space:]]+spec:[[:space:]]+//; s/[[:space:]]+#.*$//' | tr -d '"' || true)"
    [ -n "$spec" ] || continue
    if [ -n "$FILTER" ] && [[ "$id" != *"$FILTER"* && "$spec" != *"$FILTER"* ]]; then continue; fi
    shown="$spec"
    [[ "$spec" == *@sha256:* ]] && shown="${spec%%@sha256:*}@sha256:$(printf '%s' "${spec#*@sha256:}" | cut -c1-12)…"
    cur="$(pin_line current "$f")"; earlier="$(pin_line earlier "$f")"
    back="$(printf '%s\n' "$earlier" | first_entry)"
    printf '| `%s`%s | `%s` | %s | %s |\n' "$id" "$tag" "$shown" "${cur:-—}" "${back:-—}"
    [ -n "$earlier" ] && hist+="$(printf '\n%s\n%s' "$id" "$(printf '%s\n' "$earlier" | awk '{ d = 0; s = ""
      for (i = 1; i <= length($0); i++) { c = substr($0, i, 1)
        if (c == "(") d++; else if (c == ")") d--
        if (c == ";" && d == 0) { sub(/^ +/, "", s); print "  - " s; s = ""; continue }
        s = s c }
      sub(/^ +/, "", s); if (s != "") print "  - " s }')")"
  done
  if [ "$HISTORY" = 1 ] && [ -n "$hist" ]; then
    printf '\nEarlier pins, newest first:\n%s\n' "$hist"
  fi
  exit 0
fi

CYAN=$'\033[0;36m'
GREEN=$'\033[0;32m'
YELLOW=$'\033[1;33m'
NC=$'\033[0m'

echo ""
if [ -n "$FILTER" ]; then
  echo "${CYAN}═══ Image pins across ${REPO} (filter: $FILTER) ═══${NC}"
else
  echo "${CYAN}═══ Image pins across ${REPO} ═══${NC}"
fi
echo ""

# Build temp file: image_repo_tag<TAB>compose-relpath<TAB>patch-list
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT

shopt -s nullglob globstar
# Walk every engine's compose dir, at any depth: the layout is
# models/<model>/<engine>/compose/<topology>/<quant>/<serving>.yml (AGENTS.md, "Compose layout"), and a
# fixed-depth pattern matched none of them for months. compose/_archive/ is skipped: nothing boots those.
# test-image-pins-view.sh counts this view's composes against its own walk of the tree.
for f in "$REPO"/models/*/*/compose/**/*.yml; do
  [ -f "$f" ] || continue
  case "/${f#"$REPO"/}" in */_archive/*) continue ;; esac
  # Extract first `image: <repo>:<tag>` line. Match repo/tag flexibly so we
  # cover stable tags (server-cuda), nightly hashes, semver, etc.
  # A compose writes `image: ${VLLM_IMAGE:-<ref>}`: the launchers inject the engine profile's pin over
  # it (--pins shows that), so the ref after `:-` is the compose's own fallback, which is what this lists.
  image=$(command grep -E "^[[:space:]]*image:[[:space:]]+" "$f" 2>/dev/null \
    | head -1 \
    | sed -E 's/^[[:space:]]*image:[[:space:]]+//' \
    | tr -d '"' | awk '{print $1}' \
    | sed -E 's/^\$\{[A-Za-z_][A-Za-z0-9_]*:?-(.*)\}$/\1/' || true)
  if [ -z "$image" ]; then
    continue  # No image: line, skip (might be an override-only compose)
  fi
  if [[ "$image" == *'VLLM_NIGHTLY_SHA'* ]]; then
    engine_profile=$(command grep -E "^[[:space:]]*#[[:space:]]*Engine-profile:[[:space:]]*" "$f" 2>/dev/null \
      | head -1 \
      | sed -E 's/^[[:space:]]*#[[:space:]]*Engine-profile:[[:space:]]*//' \
      | awk '{print $1}' || true)
    engine_file="$REPO/scripts/lib/profiles/engines/${engine_profile}.yml"
    [ -f "$engine_file" ] || engine_file="$REPO/scripts/lib/profiles/engines/_archived/${engine_profile}.yml"
    if [ -n "$engine_profile" ] && [ -f "$engine_file" ]; then
      resolved_spec=$(command grep -E "^[[:space:]]*spec:[[:space:]]+" "$engine_file" 2>/dev/null \
        | head -1 \
        | sed -E 's/^[[:space:]]*spec:[[:space:]]+//' \
        | tr -d '"' | awk '{print $1}' || true)
      if [ -n "$resolved_spec" ]; then
        image="${resolved_spec}#${engine_profile}"
      fi
    fi
  fi
  # Apply filter if set
  if [ -n "$FILTER" ] && [[ "$image" != *"$FILTER"* ]]; then
    continue
  fi
  patches=$(command grep -oE "patches/[a-zA-Z0-9_./-]+" "$f" 2>/dev/null \
    | sed -E 's|^(patches/[a-zA-Z0-9_-]+).*|\1|' \
    | sort -u | tr '\n' ',' | sed 's/,$//' || true)
  rel="${f#$REPO/}"
  printf "%s\t%s\t%s\n" "$image" "$rel" "${patches:-none}" >> "$tmp"
done

if [ ! -s "$tmp" ]; then
  # With --filter, matching nothing is an answer. Without it, an empty walk means the layout moved again.
  if [ -n "$FILTER" ]; then
    echo "${YELLOW}(no compose matches --filter $FILTER)${NC}"
    exit 0
  fi
  echo "${YELLOW}(no compose files matched)${NC} — no models/*/*/compose/**/*.yml with an image: line under $REPO" >&2
  exit 1
fi

# Per-image summary, sorted by repo+tag
echo "${CYAN}── Pin distribution ──${NC}"
printf "%-72s %s\n" "Image" "Composes"
printf "%-72s %s\n" "-----" "--------"
awk -F'\t' '{print $1}' "$tmp" | sort | uniq -c | sort -rn \
  | awk '{cnt=$1; $1=""; sub(/^ /, ""); printf "%-72s %d\n", $0, cnt}'

# Highlight engines with pin DRIFT (same repo, multiple tags)
echo ""
echo "${CYAN}── Pin-drift detection ──${NC}"
drift=$(awk -F'\t' '{print $1}' "$tmp" | awk -F: '{print $1}' | sort -u | while read repo; do
  ntags=$(awk -F'\t' -v r="$repo" '$1 ~ "^"r":" {split($1, a, "#"); print a[1]}' "$tmp" | sort -u | wc -l)
  if [ "$ntags" -gt 1 ]; then
    printf "  ${YELLOW}%s${NC} has %d distinct tags pinned\n" "$repo" "$ntags"
  fi
done)
if [ -n "$drift" ]; then
  echo "$drift"
  echo "  ${YELLOW}^^${NC} consider consolidating to one tag per repo (see docs/NIGHTLY_BUMP_RUNBOOK.md)"
else
  echo "  ${GREEN}✓ No drift — every repo pins exactly one tag.${NC}"
fi

# Per-pin compose breakdown
echo ""
echo "${CYAN}── Per-pin compose + patch breakdown ──${NC}"
images=$(awk -F'\t' '{print $1}' "$tmp" | sort -u)
for img in $images; do
  echo ""
  echo "${GREEN}● $img${NC}"
  awk -F'\t' -v img="$img" '$1==img {
    printf "  %-58s  patches=%s\n", $2, $3
  }' "$tmp" | sort
done

# Patch surface ranking
echo ""
echo "${CYAN}── Patch surface (highest = most expensive to migrate when pin bumps) ──${NC}"
echo ""
awk -F'\t' '$3 != "none" {
  n = split($3, a, ",")
  print n "\t" $2 "\t" $3
}' "$tmp" | sort -rn | awk -F'\t' 'NR <= 10 {
  # NR, not `head -10`: head exits early, sort can take the SIGPIPE, and under
  # pipefail + set -e that aborts the script with 141 (seen under a loaded test run).
  printf "  %d patches  %s\n             (%s)\n", $1, $2, $3
}'

echo ""
echo "${YELLOW}Tip:${NC} See docs/NIGHTLY_BUMP_RUNBOOK.md for the bump procedure."
echo ""
