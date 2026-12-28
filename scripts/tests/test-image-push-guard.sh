#!/usr/bin/env bash
# c3-test-tier: catalog
# Guard: the image recipes refuse `build.sh --push` unless the image's recipe labels would name
# the code that built it (scripts/lib/image-push-guard.sh). Since 2026-10-17 strata-maya-club3090 is
# pushed from the maintainer's rig, not GitHub CI (as strata-club3090 was until Strata published its
# own images, 2026-10-20), and a rig build from a dirty or unpublished tree was seen labelled with the
# wrong commit.
#
# For EVERY image recipe (models/*/*/image/build.sh: Project Maya, the retired vllm-inkling, and whichever
# comes next), in a throwaway repo with its own bare "origin":
#   0. the recipe has the IMAGE_PUSH_GUARD_ONLY seam (a recipe without it is a failure here,
#      and is never run: it would really build) and at least two recipes are found; an image
#      folder with no build.sh must be a listed exemption (Prism's hand-built wrapper), and an
#      exemption that gains a build.sh or disappears is stale;
#   1. clean, at a commit on origin/master   → the guard passes (positive control);
#   2. a modified tracked file in the recipe → refused;
#   3. an untracked file in the recipe       → refused;
#   4. a local commit not on origin/master   → refused;
#   5. dirty but no --push                   → the guard isn't applied (test builds stay free);
#   6. a change OUTSIDE the recipe folder    → still passes (only the recipe goes into the image).
# IMAGE_PUSH_GUARD_ONLY=1 makes build.sh stop right after the guard, so nothing here touches the
# network, docker or a GPU: a stub `docker` first on PATH leaves a marker file if a recipe
# reaches it, and every case checks the marker is absent.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

rc=0
ok()  { echo "  ✓ $*"; }
bad() { echo "  ✗ $*"; rc=1; }

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t

# A repo holding only the recipe folder and the guard library, at their real paths, with a bare
# origin that already has master. Echoes the clone's path.
fixture() {  # <name> <recipe dir>
  local name="$1" recipe="$2" src="$work/$1-src" clone="$work/$1-clone"
  mkdir -p "$src/$recipe" "$src/scripts/lib"
  cp -r "$recipe/." "$src/$recipe/"
  cp scripts/lib/image-push-guard.sh "$src/scripts/lib/"
  echo "outside" > "$src/README.md"
  git -C "$src" init -q -b master
  git -C "$src" add -A && git -C "$src" commit -q -m init
  git clone -q --bare "$src" "$work/$name-origin.git"
  git clone -q "$work/$name-origin.git" "$clone"
  echo "$clone"
}

# A docker that must never run: the seam stops every recipe before its first docker call.
mkdir -p "$work/bin"
marker="$work/docker-called"
printf '#!/usr/bin/env bash\necho "$*" >>"%s"\necho "stub docker called: $*" >&2\nexit 97\n' "$marker" >"$work/bin/docker"
chmod +x "$work/bin/docker"
# Positive control: the stub on PATH is the docker a recipe would call, and it leaves the marker.
PATH="$work/bin:$PATH" docker probe >/dev/null 2>&1
[[ -s "$marker" ]] && ok "the stub docker leaves a marker when called" || bad "the stub docker left no marker"
rm -f "$marker"

run() {  # <clone> <recipe dir> [build.sh args...]  → prints output, returns build.sh's rc
  local clone="$1" recipe="$2"; shift 2
  PATH="$work/bin:$PATH" IMAGE_PUSH_GUARD_ONLY=1 bash "$clone/$recipe/build.sh" "$@" 2>&1
}
# run() is called inside $(...), so the marker is checked here, in this shell, per recipe.
check_docker_marker() {  # <recipe>
  if [[ -e "$marker" ]]; then
    bad "$1/build.sh reached docker past the seam: $(tr '\n' ';' <"$marker")"; rm -f "$marker"
  else ok "$1: no case reached docker"; fi
}

# Image folders with no build.sh: built by hand, nothing to push-guard. Each needs a reason.
declare -A NO_BUILD_SH=(
  [models/qwen3.8-27b/llama-cpp-prism/image]="wraps upstream's release tarball; built by hand per its Dockerfile header, no build.sh and no --push"
)
for d in models/*/*/image; do
  [[ -d "$d" && ! -f "$d/build.sh" ]] || continue
  if [[ -n "${NO_BUILD_SH[$d]:-}" ]]; then ok "$d has no build.sh (exempt: ${NO_BUILD_SH[$d]})"
  else bad "$d has no build.sh: give it one with the push guard and the seam, or exempt it here with a reason"; fi
done
for d in "${!NO_BUILD_SH[@]}"; do
  [[ -d "$d" ]] || bad "NO_BUILD_SH names $d, which no longer exists: remove the exemption"
  [[ -f "$d/build.sh" ]] && bad "$d has a build.sh now: remove it from NO_BUILD_SH so it is tested"
done

recipes=()
for b in models/*/*/image/build.sh; do
  [[ -f "$b" ]] && recipes+=("$(dirname "$b")")
done
if (( ${#recipes[@]} >= 2 )); then ok "found ${#recipes[@]} image recipes: ${recipes[*]}"
else bad "found ${#recipes[@]} image recipe(s) under models/*/*/image/ — expected at least 2 (Maya, vllm-inkling)"; fi

# The edited file is build.sh itself: every recipe has one, and a trailing comment changes nothing.
file=build.sh
for recipe in "${recipes[@]}"; do
  name="$(tr '/' '_' <<<"${recipe#models/}")"
  echo "== $name ($recipe)"
  if ! command grep -q 'IMAGE_PUSH_GUARD_ONLY' "$recipe/build.sh"; then
    bad "$recipe/build.sh has no IMAGE_PUSH_GUARD_ONLY seam: add it right after the push guard (see the Maya recipe); not running it"
    continue
  fi
  clone="$(fixture "$name" "$recipe")"

  out="$(run "$clone" "$recipe" --push)" \
    && command grep -q 'push guard passed' <<<"$out" \
    && ok "clean, on origin/master: guard passes" || bad "clean tree refused: $out"

  echo "# local edit" >> "$clone/$recipe/$file"
  if out="$(run "$clone" "$recipe" --push)"; then bad "a modified $file was pushed"
  else command grep -q 'uncommitted changes' <<<"$out" && ok "modified $file: refused" || bad "refused, but not for the edit: $out"; fi

  out="$(run "$clone" "$recipe")" \
    && command grep -q 'push guard not applied' <<<"$out" \
    && ok "same edit, no --push: guard not applied" || bad "a test build was refused: $out"
  git -C "$clone" checkout -q -- "$recipe/$file"

  touch "$clone/$recipe/stray.py"
  if out="$(run "$clone" "$recipe" --push)"; then bad "an untracked file in the recipe was pushed"
  else command grep -q 'stray.py' <<<"$out" && ok "untracked file: refused" || bad "refused, but didn't name the file: $out"; fi
  rm -f "$clone/$recipe/stray.py"

  echo "outside, edited" > "$clone/README.md"
  out="$(run "$clone" "$recipe" --push)" \
    && ok "a change outside the recipe folder doesn't block a push" || bad "an unrelated change blocked the push: $out"
  git -C "$clone" checkout -q -- README.md

  echo "# committed, not pushed" >> "$clone/$recipe/$file"
  git -C "$clone" commit -q -am "local only"
  if out="$(run "$clone" "$recipe" --push)"; then bad "a commit not on origin/master was pushed"
  else command grep -q 'not on origin/master' <<<"$out" && ok "commit not on origin/master: refused" || bad "refused, but not for the commit: $out"; fi

  git -C "$clone" push -q origin HEAD:master
  out="$(run "$clone" "$recipe" --push)" \
    && ok "the same commit, once on origin/master: guard passes" || bad "a pushed commit was refused: $out"
  check_docker_marker "$recipe"
done

if [[ "$rc" -eq 0 ]]; then echo "test-image-push-guard: ok"; else echo "test-image-push-guard: FAILED" >&2; fi
exit "$rc"
