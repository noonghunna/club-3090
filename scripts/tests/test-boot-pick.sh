#!/usr/bin/env bash
# c3-test-tier: unit
# test-boot-pick — the one slug an engine's pin bump boots (scripts/lib/boot_pick.py,
# docs/NIGHTLY_BUMP_RUNBOOK.md step 3), and the two weights.sh views of it:
# `coverage` (each engine's pick) and the note `remove` prints when a removal takes an
# engine's last complete weights.
#
# A fixture catalog in a fixture git repo, with composes added on known dates, and a
# fixture MODEL_DIR. Weights rotate on a real rig, so nothing here depends on what is on
# disk: each case builds the MODEL_DIR it needs. Real deletion happens only under $T.
#
#   rotation ladder: the latest single (a glob recipe) → each next single as the one
#     before loses its weights (a moved compose dated at its new path, a re-added one
#     by its latest add, a tie broken by name) → the latest dual/multi → none;
#   excluded: deprecated, upstream-gated and local slugs, however new and complete;
#   --force: every status outside production/caveats needs it, those two don't;
#   refusals: a shallow clone, a tree outside git, an undated compose — each only
#     when dates decide between slugs, each beside the same case picking on a full repo;
#   bootable = EVERY folder a slug mounts complete, and at least one: main weights
#     without their drafter companion, or a compose mounting nothing, never pick;
#   weights_complete() answers what `weights.sh show` answers, slug by slug;
#   a MODEL_DIR that isn't a directory, or one set nowhere (the checkout's models-cache/
#     standing in), is never read as "no weights";
#   the remove note: the last bootable slug's files (or only its companion's) → the
#     note; a non-last slug's, a folder sibling's (file-level, not folder-level), a
#     refused plan → no note; a picker that raises never stops the removal;
#   engine-pin-bump.sh's checklist names the pick, --force, the skip, or why not;
#   the dual/multi fallback takes only slugs the rig has the GPUs for (dual 2, multi<N> N):
#     a multi3 newer than a dual loses to it on 2 GPUs, wins on 3 and 4; alone on 2 GPUs,
#     no pick and the reason (coverage, the booted text, the remove note); an unreadable
#     GPU count picks no dual/multi slug and says so, and a single pick never reads it;
#     only the cards CUDA_VISIBLE_DEVICES selects count (the shell's or a saved one, parsed
#     by preflight's selector functions, GPU UUIDs included); NVIDIA_VISIBLE_DEVICES narrows
#     nothing; a reason quotes the selection on one line, UUIDs cut short; a compose outside
#     the layout has no card count, so the fallback leaves it out; the remove note, from a
#     shell that sees less than the rig's whole count, still fires when the weights go.
#
# The GPU count comes from CLUB3090_FAKE_GPUS (compose_hw_detect_gpus's test seam): 4
# cards unless a case says otherwise. `nvidia-smi` on PATH is a stub that logs and fails,
# so no case reads the real one, and a case that unsets the seam reads "unreadable".
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
unset GGUF_FILE DRAFT_FILE MMPROJ_FILE PIN_BUMP_PICK PIN_BUMP_ROOT CUDA_VISIBLE_DEVICES NVIDIA_VISIBLE_DEVICES
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
T="$(mktemp -d)" || exit 1      # never an empty $T: every rm -rf below is under it
[[ -d "$T" ]] || exit 1
trap 'rm -rf "$T"' EXIT
FAIL=0
# the GPU count: 4 fake cards by default; nvidia-smi a stub that logs each call and fails
fake_gpus() { local i s=""; for ((i = 0; i < $1; i++)); do s+="${s:+,}$i:RTX_3090:24576:8.6"; done; printf '%s' "$s"; }
export CLUB3090_FAKE_GPUS="$(fake_gpus 4)"
mkdir -p "$T/gpu"; SMI_LOG="$T/nvidia-smi.log"; : > "$SMI_LOG"
printf '#!/usr/bin/env bash\necho "nvidia-smi $*" >> "%s"\nexit 9\n' "$SMI_LOG" > "$T/gpu/nvidia-smi"
chmod +x "$T/gpu/nvidia-smi"
export PATH="$T/gpu:$PATH"
ok()  { echo "  ✓ $1"; }
bad() { echo "  ✗ $1" >&2; FAIL=1; }
check() { if eval "$2"; then ok "$1"; else bad "$1"; return 1; fi; }

# ── fixture repo: scripts COPIED, not symlinked (compose_registry.py and weights.py find
# their data through Path(__file__).resolve(); a symlink would read the real catalog)
R="$T/repo"
mkdir -p "$R/scripts"
cp -r "$ROOT/scripts/lib" "$R/scripts/lib"
cp "$ROOT/scripts/preflight.sh" "$ROOT/scripts/weights.sh" "$ROOT/scripts/engine-pin-bump.sh" "$R/scripts/"
rm -rf "$R/scripts/lib/profiles-local"
find "$R/scripts/lib" -name __pycache__ -type d -prune -exec rm -rf {} +
rm -f "$R/scripts/lib/profiles/models/"*.yml

recipe() {   # <variant> <folder> <file...>: a one-folder recipe of literal files
  local v="$1" f="$2"; shift 2
  local list; list="$(printf '%s, ' "$@")"
  printf '  %s:\n    hf_repo: fixture/%s\n    local_subdir: %s\n    path: %s\n    files: [%s]\n' \
    "$v" "$v" "$f" "$f" "${list%, }"
}
{
  echo "id: fxp"
  echo "display_name: Fixture picker"
  echo "weights:"
  printf '  gs:\n    hf_repo: fixture/gs\n    local_subdir: fxp-gs\n    path: fxp-gs\n    files: ["*.gguf"]\n    verify_glob: "*.gguf"\n'
  recipe mv fxp-mv mv.gguf
  recipe rd fxp-rd rd.gguf
  recipe ta fxp-ta ta.gguf
  recipe tb fxp-tb tb.gguf
  recipe dn fxp-dn dn.gguf
  recipe m4 fxp-m4 m4.gguf
  recipe dold fxp-do do.gguf
  recipe dep fxp-dep dep.gguf
  recipe gated fxp-gated gated.gguf
  recipe wip fxp-wip wip.gguf
  recipe md fxp-md md.gguf
  # a drafter: s-md's companion (and the whole of the deprecated s-dronly)
  printf '  dr:\n    hf_repo: fixture/dr\n    kind: draft\n    local_subdir: fxp-dr\n    path: fxp-dr\n    files: [dr.gguf]\n'
  recipe vv fxp-v config.json model.safetensors
  # two quants of one bucket folder, each its own recipe
  printf '  b4:\n    hf_repo: fixture/bkt\n    local_subdir: fxp-bkt\n    path: fxp-bkt/Q4\n    files: [Q4/b4.gguf]\n'
  printf '  b8:\n    hf_repo: fixture/bkt\n    local_subdir: fxp-bkt\n    path: fxp-bkt/Q8\n    files: [Q8/b8.gguf]\n'
  # the GPU cases' slugs, on another engine (qengine), so the ladder above stays as it is
  recipe gs1 fxg-s1 s1.gguf
  recipe gd2 fxg-d2 d2.gguf
  recipe gm3 fxg-m3 m3.gguf
  recipe gox fxg-ox ox.gguf
} > "$R/scripts/lib/profiles/models/fxp.yml"

entry() {   # <slug> <variant> <compose> <status> [engine] [model]
  cat <<YAML
  $1:
    model: ${6:-fxp}
    weights_variant: $2
    workload: fast-chat
    engine: ${5:-llama-cpp-local}
    drafter: null
    kv_format: q8_0
    tp: 1
    max_ctx: 32768
    max_num_seqs: 1
    mem_util: null
    compose_path: $3
    default_port: 8020
    status: $4
YAML
}
compose_text() {   # <model file under /models>
  printf 'services:\n  fx:\n    image: ghcr.io/ggml-org/llama.cpp@sha256:%s\n' "$(printf '0%.0s' {1..64})"
  printf '    volumes:\n      - ${MODEL_DIR:-../../../../../models-cache}:/models:ro\n    command: >\n'
  printf '      -m /models/${GGUF_FILE:-%s}\n      --port 8080\n' "$1"
}
C="models/fxp/llama-cpp/compose"
declare -A COMPOSE=(
  [llamacpp/fxp-s-new]="$C/single/gs/base.yml"      [llamacpp/fxp-s-moved]="$C/single/mv/base.yml"
  [llamacpp/fxp-s-readd]="$C/single/rd/base.yml"    [llamacpp/fxp-s-tie-a]="$C/single/ta/base.yml"
  [llamacpp/fxp-s-tie-b]="$C/single/tb/base.yml"    [llamacpp/fxp-d-new]="$C/dual/dn/base.yml"
  [llamacpp/fxp-m4]="$C/multi4/m4/base.yml"         [llamacpp/fxp-d-old]="$C/dual/dold/base.yml"
  [llamacpp/fxp-m4-twin]="$C/multi4/dold/twin.yml"  [llamacpp/fxp-s-dep]="$C/single/dep/base.yml"
  [llamacpp/fxp-s-gated]="$C/single/gated/base.yml" [llamacpp/fxp-s-b4]="$C/single/b4/base.yml"
  [llamacpp/fxp-s-b8]="$C/single/b8/base.yml"
  [llamacpp/fxp-s-md]="$C/single/md/base.yml"      [llamacpp/fxp-s-dronly]="$C/single/dr/base.yml"
  [llamacpp/fxp-s-remote]="$C/single/remote/base.yml"
  [qengine/fxg-single]="$C/single/gs1/base.yml"    [qengine/fxg-dual]="$C/dual/gd2/base.yml"
  [qengine/fxg-multi3]="$C/multi3/gm3/base.yml"
  [qengine/fxg-offlayout]="$C/dual/base.yml"         # no <quant>/ dir: outside the layout
)
# The weight files each slug needs, relative to MODEL_DIR (mkw creates them).
declare -A FILES=(
  [llamacpp/fxp-s-new]="fxp-gs/model-00001-of-00002.gguf fxp-gs/model-00002-of-00002.gguf"
  [llamacpp/fxp-s-moved]="fxp-mv/mv.gguf"  [llamacpp/fxp-s-readd]="fxp-rd/rd.gguf"
  [llamacpp/fxp-s-tie-a]="fxp-ta/ta.gguf"  [llamacpp/fxp-s-tie-b]="fxp-tb/tb.gguf"
  [llamacpp/fxp-d-new]="fxp-dn/dn.gguf"    [llamacpp/fxp-m4]="fxp-m4/m4.gguf"
  [llamacpp/fxp-d-old]="fxp-do/do.gguf"    [llamacpp/fxp-m4-twin]="fxp-do/do.gguf"
  [llamacpp/fxp-s-dep]="fxp-dep/dep.gguf"  [llamacpp/fxp-s-gated]="fxp-gated/gated.gguf"
  [llamacpp/fxp-s-b4]="fxp-bkt/Q4/b4.gguf" [llamacpp/fxp-s-b8]="fxp-bkt/Q8/b8.gguf"
  [vllm/fxp-v]="fxp-v/config.json fxp-v/model.safetensors"
  [llamacpp/fxloc-s]="fxloc/fxloc.gguf"
  [llamacpp/fxp-s-md]="fxp-md/md.gguf fxp-dr/dr.gguf"  [md-main]="fxp-md/md.gguf"   # md-main: without its drafter
  [llamacpp/fxp-s-dronly]="fxp-dr/dr.gguf"
  [qengine/fxg-single]="fxg-s1/s1.gguf" [qengine/fxg-dual]="fxg-d2/d2.gguf" [qengine/fxg-multi3]="fxg-m3/m3.gguf"
  [qengine/fxg-offlayout]="fxg-ox/ox.gguf"
)
declare -A MOUNT=(   # the file each llama.cpp compose hands -m
  [llamacpp/fxp-s-new]=fxp-gs/model-00001-of-00002.gguf [llamacpp/fxp-m4-twin]=fxp-do/do.gguf
  [llamacpp/fxp-s-md]=fxp-md/md.gguf [llamacpp/fxp-s-remote]=none
)
write_registry() {   # the catalog; [extra entries on stdin's argument]
  {
    echo "schema: 1"; echo; echo "entries:"
    entry llamacpp/fxp-s-new   gs    "${COMPOSE[llamacpp/fxp-s-new]}"   experimental
    entry llamacpp/fxp-s-moved mv    "${COMPOSE[llamacpp/fxp-s-moved]}" incubating
    entry llamacpp/fxp-s-readd rd    "${COMPOSE[llamacpp/fxp-s-readd]}" caveats
    entry llamacpp/fxp-s-tie-a ta    "${COMPOSE[llamacpp/fxp-s-tie-a]}" preview
    entry llamacpp/fxp-s-tie-b tb    "${COMPOSE[llamacpp/fxp-s-tie-b]}" production
    entry llamacpp/fxp-d-new   dn    "${COMPOSE[llamacpp/fxp-d-new]}"   incubating
    entry llamacpp/fxp-m4      m4    "${COMPOSE[llamacpp/fxp-m4]}"      production
    entry llamacpp/fxp-d-old   dold  "${COMPOSE[llamacpp/fxp-d-old]}"   caveats
    entry llamacpp/fxp-m4-twin dold  "${COMPOSE[llamacpp/fxp-m4-twin]}" caveats
    entry llamacpp/fxp-s-dep   dep   "${COMPOSE[llamacpp/fxp-s-dep]}"   deprecated
    entry llamacpp/fxp-s-gated gated "${COMPOSE[llamacpp/fxp-s-gated]}" upstream-gated
    entry llamacpp/fxp-s-b4    b4    "${COMPOSE[llamacpp/fxp-s-b4]}"    production
    entry llamacpp/fxp-s-b8    b8    "${COMPOSE[llamacpp/fxp-s-b8]}"    production
    entry llamacpp/fxp-s-md    md    "${COMPOSE[llamacpp/fxp-s-md]}"    production
    entry llamacpp/fxp-s-dronly dr   "${COMPOSE[llamacpp/fxp-s-dronly]}" deprecated
    entry llamacpp/fxp-s-remote md   "${COMPOSE[llamacpp/fxp-s-remote]}" production
    entry vllm/fxp-v           vv    models/fxp/vllm/compose/single/vv/base.yml production vllm-stable
    entry qengine/fxg-single   gs1   "${COMPOSE[qengine/fxg-single]}"   production qengine
    entry qengine/fxg-dual     gd2   "${COMPOSE[qengine/fxg-dual]}"     production qengine
    entry qengine/fxg-multi3   gm3   "${COMPOSE[qengine/fxg-multi3]}"   experimental qengine
    entry qengine/fxg-offlayout gox  "${COMPOSE[qengine/fxg-offlayout]}" production qengine
    printf '%s' "${1:-}"
    echo; echo "defaults: {}"; echo; echo "engine_preference: {}"; echo; echo "recommended_default_models: []"
  } > "$R/scripts/lib/profiles/registry.yaml"
}
write_registry
for s in "${!COMPOSE[@]}"; do
  m="${MOUNT[$s]:-${FILES[$s]}}"
  mkdir -p "$R/$(dirname "${COMPOSE[$s]}")"
  compose_text "$m" > "$R/${COMPOSE[$s]}"
done
# s-md mounts its main weights AND a drafter: complete only when both are (every folder).
{ compose_text fxp-md/md.gguf | sed 's#^      --port 8080#      --model-draft /models/fxp-dr/dr.gguf\n      --port 8080#'; } \
  > "$R/${COMPOSE[llamacpp/fxp-s-md]}"
command grep -q -- "--model-draft /models/fxp-dr/dr.gguf" "$R/${COMPOSE[llamacpp/fxp-s-md]}" || { echo "fixture: no drafter in s-md" >&2; exit 1; }
# s-remote mounts nothing under MODEL_DIR (llama.cpp fetches it from the hub): never complete.
printf 'services:\n  fx:\n    image: ghcr.io/ggml-org/llama.cpp@sha256:%s\n    command: >\n      --hf-repo fixture/remote --hf-file remote.gguf\n      --port 8080\n' \
  "$(printf '0%.0s' {1..64})" > "$R/${COMPOSE[llamacpp/fxp-s-remote]}"
mkdir -p "$R/models/fxp/vllm/compose/single/vv"
printf 'services:\n  fx:\n    image: vllm/vllm-openai:v0.34.0\n    command: >\n      --model /root/.cache/huggingface/fxp-v\n' \
  > "$R/models/fxp/vllm/compose/single/vv/base.yml"
# A LOCAL slug: newest of all, single, complete — and never a candidate (core only).
LOC="scripts/lib/profiles-local"
mkdir -p "$R/$LOC/models.d" "$R/$LOC/composes/fxloc/compose/single/lv"
recipe lv fxloc fxloc.gguf | { echo "id: fxloc"; echo "display_name: Fixture local"; echo "weights:"; cat; } \
  > "$R/$LOC/models.d/fxloc.yml"
compose_text fxloc/fxloc.gguf > "$R/$LOC/composes/fxloc/compose/single/lv/base.yml"
python3 - "$R/$LOC/registry.local.json" <<'PY'
import json, sys
json.dump({"llamacpp/fxloc-s": {
    "model": "fxloc", "weights_variant": "lv", "workload": "fast-chat", "engine": "llama-cpp-local",
    "drafter": None, "kv_format": "q8_0", "tp": 1, "max_ctx": 32768, "max_num_seqs": 1, "mem_util": None,
    "compose_path": "scripts/lib/profiles-local/composes/fxloc/compose/single/lv/base.yml",
    "default_port": 8021, "status": "production"}}, open(sys.argv[1], "w"), indent=1)
PY

# ── history: each compose added on a known date ───────────────────────────────────
g() {  # the fixture repo ignores the user's git config (signing, hooks, default branch)
  GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 git -C "$R" -c user.name=fixture \
    -c user.email=fixture@example.invalid -c commit.gpgsign=false "$@"
}
at() {  # at <date> <message> <git add args...>: commit what's staged plus those paths on that date
  local d="$1" msg="$2"; shift 2
  [[ $# -gt 0 ]] && g add -A -- "$@"
  GIT_AUTHOR_DATE="${d}T12:00:00+0000" GIT_COMMITTER_DATE="${d}T12:00:00+0000" g commit -q -m "$msg" || exit 1
}
g init -q -b main
# everything but the composes and the local layer first
g add -A -- scripts ":!$LOC"
at 2025-01-01 "fixture: scripts and catalog"
# moved: added at its old path in 2025, moved to its current path on 2026-02-25
mkdir -p "$R/$C/single/mv-old"; mv "$R/$C/single/mv/base.yml" "$R/$C/single/mv-old/base.yml"
at 2025-12-01 "add the moved compose at its old path" "$C/single/mv-old"
g mv "$C/single/mv-old/base.yml" "$C/single/mv/base.yml"; at 2026-02-25 "move it"
# re-added: added 2026-01-05, deleted 2026-02-10, added again 2026-02-20
at 2026-01-05 "add rd" "$C/single/rd"
cp "$R/$C/single/rd/base.yml" "$T/rd.yml"; g rm -q "$C/single/rd/base.yml"; at 2026-02-10 "drop rd"
mkdir -p "$R/$C/single/rd"; cp "$T/rd.yml" "$R/$C/single/rd/base.yml"; at 2026-02-20 "re-add rd" "$C/single/rd"
at 2025-06-01 "add the bucket quants" "$C/single/b4" "$C/single/b8"
at 2025-11-01 "add the twin" "$C/multi4/dold"
at 2026-01-15 "add d-old" "$C/dual/dold"
at 2026-02-01 "add tie-b and tie-a (one day)" "$C/single/tb" "$C/single/ta"
at 2026-03-01 "add s-new" "$C/single/gs"
at 2026-03-15 "add m4" "$C/multi4/m4"
at 2026-03-20 "add the vllm slug" models/fxp/vllm
at 2026-04-01 "add d-new" "$C/dual/dn"
at 2026-05-01 "add dep" "$C/single/dep"
at 2026-05-02 "add gated" "$C/single/gated"
at 2026-06-01 "add the local slug's compose" "$LOC"
at 2026-06-15 "add s-md (main + drafter)" "$C/single/md"
at 2026-06-16 "add the drafter-only slug" "$C/single/dr"
at 2026-07-01 "add s-remote (mounts nothing)" "$C/single/remote"
# the GPU cases: the multi3 is the NEWEST, so only the GPU filter can make the dual win
at 2026-07-10 "add the qengine single" "$C/single/gs1"
at 2026-08-01 "add the qengine dual" "$C/dual/gd2"
at 2026-08-15 "add the qengine multi3" "$C/multi3/gm3"
at 2026-09-01 "add the off-layout compose (the newest)" "$C/dual/base.yml"
[[ -z "$(g status --porcelain)" ]] || { echo "fixture repo left files uncommitted: $(g status --porcelain)" >&2; exit 1; }

# ── fixture MODEL_DIR: mkw <slug>… creates exactly those slugs' weight files ───────
MD="$T/models"
mkw() {
  rm -rf "$MD"; mkdir -p "$MD"
  local s f
  for s in "$@"; do
    for f in ${FILES[$s]}; do mkdir -p "$MD/$(dirname "$f")"; printf 'weights' > "$MD/$f"; done
  done
}
# md-main: s-md's main weights without its drafter, so s-md (newer than every slug here) and
# s-remote (newest, mounts nothing) stay incomplete through the whole ladder.
ALL_LLAMA=(llamacpp/fxp-s-new llamacpp/fxp-s-moved llamacpp/fxp-s-readd llamacpp/fxp-s-tie-a
           llamacpp/fxp-s-tie-b llamacpp/fxp-d-new llamacpp/fxp-m4 llamacpp/fxp-d-old md-main)
EXCLUDED=(llamacpp/fxp-s-dep llamacpp/fxp-s-gated llamacpp/fxloc-s)

# stub docker on PATH: remove checks for running containers; there are none here
mkdir -p "$T/bin"
printf '#!/usr/bin/env bash\ncase "$1" in ps) exit 0 ;; inspect) echo "[]" ;; *) exit 2 ;; esac\n' > "$T/bin/docker"
chmod +x "$T/bin/docker"
W()  { MODEL_DIR="$MD" PATH="$T/bin:$PATH" bash "$R/scripts/weights.sh" "$@" </dev/null; }
J()  { python3 -c "import json,sys; d=json.load(sys.stdin); print(eval(sys.argv[1]))" "$1"; }
# pick <engine> [repo]: "slug force added" of the engine's coverage row, "none", or "error: …"
pick() {
  MODEL_DIR="$MD" bash "${2:-$R}/scripts/weights.sh" coverage --json </dev/null | python3 -c '
import json, sys
r = next(x for x in json.load(sys.stdin)["engines"] if x["engine"] == sys.argv[1])
p = r["pick"]
print("error: " + r["error"] if r["error"] else "none" if p is None else
      p["slug"] + " " + ("force" if p["needs_force"] else "noforce") + " " + (p["added"] or "?"))' "$1"
}

echo "== the git dates the rule reads (first line = the latest add, no --follow)"
check "a moved compose is dated by its add at its current path (2026-02-25), not its old path's" \
  '[[ "$(g log --diff-filter=A --format=%cs -- "$C/single/mv/base.yml" | head -1)" == 2026-02-25 ]]'
check "a re-added compose prints both adds, the latest first" \
  '[[ "$(g log --diff-filter=A --format=%cs -- "$C/single/rd/base.yml" | tr "\n" " ")" == "2026-02-20 2026-01-05 " ]]'

echo "== rotation ladder (llama-cpp-local); every excluded slug complete throughout"
mkw "${ALL_LLAMA[@]}" "${EXCLUDED[@]}" vllm/fxp-v
check "1. all weights on disk → the latest single, a glob recipe (experimental → --force)" \
  '[[ "$(pick llama-cpp-local)" == "llamacpp/fxp-s-new force 2026-03-01" ]]'
check "   another engine picks its own slug (vllm-stable: vllm/fxp-v)" \
  '[[ "$(pick vllm-stable)" == "vllm/fxp-v noforce 2026-03-20" ]]'
rm -f "$MD/fxp-gs/model-00002-of-00002.gguf"
check "   the glob recipe's part 2 absent → it isn't bootable: the next single (the moved compose, incubating → --force)" \
  '[[ "$(pick llama-cpp-local)" == "llamacpp/fxp-s-moved force 2026-02-25" ]]'
rm -rf "$MD/fxp-gs"
check "2. the latest single's folder removed → the moved compose, dated at its current path" \
  '[[ "$(pick llama-cpp-local)" == "llamacpp/fxp-s-moved force 2026-02-25" ]]'
# A user's git config with log.follow=true turns a one-path `git log` into --follow.
printf '[log]\n\tfollow = true\n\tshowSignature = true\n' > "$T/gitconfig-follow"
check "   (that config does move git's answer: the moved compose's old path, 2025-12-01)" \
  '[[ "$(GIT_CONFIG_GLOBAL="$T/gitconfig-follow" git -C "$R" log --diff-filter=A --format=%cs -- "$C/single/mv/base.yml" | head -1)" == 2025-12-01 ]]'
check "   … and the pick still dates it at its current path under that config" \
  '[[ "$(GIT_CONFIG_GLOBAL="$T/gitconfig-follow" pick llama-cpp-local)" == "llamacpp/fxp-s-moved force 2026-02-25" ]]'
rm -rf "$MD/fxp-mv"
check "   next → the re-added compose, by its latest add (caveats → no --force)" \
  '[[ "$(pick llama-cpp-local)" == "llamacpp/fxp-s-readd noforce 2026-02-20" ]]'
rm -rf "$MD/fxp-rd"
check "   next → a tie on 2026-02-01, broken by name: tie-a (preview → --force)" \
  '[[ "$(pick llama-cpp-local)" == "llamacpp/fxp-s-tie-a force 2026-02-01" ]]'
rm -rf "$MD/fxp-ta"
check "   next → tie-b (production → no --force)" \
  '[[ "$(pick llama-cpp-local)" == "llamacpp/fxp-s-tie-b noforce 2026-02-01" ]]'
rm -rf "$MD/fxp-tb"
check "3. no single left → the latest dual/multi (incubating → --force)" \
  '[[ "$(pick llama-cpp-local)" == "llamacpp/fxp-d-new force 2026-04-01" ]]'
rm -rf "$MD/fxp-dn"
check "   next → the multi4 slug (production → no --force)" \
  '[[ "$(pick llama-cpp-local)" == "llamacpp/fxp-m4 noforce 2026-03-15" ]]'
rm -rf "$MD/fxp-m4"
check "   next → d-old over its older twin on the same weights (caveats → no --force)" \
  '[[ "$(pick llama-cpp-local)" == "llamacpp/fxp-d-old noforce 2026-01-15" ]]'
rm -rf "$MD/fxp-do"
check "4. no candidate's weights left → none, though deprecated, upstream-gated and local slugs are complete" \
  '[[ "$(pick llama-cpp-local)" == none ]]'
check "   … and they are complete (show reads them complete), so the exclusion is what kept them out" \
  '[[ "$(for s in "${EXCLUDED[@]}"; do W show "$s" --json | J "all(f[\"state\"] == \"complete\" for f in d[\"folders\"])"; done | sort -u)" == True ]]'
mkw
check "   an empty MODEL_DIR → none" '[[ "$(pick llama-cpp-local)" == none ]]'
out="$(W coverage)"
check "   the text view says the next pin bump skips the boot test" \
  '[[ "$(command grep "^llama-cpp-local " <<<"$out")" == *"none"*"0/13"*"its next pin bump skips its boot test"* ]]'

echo "== bootable = EVERY folder the slug mounts complete, and at least one folder"
mkw md-main llamacpp/fxp-s-tie-b
check "s-md's main weights without its drafter → not bootable, though newer: tie-b" \
  '[[ "$(pick llama-cpp-local)" == "llamacpp/fxp-s-tie-b noforce 2026-02-01" ]]'
mkw llamacpp/fxp-s-md llamacpp/fxp-s-tie-b
check "  its positive control: with the drafter too → s-md (2026-06-15, production → no --force)" \
  '[[ "$(pick llama-cpp-local)" == "llamacpp/fxp-s-md noforce 2026-06-15" ]]'
check "s-remote, the newest single, mounts nothing under MODEL_DIR → never bootable (show lists no folder)" \
  '[[ "$(W show llamacpp/fxp-s-remote --json | J "len(d[\"folders\"])")" == 0 && "$(pick llama-cpp-local)" != llamacpp/fxp-s-remote* ]]'

echo "== weights_complete() answers what weights.sh show answers"
mkw "${ALL_LLAMA[@]}" vllm/fxp-v llamacpp/fxp-s-b8
rm -f "$MD/fxp-gs/model-00002-of-00002.gguf"          # a glob recipe incomplete
python3 - "$R" "$MD" > "$T/complete.txt" <<'PY'
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / "scripts" / "lib"))
import weights_folders as wf
idx = wf.build_index(Path(sys.argv[1]), Path(sys.argv[2]))
for s in sorted(idx.registry):
    print(s, wf.weights_complete(idx, s))
PY
mismatch=""; n=0; n_true=0
while read -r s v; do
  want="$(W show "$s" --json | J 'str(bool(d["folders"]) and all(f["state"] == "complete" for f in d["folders"]))')"
  n=$((n + 1)); [[ "$v" == True ]] && n_true=$((n_true + 1))
  [[ "$v" == "$want" ]] || mismatch+=" $s($v≠$want)"
done < "$T/complete.txt"
check "every slug ($n) agrees with show; $n_true complete, the rest not (incl. the half-present glob recipe)" \
  '[[ -z "$mismatch" && $n -ge 15 && $n_true -ge 5 && $n_true -lt $n ]]' || echo "      mismatches:$mismatch" >&2
check "  the half-present glob recipe reads incomplete there" \
  '[[ "$(command grep "^llamacpp/fxp-s-new " "$T/complete.txt")" == "llamacpp/fxp-s-new False" ]]'

echo "== refusals: only when dates decide, each beside a full repo that picks"
mkw llamacpp/fxp-s-tie-a llamacpp/fxp-s-tie-b llamacpp/fxp-d-old
check "full repo, two singles to rank → tie-a (the positive control for the three refusals below)" \
  '[[ "$(pick llama-cpp-local)" == "llamacpp/fxp-s-tie-a force 2026-02-01" ]]'
S="$T/shallow"
git clone -q --depth 1 "file://$R" "$S" 2>/dev/null
check "a --depth 1 clone really is shallow (else the control below is vacuous)" \
  '[[ "$(git -C "$S" rev-parse --is-shallow-repository)" == true ]]'
check "shallow clone, two singles to rank → refused, naming the cause" \
  '[[ "$(pick llama-cpp-local "$S")" == "error: "*"shallow clone"*"git fetch --unshallow"* ]]'
mkw llamacpp/fxp-s-tie-b llamacpp/fxp-d-old
check "shallow clone, one single → picked: nothing to rank" \
  '[[ "$(pick llama-cpp-local "$S")" == "llamacpp/fxp-s-tie-b noforce "* ]]'
NG="$T/nogit"; cp -a "$R" "$NG"; rm -rf "$NG/.git"
mkw llamacpp/fxp-s-tie-a llamacpp/fxp-s-tie-b
check "outside a git checkout, two singles to rank → refused" \
  '[[ "$(pick llama-cpp-local "$NG")" == "error: "*"not a git checkout"* ]]'
U="$T/undated"; cp -a "$R" "$U"
mkdir -p "$U/$C/single/wip"; compose_text fxp-wip/wip.gguf > "$U/$C/single/wip/base.yml"
python3 - "$U/scripts/lib/profiles/registry.yaml" "$(entry llamacpp/fxp-s-wip wip "$C/single/wip/base.yml" production)" <<'PY'
import sys
p, add = sys.argv[1], sys.argv[2]
t = open(p, encoding="utf-8").read()
open(p, "w", encoding="utf-8").write(t.replace("\ndefaults: {}", add + "\n\ndefaults: {}", 1))
PY
FILES[llamacpp/fxp-s-wip]="fxp-wip/wip.gguf"
mkw llamacpp/fxp-s-tie-b llamacpp/fxp-s-wip
check "an uncommitted compose among the singles to rank → refused, naming its slug" \
  '[[ "$(pick llama-cpp-local "$U")" == "error: no git add date for the compose of llamacpp/fxp-s-wip"* ]]'

echo "== a MODEL_DIR that isn't there is not a disk with no weights"
out="$(MODEL_DIR="$T/no-such-dir" bash "$R/scripts/weights.sh" coverage 2>&1 </dev/null)"; rc=$?
check "coverage, MODEL_DIR set but missing → error (exit 1), never \"none\"" \
  '[[ $rc == 1 && "$out" == *"MODEL_DIR $T/no-such-dir (environment) is not a directory"* && "$out" != *"skips the boot"* ]]'
out="$(env -u MODEL_DIR bash "$R/scripts/weights.sh" coverage 2>&1 </dev/null)"; rc=$?
check "coverage, MODEL_DIR unset, no settings, no models-cache/ → error (exit 1), naming the default" \
  '[[ $rc == 1 && "$out" == *"$R/models-cache (default) is not a directory"* ]]'
mkdir -p "$R/models-cache"
out="$(env -u MODEL_DIR bash "$R/scripts/weights.sh" coverage 2>&1 </dev/null)"; rc=$?
check "  with an empty models-cache/ standing in → it runs, and its header says MODEL_DIR is not set" \
  '[[ $rc == 0 && "$out" == *"MODEL_DIR=$R/models-cache (not set anywhere: the checkout'"'"'s models-cache/)"* ]]'
check "  … and an engine with no pick says what the bump will do there: refuse, not skip" \
  '[[ "$(command grep "^llama-cpp-local " <<<"$out")" == *"none"*"its next pin bump refuses to pick a slug until MODEL_DIR is set"* && "$out" != *"skips its boot test"* ]]'
mkdir -p "$R/models-cache/fxp-dn"; printf weights > "$R/models-cache/fxp-dn/dn.gguf"
plan="$(env -u MODEL_DIR PATH="$T/bin:$PATH" bash "$R/scripts/weights.sh" remove llamacpp/fxp-d-new --dry-run --json </dev/null)"
check "  the remove note there says the same (the last bootable slug's files, MODEL_DIR set nowhere)" \
  '[[ "$(J "\" \".join(n for n in d[\"notes\"] if \"pin bump\" in n)" <<<"$plan")" == *"next pin bump refuses to pick a slug until MODEL_DIR is set"* ]]'
rm -rf "$R/models-cache"
# weights.sh exports a saved MODEL_DIR before Python runs: the header still says it came from settings.
mkdir -p "$T/cfg"; printf 'MODEL_DIR=%s\n' "$MD" > "$T/cfg/club3090.env"
out="$(env -u MODEL_DIR CLUB3090_CONFIG_DIR="$T/cfg" bash "$R/scripts/weights.sh" coverage 2>&1 </dev/null)"
check "MODEL_DIR only in the settings → the header says so" '[[ "$out" == *"MODEL_DIR=$MD (from your settings)"* ]]'
out="$(MODEL_DIR="$MD" CLUB3090_CONFIG_DIR="$T/cfg" bash "$R/scripts/weights.sh" coverage 2>&1 </dev/null)"
check "  and the shell's own MODEL_DIR → the environment" '[[ "$out" == *"MODEL_DIR=$MD (from the environment)"* ]]'

echo "== weights.sh remove: the note when an engine's last bootable weights go"
note_of() { J '"\n".join(n for n in d["notes"] if "pin bump" in n)'; }
mkw llamacpp/fxp-d-new llamacpp/fxp-s-dep vllm/fxp-v
plan="$(W remove llamacpp/fxp-d-new --dry-run --json)"
check "dry run, the last bootable llama-cpp-local slug → the note (exit 0: it never refuses)" \
  '[[ "$(J "d[\"exit\"]" <<<"$plan")" == 0 && "$(note_of <<<"$plan")" == "no llama-cpp-local slug keeps complete weights once these files go, so the engine'"'"'s next pin bump skips its boot test"* ]]'
check "  the text dry run prints it as one note line" \
  '[[ "$(W remove llamacpp/fxp-d-new --dry-run | command grep -c "note    no llama-cpp-local slug keeps complete weights")" == 1 ]]'
dig="$(J 'd["digest"]' <<<"$plan")"
out="$(W remove llamacpp/fxp-d-new --yes --digest "$dig")"; rc=$?
check "the real removal prints it too, deletes, and exits 0" \
  '[[ $rc == 0 && "$out" == *"note    no llama-cpp-local slug keeps complete weights"* && ! -e "$MD/fxp-dn/dn.gguf" ]]'
check "  afterwards coverage agrees: none" '[[ "$(pick llama-cpp-local)" == none ]]'
mkw llamacpp/fxp-s-tie-b llamacpp/fxp-d-old
plan="$(W remove llamacpp/fxp-s-tie-b --dry-run --json)"
check "a non-last slug's files (d-old stays complete) → no note" \
  '[[ "$(J "d[\"exit\"]" <<<"$plan")" == 0 && -z "$(note_of <<<"$plan")" ]]'
mkw llamacpp/fxp-s-b4 llamacpp/fxp-s-b8
plan="$(W remove llamacpp/fxp-s-b4 --dry-run --json)"
check "a folder sibling (b8 in the same bucket stays complete) → no note" \
  '[[ "$(J "d[\"exit\"]" <<<"$plan")" == 0 && -z "$(note_of <<<"$plan")" ]]'
check "  the plan takes Q4's file only, not the bucket (so a folder-level subtraction would have fired)" \
  '[[ "$(J "[t[\"path\"][len(\"$MD/\"):] for t in d[\"targets\"] if not t[\"bookkeeping\"]]" <<<"$plan")" == "['"'"'fxp-bkt/Q4/b4.gguf'"'"']" ]]'
mkw llamacpp/fxp-s-b4
plan="$(W remove llamacpp/fxp-s-b4 --dry-run --json)"
check "  its positive control: b4 alone the last bootable slug → the note" \
  '[[ -n "$(note_of <<<"$plan")" ]]'
mkw llamacpp/fxp-d-old
plan="$(W remove llamacpp/fxp-d-old --dry-run --json)"
check "a plan refused as shared (the twin needs the file) runs nothing → no note" \
  '[[ "$(J "d[\"exit\"]" <<<"$plan")" == 3 && -z "$(note_of <<<"$plan")" ]]'
plan="$(W remove llamacpp/fxp-d-old --dry-run --allow-shared --json)"
check "  with --allow-shared it would run, taking d-old's AND the twin's weights → the note" \
  '[[ "$(J "d[\"exit\"]" <<<"$plan")" == 0 && -n "$(note_of <<<"$plan")" ]]'
mkw llamacpp/fxp-s-md
plan="$(W remove llamacpp/fxp-s-dronly --dry-run --json)"
check "only a companion's file goes (the drafter s-md needs): refused as shared → no note" \
  '[[ "$(J "d[\"exit\"]" <<<"$plan")" == 3 && -z "$(note_of <<<"$plan")" ]]'
plan="$(W remove llamacpp/fxp-s-dronly --dry-run --allow-shared --json)"
check "  with --allow-shared: the plan takes the drafter alone, and s-md, the last bootable slug, loses it → the note" \
  '[[ "$(J "[t[\"path\"][len(\"$MD/\"):] for t in d[\"targets\"] if not t[\"bookkeeping\"]]" <<<"$plan")" == "['"'"'fxp-dr/dr.gguf'"'"']" && -n "$(note_of <<<"$plan")" ]]'
mkw vllm/fxp-v llamacpp/fxp-s-tie-b
plan="$(W remove vllm/fxp-v --dry-run --json)"
check "the note names the engine that loses its pick (vllm-stable), not another" \
  '[[ "$(note_of <<<"$plan")" == "no vllm-stable slug keeps"* ]]'

echo "== engine-pin-bump.sh: the checklist names the pick"
EPB() { MODEL_DIR="${EPB_MODEL_DIR:-$MD}" bash "$R/scripts/engine-pin-bump.sh" llama-cpp-local \
          "ghcr.io/ggml-org/llama.cpp@sha256:$(printf 'b%.0s' {1..64})" --check --offline 2>&1; }
step4() { local c="${1#*remaining checklist}"; c="${c#*  4. }"; printf '%s' "${c%%  5. *}"; }
mkw "${ALL_LLAMA[@]}"
out="$(EPB)"; rc=$?
# (the pick is matched from `switch.sh` on: test-tests-never-launch reads `bash …switch.sh` as a launch)
check "the latest single, with --force (experimental)" \
  '[[ $rc == 0 && "$(step4 "$out")" == *"This rig'"'"'s pick: "*"switch.sh --force llamacpp/fxp-s-new"* ]]'
check "  step 4 keeps the rule: bench.sh before verify-full, on the same boot" \
  '[[ "$(step4 "$out")" == *"bench.sh"*"verify-full"*"same boot"* ]]'
mkw llamacpp/fxp-s-tie-b llamacpp/fxp-d-new
check "a production pick → no --force" \
  '[[ "$(step4 "$(EPB)")" == *"This rig'"'"'s pick: "*"/switch.sh llamacpp/fxp-s-tie-b"* ]]'
mkw
out="$(EPB)"; rc=$?
check "no weights on disk → skip the boot, with the booted text to write" \
  '[[ $rc == 0 && "$(step4 "$out")" == *"This rig'"'"'s pick: none"*"booted none: no llama-cpp-local slug had complete weights"* ]]'
mkw "${ALL_LLAMA[@]}"
out="$(CLUB3090_WEIGHTS_READER_DISABLE=1 EPB)"; rc=$?
check "the weights reader can't run → no pick, said in step 4, exit still 0" \
  '[[ $rc == 0 && "$(step4 "$out")" == *"none could be made"*"Pick it by hand"* ]]'
out="$(EPB_MODEL_DIR="$T/no-such-dir" EPB)"; rc=$?
check "MODEL_DIR missing → no pick and no skip advice: step 4 says why, exit still 0" \
  '[[ $rc == 0 && "$(step4 "$out")" == *"none could be made"*"is not a directory"* && "$(step4 "$out")" != *"skip the boot"* ]]'
mkdir -p "$R/models-cache"
out="$(env -u MODEL_DIR bash "$R/scripts/engine-pin-bump.sh" llama-cpp-local \
         "ghcr.io/ggml-org/llama.cpp@sha256:$(printf 'b%.0s' {1..64})" --check --offline 2>&1)"; rc=$?
check "MODEL_DIR unset, an empty models-cache/ standing in → no pick: it won't call that no weights" \
  '[[ $rc == 0 && "$(step4 "$out")" == *"none could be made"*"set neither in the environment nor in your settings"* ]]'
rmdir "$R/models-cache"
mkw "${ALL_LLAMA[@]}"
out="$(PIN_BUMP_PICK=0 EPB)"
check "PIN_BUMP_PICK=0 (strata-pin-bump.sh, which boots its own pick) → no pick" \
  '[[ "$(step4 "$out")" == *"no pick here: PIN_BUMP_PICK=0"* && "$(step4 "$out")" != *"switch.sh --force"* ]]'

echo "== the dual/multi fallback: only slugs the rig has the GPUs for (qengine's fixture slugs)"
check "no case so far read the GPU count through nvidia-smi (the fake count answered, or none was needed)" '[[ ! -s "$SMI_LOG" ]]'
G1="$(fake_gpus 1)"; G2="$(fake_gpus 2)"; G3="$(fake_gpus 3)"
why_of() {  # why_of <engine> [repo]: why the engine's coverage row has no pick ("" when it has one)
  MODEL_DIR="$MD" bash "${2:-$R}/scripts/weights.sh" coverage --json </dev/null | python3 -c '
import json, sys
print(next(x for x in json.load(sys.stdin)["engines"] if x["engine"] == sys.argv[1])["why"])' "$1"
}
mkw qengine/fxg-dual qengine/fxg-multi3
check "4 GPUs, a dual and a newer multi3 complete, no single → the multi3 (the newer; experimental → --force)" \
  '[[ "$(pick qengine)" == "qengine/fxg-multi3 force 2026-08-15" ]]'
check "3 GPUs, exactly the multi3's count → the multi3" \
  '[[ "$(CLUB3090_FAKE_GPUS="$G3" pick qengine)" == "qengine/fxg-multi3 force 2026-08-15" ]]'
check "2 GPUs → the dual, though older: the multi3 needs 3" \
  '[[ "$(CLUB3090_FAKE_GPUS="$G2" pick qengine)" == "qengine/fxg-dual noforce 2026-08-01" ]]'
check "  a shallow clone, 2 GPUs → the dual too: the GPUs filter before the dates rank, so one slug is left" \
  '[[ "$(CLUB3090_FAKE_GPUS="$G2" pick qengine "$S")" == "qengine/fxg-dual noforce "* ]]'
check "  (its control: 4 GPUs there leave two slugs to rank, so the shallow clone refuses)" \
  '[[ "$(pick qengine "$S")" == "error: "*"shallow clone"* ]]'
check "1 GPU → none: the dual needs 2 as well, and coverage says so" \
  '[[ "$(CLUB3090_FAKE_GPUS="$G1" pick qengine)" == none && "$(CLUB3090_FAKE_GPUS="$G1" why_of qengine)" == *"need more GPUs than this rig has (1)" ]]'
mkw qengine/fxg-multi3
check "2 GPUs, only the multi3 complete → none, and coverage --json says why" \
  '[[ "$(CLUB3090_FAKE_GPUS="$G2" pick qengine)" == none && "$(CLUB3090_FAKE_GPUS="$G2" why_of qengine)" == "the dual/multi slugs with complete weights need more GPUs than this rig has (2)" ]]'
out="$(CLUB3090_FAKE_GPUS="$G2" W coverage)"
check "  the text view gives the reason, then what the next pin bump does" \
  '[[ "$(command grep "^qengine " <<<"$out")" == *"none"*"1/4"*"need more GPUs than this rig has (2): its next pin bump skips its boot test" ]]'
check "  4 GPUs → the multi3 alone is the pick" '[[ "$(pick qengine)" == "qengine/fxg-multi3 force 2026-08-15" && -z "$(why_of qengine)" ]]'
mkw
check "  no weights at all → none, with no GPU reason (the old text)" \
  '[[ "$(CLUB3090_FAKE_GPUS="$G2" pick qengine)" == none && "$(CLUB3090_FAKE_GPUS="$G2" why_of qengine)" == "" ]]'

echo "   a compose outside the layout has no card count: the fallback leaves it out"
check "the off-layout slug (compose/dual/base.yml) reads as dual, with no card count" \
  '[[ "$(cd "$R" && PYTHONPATH=scripts/lib python3 -c "import boot_pick as b; s=\"qengine/fxg-offlayout\"; print(b.compose_registry.slug_topology(s), b.cards_needed(b.compose_registry.get_registry()[s]))")" == "dual None" ]]'
mkw qengine/fxg-offlayout
check "  only it complete, 4 GPUs → none" '[[ "$(pick qengine)" == none ]]'
mkw qengine/fxg-offlayout qengine/fxg-dual
check "  with the dual complete too → the dual, though the off-layout compose is newer" \
  '[[ "$(pick qengine)" == "qengine/fxg-dual noforce 2026-08-01" ]]'

echo "   the GPU count unreadable: CLUB3090_FAKE_GPUS unset, and the stub nvidia-smi fails"
# llama-cpp-local's d-new too, so two engines fall back in each coverage run
mkw qengine/fxg-dual llamacpp/fxp-d-new
: > "$SMI_LOG"
check "only the dual complete → none, and the reason says the GPU count couldn't be read" \
  '[[ "$(unset CLUB3090_FAKE_GPUS; pick qengine)" == none && "$(unset CLUB3090_FAKE_GPUS; why_of qengine)" == *"couldn'"'"'t read the rig'"'"'s GPU count"* ]]'
check "  read through the real path: nvidia-smi (the stub) was asked once per run, though two engines fell back" \
  '[[ "$(wc -l < "$SMI_LOG")" == 2 && "$(unset CLUB3090_FAKE_GPUS; pick llama-cpp-local)" == none ]]'
mkw qengine/fxg-dual
plan="$(unset CLUB3090_FAKE_GPUS; W remove qengine/fxg-dual --dry-run --json)"
check "remove the only complete dual, count unreadable → the note still fires, quoting this shell's reason" \
  '[[ "$(J "d[\"exit\"]" <<<"$plan")" == 0 && "$(note_of <<<"$plan")" == "no qengine slug keeps complete weights once these files go, so the engine'"'"'s next pin bump skips its boot test (from this shell it has no pick even now: "*"couldn'"'"'t read the rig'"'"'s GPU count"* ]]'
mkw qengine/fxg-single qengine/fxg-dual
: > "$SMI_LOG"
check "a single complete as well → the single, as before, and the GPU count is never read" \
  '[[ "$(unset CLUB3090_FAKE_GPUS; pick qengine)" == "qengine/fxg-single noforce 2026-07-10" && ! -s "$SMI_LOG" ]]'

echo "   CUDA_VISIBLE_DEVICES narrows the count, parsed with preflight's selector functions; NVIDIA_VISIBLE_DEVICES doesn't"
mkw qengine/fxg-dual qengine/fxg-multi3
check "4 GPUs, CUDA_VISIBLE_DEVICES=0,1 → the dual; the multi3 is refused" \
  '[[ "$(CUDA_VISIBLE_DEVICES=0,1 pick qengine)" == "qengine/fxg-dual noforce 2026-08-01" ]]'
check "  CUDA_VISIBLE_DEVICES=0 → no dual/multi fallback, and the reason names the selection" \
  '[[ "$(CUDA_VISIBLE_DEVICES=0 pick qengine)" == none && "$(CUDA_VISIBLE_DEVICES=0 why_of qengine)" == "the dual/multi slugs with complete weights need more GPUs than this rig has (1, the cards CUDA_VISIBLE_DEVICES=0 selects)" ]]'
check "  CUDA_VISIBLE_DEVICES=1,3 → two of the four cards: the dual" \
  '[[ "$(CUDA_VISIBLE_DEVICES=1,3 pick qengine)" == "qengine/fxg-dual noforce 2026-08-01" ]]'
check "  CUDA_VISIBLE_DEVICES empty, or all → every card, as preflight reads them: the multi3" \
  '[[ "$(CUDA_VISIBLE_DEVICES= pick qengine)" == "qengine/fxg-multi3 force 2026-08-15" && "$(CUDA_VISIBLE_DEVICES=all pick qengine)" == "qengine/fxg-multi3 force 2026-08-15" ]]'
check "  CUDA_VISIBLE_DEVICES=5,6 selects none of the cards → as unreadable: no fallback, and it says why" \
  '[[ "$(CUDA_VISIBLE_DEVICES=5,6 pick qengine)" == none && "$(CUDA_VISIBLE_DEVICES=5,6 why_of qengine)" == *"couldn'"'"'t read the rig'"'"'s GPU count: CUDA_VISIBLE_DEVICES=5,6 selects none of its cards)" ]]'
check "  NVIDIA_VISIBLE_DEVICES=0 narrows nothing (#1721): the multi3" \
  '[[ "$(NVIDIA_VISIBLE_DEVICES=0 pick qengine)" == "qengine/fxg-multi3 force 2026-08-15" ]]'
mkdir -p "$T/cfgcvd"; printf 'CUDA_VISIBLE_DEVICES=0,1\n' > "$T/cfgcvd/club3090.env"
check "  a saved CUDA_VISIBLE_DEVICES=0,1 counts too, as switch.sh reads settings: the dual" \
  '[[ "$(CLUB3090_CONFIG_DIR="$T/cfgcvd" pick qengine)" == "qengine/fxg-dual noforce 2026-08-01" ]]'
check "  … and the shell's own, even empty, wins over it: the multi3" \
  '[[ "$(CUDA_VISIBLE_DEVICES= CLUB3090_CONFIG_DIR="$T/cfgcvd" pick qengine)" == "qengine/fxg-multi3 force 2026-08-15" ]]'
check "  a newline and spaces in it: the reason quotes it on one line, trimmed (0,7: card 7 isn't there)" \
  '[[ "$(CUDA_VISIBLE_DEVICES=$'"'"'0,\n 7 '"'"' pick qengine)" == none && "$(CUDA_VISIBLE_DEVICES=$'"'"'0,\n 7 '"'"' why_of qengine)" == "the dual/multi slugs with complete weights need more GPUs than this rig has (1, the cards CUDA_VISIBLE_DEVICES=0,7 selects)" ]]'
# GPU UUIDs: a stub nvidia-smi that answers only the index,uuid query preflight's normalizer makes
U0=GPU-0a0a0a0a-1111-2222-3333-444455556666; U1=GPU-1b1b1b1b-1111-2222-3333-444455556666
UX=GPU-ffffffff-1111-2222-3333-444455556666
mkdir -p "$T/gpu-uuid"
cat > "$T/gpu-uuid/nvidia-smi" <<'SH'
#!/usr/bin/env bash
case "$*" in
  *--query-gpu=index,uuid*)
    for h in 0a0a0a0a 1b1b1b1b 2c2c2c2c 3d3d3d3d; do echo "${h:0:1}, GPU-$h-1111-2222-3333-444455556666"; done ;;
  *) exit 9 ;;
esac
SH
chmod +x "$T/gpu-uuid/nvidia-smi"
UP="$T/gpu-uuid:$PATH"
check "  one GPU UUID → 1 card: no fallback; the reason cuts the UUID to its first 8 characters" \
  '[[ "$(PATH="$UP" CUDA_VISIBLE_DEVICES=$U0 pick qengine)" == none && "$(PATH="$UP" CUDA_VISIBLE_DEVICES=$U0 why_of qengine)" == "the dual/multi slugs with complete weights need more GPUs than this rig has (1, the cards CUDA_VISIBLE_DEVICES=GPU-0a0a0a0a… selects)" ]]'
check "  two GPU UUIDs → 2 cards: the dual" \
  '[[ "$(PATH="$UP" CUDA_VISIBLE_DEVICES=$U0,$U1 pick qengine)" == "qengine/fxg-dual noforce 2026-08-01" ]]'
check "  an unknown GPU UUID → selects none: no fallback, said with the UUID cut short" \
  '[[ "$(PATH="$UP" CUDA_VISIBLE_DEVICES=$UX pick qengine)" == none && "$(PATH="$UP" CUDA_VISIBLE_DEVICES=$UX why_of qengine)" == *"CUDA_VISIBLE_DEVICES=GPU-ffffffff… selects none of its cards)" ]]'
plan="$(CUDA_VISIBLE_DEVICES=0 W remove qengine/fxg-dual --dry-run --json)"
check "  remove the dual with CUDA_VISIBLE_DEVICES=0: no pick from this shell either way, and the multi3 keeps its weights → no note" \
  '[[ "$(J "d[\"exit\"]" <<<"$plan")" == 0 && -z "$(note_of <<<"$plan")" ]]'
mkw qengine/fxg-dual
plan="$(CUDA_VISIBLE_DEVICES=0 W remove qengine/fxg-dual --dry-run --json)"
check "  remove the only complete dual with CUDA_VISIBLE_DEVICES=0 (no pick from this shell even now) → the note still fires, naming the selection" \
  '[[ "$(J "d[\"exit\"]" <<<"$plan")" == 0 && "$(note_of <<<"$plan")" == "no qengine slug keeps complete weights once these files go, so the engine'"'"'s next pin bump skips its boot test (from this shell it has no pick even now: "*"(1, the cards CUDA_VISIBLE_DEVICES=0 selects)"* ]]'

echo "   engine-pin-bump.sh's step 4, and the remove note"
EPBQ() { MODEL_DIR="$MD" bash "$R/scripts/engine-pin-bump.sh" qengine \
           "ghcr.io/bpx03/qengine@sha256:$(printf 'b%.0s' {1..64})" --check --offline 2>&1; }
mkw qengine/fxg-multi3
out="$(CLUB3090_FAKE_GPUS="$G2" EPBQ)"; rc=$?
check "2 GPUs, only the multi3 → skip the boot; the booted text gives the GPU reason, with no ' · ' in it" \
  '[[ $rc == 0 && "$(step4 "$out")" == *"This rig'"'"'s pick: none. No single-GPU qengine slug has complete weights"*"booted none: no single-GPU qengine slug had complete weights, and the dual/multi slugs with complete weights need more GPUs than this rig has (2)"* && "$(step4 "$out")" != *" · "* ]]'
check "  4 GPUs → it names the multi3 (--force: experimental)" '[[ "$(step4 "$(EPBQ)")" == *"switch.sh --force qengine/fxg-multi3"* ]]'
out="$(unset CLUB3090_FAKE_GPUS; EPBQ)"
check "  GPU count unreadable → skip, saying it couldn't be read" \
  '[[ "$(step4 "$out")" == *"booted none: no single-GPU qengine slug had complete weights, and "*"couldn'"'"'t read the rig'"'"'s GPU count"* ]]'
out="$(CUDA_VISIBLE_DEVICES=$' 0\n' EPBQ)"
check "  a newline in CUDA_VISIBLE_DEVICES never reaches the booted text: it ends on its own line" \
  '[[ "$(command grep -c "^     booted none: .*(1, the cards CUDA_VISIBLE_DEVICES=0 selects)\$" <<<"$out")" == 1 ]]'
out="$(PATH="$UP" CUDA_VISIBLE_DEVICES=$U0 EPBQ)"
check "  a GPU UUID selection: the booted text carries its first 8 characters, never the whole UUID" \
  '[[ "$out" == *"booted none: "*"CUDA_VISIBLE_DEVICES=GPU-0a0a0a0a… selects)"* && "$out" != *"$U0"* ]]'
plan="$(CLUB3090_FAKE_GPUS="$G2" W remove qengine/fxg-multi3 --dry-run --json)"
check "remove the multi3, its weights alone complete, 2 GPUs: nothing was pickable before → no note" \
  '[[ "$(J "d[\"exit\"]" <<<"$plan")" == 0 && -z "$(note_of <<<"$plan")" ]]'
: > "$SMI_LOG"
mkw qengine/fxg-dual qengine/fxg-multi3
plan="$(CLUB3090_FAKE_GPUS="$G2" W remove qengine/fxg-dual --dry-run --json)"
check "remove the dual, 2 GPUs: the multi3 stays complete but can't be picked → the note, with the reason" \
  '[[ "$(J "d[\"exit\"]" <<<"$plan")" == 0 && "$(note_of <<<"$plan")" == "no single-GPU qengine slug keeps complete weights once these files go, and the dual/multi slugs with complete weights need more GPUs than this rig has (2), so the engine'"'"'s next pin bump skips its boot test"* ]]'
plan="$(W remove qengine/fxg-dual --dry-run --json)"
check "  its positive control, 4 GPUs: the multi3 stays pickable → no note" \
  '[[ "$(J "d[\"exit\"]" <<<"$plan")" == 0 && -z "$(note_of <<<"$plan")" ]]'

echo "== the note can never stop a removal"
RB="$T/broken-picker"; cp -a "$R" "$RB"
echo 'raise RuntimeError("boom")' > "$RB/scripts/lib/boot_pick.py"
mkw llamacpp/fxp-d-new
out="$(MODEL_DIR="$MD" PATH="$T/bin:$PATH" bash "$RB/scripts/weights.sh" remove llamacpp/fxp-d-new --dry-run --json </dev/null)"; rc=$?
check "a picker that raises → the dry run still exits 0, its plan intact, with a one-line note" \
  '[[ $rc == 0 && "$(J "len(d[\"targets\"])" <<<"$out")" -ge 1 && "$(J "[n for n in d[\"notes\"] if \"not checked\" in n]" <<<"$out")" == "['"'"'pin-bump boot coverage not checked (RuntimeError: boom)'"'"']" ]]'
dig="$(J 'd["digest"]' <<<"$out")"
out="$(MODEL_DIR="$MD" PATH="$T/bin:$PATH" bash "$RB/scripts/weights.sh" remove llamacpp/fxp-d-new --yes --digest "$dig" </dev/null)"; rc=$?
check "  and the real removal proceeds" '[[ $rc == 0 && ! -e "$MD/fxp-dn/dn.gguf" && "$out" == *"not checked (RuntimeError: boom)"* ]]'

echo "== the picker module itself"
check "no case since the unreadable ones read the GPU count through nvidia-smi" '[[ ! -s "$SMI_LOG" ]]'
check "FUNCTIONAL_STATUSES is imported, never redefined" \
  '[[ -z "$(command grep -n "frozenset({\"production\"" "$ROOT/scripts/lib/boot_pick.py")" && -n "$(command grep -n "compose_registry.FUNCTIONAL_STATUSES" "$ROOT/scripts/lib/boot_pick.py")" ]]'

[[ $FAIL == 0 ]] && echo "test-boot-pick: PASS" || { echo "test-boot-pick: FAIL" >&2; exit 1; }
