#!/usr/bin/env bash
# c3-test-tier: unit
# test-weights-recipe-globs — a recipe's `files:` can hold glob patterns
# (Inkling-2-Mini's `*.safetensors`, `*.json`, `tiktoken/*`): setup.sh hands them to
# `hf download` and catalog_rules.py checks them with fnmatch. Everything else that
# reads `files:` must read them as patterns too:
#
#   weights_folders.py  show (state, recipe size), the shared-file claims and the
#                       removal plan all go through ONE resolver, recipe_files(),
#                       so they see the same expanded file set — of it, only the
#                       files hf's repo listing names when the folder has one;
#   preflight.sh        the printed `hf download` line hands hf the patterns,
#                       quoted, in a form every hf CLI reads as patterns;
#   setup.sh            _hf_download_repo hands hf the patterns, never what they
#                       expand to in $PWD.
#
# Before the fix, a complete Inkling-2-Mini folder read "incomplete (3 of 4 recipe
# files absent)", and `remove --dry-run` planned to delete chat_template.jinja alone.
#
# Fixture catalog + fixture MODEL_DIR only (weights rotate on the rig: nothing here
# depends on what is on disk). Real deletion happens only under $T.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
export LC_NUMERIC=C   # awk below (extracting setup.sh's function)
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
T="$(mktemp -d)" || exit 1      # never an empty $T: every rm -rf below is under it
[[ -d "$T" ]] || exit 1
trap 'rm -rf "$T"' EXIT
FAIL=0
ok()  { echo "  ✓ $1"; }
bad() { echo "  ✗ $1" >&2; FAIL=1; }
check() { if eval "$2"; then ok "$1"; else bad "$1"; return 1; fi; }

# ── fixture repo: scripts COPIED, not symlinked (weights.py and compose_registry.py
# find their data through Path(__file__).resolve(); a symlink would read the real catalog)
R="$T/repo"
mkdir -p "$R/scripts"
cp -r "$ROOT/scripts/lib" "$R/scripts/lib"
cp "$ROOT/scripts/preflight.sh" "$ROOT/scripts/weights.sh" "$R/scripts/"
rm -rf "$R/scripts/lib/profiles-local"
find "$R/scripts/lib" -name __pycache__ -type d -prune -exec rm -rf {} +
rm -f "$R/scripts/lib/profiles/models/"*.yml

LREV=2222222222222222222222222222222222222222
cat > "$R/scripts/lib/profiles/models/fxg.yml" <<YAML
id: fxg
display_name: Fixture globs
weights:
  g:          # the Inkling-2-Mini shape: one repo, fetched by pattern
    hf_repo: fixture/fxg
    local_subdir: fxg
    path: fxg
    files: ["*.safetensors", "*.json", chat_template.jinja, "tiktoken/*"]
  gg:         # a split GGUF fetched by one pattern
    hf_repo: fixture/fxgg
    local_subdir: fxgg
    path: fxgg
    files: ["*.gguf"]
    verify_glob: "*.gguf"
  mm:         # another recipe's folder INSIDE fxgg/, where gg's \`*.gguf\` reaches it
    hf_repo: fixture/fxgg-mm
    local_subdir: fxgg/mm
    path: fxgg/mm
    files: [fxgg-mm.gguf]
    verify_glob: "*.gguf"
  gq:         # one quant of a bucket, by pattern, beside another quant's part-set
    hf_repo: fixture/fxgq
    local_subdir: fxgq
    path: fxgq
    files: ["*Q4*.gguf"]
    verify_glob: "*Q4*.gguf"
  gdd:        # a glob that leaves its folder
    hf_repo: fixture/fxgdd
    local_subdir: fxgdd
    path: fxgdd
    files: ["../fxg-outside/*.gguf"]
    verify_glob: "*.gguf"
  l:          # hf left its repo listing in the folder (.cache/huggingface/trees/<rev>.json)
    hf_repo: fixture/fxl
    revision: $LREV
    local_subdir: fxl
    path: fxl
    files: ["*.safetensors", "*.json"]
  st:         # a safetensors part-set fetched without its index
    hf_repo: fixture/fxst
    local_subdir: fxst
    path: fxst
    files: ["*.safetensors"]
  bq:         # one quant's dir of a bucket, by pattern
    hf_repo: fixture/fxbq
    local_subdir: fxbq
    path: fxbq
    files: ["Q4/*.gguf"]
    verify_glob: "Q4/*.gguf"
  sub:        # an index and its shards one dir down
    hf_repo: fixture/fxsub
    local_subdir: fxsub
    path: fxsub
    files: ["sub/*"]
  br:         # a literal name with [ ] in it, beside the file the pattern reading would match
    hf_repo: fixture/fxbr
    local_subdir: fxbr
    path: fxbr
    files: ["model[1].gguf"]
    verify_glob: "*.gguf"
  ts:         # a trailing / — everything below that dir, as hf reads it
    hf_repo: fixture/fxts
    local_subdir: fxts
    path: fxts
    files: [config.json, "tiktoken/"]
  all:        # "*": every file of the folder but hf's and setup.sh's bookkeeping
    hf_repo: fixture/fxall
    local_subdir: fxall
    path: fxall
    files: ["*"]
  m2:         # two of hf's listings in one folder: this revision's and an older one's
    hf_repo: fixture/fxm
    local_subdir: fxm
    path: fxm
    files: ["*.safetensors", "*.json"]
  ab:         # repo A's files beside repo B's, whose listing is the only one there
    hf_repo: fixture/fxab
    local_subdir: fxab
    path: fxab
    files: ["A-*.gguf"]
    verify_glob: "A-*.gguf"
  np:         # a listing that is the whole truth: a lone "-00001-of-00002" name is complete
    hf_repo: fixture/fxnp
    local_subdir: fxnp
    path: fxnp
    files: ["*.safetensors"]
  gb:         # A's part-set beside B's file, and only B's listing in the folder
    hf_repo: fixture/fxgb
    local_subdir: fxgb
    path: fxgb
    files: ["*.gguf"]
    verify_glob: "*.gguf"
  dm:         # a main glob that also matches the drafter recipe beside it
    hf_repo: fixture/fxd
    local_subdir: fxd
    path: fxd
    files: ["*.gguf"]
    verify_glob: "*.gguf"
  dd:
    hf_repo: fixture/fxd-draft
    kind: draft
    local_subdir: fxd
    path: fxd
    files: [draft.gguf]
    verify_glob: draft.gguf
YAML

entry() {   # <slug> <variant> <compose> [status]
  cat <<YAML
  $1:
    model: fxg
    weights_variant: $2
    workload: fast-chat
    engine: llama-cpp-local
    drafter: null
    kv_format: q8_0
    tp: 1
    max_ctx: 32768
    max_num_seqs: 1
    mem_util: null
    compose_path: $3
    default_port: 8020
    status: ${4:-production}
YAML
}
llama_compose() {   # <path under compose/single/> <model file under /models> [drafter file]
  mkdir -p "$R/models/fxg/llama-cpp/compose/single/$(dirname "$1")"
  {
    printf 'services:\n  fx:\n    image: ghcr.io/ggml-org/llama.cpp@sha256:%s\n' "$(printf '0%.0s' {1..64})"
    printf '    volumes:\n      - ${MODEL_DIR:-../../../../models-cache}:/models:ro\n    command: >\n'
    printf '      -m /models/${GGUF_FILE:-%s}\n' "$2"
    [[ -n "${3:-}" ]] && printf '      --model-draft /models/%s\n' "$3"
    printf '      --port 8080\n'
  } > "$R/models/fxg/llama-cpp/compose/single/$1"
  echo "models/fxg/llama-cpp/compose/single/$1"
}
vllm_compose() {    # <name> <folder under MODEL_DIR>
  mkdir -p "$R/models/fxg/vllm/compose/single/$1"
  printf 'services:\n  fx:\n    image: vllm/vllm-openai:v0.34.0\n    command: >\n      --model /root/.cache/huggingface/%s\n' \
    "$2" > "$R/models/fxg/vllm/compose/single/$1/base.yml"
  echo "models/fxg/vllm/compose/single/$1/base.yml"
}
{
  echo "schema: 1"
  echo
  echo "entries:"
  entry vllm/fxg                   g   "$(vllm_compose g fxg)"
  entry llamacpp/fxgg-a            gg  "$(llama_compose gg/base.yml fxgg/fxgg-00001-of-00002.gguf)"
  entry llamacpp-club3090/fxgg-old gg  "$(llama_compose gg/old.yml fxgg/fxgg-00001-of-00002.gguf)" deprecated
  entry llamacpp/fxgg-mm           mm  "$(llama_compose mm/base.yml fxgg/mm/fxgg-mm.gguf)"
  entry llamacpp/fxgq              gq  "$(llama_compose gq/base.yml fxgq/fx-Q4-00001-of-00002.gguf)"
  entry llamacpp/fxgdd             gdd "$(llama_compose gdd/base.yml fxgdd/x.gguf)"
  entry vllm/fxl                   l   "$(vllm_compose l fxl)"
  entry vllm/fxst                  st  "$(vllm_compose st fxst)"
  entry llamacpp/fxbq              bq  "$(llama_compose bq/base.yml fxbq/Q4/fx-Q4-00001-of-00002.gguf)"
  entry vllm/fxsub                 sub "$(vllm_compose sub fxsub)"
  entry vllm/fxbr                  br  "$(vllm_compose br fxbr)"
  entry vllm/fxts                  ts  "$(vllm_compose ts fxts)"
  entry vllm/fxall                 all "$(vllm_compose all fxall)"
  entry llamacpp/fxd               dm  "$(llama_compose dm/base.yml fxd/model.gguf fxd/draft.gguf)"
  entry vllm/fxm                   m2  "$(vllm_compose m2 fxm)"
  entry vllm/fxab                  ab  "$(vllm_compose ab fxab)"
  entry vllm/fxnp                  np  "$(vllm_compose np fxnp)"
  entry vllm/fxgb                  gb  "$(vllm_compose gb fxgb)"
  echo
  echo "defaults: {}"
  echo
  echo "engine_preference: {}"
  echo
  echo "recommended_default_models: []"
} > "$R/scripts/lib/profiles/registry.yaml"

# ── fixture model dir ────────────────────────────────────────────────────────────
MD="$T/models"
OUT="$T/outside"
G="$MD/fxg"
TREES=".cache/huggingface/trees/1111111111111111111111111111111111111111.json"
mk() { mkdir -p "$(dirname "$1")"; printf '%s' "${2:-weights}" > "$1"; }
# The files the g recipe's four entries name in fxg/ (nested.json is matched twice —
# by *.json and by tiktoken/*, since fnmatch's `*` crosses `/` — and listed once).
G_FILES="chat_template.jinja config.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors model.safetensors.index.json mtp.safetensors tiktoken/fxg.tiktoken tiktoken/sub/nested.json"
build_model_dir() {
  rm -rf "$MD" "$OUT"
  mkdir -p "$MD" "$OUT"
  mk "$G/model-00001-of-00002.safetensors"; mk "$G/model-00002-of-00002.safetensors"
  mk "$G/model.safetensors.index.json" \
    '{"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}'
  mk "$G/mtp.safetensors"; mk "$G/config.json" '{}'; mk "$G/chat_template.jinja" '{{ x }}'
  mk "$G/tiktoken/fxg.tiktoken"; mk "$G/tiktoken/sub/nested.json" '{}'
  mk "$G/README.md" "a user's own file — no pattern matches it"
  mk "$G/.setup-verified.tsv" "sha	1	1	main	config.json"
  mk "$G/$TREES" "[]"                                               # not a listing hf can read: no listing
  mk "$G/.cache/huggingface/download/config.json.metadata" meta     # hf's record of one matched file
  mk "$MD/fxgg/fxgg-00001-of-00002.gguf"; mk "$MD/fxgg/fxgg-00002-of-00002.gguf"
  mk "$MD/fxgg/mm/fxgg-mm.gguf"
  mk "$MD/fxgq/fx-Q4-00001-of-00002.gguf"; mk "$MD/fxgq/fx-Q4-00002-of-00002.gguf"
  mk "$MD/fxgq/fx-Q8-00001-of-00002.gguf"                           # another quant, its part 2 absent
  mk "$MD/fxgdd/x.gguf"; mk "$MD/fxg-outside/victim.gguf" victim
  # fxl: hf's listing names README.md, config.json, generation_config.json and
  # model.safetensors (sizes as written by mk); the user's two files match the patterns too.
  mk "$MD/fxl/model.safetensors"; mk "$MD/fxl/config.json" '{}'; mk "$MD/fxl/generation_config.json" '{}'
  mk "$MD/fxl/notes.json" "a user's own note"
  mk "$MD/fxl/my-finetune/adapter_model.safetensors" "a user's own adapter"
  mk "$MD/fxl/.cache/huggingface/trees/$LREV.json" \
    '{"format_version": 1, "files": {"README.md": {"size": 5, "blob_id": "a"}, "config.json": {"size": 2, "blob_id": "b"}, "generation_config.json": {"size": 2, "blob_id": "c"}, "model.safetensors": {"size": 7, "blob_id": "d", "lfs_sha256": "0", "lfs_size": 7}}}'
  mk "$MD/fxst/model-00001-of-00003.safetensors"                    # 1 of 3, no index
  mk "$MD/fxbq/Q4/fx-Q4-00001-of-00002.gguf"                        # part 2 of 2 absent
  mk "$MD/fxsub/sub/model.safetensors.index.json" \
    '{"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}'
  mk "$MD/fxsub/sub/model-00001-of-00002.safetensors"               # its index names a second one
  mk "$MD/fxbr/model[1].gguf"; mk "$MD/fxbr/model1.gguf" "another model"
  mk "$MD/fxts/config.json" '{}'; mk "$MD/fxts/tiktoken/a.bin"; mk "$MD/fxts/tiktoken/sub/b.bin"
  mk "$MD/fxts/.cache/huggingface/download/tiktoken/c.bin.lock" lock  # c.bin: still downloading
  mk "$MD/fxall/a.bin"; mk "$MD/fxall/.setup-verified.tsv" "sha	1	1	main	a.bin"
  mk "$MD/fxall/.cache/huggingface/download/a.bin.metadata" meta
  mk "$MD/fxd/model.gguf"; mk "$MD/fxd/draft.gguf"
  # fxm: this revision (aaaa…, the OLDER file) names the two shards and config.json; an
  # earlier revision (bbbb…, the NEWER file) named old-model.safetensors, still on disk
  # after a re-download, and old-model-2.safetensors, which is not. extra.json is in
  # neither but hf has a record of it; notes.json is in neither and has none.
  mk "$MD/fxm/model-00001-of-00002.safetensors"; mk "$MD/fxm/model-00002-of-00002.safetensors"
  mk "$MD/fxm/config.json" '{}'; mk "$MD/fxm/old-model.safetensors"
  mk "$MD/fxm/extra.json" '{}'; mk "$MD/fxm/.cache/huggingface/download/extra.json.metadata" meta
  mk "$MD/fxm/notes.json" "a user's own note"
  mk "$MD/fxm/.cache/huggingface/trees/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.json" \
    '{"format_version": 1, "files": {"config.json": {"size": 2, "blob_id": "c"}, "model-00001-of-00002.safetensors": {"size": 7, "blob_id": "1", "lfs_sha256": "1", "lfs_size": 7}, "model-00002-of-00002.safetensors": {"size": 7, "blob_id": "2", "lfs_sha256": "2", "lfs_size": 7}}}'
  mk "$MD/fxm/.cache/huggingface/trees/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.json" \
    '{"format_version": 1, "files": {"config.json": {"size": 2, "blob_id": "c"}, "old-model.safetensors": {"size": 7, "blob_id": "o", "lfs_sha256": "o", "lfs_size": 7}, "old-model-2.safetensors": {"size": 7, "blob_id": "p", "lfs_sha256": "p", "lfs_size": 7}}}'
  touch -d '2026-01-01 00:00:00' "$MD/fxm/.cache/huggingface/trees/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.json"
  touch -d '2026-06-01 00:00:00' "$MD/fxm/.cache/huggingface/trees/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.json"
  mk "$MD/fxab/A-model.gguf"; mk "$MD/fxab/B-model.gguf"
  mk "$MD/fxab/.cache/huggingface/download/A-model.gguf.metadata" meta   # A came through hf too
  mk "$MD/fxab/.cache/huggingface/trees/cccccccccccccccccccccccccccccccccccccccc.json" \
    '{"format_version": 1, "files": {"B-model.gguf": {"size": 7, "blob_id": "b", "lfs_sha256": "b", "lfs_size": 7}}}'
  mk "$MD/fxgb/A-00001-of-00002.gguf"; mk "$MD/fxgb/.cache/huggingface/download/A-00001-of-00002.gguf.metadata" meta
  mk "$MD/fxgb/B.gguf"                                               # A's part 2 is absent
  mk "$MD/fxgb/.cache/huggingface/trees/eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee.json" \
    '{"format_version": 1, "files": {"B.gguf": {"size": 7, "blob_id": "b", "lfs_sha256": "b", "lfs_size": null}}}'
  mk "$MD/fxnp/odd-00001-of-00002.safetensors"
  mk "$MD/fxnp/.cache/huggingface/trees/dddddddddddddddddddddddddddddddddddddddd.json" \
    '{"format_version": 1, "files": {"odd-00001-of-00002.safetensors": {"size": 7, "blob_id": "d", "lfs_sha256": "d", "lfs_size": 7}}}'
}

# ── stub docker on PATH: no containers running ───────────────────────────────────
mkdir -p "$T/bin"
printf '#!/usr/bin/env bash\ncase "$1" in ps) exit 0 ;; inspect) echo "[]" ;; *) exit 2 ;; esac\n' > "$T/bin/docker"
chmod +x "$T/bin/docker"

W() { MODEL_DIR="$MD" PATH="$T/bin:$PATH" bash "$R/scripts/weights.sh" "$@" </dev/null; }
J() { python3 -c "import json,sys; d=json.load(sys.stdin); print(eval(sys.argv[1]))" "$1"; }
state() { W show "$1" --json | J '" | ".join(f["state"] + ((": " + f["note"]) if f.get("note") else "") for f in d["folders"])'; }
codes() { W remove "$1" --dry-run --json | J '" ".join(sorted({r["code"] for r in d["refusals"]}))'; }
# The non-bookkeeping targets of a dry run, relative to a folder (default fxg/), sorted.
targets() {
  python3 -c 'import json,sys; d=json.load(sys.stdin)
print(" ".join(sorted(t["path"][len(sys.argv[1]) + 1:] for t in d["targets"] if not t["bookkeeping"])))' "${1:-$G}"
}
RMY() {
  local slug="$1" dig; shift
  dig="$(W remove "$slug" --dry-run --json "$@" | J 'd["digest"]')"
  W remove "$slug" --yes --digest "$dig" "$@"
}

build_model_dir

echo "== the fixture catalog is the one being read"
W show vllm/fxg --json >/dev/null; rc=$?
check "a fixture-only slug resolves (rc=$rc)" '[[ $rc == 0 ]]'
W show vllm/minimal >/dev/null 2>&1; rc=$?
check "a real-catalog slug is unknown here (rc=$rc)" '[[ $rc == 1 ]]'

echo "== show: a glob recipe whose files are all there is complete"
s="$(state vllm/fxg)"
check "fxg/ is complete (got: $s)" '[[ "$s" == complete ]]'
out="$(W show vllm/fxg --json)"
plan="$(W remove vllm/fxg --dry-run --json)"
rb="$(J 'd["folders"][0].get("recipe_bytes")' <<<"$out")"
tb="$(J 'sum(t["bytes"] for t in d["targets"] if not t["bookkeeping"])' <<<"$plan")"
check "its recipe size is the size of the files the dry run would delete ($rb == $tb)" '[[ "$rb" == "$tb" && "$rb" != 0 && "$rb" != None ]]'

echo "== remove --dry-run: every glob-matched file, nothing else"
rc="$(J 'd["exit"]' <<<"$plan")"
got="$(targets <<<"$plan")"
check "dry run: rc 0 (no other slug uses fxg/)" '[[ $rc == 0 ]]'
check "  the weight files are exactly the eight the patterns match" '[[ "$got" == "$G_FILES" ]]' || echo "      got: $got" >&2
check "  hf's record of a matched file goes as bookkeeping" \
  '[[ "$(J "[t[\"path\"].endswith(\"download/config.json.metadata\") for t in d[\"targets\"] if t[\"bookkeeping\"]]" <<<"$plan")" == "[True]" ]]'
check "  hf's trees/ dir (*.json matches it) and setup.sh's marker are not targets; neither is the user's file" \
  '[[ "$(J "[t[\"path\"] for t in d[\"targets\"] if t[\"path\"].endswith((\"$TREES\", \".setup-verified.tsv\", \"README.md\"))]" <<<"$plan")" == "[]" ]]'
check "  no listing: each glob match hf has no download record of carries a note (config.json has one; the literal entry needs none)" \
  '[[ "$(J "\" \".join(sorted(t[\"path\"][len(\"$G/\"):] for t in d[\"targets\"] if \"no download record\" in t.get(\"note\", \"\")))" <<<"$plan")" == "model-00001-of-00002.safetensors model-00002-of-00002.safetensors model.safetensors.index.json mtp.safetensors tiktoken/fxg.tiktoken tiktoken/sub/nested.json" ]]'
check "  the dry run deleted nothing" '[[ -f "$G/config.json" && -f "$G/tiktoken/fxg.tiktoken" ]]'

echo "== show, the claims and remove read ONE expansion (in-process)"
MODEL_DIR="$MD" PATH="$T/bin:$PATH" python3 - "$R" "$MD" "$G" > "$T/inproc.txt" 2>&1 <<'PY'
import os, sys
from pathlib import Path
root, md, g = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(root / "scripts" / "lib"))
import weights_folders as wf
idx = wf.build_index(root, md)
(m,) = [m for m in idx.of("vllm/fxg") if m.recipe]
base = idx.model_dir / m.subdir
resolver = {os.path.realpath(base / r) for n in wf.recipe_files(idx, base, m.files) for r in n.files}
claims = set(wf._claims(idx, m)) - {os.path.realpath(idx.model_dir / m.rel)}
plan = {t["resolved"] for t in wf.plan_remove(idx, "vllm/fxg").targets if not t["bookkeeping"]}
print("resolver", " ".join(sorted(os.path.relpath(p, g) for p in resolver)))
print("same", resolver == claims == plan and len(resolver) > 0)
PY
check "recipe_files() names the eight files" '[[ "$(sed -n "s/^resolver //p" "$T/inproc.txt")" == "$G_FILES" ]]'
check "  and the claims and the removal plan name exactly that set" '[[ "$(sed -n "s/^same //p" "$T/inproc.txt")" == True ]]' \
  || sed 's/^/      /' "$T/inproc.txt" >&2

echo "== hf's repo listing in the folder: only the files it names count"
s="$(state vllm/fxl)"
check "fxl/ is complete (got: $s)" '[[ "$s" == complete ]]'
plan="$(W remove vllm/fxl --dry-run --json)"
check "dry run: rc 0, and the weight files are the three the listing names (got: $(targets "$MD/fxl" <<<"$plan"))" \
  '[[ "$(J "d[\"exit\"]" <<<"$plan")" == 0 && "$(targets "$MD/fxl" <<<"$plan")" == "config.json generation_config.json model.safetensors" ]]'
check "  the user's matching files are listed as left alone, not planned" \
  '[[ "$(J "\" | \".join(n[len(\"$MD/fxl/\"):] for n in d[\"notes\"] if \"left alone\" in n)" <<<"$plan")" == "my-finetune/adapter_model.safetensors: left alone (not in the repo listing; \`*.safetensors\` matches it) | notes.json: left alone (not in the repo listing; \`*.json\` matches it)" ]]'
check "  with a listing to ask, no target carries the no-record note" \
  '[[ "$(J "[t for t in d[\"targets\"] if t.get(\"note\")]" <<<"$plan")" == "[]" ]]'
RMY vllm/fxl >/dev/null; rc=$?
check "remove --yes: rc 0, the listed files are gone, the user's two files are not" \
  '[[ $rc == 0 && ! -e "$MD/fxl/model.safetensors" && ! -e "$MD/fxl/config.json" && -f "$MD/fxl/notes.json" && -f "$MD/fxl/my-finetune/adapter_model.safetensors" ]]'
plan="$(W remove vllm/fxl --dry-run --json)"
check "the same removal again: the user's two files are still left alone, not planned (got: $(targets "$MD/fxl" <<<"$plan"))" \
  '[[ -z "$(targets "$MD/fxl" <<<"$plan")" && "$(J "len([n for n in d[\"notes\"] if \"left alone\" in n])" <<<"$plan")" == 2 ]]'
s="$(state vllm/fxl)"
check "  and the folder, its weights gone, does not read complete from the user's leftovers (got: $s)" '[[ "$s" == missing ]]'
RMY vllm/fxl >/dev/null; rc=$?
check "  a second real removal: rc 0, and both of the user's files survive it" \
  '[[ $rc == 0 && -f "$MD/fxl/notes.json" && -f "$MD/fxl/my-finetune/adapter_model.safetensors" ]]'
build_model_dir
rm -f "$MD/fxl/generation_config.json"
s="$(state vllm/fxl)"
check "a listed file a pattern matches is absent (*.json still matches): incomplete (got: $s)" \
  '[[ "$s" == "incomplete: 1 file(s) the recipe'"'"'s patterns cover are absent or short: generation_config.json" ]]'
build_model_dir
printf '{"temperature": 0.7}' > "$MD/fxl/generation_config.json"
s="$(state vllm/fxl)"
check "a listed config edited in place (not LFS: no size to keep): still complete (got: $s)" '[[ "$s" == complete ]]'
printf 'weight' > "$MD/fxl/model.safetensors"
s="$(state vllm/fxl)"
check "a listed weight (LFS) one byte short of its listed size: incomplete (got: $s)" '[[ "$s" == *"absent or short: model.safetensors" ]]'

echo "== several listings in a folder: each counts only for the files it names"
build_model_dir
s="$(state vllm/fxm)"
check "this revision's listing (the most matches) decides completeness, not the newer file (got: $s)" '[[ "$s" == complete ]]'
plan="$(W remove vllm/fxm --dry-run --json)"
check "  the shards, config.json, the earlier revision's old-model.safetensors and the recorded extra.json are planned (got: $(targets "$MD/fxm" <<<"$plan"))" \
  '[[ "$(targets "$MD/fxm" <<<"$plan")" == "config.json extra.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors old-model.safetensors" ]]'
check "  notes.json — in no listing, no hf record — is the one left alone" \
  '[[ "$(J "\" | \".join(n[len(\"$MD/fxm/\"):] for n in d[\"notes\"] if \"left alone\" in n)" <<<"$plan")" == "notes.json: left alone (not in the repo listing; \`*.json\` matches it)" ]]'
rm -f "$MD/fxm/model-00002-of-00002.safetensors"
s="$(state vllm/fxm)"
check "  a shard of this revision absent: incomplete (got: $s)" '[[ "$s" == incomplete:* ]]'
s="$(state vllm/fxab)"
check "another repo's listing in the folder doesn't decide for A-*.gguf, whose file hf recorded: complete (got: $s)" '[[ "$s" == complete ]]'
plan="$(W remove vllm/fxab --dry-run --json)"
check "  A-model.gguf is planned, nothing is left alone, B-model.gguf is not touched" \
  '[[ "$(targets "$MD/fxab" <<<"$plan")" == "A-model.gguf" && "$(J "[n for n in d[\"notes\"] if \"left alone\" in n]" <<<"$plan")" == "[]" ]]'
rm -f "$MD/fxab/.cache/huggingface/download/A-model.gguf.metadata"
plan="$(W remove vllm/fxab --dry-run --json)"
check "  without hf's record of it, beside a listing that doesn't name it, A-model.gguf is left alone (fails safe)" \
  '[[ -z "$(targets "$MD/fxab" <<<"$plan")" && "$(J "len([n for n in d[\"notes\"] if \"left alone\" in n])" <<<"$plan")" == 1 ]]'
s="$(state vllm/fxgb)"
check "a part-set the only listing doesn't name is still checked by its numbering: incomplete (got: $s)" \
  '[[ "$s" == *"absent or short: A-00002-of-00002.gguf" ]]'
mk "$MD/fxgb/A-00002-of-00002.gguf"; mk "$MD/fxgb/.cache/huggingface/download/A-00002-of-00002.gguf.metadata" meta
s="$(state vllm/fxgb)"
check "  positive control — with part 2 there: complete (got: $s)" '[[ "$s" == complete ]]'
printf 'w' > "$MD/fxgb/B.gguf"
s="$(state vllm/fxgb)"
check "  a listed weight whose lfs_size is null is still held to its size: incomplete (got: $s)" '[[ "$s" == *"absent or short: B.gguf" ]]'
s="$(state vllm/fxnp)"
check "with a listing to ask, a part-set's numbering isn't second-guessed: odd-00001-of-00002 alone is complete (got: $s)" '[[ "$s" == complete ]]'

echo "== negative controls: a glob recipe with files missing is NOT complete"
build_model_dir
rm -rf "$G/tiktoken"
s="$(state vllm/fxg)"
check "tiktoken/* matching nothing: incomplete, 1 of 4 (got: $s)" '[[ "$s" == "incomplete: 1 of 4 recipe files absent" ]]'
build_model_dir
rm -f "$G/model-00002-of-00002.safetensors"
s="$(state vllm/fxg)"
check "a shard the index names is absent (*.safetensors still matches): incomplete (got: $s)" \
  '[[ "$s" == *"absent or short: model-00002-of-00002.safetensors" ]]'
build_model_dir
rm -f "$MD/fxgg/fxgg-00002-of-00002.gguf"
s="$(state llamacpp/fxgg-a)"
check "a GGUF part-set missing a part (*.gguf still matches): incomplete (got: $s)" '[[ "$s" == *"absent or short: fxgg-00002-of-00002.gguf" ]]'
build_model_dir
s="$(state llamacpp/fxgq)"
check "another quant's broken part-set beside it does not count against *Q4*.gguf (got: $s)" '[[ "$s" == complete ]]'
rm -f "$MD/fxgq/fx-Q4-00002-of-00002.gguf"
s="$(state llamacpp/fxgq)"
check "  …its own missing part does (got: $s)" '[[ "$s" == incomplete:* ]]'
build_model_dir
s="$(state vllm/fxst)"
check "a safetensors part-set with no index, 1 of 3 there: incomplete (got: $s)" \
  '[[ "$s" == *"2 file(s)"*"model-00002-of-00003.safetensors, model-00003-of-00003.safetensors" ]]'
s="$(state llamacpp/fxbq)"
check "Q4/*.gguf with part 2 of 2 absent, one dir down: incomplete (got: $s)" '[[ "$s" == *"absent or short: Q4/fx-Q4-00002-of-00002.gguf" ]]'
s="$(state vllm/fxsub)"
check "an index and its shards one dir down, a shard absent: incomplete (got: $s)" \
  '[[ "$s" == *"absent or short: sub/model-00002-of-00002.safetensors" ]]'
mk "$MD/fxst/model-00002-of-00003.safetensors"; mk "$MD/fxst/model-00003-of-00003.safetensors"
mk "$MD/fxbq/Q4/fx-Q4-00002-of-00002.gguf"; mk "$MD/fxsub/sub/model-00002-of-00002.safetensors"
s="$(state vllm/fxst) / $(state llamacpp/fxbq) / $(state vllm/fxsub)"
check "  positive control — the same three, with the missing parts added: complete (got: $s)" \
  '[[ "$s" == "complete / complete / complete" ]]'
build_model_dir
find "$G" -mindepth 1 -maxdepth 1 ! -name .cache ! -name .setup-verified.tsv -exec rm -rf {} +
s="$(state vllm/fxg)"
check "only hf's bookkeeping left: missing (got: $s)" '[[ "$s" == missing ]]'
s="$(MODEL_DIR=/nonexistent PATH="$T/bin:$PATH" bash "$R/scripts/weights.sh" show vllm/fxg --json </dev/null | J 'd["folders"][0]["state"]')"
check "MODEL_DIR=/nonexistent: missing (got: $s)" '[[ "$s" == missing ]]'

echo "== what an entry names"
build_model_dir
plan="$(W remove vllm/fxbr --dry-run --json)"
check "model[1].gguf, which exists as written, names that file only — not model1.gguf (got: $(targets "$MD/fxbr" <<<"$plan"))" \
  '[[ "$(targets "$MD/fxbr" <<<"$plan")" == "model[1].gguf" ]]'
plan="$(W remove vllm/fxts --dry-run --json)"
check "tiktoken/ names everything below it (got: $(targets "$MD/fxts" <<<"$plan"))" \
  '[[ "$(targets "$MD/fxts" <<<"$plan")" == "config.json tiktoken/a.bin tiktoken/sub/b.bin" ]]'
check "  an in-flight match (only hf's .lock of it) has its record planned, as bookkeeping" \
  '[[ "$(J "[t[\"bookkeeping\"] for t in d[\"targets\"] if t[\"path\"].endswith(\"download/tiktoken/c.bin.lock\")]" <<<"$plan")" == "[True]" ]]'
plan="$(W remove vllm/fxall --dry-run --json)"
check "\"*\": every file but setup.sh's marker, which goes only as the emptied folder's bookkeeping" \
  '[[ "$(targets "$MD/fxall" <<<"$plan")" == "a.bin" && "$(J "[t[\"bookkeeping\"] for t in d[\"targets\"] if t[\"path\"].endswith(\".setup-verified.tsv\")]" <<<"$plan")" == "[True]" ]]'
plan="$(W remove llamacpp/fxd --dry-run --json)"
check "a file two of the slug's recipes name (*.gguf and draft.gguf) is planned once (got: $(targets "$MD/fxd" <<<"$plan"))" \
  '[[ "$(J "d[\"exit\"]" <<<"$plan")" == 0 && "$(targets "$MD/fxd" <<<"$plan")" == "draft.gguf model.gguf" ]]'
mk "$MD/fxts/tiktoken/$(printf 'bad\377').bin"
out="$(W remove vllm/fxts --dry-run 2>&1)"; rc=$?
check "a matched file whose name isn't UTF-8: the text dry run prints it escaped (rc=$rc)" \
  '[[ $rc == 0 && "$out" == *"bad\\udcff.bin"* ]]'

echo "== shared: a file another slug's glob needs is refused"
build_model_dir
out="$(W remove llamacpp/fxgg-a --dry-run --json)"; rc=$?
check "removing fxgg-a: rc 3 shared — the deprecated slug on the same *.gguf recipe needs its files" \
  '[[ $rc == 3 && "$(J "[s[\"slug\"] for r in d[\"refusals\"] if r[\"code\"] == \"shared\" for s in r[\"slugs\"]]" <<<"$out")" == *fxgg-old* ]]'
check "  the plan holds both parts and mm/'s file (all match *.gguf), part 2 claimed through the glob alone" \
  '[[ "$(J "\" \".join(sorted(t[\"path\"].split(\"/fxgg/\")[1] for t in d[\"targets\"] if not t[\"bookkeeping\"]))" <<<"$out")" == "fxgg-00001-of-00002.gguf fxgg-00002-of-00002.gguf mm/fxgg-mm.gguf" && "$(J "\" \".join(r[\"message\"].split()[0] for r in d[\"refusals\"])" <<<"$out")" == 3 ]]'
out="$(W remove llamacpp/fxgg-mm --dry-run --json)"; rc=$?
check "removing fxgg-mm: rc 3 shared — its file sits where fxgg-a's *.gguf reaches it (no listing to say otherwise)" \
  '[[ $rc == 3 && "$(J "sorted(s[\"slug\"] for r in d[\"refusals\"] for s in r.get(\"slugs\", []))" <<<"$out")" == *llamacpp/fxgg-a* ]]'
RMY llamacpp/fxgg-mm >/dev/null; rc=$?
check "  remove --yes without --allow-shared: rc 3, nothing deleted" '[[ $rc == 3 && -f "$MD/fxgg/mm/fxgg-mm.gguf" ]]'
RMY llamacpp/fxgg-mm --allow-shared >/dev/null; rc=$?
check "  positive control — --allow-shared: rc 0, the file is gone and the parts beside it stay" \
  '[[ $rc == 0 && ! -e "$MD/fxgg/mm/fxgg-mm.gguf" && -f "$MD/fxgg/fxgg-00001-of-00002.gguf" && -f "$MD/fxgg/fxgg-00002-of-00002.gguf" ]]'

echo "== a glob never widens what a removal may touch"
build_model_dir
check "a glob that leaves its folder (\`..\`): rc 4 escape" '[[ "$(codes llamacpp/fxgdd)" == escape ]]'
RMY llamacpp/fxgdd >/dev/null
check "  and the file it would match survives" '[[ -f "$MD/fxg-outside/victim.gguf" ]]'
mk "$OUT/lf.safetensors" victim; ln -s "$OUT/lf.safetensors" "$G/linked.safetensors"
check "a glob-matched file that is a symlink: rc 4 symlink" '[[ "$(codes vllm/fxg)" == symlink ]]'
RMY vllm/fxg >/dev/null
check "  nothing deleted: the link, its target and the matched weights all survive" \
  '[[ -L "$G/linked.safetensors" && -f "$OUT/lf.safetensors" && -f "$G/config.json" ]]'
rm -f "$G/linked.safetensors"
mk "$OUT/tk/behind.json" victim; ln -s "$OUT/tk" "$G/tk-link"
plan="$(W remove vllm/fxg --dry-run --json)"
check "a dir linked below the folder is not walked: the file behind it is not planned" \
  '[[ "$(J "d[\"exit\"]" <<<"$plan")" == 0 && "$(targets <<<"$plan")" == "$G_FILES" && -f "$OUT/tk/behind.json" ]]'

echo "== a recipe folder linked onto another disk: the patterns match at the target"
build_model_dir
mkdir -p "$T/disk2"; mv "$G" "$T/disk2/fxg"; ln -s "$T/disk2/fxg" "$G"
s="$(state vllm/fxg)"
check "fxg/ → another disk: complete (got: $s)" '[[ "$s" == complete ]]'
plan="$(W remove vllm/fxg --dry-run --json)"
check "  the dry run plans the same eight files, resolved on the other disk" \
  '[[ "$(J "d[\"exit\"]" <<<"$plan")" == 0 && "$(targets <<<"$plan")" == "$G_FILES" && "$(J "all(t[\"resolved\"].startswith(\"$T/disk2/fxg/\") for t in d[\"targets\"])" <<<"$plan")" == True ]]'

echo "== remove --yes: the matched files go, the rest stays"
build_model_dir
RMY vllm/fxg >/dev/null; rc=$?
check "rc 0" '[[ $rc == 0 ]]'
left=""; for f in $G_FILES; do [[ -e "$G/$f" ]] && left+=" $f"; done
check "every matched file is gone (left:${left:- none})" '[[ -z "$left" && ! -e "$G/.cache/huggingface/download/config.json.metadata" ]]'
check "  tiktoken/, emptied, is removed" '[[ ! -e "$G/tiktoken" ]]'
check "  the user's file, setup.sh's marker and hf's trees/ dir survive (the folder is not emptied)" \
  '[[ -f "$G/README.md" && -f "$G/.setup-verified.tsv" && -f "$G/$TREES" ]]'
s="$(state vllm/fxg)"
check "  show now says missing (got: $s)" '[[ "$s" == missing ]]'

# ── the shell readers ────────────────────────────────────────────────────────────
# A cwd where every pattern WOULD expand: an unquoted *.json becomes a.json here.
CWD="$T/cwd"
mkdir -p "$CWD/tiktoken"; : > "$CWD/a.json"; : > "$CWD/b.safetensors"; : > "$CWD/tiktoken/x"
# A stand-in for `hf download`: records its argv, then decides what it would fetch the
# way huggingface_hub's own CLI does. HF_SIM=0.36 is the 0.x argparse CLI (--include
# nargs="*": a repeated flag keeps only its LAST value); otherwise the 1.x one (typer:
# --include repeatable). Either way ONE positional name is fetched as that literal file,
# several are patterns, and --include counts only with no positional name.
cat > "$T/bin/hf" <<'PY'
#!/usr/bin/env python3
import argparse, os, sys
argv = sys.argv[1:]
open(os.environ["HF_ARGV"], "w", encoding="utf-8").write("\n".join(argv) + "\n")
if not argv or argv[0] != "download":
    sys.exit(2)
args, sub = argv[1:], []
if os.environ.get("HF_SIM") == "0.36":
    p = argparse.ArgumentParser()
    p.add_argument("repo_id")
    p.add_argument("filenames", nargs="*")
    p.add_argument("--revision")
    p.add_argument("--include", nargs="*")
    p.add_argument("--exclude", nargs="*")
    p.add_argument("--local-dir")
    a = p.parse_args(args)
    names, include = a.filenames, a.include or []
else:
    takes = {"--revision", "--include", "--exclude", "--local-dir", "--repo-type", "--cache-dir", "--token"}
    pos, include, i = [], [], 0
    while i < len(args):
        if args[i] in takes:
            if args[i] == "--include":
                include.append(args[i + 1])
            i += 2
            continue
        pos.append(args[i])
        i += 1
    names = [n for n in pos[1:] if not n.endswith("/")]
    sub = [n.rstrip("/") + "/**" for n in pos[1:] if n.endswith("/")]
if len(names) == 1 and not sub:
    req = "file " + names[0]
elif not names and not sub:
    req = ("patterns " + " ".join(include)) if include else "everything"
else:
    req = "patterns " + " ".join(names + sub)
open(os.environ["HF_REQ"], "w", encoding="utf-8").write(req + "\n")
PY
chmod +x "$T/bin/hf"
export HF_ARGV="$T/hf.argv" HF_REQ="$T/hf.req"
argv() { tr '\n' ' ' < "$HF_ARGV" | sed 's/ $//'; }
req() { cat "$HF_REQ" 2>/dev/null; }
both() {   # <command>: what hf 0.36 and hf 1.x would fetch for it, "<0.36> | <1.x>"
  local a b
  rm -f "$HF_REQ"; (cd "$CWD" && HF_SIM=0.36 MODEL_DIR="$T/dl" PATH="$T/bin:$PATH" bash -c "$1" >/dev/null 2>&1); a="$(req)"
  rm -f "$HF_REQ"; (cd "$CWD" && HF_SIM=1.x MODEL_DIR="$T/dl" PATH="$T/bin:$PATH" bash -c "$1" >/dev/null 2>&1); b="$(req)"
  echo "$a | $b"
}
ALL4="patterns *.safetensors *.json chat_template.jinja tiktoken/*"

echo "== the stand-in hf reproduces why a repeated --include can't carry the patterns"
r="$(both "hf download fixture/fxg --include '*.safetensors' --include 'tiktoken/*' --local-dir x")"
check "hf 0.36 keeps only the last --include; 1.x keeps both (got: $r)" \
  '[[ "$r" == "patterns tiktoken/* | patterns *.safetensors tiktoken/*" ]]'

echo "== preflight: the printed hf download line"
hint() {   # <WEIGHT_FILES>
  WF="$1" bash -c 'source "$1/scripts/preflight.sh" >/dev/null 2>&1
    WEIGHT_REPO=fixture/fxg WEIGHT_REVISION=abc123 WEIGHT_SUBDIR=fxg WEIGHT_FILES="$WF"
    _preflight_weight_hf_command "\$MODEL_DIR"' _ "$R"
}
h="$(hint '*.safetensors *.json chat_template.jinja tiktoken/*')"
check "several entries, globs among them: every entry a quoted name (got: $h)" \
  "[[ \"\$h\" == \"hf download fixture/fxg '*.safetensors' '*.json' 'chat_template.jinja' 'tiktoken/*' --revision abc123 --local-dir \\\$MODEL_DIR/fxg\" ]]"
r="$(both "$h")"
check "  run from a cwd where they'd expand, hf 0.36 and 1.x both fetch the four patterns (got: $r)" \
  '[[ "$r" == "$ALL4 | $ALL4" ]]'
h="$(hint '*.gguf')"
check "one glob entry: one quoted --include (got: $h)" \
  "[[ \"\$h\" == \"hf download fixture/fxg --include '*.gguf' --revision abc123 --local-dir \\\$MODEL_DIR/fxg\" ]]"
r="$(both "$h")"
check "  hf 0.36 and 1.x both fetch the pattern (got: $r)" '[[ "$r" == "patterns *.gguf | patterns *.gguf" ]]'
h="$(hint 'fx-Q8.gguf')"
check "no glob: the line is unchanged (got: $h)" \
  '[[ "$h" == "hf download fixture/fxg fx-Q8.gguf --revision abc123 --local-dir \$MODEL_DIR/fxg" ]]'
h="$(hint "it's*.gguf")"
r="$(both "$h")"
check "a quote in a pattern survives the quoting (got: $r)" "[[ \"\$r\" == \"patterns it's*.gguf | patterns it's*.gguf\" ]]"

echo "== setup.sh: _hf_download_repo hands hf the patterns"
awk '/^_hf_download_repo\(\) \{/{f=1} f{print} f&&/^\}$/{exit}' "$ROOT/scripts/setup.sh" > "$T/fn.sh"
check "the function is extracted" 'command grep -q "_hf_download_repo()" "$T/fn.sh" && command grep -q "^}$" "$T/fn.sh"'
mkdir -p "$T/root/scripts/lib/profiles"
cat > "$T/root/scripts/lib/profiles/hf_fetch.py" <<'FAKE'
import os, sys
args = sys.argv[1:]
if "--preflight" in args:
    print("transport: " + os.environ["VERDICT"]); sys.exit(0)
open(os.environ["HF_ARGV"], "w", encoding="utf-8").write("\n".join(args) + "\n")
FAKE
dl() {   # <transport verdict> <files> [HF_SIM]
  rm -f "$HF_ARGV" "$HF_REQ"
  (cd "$CWD" && VERDICT="$1" HF_SIM="${3:-1.x}" PATH="$T/bin:$PATH" MODEL_DIR="$T/dl" ROOT_DIR="$T/root" HF_DOWNLOAD_RETRY_SLEEP=0 \
    bash -c 'set -uo pipefail; source "$1"; ensure_hf_cli() { return 0; }; _hf_download_repo fixture/fxg fxg "$2" abc123' \
    _ "$T/fn.sh" "$2" >/dev/null 2>&1)
}
dl classic '*.safetensors *.json chat_template.jinja tiktoken/*' 0.36; a="$(req)"
check "classic path: the patterns, one argument each (got: $(argv))" \
  '[[ "$(argv)" == "download fixture/fxg *.safetensors *.json chat_template.jinja tiktoken/* --revision abc123 --local-dir $T/dl/fxg" ]]'
dl classic '*.safetensors *.json chat_template.jinja tiktoken/*'; b="$(req)"
check "  hf 0.36 and 1.x both fetch the four patterns (got: $a | $b)" '[[ "$a | $b" == "$ALL4 | $ALL4" ]]'
dl classic '*.gguf' 0.36; a="$(req)"
check "classic path, one glob entry: --include (got: $(argv))" \
  '[[ "$(argv)" == "download fixture/fxg --include *.gguf --revision abc123 --local-dir $T/dl/fxg" ]]'
dl classic '*.gguf'; b="$(req)"
check "  hf 0.36 and 1.x both fetch the pattern (got: $a | $b)" '[[ "$a | $b" == "patterns *.gguf | patterns *.gguf" ]]'
dl classic 'fx-Q8.gguf'; b="$(req)"
check "classic path, one literal file: that file, as before (got: $(argv) → $b)" \
  '[[ "$(argv)" == "download fixture/fxg fx-Q8.gguf --revision abc123 --local-dir $T/dl/fxg" && "$b" == "file fx-Q8.gguf" ]]'
dl needs-fallback '*.safetensors *.json chat_template.jinja tiktoken/*'
check "ladder path: the patterns as --include (got: $(argv))" \
  '[[ "$(argv)" == "fixture/fxg --local-dir $T/dl/fxg --revision abc123 --include *.safetensors --include *.json --include chat_template.jinja --include tiktoken/*" ]]'
dl classic ''; b="$(req)"
check "no files: the whole repo, as before (got: $(argv))" \
  '[[ "$(argv)" == "download fixture/fxg --revision abc123 --local-dir $T/dl/fxg" && "$b" == everything ]]'

if [[ $FAIL -ne 0 ]]; then
  echo "test-weights-recipe-globs: FAIL" >&2
  exit 1
fi
echo "test-weights-recipe-globs: ok"
