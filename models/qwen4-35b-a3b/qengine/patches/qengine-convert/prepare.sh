#!/usr/bin/env bash
# prepare.sh: build QEngine's layout of one of our AutoRound Qwen4-35B-A3B exports, once:
# wasifb/Qwen4-35B-A3B-AutoRound-W4A16 (the qengine/qwen4-35b-a3b-*-autoround composes) or
# wasifb/ThinkingCap-Qwen4-35B-A3B-AutoRound-W4A16 (qengine/thinkingcap-qwen4-35b-a3b-*). The composes run it inside
# the QEngine image before the server.
#
#   QE_CONVERT_SRC   the AutoRound export as downloaded (read-only; default /app/models/autoround)
#   QE_TOKEN_RANK    QEngine's MTP draft vocabulary (default: token_rank.bin in QE_MODEL, which setup.sh downloads
#                    there as the autoround-int4-fp8ple-qengine weights companion; QEngine's image doesn't ship it)
#   QE_MODEL         the folder QEngine serves, written here (default /app/models/Qwen4-35B-A3B-QE)
#   QE_RECONVERT=1   convert again even when the folder is current
#   QE_CHECKPOINT_ID the export's Hugging Face id, written to the converted config.json as qengine_checkpoint (the
#                    identity QEngine's steering vectors match) and named in the fix hints (default
#                    wasifb/Qwen4-35B-A3B-AutoRound-W4A16; the ThinkingCap-Qwen4 composes set theirs)
#
# The folder is current when its marker names this converter and the source's index, config and MTP layer
# (model_extra_tensors.safetensors): a later start skips straight to the server. The MTP file is hashed because an
# MTP-only update (Qwen's of 2026-12-07, wasifb/Qwen4-35B-A3B-AutoRound-W4A16 @94890df0) changes neither the index
# nor the config, and is the same size; the other shards are identified by the index. The converter is QEngine v1.7.3's tools/ with
# bpx03/QEngine#76 (README.md here). It reads every tensor, keeps every INT4 code as it is,
# builds the INT8 n-gram table from the export's FP8 table, and keeps PLE k/v BF16 (INT8 at
# load). Only the shared expert is RTN-quantized to INT4, the converter's default: QEngine
# 1.7.3 refuses a BF16 shared expert next to INT4 experts.
set -euo pipefail
SRC="${QE_CONVERT_SRC:-/app/models/autoround}"
DST="${QE_MODEL:-/app/models/Qwen4-35B-A3B-QE}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RANK="${QE_TOKEN_RANK:-$DST/token_rank.bin}"
CKPT="${QE_CHECKPOINT_ID:-wasifb/Qwen4-35B-A3B-AutoRound-W4A16}"
TOOL_ID="QEngine v1.7.3 tools + bpx03/QEngine#76 @fa36a177"

# With neither model folder mounted, this is scripts/check-patches-on-image.py checking the vendored tools against a
# QEngine image (no weights, no GPU, no network): import them with the image's python and run both tools' --help. A
# real start always mounts both folders (the compose, and preflight requires them to exist).
if [ ! -e "$SRC" ] && [ ! -e "$DST" ]; then
  python3 - "$HERE/tools" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import numpy, torch  # noqa: F401  (the converter's dependencies, from the image)
from qformats import families, sources, st, targets  # noqa: F401
print(f"[prepare] tools import on this image (numpy {numpy.__version__}, torch {torch.__version__})", file=sys.stderr)
PY
  python3 "$HERE/tools/convert_flash_next.py" --help >/dev/null
  python3 "$HERE/tools/convert_ngram_fp8.py" --help >/dev/null
  echo "[prepare] no model folders mounted: tool check only, both tools run on this image ($TOOL_ID)" >&2
  exit 0
fi

for f in config.json model.safetensors.index.json quantization_config.json \
         tokenizer-compat/tokenizer.json tokenizer-compat/chat_template.jinja tokenizer-compat/tokenizer_config.json; do
  if [ ! -f "$SRC/$f" ]; then
    echo "[prepare] the AutoRound export is incomplete: $SRC/$f is missing." >&2
    echo "[prepare] Fix: bash scripts/setup.sh <this slug> (downloads $CKPT)." >&2
    exit 1
  fi
done
if [ ! -f "$RANK" ]; then
  echo "[prepare] QEngine's MTP draft vocabulary is missing: $RANK (the autoround-int4-fp8ple-qengine weights companion)." >&2
  echo "[prepare] Fix: bash scripts/setup.sh <this slug> (1 MB from bpx03/Qwen4-35B-A3B-INT4-DenseINT8-QEngine)." >&2
  exit 1
fi
src_id="$(cat "$SRC/model.safetensors.index.json" "$SRC/config.json" "$SRC/model_extra_tensors.safetensors" \
  | sha256sum | cut -c1-16)"
want="$TOOL_ID · source $src_id"
mark="$DST/.club3090-prepared"
if [ "${QE_RECONVERT:-0}" != 1 ] && [ -f "$mark" ] && [ "$(cat "$mark")" = "$want" ]; then
  echo "[prepare] $DST is current ($want)" >&2
  exit 0
fi

# The converter needs PyTorch, which QEngine's :<release>-vision image has and its text image (:<release>) doesn't
# (#2275). Check before anything is removed or written: without it the folder's files are deleted, the 20.8 GB n-gram
# step runs, and only then does the layer step die on a bare `import torch` that names no image. A folder
# converted once is current, so the text image can serve it (with VISION=0) without reaching this check.
if ! python3 -c 'import importlib.util, sys; sys.exit(importlib.util.find_spec("torch") is None)'; then
  echo "[prepare] converting the AutoRound export needs PyTorch, and this image has none (QEngine's text image ships without it)." >&2
  echo "[prepare] Fix: the :<release>-vision image the slug pins (engines/qengine.yml), e.g. unset QENGINE_IMAGE; once converted, the folder serves on either image." >&2
  exit 1
fi

# The folder is this slug's own: group-writable, so the user can remove it without root.
chgrp "$(id -g)" "$DST" 2>/dev/null || true
chmod 2775 "$DST" 2>/dev/null || true
# About 40 GB is written (the 20.8 GB n-gram table and the layers); an earlier conversion's files are replaced.
need_kb=$((42 * 1024 * 1024))
have_kb=$(( $(df -Pk "$DST" | awk 'NR == 2 {print $4}') + $(du -sk "$DST" | cut -f1) ))
if [ "$have_kb" -lt "$need_kb" ]; then
  echo "[prepare] converting needs about 42 GB where $DST lives; $((have_kb / 1024 / 1024)) GB are free." >&2
  echo "[prepare] Fix: free disk space under MODEL_DIR, then start again." >&2
  exit 1
fi
# Only the converter's own files are removed: the engine opens every .safetensors in this folder.
# token_rank.bin is setup.sh's download, kept; the converter copies it only into a folder without one.
find "$DST" -mindepth 1 -maxdepth 1 -type f \( -name '*.safetensors' -o -name '*.json' -o -name '*.jinja' \
  -o -name '.club3090-prepared' \) -delete
other="$(find "$DST" -mindepth 1 -maxdepth 1 ! -name '.*' ! -name token_rank.bin | head -3)"
if [ -n "$other" ]; then
  echo "[prepare] $DST holds files this converter didn't write (e.g. $other)." >&2
  echo "[prepare] Fix: the folder is this slug's own; move those files elsewhere and start again." >&2
  exit 1
fi

echo "[prepare] converting $SRC for QEngine into $DST ($want); about 2 minutes, once" >&2
t0=$(date +%s)
python3 "$HERE/tools/convert_ngram_fp8.py" --model "$SRC" --out "$DST/ngram_int8.safetensors" \
  --workers "${QE_CONVERT_WORKERS:-8}" >&2
QE_NGRAM_EXTERNAL=1 python3 "$HERE/tools/convert_flash_next.py" --src "$SRC" --dst "$DST" \
  --workers "${QE_CONVERT_WORKERS:-4}" --mtp-int4 --keep-bf16 ple.key_proj,ple.value_proj \
  --token-rank "$RANK" --checkpoint-id "$CKPT" >&2
# Every sampled INT4 matrix (trunk and MTP experts) must have come through bit for bit.
python3 - "$DST/convert_report.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
bad = [L for L, s in r.get("layers", {}).items() if s.get("experts_bitexact") is not True]
if r.get("mtp", {}).get("mtp.experts_bitexact") is not True:
    bad.append("mtp")
if len(r.get("layers", {})) != 40 or bad:
    sys.exit(f"[prepare] the conversion check failed: {len(r.get('layers', {}))} layers, not bit-exact: {bad}")
print("[prepare] 40 layers + MTP: sampled INT4 matrices bit-exact", file=sys.stderr)
PY
echo "$want" > "$mark"
echo "[prepare] done in $(( $(date +%s) - t0 )) s" >&2
