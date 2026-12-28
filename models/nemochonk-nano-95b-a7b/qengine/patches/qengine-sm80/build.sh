#!/usr/bin/env bash
# Build QEngine's Mistral 5 two-card library (libqmistral5.so, build_mistral5_2) for another GPU arch from the
# source commit the pinned image was built from, in the author's CUDA 13.1.1 build environment (the Flash-Next
# overlay's builder image). The compose mounts the result over /app/build_mistral5_2/libqmistral5.so.
#
# usage: bash build.sh [arch=80] [out=<this dir>/build/sm<arch>-<rev>-p<patch-set hash>]
#   QENGINE_SRC=<checkout>  build from an existing checkout instead of cloning the pinned rev
#   QENGINE_REV=<commit>    source commit (default: the pinned image's revision label)
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ARCH="${1:-80}"
REV="${QENGINE_REV:-6c62e6df7fdcff2eb86e2636c5f5825da7a6deab}"   # QEngine 2.7.1 (ghcr.io/bpx03/qengine:2.7.1-vision)
# the patch set's hash in the folder name: a rebuild never overwrites a library a running server has mapped
PH=""
if ls "$HERE"/patches/*.patch >/dev/null 2>&1; then PH="-p$(cat "$HERE"/patches/*.patch | sha256sum | cut -c1-8)"; fi
OUT="${2:-$HERE/build/sm${ARCH}-${REV:0:8}${PH}}"
IMG=qengine-builder:cuda13.1.1
FN="$HERE/../../../../qwen3.8-flash-next/qengine/patches/qengine-sm80"   # Dockerfile.builder and its source clones

docker image inspect "$IMG" >/dev/null 2>&1 || docker build -t "$IMG" -f "$FN/Dockerfile.builder" "$FN"

SRC="${QENGINE_SRC:-}"
if [ -z "$SRC" ]; then
  SRC="$HERE/build/src-${REV:0:8}"
  [ -d "$FN/build/src-${REV:0:8}/.git" ] && SRC="$FN/build/src-${REV:0:8}"   # reuse the Flash-Next overlay's clone
  if [ ! -d "$SRC/.git" ]; then
    git clone -q https://github.com/bpx03/QEngine.git "$SRC"
  fi
  git -C "$SRC" checkout -q "$REV"
fi
SRC="$(cd "$SRC" && pwd)"
mkdir -p "$OUT"
# upstream's own script (src/models/mistral5/build.sh): NG=2 = the two-card build; ARCHS replaces its "86 + this machine"
docker run --rm -u "$(id -u):$(id -g)" -v "$SRC":/src:ro -v "$HERE":/patch:ro -v "$OUT":/out "$IMG" bash -ec "
  mkdir -p /tmp/s && cp -r /src/src /tmp/s/ && { [ ! -d /src/cmake ] || cp -r /src/cmake /tmp/s/; } && { [ ! -d /src/tests ] || cp -r /src/tests /tmp/s/; }
  cd /tmp/s
  for p in /patch/patches/*.patch; do [ -e \"\$p\" ] && { echo \"apply \$(basename \$p)\"; patch -p1 -s < \"\$p\"; }; done
  cd src/models/mistral5
  NG=2 ARCHS=$ARCH OUT=/tmp/b bash build.sh >/out/build.log 2>&1 || { grep -E -B2 -A5 ' error' /out/build.log | head -40; exit 1; }
  cp /tmp/b/libqmistral5.so /out/ && echo $REV > /out/qe_build.txt" 2>&1 | grep -E '^apply|error' || true
[ -s "$OUT/libqmistral5.so" ] || { echo "build failed: $OUT/build.log" >&2; exit 1; }
echo "built $OUT (sm_$ARCH, source ${REV:0:8}, two cards)"
