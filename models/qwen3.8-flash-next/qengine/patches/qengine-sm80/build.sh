#!/usr/bin/env bash
# Build QEngine's CUDA libraries (libqflash.so, libqengine.so, flash_run) for another GPU
# arch from the source commit the pinned image was built from, in the author's CUDA 13.1.1
# build environment. The compose mounts the result over /app/build in the author's image.
#
# usage: bash build.sh [arch=80] [out=<this dir>/build/sm<arch>-<rev>]
#   QENGINE_SRC=<checkout>  build from an existing checkout instead of cloning the pinned rev
#   QENGINE_REV=<commit>    source commit (default: the pinned image's revision label)
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ARCH="${1:-80}"
REV="${QENGINE_REV:-6c62e6df7fdcff2eb86e2636c5f5825da7a6deab}"   # QEngine 2.7.1 (ghcr.io/bpx03/qengine:2.7.1-vision)
# the patch set's hash in the folder name: a rebuild never overwrites libraries a running server has mapped
PH=""
if ls "$HERE"/patches/*.patch >/dev/null 2>&1; then PH="-p$(cat "$HERE"/patches/*.patch | sha256sum | cut -c1-8)"; fi
OUT="${2:-$HERE/build/sm${ARCH}-${REV:0:8}${PH}}"
IMG=qengine-builder:cuda13.1.1

docker image inspect "$IMG" >/dev/null 2>&1 || docker build -t "$IMG" -f "$HERE/Dockerfile.builder" "$HERE"

SRC="${QENGINE_SRC:-}"
if [ -z "$SRC" ]; then
  SRC="$HERE/build/src-${REV:0:8}"
  if [ ! -d "$SRC/.git" ]; then
    git clone -q https://github.com/bpx03/QEngine.git "$SRC"
  fi
  git -C "$SRC" checkout -q "$REV"
fi
SRC="$(cd "$SRC" && pwd)"
# local source patches (patches/*.patch next to this script), applied to a copy
mkdir -p "$OUT"
docker run --rm -u "$(id -u):$(id -g)" -v "$SRC":/src:ro -v "$HERE":/patch:ro -v "$OUT":/out "$IMG" bash -ec "
  mkdir -p /tmp/s && cp -r /src/CMakeLists.txt /src/src /src/server /tmp/s/
  cd /tmp/s
  for p in /patch/patches/*.patch; do [ -e \"\$p\" ] && { echo \"apply \$(basename \$p)\"; patch -p1 -s < \"\$p\"; }; done
  # up to 1.3.3 CMakeLists.txt overwrote the arch; since 1.3.4 -DCMAKE_CUDA_ARCHITECTURES is honoured
  sed -i 's/set(CMAKE_CUDA_ARCHITECTURES 86)/set(CMAKE_CUDA_ARCHITECTURES $ARCH)/' CMakeLists.txt
  cmake -S . -B /tmp/b -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=$ARCH -DQE_GIT_HASH=$REV >/dev/null
  # only the libraries the overlay mounts (2.x also builds the Qwen4, Inkling and GLM engines, not served here)
  cmake --build /tmp/b -j\$(nproc) --target qflash qengine flash_run >/out/build.log 2>&1 || { grep -E -A3 'error|FAILED' /out/build.log | grep -v -E 'warning|snprintf' | head -40; exit 1; }
  cp /tmp/b/libqflash.so /tmp/b/libqengine.so /tmp/b/flash_run /out/"
echo "built $OUT (sm_$ARCH, source ${REV:0:8})"
