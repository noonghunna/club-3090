#!/usr/bin/env bash
# c3-test-tier: catalog
set -euo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)

# Force Python's UTF-8 mode (PEP 540) for every python3 this script runs.
# Repo sources are full of unicode (— × → ⚠), and without this a rig on a real
# non-UTF-8 locale (de_DE.iso88591 and friends) decodes reads, stdout AND argv
# with the locale codec, which crashes the launcher/emit paths (#779). Python
# already auto-enables UTF-8 mode for the C/POSIX locale, so this covers the
# case it does NOT: a genuine non-UTF-8, non-C locale. Exported, so child
# processes and nested scripts inherit it. Guarded by test-locale-utf8.sh.
export PYTHONUTF8="${PYTHONUTF8:-1}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

python3 - <<'PY'
from __future__ import annotations

import os
import re
from pathlib import Path

import yaml

root = Path.cwd().resolve()
compose_files = sorted(Path("models").glob("*/*/compose/*/*/*.yml"))
failures: list[str] = []

ENV_DEFAULT = re.compile(r"^\$\{[^}:]+:-(.+)\}$")
# One ${VAR:-default} with no ${ inside its default: the innermost of a nested one.
INNER_DEFAULT = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*:-([^${}]*)\}")

def interpolate_unset(source: str) -> str:
    """What a raw `docker compose up` with none of the variables set mounts: every
    ${VAR:-default} replaced by its default, innermost first. #1466 phase 4 made the
    shared-dir mounts nested and suffixed —
        ${CLUB3090_ENGINE_CACHE_DIR:-../../../cache}/triton
        ${KV_OFFLOAD_DIR:-${CLUB3090_DATA_DIR:-../../../../../..}/kv-offload}
    — and the whole-string pattern above skipped both, so their in-repo fallbacks
    (the raw-compose path) went unchecked."""
    prev = None
    while prev != source:
        prev, source = source, INNER_DEFAULT.sub(lambda m: m.group(1), source)
    return source

def host_source(source: str) -> str | None:
    if "${" in source:
        resolved = interpolate_unset(source)
        # A variable without a default (${MODEL_DIR}) has nothing in-repo to check.
        return resolved if resolved and "${" not in resolved else None
    if source.startswith("/") or source.startswith("~"):
        return None
    if not source.startswith("."):
        return None
    return source

def split_volume(value: str) -> tuple[str, str | None]:
    # Compose short-form host paths in this repo do not contain ':' except as
    # the source/target separator — and inside ${VAR:-default}, where a plain
    # split(":") cut the source at the ':-' and every such mount was skipped
    # unchecked (#1466 phase 4). Preserve the first two fields and ignore ro/rw.
    parts, cur, depth, i = [], "", 0, 0
    while i < len(value):
        if value.startswith("${", i):
            depth, cur, i = depth + 1, cur + "${", i + 2
            continue
        ch = value[i]
        if ch == "}" and depth:
            depth -= 1
        if ch == ":" and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
        i += 1
    parts.append(cur)
    if len(parts) < 2:
        return value, None
    return parts[0], parts[1]

def check(cond: bool, msg: str) -> None:
    if cond:
        print(f"PASS: {msg}")
    else:
        print(f"FAIL: {msg}")
        failures.append(msg)

for compose in compose_files:
    data = yaml.safe_load(compose.read_text()) or {}
    base = compose.parent.resolve()
    services = data.get("services", {}) or {}
    for service_name, service in sorted(services.items()):
        for volume in service.get("volumes", []) or []:
            if isinstance(volume, str):
                raw_source, target = split_volume(volume)
                source = host_source(raw_source)
            elif isinstance(volume, dict):
                raw_source = str(volume.get("source", ""))
                target = str(volume.get("target", ""))
                source = host_source(raw_source)
            else:
                continue
            if source is None:
                continue
            raw_path = base / source
            lexical = Path(os.path.abspath(raw_path))
            resolved = raw_path.resolve()
            label = f"{compose}:{service_name}:{target or raw_source}"
            check(str(lexical).startswith(str(root)), f"{label}: resolves inside repo")
            if "models-cache" in resolved.parts:
                check(resolved == root / "models-cache" or root / "models-cache" in resolved.parents, f"{label}: models-cache points at repo root")
            elif "cache" in resolved.parts:
                cache_idx = resolved.parts.index("cache")
                cache_root = Path(*resolved.parts[:cache_idx + 1])
                check(cache_root.exists(), f"{label}: cache root exists")
            elif "patches" in resolved.parts and "genesis" in resolved.parts:
                patches_idx = resolved.parts.index("patches")
                patches_root = Path(*resolved.parts[:patches_idx + 1])
                check(patches_root.exists(), f"{label}: patches root exists")
            else:
                check(resolved.exists(), f"{label}: source exists")

if failures:
    raise SystemExit(f"{len(failures)} mount-resolution checks failed")
PY

echo "test-compose-mounts-resolve: ok"
