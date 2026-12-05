#!/usr/bin/env bash
# c3-test-tier: unit
# #319: weights-fetch schema should support an optional `revision:` pin
# (commit SHA / tag) per weights variant, round-tripping through weights.py as
# WEIGHT_REVISION. Unset must stay empty (track HEAD = today's behavior).
#
# In-process: imports weights.py and points PROFILE_ROOT at a throwaway fixture
# tree, so no real model entry is touched and the tracked models/ dir is never
# written to.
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

python3 - "$ROOT_DIR" <<'PY'
from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

root = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location(
    "weights", root / "scripts" / "lib" / "profiles" / "weights.py"
)
weights = importlib.util.module_from_spec(spec)
spec.loader.exec_module(weights)

FIXTURE = """\
schema_version: 1
id: revfixture
display_name: Revision Fixture
weights:
  pinned:
    local_subdir: revfixture-pinned
    hf_repo: example/Repo
    revision: 65f69c7abc1234
    engine: vllm
    kind: main
  floating:
    local_subdir: revfixture-floating
    hf_repo: example/Repo
    engine: vllm
    kind: main
"""

failures = []
with tempfile.TemporaryDirectory() as tmp:
    # The fixture sits at the real depth, <repo>/scripts/lib/profiles: weights.py takes the
    # repo root as PROFILE_ROOT.parents[2] to find local extensions (#1562). A shallow
    # PROFILE_ROOT has no parents[2] (#1604), and a deep TMPDIR would point the extension
    # scan at an unrelated directory above the fixture. Here it scans <tmp>, which has none.
    profile_root = Path(tmp) / "scripts" / "lib" / "profiles"
    models = profile_root / "models"
    models.mkdir(parents=True)
    (models / "revfixture.yml").write_text(FIXTURE, encoding="utf-8")
    weights.PROFILE_ROOT = profile_root
    assert weights.PROFILE_ROOT.parents[2] == Path(tmp)

    pinned = weights._recipe("revfixture", "pinned")
    if pinned.get("WEIGHT_REVISION") != "65f69c7abc1234":
        failures.append(
            f"pinned: WEIGHT_REVISION got {pinned.get('WEIGHT_REVISION')!r} "
            f"expected '65f69c7abc1234'"
        )

    floating = weights._recipe("revfixture", "floating")
    if floating.get("WEIGHT_REVISION") != "":
        failures.append(
            f"floating: WEIGHT_REVISION got {floating.get('WEIGHT_REVISION')!r} "
            f"expected '' (unset = track HEAD)"
        )

if failures:
    print("ASSERTION FAILED:", file=sys.stderr)
    for f in failures:
        print(f"  {f}", file=sys.stderr)
    sys.exit(1)

print("OK: weights.py round-trips optional revision: as WEIGHT_REVISION")
PY
