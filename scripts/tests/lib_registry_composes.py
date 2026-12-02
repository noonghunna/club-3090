"""The composes a guard covers, picked from the curated registry by engine KIND (and model), never by directory.

A helper, not a test module (test-pytest-modules.sh runs only test_*.py). Guards that globbed
models/*/vllm/compose/ skipped every vLLM-family compose kept under a derivative engine directory
(vllm-inkling, vllm-lmcache, vllm-hyperqwen, bucko-vllm): the directory names the engine profile,
while scripts/lib/engine-kind.sh, the one classifier, names the family.

The curated registry, not the local layer: a rig's gitignored profiles-local must not decide whether
the suite is green. test-compose-registry-disk fails on a non-archive compose that is on disk but not
registered, so a new compose cannot fall outside this list unnoticed. _archive composes are skipped.

    python3 scripts/tests/lib_registry_composes.py --kind vllm [--model M ...]

prints one repo-relative compose path per line, sorted and unique, and exits 1 when nothing matches
(a consumer must still assert the count it received: a crash also prints nothing).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.lib.profiles import compose_registry as cr  # noqa: E402
from scripts.lib.profiles.launch_knobs_check import engine_kinds  # noqa: E402


def registry_composes(kind: str, models: set[str] | None = None, root: Path = ROOT) -> list[str]:
    """Repo-relative compose paths of every curated entry whose engine is of `kind` (and whose
    model is in `models`, when given). Every status counts: a deprecated compose is still on disk.
    `root` only chooses which checkout's scripts/lib/engine-kind.sh classifies the engines; the
    registry is always the one imported from this checkout."""
    reg = cr.COMPOSE_REGISTRY
    kinds = engine_kinds(root, (e["engine"] for e in reg.values()))
    out = set()
    for e in reg.values():
        if kinds[e["engine"]] != kind:
            continue
        if models is not None and e["model"] not in models:
            continue
        cp = e["compose_path"]
        if "_archive" in cp.split("/"):
            continue
        out.add(cp)
    return sorted(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kind", required=True, help="engine family, as engine-kind.sh prints it (vllm, sglang, ...)")
    ap.add_argument("--model", action="append", help="registry model id; repeat for several")
    args = ap.parse_args(argv)
    paths = registry_composes(args.kind, set(args.model) if args.model else None)
    for p in paths:
        print(p)
    return 0 if paths else 1


if __name__ == "__main__":
    sys.exit(main())
