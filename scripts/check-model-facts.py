#!/usr/bin/env python3
"""Compare a model profile's architecture dims with its config.json.

    python3 scripts/check-model-facts.py --model qwen3.8-27b            # network
    python3 scripts/check-model-facts.py --model qwen3.8-27b --strict   # unchecked = fail
    python3 scripts/check-model-facts.py --profile <file.yml> --config-json <config.json>
    python3 scripts/check-model-facts.py --check-allowlist              # offline

Exit 0 when every compared field agrees (or carries an override with a reason);
1 on a mismatch, a stale override, an invalid profile, a declared facts_source
that can't be read, or (with --strict) no readable config.json for a profile
off the GGUF-only allowlist; 3 when the facts stay unverified (HF unreachable,
an allowlisted GGUF-only profile) — a warning, never a pass; 2 on usage errors.
The logic lives in scripts/lib/profiles/model_facts.py; see its docstring.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.lib.profiles import model_facts  # noqa: E402

if __name__ == "__main__":
    sys.exit(model_facts.main())
