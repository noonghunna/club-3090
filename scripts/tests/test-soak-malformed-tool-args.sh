#!/usr/bin/env bash
# c3-test-tier: unit
# test-soak-malformed-tool-args — malformed tool_call arguments must not poison
# continuous-mode conversation history (club-3090#1195).
#
# When a model emits invalid JSON in tool_calls[].function.arguments (truncated
# object, unescaped quote, or empty string), upstream llama.cpp's
# workaround::func_args_not_string() throws HTTP 500 when that assistant turn is
# replayed on the next turn. Every subsequent turn in the session then fails
# until the poisoned message leaves context.
set -euo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config
export PYTHONUTF8="${PYTHONUTF8:-1}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

python3 - <<'PY'
import importlib.util
import json
import pathlib
import tempfile

helper_path = pathlib.Path("scripts/soak-helper.py")
spec = importlib.util.spec_from_file_location("soak_helper", helper_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def run_ingest(arguments):
    with tempfile.TemporaryDirectory() as tmp:
        state_path = pathlib.Path(tmp) / "state.json"
        metrics_path = pathlib.Path(tmp) / "metrics.json"
        state = mod.continuous_initial_state(1)
        state["messages"].append({"role": "user", "content": "Check weather in Paris"})
        state_path.write_text(json.dumps(state))
        metrics = {
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": arguments},
                }
            ],
        }
        metrics_path.write_text(json.dumps(metrics))
        mod.cmd_ingest(str(state_path), str(metrics_path), 1)
        return json.loads(state_path.read_text())


# 1. Valid JSON passes through verbatim without incrementing malformed counter.
valid_args = '{"location": "Paris"}'
state_valid = run_ingest(valid_args)
stored_valid = state_valid["messages"][-2]["tool_calls"][0]["function"]["arguments"]
assert stored_valid == valid_args, f"valid args altered: {stored_valid!r}"
assert state_valid.get("malformed_tool_call_args", 0) == 0

# 2. Malformed JSON payloads matching club-3090#1195 reproduction table must be
#    stored as valid JSON while preserving the raw text and counting the fault.
bad_cases = [
    '{"location": "Paris", "note": "unterminated',
    '{"location": "Paris", "note": "truncated',
    "",
]
for raw in bad_cases:
    state_bad = run_ingest(raw)
    stored = state_bad["messages"][-2]["tool_calls"][0]["function"]["arguments"]
    parsed = json.loads(stored)
    assert parsed.get("_malformed_arguments") == raw, (
        f"raw malformed args not preserved for {raw!r}: {stored!r}"
    )
    assert state_bad.get("malformed_tool_call_args") == 1, (
        f"malformed counter not incremented for {raw!r}: {state_bad.get('malformed_tool_call_args')!r}"
    )

print("PASS: test-soak-malformed-tool-args")
PY
