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
#    The last five parse in Python, but llama.cpp refuses NaN / Infinity (500), and
#    GLM-5.3-Flash's template refuses anything that isn't an object (400).
bad_cases = [
    '{"location": "Paris", "note": "unterminated',
    '{"location": "Paris", "note": "truncated',
    "",
    '{"days": NaN}',
    '{"days": -Infinity}',
    '"Paris"',
    '["Paris"]',
    "null",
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

PY

# 3. The fault stays visible. The replay above hides it from the engine, so the soak's
#    own results must name it: a whole run against the stub, no GPU, no engine.
# shellcheck source=fixtures/soak-harness/soak-env.sh
source "${ROOT_DIR}/scripts/tests/fixtures/soak-harness/soak-env.sh"
fail() { echo "FAIL: $1" >&2; exit 1; }
soak_env_init
trap soak_env_cleanup EXIT
export SOAK_SESSIONS=1 SOAK_TURNS=5

printf 'whole:20000\nbrokencall:20000\nwhole:20000\n' > "${SOAK_ENV_DIR}/broken.plan"
soak_stub_start "${SOAK_ENV_DIR}/broken.plan"
soak_run "$ROOT_DIR" "${SOAK_ENV_DIR}/broken" SOAK_MODE=continuous
soak_stub_stop
summary="$(cat "${SOAK_ENV_DIR}/broken/summary.md")"
[[ "$SOAK_RC" -eq 0 ]] || fail "a broken tool call is a warning, not a failure: rc $SOAK_RC"
[[ "$summary" == *"1 tool call(s) in 1 of 5 turn(s) had arguments that aren't a JSON object (s1 t2)"* ]] \
  || fail "the summary doesn't name the broken call: $summary"
[[ "$SOAK_OUT" == *"broken_tool_calls    1 in 1 / 5 turns"* ]] || fail "the console doesn't show the broken call"
# What turn 3 sent back to the engine is an object again.
python3 - "${SOAK_ENV_DIR}/broken" <<'PY'
import json, pathlib, sys
req = json.loads(next(pathlib.Path(sys.argv[1]).rglob("s1-t3.json")).read_text(encoding="utf-8"))
args = [json.loads(c["function"]["arguments"]) for m in req["messages"] for c in m.get("tool_calls") or []]
assert len(args) == 2 and all(isinstance(a, dict) for a in args), args
assert "_malformed_arguments" in args[1] and "_malformed_arguments" not in args[0], args
PY

# Control: the same run with whole calls only says nothing about broken ones.
printf 'whole:20000\n' > "${SOAK_ENV_DIR}/clean.plan"
soak_stub_start "${SOAK_ENV_DIR}/clean.plan"
soak_run "$ROOT_DIR" "${SOAK_ENV_DIR}/clean" SOAK_MODE=continuous
soak_stub_stop
[[ "$SOAK_RC" -eq 0 ]] || fail "clean run: rc $SOAK_RC"
[[ "$SOAK_OUT$(cat "${SOAK_ENV_DIR}/clean/summary.md")" != *"broken_tool_calls"* ]] || fail "clean run reports a broken call"
[[ "$(cat "${SOAK_ENV_DIR}/clean/summary.md")" != *"JSON object"* ]] || fail "clean run warns about a broken call"

echo "PASS: test-soak-malformed-tool-args"
