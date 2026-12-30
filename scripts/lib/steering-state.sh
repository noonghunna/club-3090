# shellcheck shell=bash
# steering-state.sh — is the server under test steered (docs/engines/QENGINE.md → Activation steering)?
#
#   steering_served <url> [<extra-body JSON>] [<model>]   the vector the run's requests use, or nothing
#   steering_note   <prefix> <vector>           one line saying so, or nothing
#
# A steered run doesn't measure the catalogued model, so every test script says it is one, and
# none of its numbers become a measurement record (measurement_record.py asks again itself), a
# baseline or a BENCHMARKS.md row. The answer comes from the running engine (GET /v1/steering),
# never from a setting: the setting may have changed since the launch. Nothing on every other
# engine, and on a server that doesn't answer.
export PYTHONUTF8="${PYTHONUTF8:-1}"
_STEERING_LIB="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

steering_served() {
  python3 "${_STEERING_LIB}/steering.py" served "$1" ${2:+--extra-body "$2"} ${3:+--model "$3"} 2>/dev/null || true
}

steering_note() {
  [[ -n "$2" ]] || return 0
  echo "${1}steering: ${2} is ON for this run's requests. These results are the steered model's: no measurement record, baseline or BENCHMARKS.md row."
}
