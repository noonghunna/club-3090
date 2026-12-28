#!/usr/bin/env bash
# c3-test-tier: catalog
# test-qengine-ds-threads — QEngine's DeepSeek slugs size the CPU lane by the machine.
#
# WHY: the DSV4 engine starts 24 CPU threads whatever the CPU, each pinned to a CPU of its own number. On a
# machine with 16 CPUs, 24 threads then share 16. The slugs pass 24 or half the CPUs, whichever is less: a big
# machine keeps the engine's own number, a small one isn't oversubscribed. For every compose of the model's qengine/ folder, its own
# start script (the part from THREADS on, with nproc and QEngine's entrypoint replaced) must give:
#   1. half the CPUs, never less than 1 nor more than 24;
#   2. THREADS when it is set; a clear stop on a value that isn't a whole number of 1 or more;
#   3. QE_ENGINE_ARGS after ours, all in ONE --engine-args=… argument: the engine takes the last --cpu-threads,
#      and the server's parser would read a separate value that starts with -- as a flag of its own;
#   4. THREADS in `environment:`, or Docker never passes it in.
set -euo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL: test-qengine-ds-threads — $1" >&2; exit 1; }
unset THREADS QE_ENGINE_ARGS

mkdir -p "$T/bin"
printf '#!/usr/bin/env bash\necho "$FAKE_CPUS"\n' > "$T/bin/nproc"
printf '#!/usr/bin/env bash\necho "$#|$*"\n' > "$T/bin/qengine-entrypoint"
chmod +x "$T/bin/nproc" "$T/bin/qengine-entrypoint"

mapfile -t COMPOSES < <(find models/deepseek-v4.1-flash-1214/qengine/compose -name '*.yml' | sort)
[[ ${#COMPOSES[@]} -ge 2 ]] || fail "found ${#COMPOSES[@]} composes: the search is wrong, not the tree"
for c in "${COMPOSES[@]}"; do
  python3 - "$c" "$T" <<'PY' || fail "$c: see above"
import sys, yaml
svc = next(iter(yaml.safe_load(open(sys.argv[1], encoding="utf-8"))["services"].values()))
if "THREADS" not in svc["environment"]:
    sys.exit("THREADS is not in environment:, so Docker never passes it in")
s = svc["entrypoint"][2].replace("$$", "$")
at, ep = s.find("# THREADS (our knob)"), "/usr/local/bin/qengine-entrypoint"
if at < 0 or s.count(ep) != 1:
    sys.exit("could not cut the THREADS part out of the start script")
open(sys.argv[2] + "/ep.sh", "w").write("set -euo pipefail\n" + s[at:].replace(ep, "qengine-entrypoint"))
PY
  args() { env PATH="$T/bin:$PATH" "$@" bash "$T/ep.sh" 2>"$T/err"; }
  for pair in 1:1 2:1 3:1 16:8 32:16 48:24 128:24; do
    got="$(args FAKE_CPUS="${pair%:*}")" || fail "$c: ${pair%:*} CPUs: $(cat "$T/err")"
    [[ "$got" == "1|--engine-args=--cpu-threads ${pair#*:}" ]] || fail "$c: ${pair%:*} CPUs gave: $got"
  done
  got="$(args FAKE_CPUS=32 THREADS=20)"; [[ "$got" == "1|--engine-args=--cpu-threads 20" ]] || fail "$c: THREADS=20 gave: $got"
  got="$(args FAKE_CPUS=32 QE_ENGINE_ARGS='--cpu-threads 24 --reserve-gb 1.0')"
  [[ "$got" == "1|--engine-args=--cpu-threads 16 --cpu-threads 24 --reserve-gb 1.0" ]] || fail "$c: QE_ENGINE_ARGS gave: $got"
  for v in 0 -4 four 1.5; do
    ! args FAKE_CPUS=32 THREADS="$v" >/dev/null || fail "$c: THREADS=$v was accepted"
    command grep -q "THREADS='$v'" "$T/err" || fail "$c: THREADS=$v: the message doesn't name it: $(cat "$T/err")"
  done
done
echo "test-qengine-ds-threads: ok (${#COMPOSES[@]} composes: half the CPUs, 1 to 24; THREADS and QE_ENGINE_ARGS win; bad values refused)"
