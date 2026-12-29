#!/usr/bin/env bash
# c3-test-tier: catalog
# test-registry-compose-defaults — the registry's max_num_seqs / mem_util / max_ctx / default_port must match the compose defaults they describe.
#
# WHY THIS TEST EXISTS
# --------------------
# The registry repeats two numbers that really live in each compose: the concurrency cap
# (vLLM --max-num-seqs, SGLang --max-running-requests) and the memory fraction (vLLM
# --gpu-memory-utilization, SGLang --mem-fraction-static). Nothing kept them in step, and on
# 2026-09-25 twenty entries had drifted: all 18 Qwen3.8 / ThinkingCap SGLang dual-fast + multi4/multi8
# slugs still said max_num_seqs 1 after the composes moved to 2 (2026-09-15), the dual-fast pair said
# mem_util 0.9 after 0.95, and two vLLM slugs kept a mem_util their compose had since derated. Tools
# that read the registry (c3, kv-calc) then describe a config the compose does not boot.
# The compose is what runs, so it is the source of truth here; fix the registry, not the compose.
#
# max_ctx (#2054) is the third number, checked on every engine: the card pages and c3 show it, and a
# context change made on one side only ships one context while documenting another. Until 2026-11-16
# only the generated slug tables noticed (test-docs-slug-tables), and only by accident. It is read from
# whichever context flag or env default the compose sets; deprecated slugs are skipped (nothing boots
# them, and three retired ik-llama slugs disagree), and a compose whose context isn't a plain or
# defaulted literal is counted as not statically resolvable.
#
# default_port is the fourth, on every slug. switch.sh waits on the registry's port, so a compose that publishes
# another one boots, serves, and is reported as failed after ten minutes. vllm/gemma-12b-qat-w4a16-single shipped
# that way until 2026-12-29: copied from its INT8 sibling, it still published the sibling's 8038.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1

python3 - <<'PY'
import re, sys
sys.path.insert(0, ".")
from scripts.lib.profiles import compose_registry as cr

from pathlib import Path
from scripts.lib.profiles.launch_knobs_check import engine_kinds

FLAGS = {  # engine kind (scripts/lib/engine-kind.sh) -> (concurrency flag, memory flag)
    "vllm": ("--max-num-seqs", "--gpu-memory-utilization"),
    "sglang": ("--max-running-requests", "--mem-fraction-static"),
}
VALUE = r'"?\$*\{?(?:[A-Z_]+:-)?([0-9.]+)\}?"?'  # \$* also reads a runtime-deferred $${V:-X}

def flag_default(txt, flag):
    """The default a compose boots with for `flag`: inline (`flag X` / `flag=X` / `flag "${V:-X}"`) or the
    next YAML list item (`- flag` then `- "${V:-X}"`). None if absent or not a plain/defaulted value.
    Comment lines are left out, as in ctx_defaults: a header that quotes the flag would make it AMBIGUOUS."""
    f = re.escape(flag)
    body = "\n".join(l for l in txt.splitlines() if not l.lstrip().startswith("#"))
    vals = re.findall(rf'{f}[ =]+{VALUE}(?=[\s"\\]|$)', body, re.M)
    vals += re.findall(rf'-\s+{f}\s*\n\s*-\s+{VALUE}\s*$', body, re.M)
    vals = sorted(set(vals))
    return vals[0] if len(vals) == 1 else (None if not vals else "AMBIGUOUS:" + ",".join(vals))

# QEngine takes its seat count from an env default, not a flag: QE_MAX_SEQS (27B), FLASH_MAX_SEQS (Flash-Next),
# INK_SLOTS (Inkling). Until 2026-12-03 this test skipped QEngine, and qengine/qwen38-flash-next-dual said
# max_num_seqs 16 while its compose booted 8.
QENGINE_SEAT_ENVS = ("QE_MAX_SEQS", "FLASH_MAX_SEQS", "INK_SLOTS")

def env_default(txt, keys):
    """The default a compose's environment sets for any of `keys` (`- KEY=${KEY:-N}` or `KEY: "${KEY:-N}"`),
    from non-comment lines. None if absent or passed through bare; AMBIGUOUS if several values."""
    body = "\n".join(l for l in txt.splitlines() if not l.lstrip().startswith("#"))
    vals = set()
    for k in keys:
        vals.update(re.findall(rf'^\s+-\s+"?{k}=\$\{{{k}:-([0-9]+)\}}', body, re.M))
        vals.update(re.findall(rf'^\s+{k}:\s*"?\$\{{{k}:-([0-9]+)\}}"?\s*$', body, re.M))
    vals = sorted(vals)
    return vals[0] if len(vals) == 1 else (None if not vals else "AMBIGUOUS:" + ",".join(vals))

# Controls for env_default: it reads the list and map forms, ignores comments and bare pass-throughs.
assert env_default("    environment:\n      - FLASH_MAX_SEQS=${FLASH_MAX_SEQS:-8}\n", QENGINE_SEAT_ENVS) == "8"
assert env_default('    environment:\n      QE_MAX_SEQS: "${QE_MAX_SEQS:-16}"\n', QENGINE_SEAT_ENVS) == "16"
assert env_default("#   - FLASH_MAX_SEQS=${FLASH_MAX_SEQS:-4}\n      - INK_SLOTS\n", QENGINE_SEAT_ENVS) is None
assert env_default("      - QE_MAX_SEQS=${QE_MAX_SEQS:-4}\n      - INK_SLOTS=${INK_SLOTS:-2}\n",
                   QENGINE_SEAT_ENVS).startswith("AMBIGUOUS")

reg = cr.COMPOSE_REGISTRY  # the curated catalog: a rig's gitignored local layer must not decide this test
# By engine kind, not by the compose's directory: vllm-hyperqwen, vllm-lmcache, ... pass the same flags.
kinds = engine_kinds(Path("."), ((e if isinstance(e, dict) else vars(e)).get("engine") or "" for e in reg.values()))
bad, checked, unparsed, qengine_checked = [], 0, [], 0
for slug, e in sorted(reg.items()):
    e = e if isinstance(e, dict) else vars(e)
    cp = e.get("compose_path") or ""
    parts = cp.split("/")
    eng = kinds.get(e.get("engine") or "")
    if (eng not in FLAGS and eng != "qengine") or "_archive" in parts:
        continue
    try:
        txt = open(cp, encoding="utf-8").read()
    except OSError:
        continue
    if eng == "qengine":
        want, got = e.get("max_num_seqs"), env_default(txt, QENGINE_SEAT_ENVS)
        if want is None:
            continue
        if got is None or got.startswith("AMBIGUOUS"):
            unparsed.append(f"{slug}:max_num_seqs={got}")
            continue
        checked += 1
        qengine_checked += 1
        if int(got) != int(want):
            bad.append(f"{slug}: registry max_num_seqs={want} but {cp} boots {'/'.join(QENGINE_SEAT_ENVS)} {got}")
        continue
    cflag, mflag = FLAGS[eng]
    for field, flag, cast in (("max_num_seqs", cflag, int), ("mem_util", mflag, float)):
        want = e.get(field)
        got = flag_default(txt, flag)
        if want is None:
            continue
        if got is None or got.startswith("AMBIGUOUS"):
            unparsed.append(f"{slug}:{field}={got}")
            continue
        checked += 1
        if cast(got) != cast(want):
            bad.append(f"{slug}: registry {field}={want} but {cp} boots {flag} {got}")

# max_ctx, on every engine: the context the compose boots with, from its context flag or env default
CTX_FLAGS = ("--max-model-len", "--context-length", "--ctx-size", "-c", "--max-ctx", "--max-seq-len",
             "--max-context")
CTX_ENVS = ("CONTEXT", "MAX_MODEL_LEN", "CTX_SIZE", "CTX", "MAX_CTX", "CONTEXT_LENGTH", "MAX_SEQ_LEN")
INT = r'"?\$*\{?(?:[A-Z_]+:-)?([0-9]+)\}?"?'

def ctx_defaults(txt):
    """Every context default the compose's non-comment lines set, as ints: a flag inline or as the next list
    item, or an env key (`KEY: "${KEY:-N}"`, `- KEY=${KEY:-N}`). One value is a reading; none or several is not."""
    body = "\n".join(l for l in txt.splitlines() if not l.lstrip().startswith("#"))
    vals = set()
    for flag in CTX_FLAGS:
        f = re.escape(flag)
        vals.update(re.findall(rf'(?<![\w-]){f}[ =]+{INT}(?=[\s"\\]|$)', body, re.M))
        vals.update(re.findall(rf"-\s+['\"]?{f}['\"]?\s*\n\s*-\s+['\"]?{INT}['\"]?\s*$", body, re.M))
    for key in CTX_ENVS:
        vals.update(re.findall(rf'^\s+{key}:\s*{INT}\s*$', body, re.M))
        vals.update(re.findall(rf'^\s+-\s+{key}=\$\{{{key}:-([0-9]+)\}}', body, re.M))
    return sorted({int(v) for v in vals})

ctx_checked, ctx_unparsed = 0, []
for slug, e in sorted(reg.items()):
    e = e if isinstance(e, dict) else vars(e)
    cp, want = e.get("compose_path") or "", e.get("max_ctx")
    if not want or "_archive" in cp.split("/") or e.get("status") == "deprecated":
        continue
    try:
        txt = open(cp, encoding="utf-8").read()
    except OSError:
        continue
    got = ctx_defaults(txt)
    if len(got) != 1:
        ctx_unparsed.append(f"{slug}:max_ctx={got or None}")
        continue
    ctx_checked += 1
    if got[0] != int(want):
        bad.append(f"{slug}: registry max_ctx={want} but {cp} boots context {got[0]}")

# default_port, on every slug: the host port the compose publishes, `${PORT:-N}`
def port_defaults(txt):
    body = "\n".join(l for l in txt.splitlines() if not l.lstrip().startswith("#"))
    return sorted({int(v) for v in re.findall(r"\$\{PORT:-([0-9]+)\}", body)})

assert port_defaults('      - "${BIND_HOST:-0.0.0.0}:${ESTATE_PORT:-${PORT:-8038}}:8000"\n# ${PORT:-1}\n') == [8038]

port_checked = 0
for slug, e in sorted(reg.items()):
    e = e if isinstance(e, dict) else vars(e)
    cp, want = e.get("compose_path") or "", e.get("default_port")
    if not want or not Path(cp).is_file():
        continue
    got = port_defaults(open(cp, encoding="utf-8").read())
    port_checked += 1
    if got != [int(want)]:
        bad.append(f"{slug}: registry default_port={want} but {cp} publishes {got or 'no ${PORT:-N}'}")

for b in bad:
    print(f"✗ {b}", file=sys.stderr)
if bad:
    print(f"test-registry-compose-defaults: {len(bad)} drifted field(s) of {checked + ctx_checked + port_checked} checked — fix "
          f"registry.yaml (the compose is what runs), then re-run migrate_registry_to_yaml.py", file=sys.stderr)
    sys.exit(1)
if checked < 100:
    print(f"✗ only {checked} fields compared — the parser has stopped recognising the compose flags", file=sys.stderr)
    sys.exit(1)
if qengine_checked < 6:
    print(f"✗ only {qengine_checked} QEngine seat counts compared (6 expected) — the parser has stopped recognising "
          f"{'/'.join(QENGINE_SEAT_ENVS)}", file=sys.stderr)
    sys.exit(1)
if ctx_checked < 120:
    print(f"✗ only {ctx_checked} max_ctx values compared — the parser has stopped recognising the compose context "
          f"settings", file=sys.stderr)
    sys.exit(1)
if port_checked < 200:
    print(f"✗ only {port_checked} ports compared — the registry has stopped giving a default_port or a compose_path",
          file=sys.stderr)
    sys.exit(1)
print(f"test-registry-compose-defaults: ok ({checked} registry fields, {ctx_checked} max_ctx values and "
      f"{port_checked} ports match their compose defaults; {len(unparsed) + len(ctx_unparsed)} not statically resolvable, skipped)")
PY
