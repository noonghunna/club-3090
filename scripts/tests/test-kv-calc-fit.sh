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

# test-kv-calc-fit.sh — fixture test for `tools/kv-calc.py --fit … --json`.
#
# Contract: `--fit <slug|model> --card <gpu> --json` emits
#   {"verdict": "fits-clean"|"fits-constrained"|"wont-fit",
#    "vram_est_gb": float, "band_gb": float, "max_ctx": int}
# or, when an input can't be resolved (unknown slug/model, non-vLLM compose,
# unrecognized card),
#   {"verdict": "unknown", "error": "..."}.
#
# This asserts the SHAPE of the new emit (valid JSON + expected top-level
# keys + verdict enum) and that the wrapper REUSES the existing pricing
# (the slug path and the bare-model→curated-default path agree). It does
# NOT re-derive the GB math — that is kv-calc's calibrated authority, with
# its own --calibration gate.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

python3 - "$ROOT_DIR" <<'PY'
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
KVCALC = ROOT / "tools" / "kv-calc.py"

failures: list[str] = []


def check(cond: bool, msg: str) -> None:
    if cond:
        print(f"PASS: {msg}")
    else:
        print(f"FAIL: {msg}", file=sys.stderr)
        failures.append(msg)


def run_fit(*extra_args: str) -> tuple[int, str, str]:
    proc = subprocess.run(
        [sys.executable, str(KVCALC), *extra_args],
        capture_output=True, text=True,
    )
    return proc.returncode, proc.stdout, proc.stderr


VERDICTS_OK = {"fits-clean", "fits-constrained", "wont-fit"}
TOP_KEYS_OK = {"verdict", "vram_est_gb", "band_gb", "max_ctx"}

# ---------------------------------------------------------------------------
# (a) a known registry slug on a known card → valid JSON, ok-shape verdict.
# ---------------------------------------------------------------------------
rc, out, err = run_fit("--fit", "vllm/dual", "--card", "rtx3090", "--json")
check(rc == 0, f"(a) vllm/dual rtx3090 exits 0 (got {rc}; stderr={err.strip()!r})")
try:
    d = json.loads(out)
    parsed = True
except Exception as exc:  # noqa: BLE001
    d, parsed = {}, False
    check(False, f"(a) output is valid JSON (got {exc}; out={out!r})")
if parsed:
    check(d.get("verdict") in VERDICTS_OK,
          f"(a) verdict is an ok-shape enum value (got {d.get('verdict')!r})")
    check(set(d.keys()) == TOP_KEYS_OK,
          f"(a) top-level keys == {sorted(TOP_KEYS_OK)} (got {sorted(d.keys())})")
    check(isinstance(d.get("vram_est_gb"), (int, float)) and d["vram_est_gb"] > 0,
          f"(a) vram_est_gb is a positive number (got {d.get('vram_est_gb')!r})")
    check(isinstance(d.get("band_gb"), (int, float)) and d["band_gb"] > 0,
          f"(a) band_gb is a positive number (got {d.get('band_gb')!r})")
    check(isinstance(d.get("max_ctx"), int) and not isinstance(d.get("max_ctx"), bool)
          and d["max_ctx"] > 0,
          f"(a) max_ctx is a positive int (got {d.get('max_ctx')!r})")

# ---------------------------------------------------------------------------
# (a') SEAM regression: the HYPHENATED hardware-profile id 'rtx-3090' — the
#      exact form switch.sh --explain (explain_detect_card) feeds — must
#      resolve to a real verdict, identical to the de-hyphenated 'rtx3090'.
#      (kv-calc's normalizer used to not strip hyphens → returned 'unknown'
#      RC=2 → switch.sh silently showed "fit unavailable" on the 3090 rig.)
# ---------------------------------------------------------------------------
rc_h, out_h, err_h = run_fit("--fit", "vllm/dual", "--card", "rtx-3090", "--json")
check(rc_h == 0, f"(a') hyphenated --card rtx-3090 exits 0 (got {rc_h}; stderr={err_h.strip()!r})")
try:
    dh = json.loads(out_h)
    check(dh.get("verdict") in VERDICTS_OK,
          f"(a') rtx-3090 yields a real verdict, not 'unknown' (got {dh.get('verdict')!r})")
    check(dh == json.loads(out),
          "(a') rtx-3090 prices identically to rtx3090 (hyphen-insensitive)")
except Exception as exc:  # noqa: BLE001
    check(False, f"(a') rtx-3090 output is valid JSON (got {exc}; out={out_h!r})")

# ---------------------------------------------------------------------------
# (b) a bare catalogued model resolves to its curated vLLM default and prices
#     identically to that default slug (the wrapper reuses one pricing path).
# ---------------------------------------------------------------------------
rc_m, out_m, _ = run_fit("--fit", "qwen3.6-27b", "--card", "rtx3090", "--json")
rc_s, out_s, _ = run_fit("--fit", "vllm/dual", "--card", "rtx3090", "--json")
check(rc_m == 0, f"(b) bare model qwen3.6-27b exits 0 (got {rc_m})")
try:
    check(json.loads(out_m) == json.loads(out_s),
          "(b) bare model == its curated default slug (vllm/dual) — single pricing path")
except Exception as exc:  # noqa: BLE001
    check(False, f"(b) bare-model/slug JSON both parse (got {exc})")

# ---------------------------------------------------------------------------
# (c) --card accepts a bare GB number (uncatalogued cards never block).
# ---------------------------------------------------------------------------
rc_n, out_n, _ = run_fit("--fit", "vllm/dual", "--card", "48", "--json")
check(rc_n == 0, f"(c) numeric --card exits 0 (got {rc_n})")
try:
    check(json.loads(out_n).get("verdict") in VERDICTS_OK,
          "(c) numeric --card yields an ok-shape verdict")
except Exception as exc:  # noqa: BLE001
    check(False, f"(c) numeric --card JSON parses (got {exc})")

# ---------------------------------------------------------------------------
# (d) unresolvable inputs degrade to {"verdict":"unknown","error":...},
#     non-zero exit, valid JSON — never a crash/traceback.
# ---------------------------------------------------------------------------
for label, fit_arg, card_arg in (
    ("unknown slug/model", "definitely-not-a-real-slug", "rtx3090"),
    # llama.cpp slugs with a kvcalc_key are NOW priceable (llama projection);
    # the unknown fixture must be a slug that is STILL kvcalc_key=SKIP.
    ("non-priced slug (kvcalc SKIP)", "beellama/carnice-v2-dual-q8-mtp", "rtx3090"),
    ("unrecognized card", "vllm/dual", "frobnicator-9000"),
):
    rc_u, out_u, err_u = run_fit("--fit", fit_arg, "--card", card_arg, "--json")
    check("Traceback" not in err_u,
          f"(d) {label}: no traceback on stderr (got {err_u.strip()!r})")
    try:
        du = json.loads(out_u)
        ok = (du.get("verdict") == "unknown" and isinstance(du.get("error"), str)
              and du["error"])
        check(ok, f"(d) {label}: emits {{verdict:unknown, error:str}} (got {du!r})")
    except Exception as exc:  # noqa: BLE001
        check(False, f"(d) {label}: output is valid JSON (got {exc}; out={out_u!r})")
    check(rc_u != 0, f"(d) {label}: exits non-zero (got {rc_u})")

# ---------------------------------------------------------------------------
# (e) --fit-all: ONE process emits a verdict for EVERY registry slug, shaped
#     {card, card_vram_gb, variants:{slug: <fit_verdict>}}. vLLM slugs get a
#     real verdict identical to the per-slug --fit; non-vLLM (kvcalc SKIP) get
#     {"verdict":"skip"}. This is the cockpit catalog's batched fit path —
#     one subprocess instead of N.
# ---------------------------------------------------------------------------
rc_a, out_a, err_a = run_fit("--fit-all", "--card", "rtx3090", "--json")
check(rc_a == 0, f"(e) --fit-all exits 0 (got {rc_a}; stderr={err_a.strip()!r})")
try:
    da = json.loads(out_a)
    parsed_a = True
except Exception as exc:  # noqa: BLE001
    da, parsed_a = {}, False
    check(False, f"(e) --fit-all output is valid JSON (got {exc}; out={out_a!r})")
if parsed_a:
    check(set(da.keys()) >= {"card", "card_vram_gb", "variants"},
          f"(e) top-level keys include card/card_vram_gb/variants (got {sorted(da.keys())})")
    variants = da.get("variants", {})
    check(isinstance(variants, dict) and len(variants) > 10,
          f"(e) variants is a non-trivial dict (got {len(variants) if isinstance(variants, dict) else variants!r})")
    check("vllm/dual" in variants and variants["vllm/dual"].get("verdict") in VERDICTS_OK,
          f"(e) vllm/dual has a real verdict in the batch (got {variants.get('vllm/dual')!r})")
    check(variants.get("vllm/dual") == json.loads(out),
          "(e) batch vllm/dual == per-slug --fit (one pricing path)")
    check(variants.get("beellama/carnice-v2-dual-q8-mtp", {}).get("verdict") == "skip",
          f"(e) non-priced dual llama slug → skip (got {variants.get('beellama/carnice-v2-dual-q8-mtp')!r})")
    check(all(isinstance(v, dict) and isinstance(v.get("verdict"), str)
              for v in variants.values()),
          "(e) every variant value carries a verdict string")

# (f) required_sm / fallback_sm gate — the arch floor surfaced in the fit
# verdict. The NVFP4 slugs carry fallback_sm=7.5 (Marlin W4A16 weight-only
# fallback; live-confirmed on 2x3090 sm_86 2026-07-11): a card in the band
# [fallback_sm, required_sm) gets a REAL priced verdict PLUS an `hw_fallback`
# annotation (the cockpit ⚑ badge) instead of incompatible-hw. Contract:
# band card → priced + annotated; native card → priced, NO annotation;
# bare-number --card carries no arch info → gate skipped; --fit-all mirrors.
# (incompatible-hw remains the verdict for required_sm rows with NO
# fallback_sm / cards below the fallback floor — no such combo exists in the
# current registry+card tables, so that branch has no live fixture.)
rc_f, out_f, err_f = run_fit("--fit", "vllm/qwen-27b-dual-nvfp4", "--card", "rtx-3090", "--json")
check(rc_f == 0, f"(f) nvfp4 --card rtx-3090 exits 0 (got {rc_f})")
try:
    df = json.loads(out_f)
except Exception as exc:  # noqa: BLE001
    df = {}
    check(False, f"(f) nvfp4/3090 output is valid JSON (got {exc})")
check(df.get("verdict") in VERDICTS_OK and df.get("verdict") != "incompatible-hw",
      f"(f) nvfp4 on rtx-3090 (fallback band) → real priced verdict (got {df.get('verdict')!r})")
fb = df.get("hw_fallback") or {}
check(fb.get("required_sm") == 9.0 and fb.get("card_sm") == 8.6,
      f"(f) hw_fallback carries required_sm=9.0/card_sm=8.6 (got {fb!r})")
check("fallback" in str(fb.get("note", "")),
      f"(f) hw_fallback note names the fallback (got {fb.get('note')!r})")

rc_g, out_g, _err_g = run_fit("--fit", "vllm/qwen-27b-dual-nvfp4", "--card", "rtx-5090", "--json")
dg = json.loads(out_g) if rc_g == 0 else {}
check(dg.get("verdict") in VERDICTS_OK and dg.get("verdict") != "incompatible-hw",
      f"(f) nvfp4 on rtx-5090 (sm 12.0) → real priced verdict (got {dg.get('verdict')!r})")
check("hw_fallback" not in dg,
      f"(f) native-sm card carries NO hw_fallback annotation (got {dg.get('hw_fallback')!r})")

rc_h, out_h, _err_h = run_fit("--fit", "vllm/qwen-27b-dual-nvfp4", "--card", "64", "--json")
dh = json.loads(out_h) if rc_h == 0 else {}
check(dh.get("verdict") != "incompatible-hw" and "hw_fallback" not in dh,
      f"(f) bare-number --card 64 skips the sm gate — permissive, unannotated (got {dh.get('verdict')!r})")

# batch parity: --fit-all --card rtx-3090 prices + annotates nvfp4 too
rc_i, out_i, _err_i = run_fit("--fit-all", "--card", "rtx-3090", "--json")
di = json.loads(out_i) if rc_i == 0 else {"variants": {}}
d_single = di.get("variants", {}).get("vllm/qwen-27b-single-nvfp4", {})
check(d_single.get("verdict") != "incompatible-hw",
      f"(f) --fit-all on rtx-3090: single-nvfp4 NOT incompatible-hw (got {d_single.get('verdict')!r})")
check((d_single.get("hw_fallback") or {}).get("card_sm") == 8.6,
      f"(f) --fit-all on rtx-3090: single-nvfp4 carries hw_fallback (got {d_single.get('hw_fallback')!r})")

# (g) supported_sm gate: an explicit list of SMs (compat C3 tests membership) makes a
# card outside it incompatible-hw, before pricing AND before the SKIP short-circuit,
# so the cockpit hides it like a required_sm miss. Shipped supported_sm slugs also
# carry required_sm 8.6, and no --card kv-calc knows clears that floor while
# missing their list, so the older floor gate would answer first and prove nothing.
# Instead: kv-calc in-process, with synthetic registry rows shaped like
# vllm/qwen38-flash-next-dual (supported_sm [8.0], no required_sm), one SKIP and
# one priced (a copy of a priced row), on rtx-3090 (sm 8.6) and a100-40gb (sm 8.0).
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("kv_calc_g", str(KVCALC))
kvc = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = kvc  # dataclasses resolve the module through sys.modules
_spec.loader.exec_module(kvc)
from scripts.lib.profiles.compose_registry import COMPOSE_REGISTRY as _REG  # noqa: E402
_priced_src = "vllm/dual"
check(_REG.get(_priced_src, {}).get("kvcalc_key") not in (None, "SKIP"), f"(g) fixture {_priced_src} is a priced row")
_REG["x/sm80-only-skip"] = {**_REG[_priced_src], "kvcalc_key": "SKIP", "supported_sm": [8.0], "required_sm": None}
_REG["x/sm80-only-priced"] = {**_REG[_priced_src], "supported_sm": [8.0], "required_sm": None}

g = kvc._supported_sm_gate({"supported_sm": [8.0]}, 8.6)
check(g is not None and g["verdict"] == "incompatible-hw" and g["supported_sm"] == [8.0] and g["card_sm"] == 8.6
      and "runs only on sm 8.0" in g["error"], f"(g) gate: [8.0] vs sm 8.6 → incompatible-hw (got {g!r})")
check(kvc._supported_sm_gate({"supported_sm": [8.0]}, 8.0) is None, "(g) gate: [8.0] vs sm 8.0 → allowed")
check(kvc._supported_sm_gate({"supported_sm": [8.0]}, None) is None, "(g) gate: unknown card SM → no gate")
check(kvc._supported_sm_gate({}, 8.6) is None, "(g) gate: no list → no gate")

fa = kvc.fit_all_verdicts("rtx-3090", 24.0)["variants"]
check(fa["x/sm80-only-skip"].get("verdict") == "incompatible-hw" and fa["x/sm80-only-skip"].get("supported_sm") == [8.0],
      f"(g) --fit-all rtx-3090: SKIP row outside its list → incompatible-hw, not skip (got {fa['x/sm80-only-skip']!r})")
check(fa["x/sm80-only-priced"].get("verdict") == "incompatible-hw",
      f"(g) --fit-all rtx-3090: priced row outside its list → incompatible-hw (got {fa['x/sm80-only-priced']!r})")
fb = kvc.fit_all_verdicts("a100-40gb", 24.0)["variants"]
check(fb["x/sm80-only-skip"].get("verdict") == "skip",
      f"(g) --fit-all a100-40gb (sm 8.0, in the list): SKIP row stays skip (got {fb['x/sm80-only-skip']!r})")
check(fb["x/sm80-only-priced"].get("verdict") != "incompatible-hw",
      f"(g) --fit-all a100-40gb: priced row in its list is priced (got {fb['x/sm80-only-priced']!r})")
fv1 = kvc.fit_verdict("x/sm80-only-priced", "rtx-3090", 24.0)
check(fv1.get("verdict") == "incompatible-hw" and fv1.get("supported_sm") == [8.0],
      f"(g) --fit rtx-3090: priced row outside its list → incompatible-hw (got {fv1!r})")
fv2 = kvc.fit_verdict("x/sm80-only-priced", "48", 24.0)
check(fv2.get("verdict") != "incompatible-hw", f"(g) --fit with a bare-number card skips the gate (got {fv2.get('verdict')!r})")
for _k in ("x/sm80-only-skip", "x/sm80-only-priced"):
    _REG.pop(_k, None)

# The rule over the real registry: every supported_sm miss on rtx-3090 / a100-40gb is
# incompatible-hw (covers slugs added later, e.g. an sm_80-only slug on a 3090).
for _card, _sm in (("rtx-3090", 8.6), ("a100-40gb", 8.0)):
    rc_m, out_m, _ = run_fit("--fit-all", "--card", _card, "--json")
    dm = (json.loads(out_m) if rc_m == 0 else {}).get("variants", {})
    bad = sorted(s for s, e in _REG.items() if e.get("supported_sm")
                 and round(_sm, 1) not in {round(float(x), 1) for x in e["supported_sm"]}
                 and dm.get(s, {}).get("verdict") != "incompatible-hw")
    check(rc_m == 0 and not bad, f"(g) --fit-all on {_card}: every supported_sm miss is incompatible-hw (not: {bad})")

if failures:
    print(f"\n{len(failures)} assertion(s) failed.", file=sys.stderr)
    sys.exit(1)
print("\nAll --fit / --fit-all JSON shape assertions passed (a-g).")
PY

echo "test-kv-calc-fit.sh OK"
