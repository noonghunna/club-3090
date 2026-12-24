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

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

run_test() {
    local name="$1"
    local tmp
    tmp="$(mktemp)"
    cat > "$tmp"
    if python3 "$tmp"; then
        echo "PASS: $name"
        rm -f "$tmp"
    else
        echo "FAIL: $name"
        rm -f "$tmp"
        exit 1
    fi
}

run_test "load_profiles parses all profile groups" <<'PY'
import pathlib, shutil, tempfile
import yaml
from scripts.lib.profiles.compat import load_profiles

def census(profiles_root, local_root):
    """Every profile file on disk loads, and nothing else does: each group's ids are the ids its files
    declare, plus the local layer's models.d / engines.d. Derived from the tree, not hand-kept. A
    `len(p.<group>) == N` per group made every PR that adds a profile edit the same adjacent lines, so
    two such PRs always conflicted. Two files declaring one id fail here (the loader keeps only one)."""
    def ids(*dirs, key="id"):
        # several dirs are one namespace: engines/ and engines/_archived/ (the loader refuses an id in both)
        files = [f for d in dirs if pathlib.Path(d).is_dir() for f in sorted(pathlib.Path(d).glob("*.yml"))]
        got = [yaml.safe_load(f.read_text(encoding="utf-8"))[key] for f in files]
        dup = sorted({x for x in got if got.count(x) > 1})
        assert not dup, f"{', '.join(map(str, dirs))}: two files declare the same {key}: {dup}"
        return set(got)
    want = {
        "hardware": ids(f"{profiles_root}/hardware"),
        "models": ids(f"{profiles_root}/models") | ids(f"{local_root}/models.d"),
        "workloads": ids(f"{profiles_root}/workloads"),
        "engines": ids(f"{profiles_root}/engines", f"{profiles_root}/engines/_archived")
                   | ids(f"{local_root}/engines.d"),
        "drafters": ids(f"{profiles_root}/drafters"),
        "calibration": ids(f"{profiles_root}/calibration", key="model"),
    }
    p = load_profiles(pathlib.Path(profiles_root))
    for group, w in want.items():
        assert w, f"{group}: no profile files under {profiles_root} (wrong root?)"
        got = set(getattr(p, group))
        assert got == w, f"{group}: loaded but not on disk {sorted(got - w)}, on disk but not loaded {sorted(w - got)}"

census("scripts/lib/profiles", "scripts/lib/profiles-local")

# negative control: a second file declaring an existing engine's id fails the census
tmp = pathlib.Path(tempfile.mkdtemp())
try:
    shutil.copytree("scripts/lib/profiles", tmp / "profiles")
    shutil.copy(tmp / "profiles/engines/strata.yml", tmp / "profiles/engines/strata-copy.yml")
    try:
        census(tmp / "profiles", tmp / "profiles-local")
    except AssertionError as e:
        assert "two files declare the same id: ['strata']" in str(e), e
    else:
        raise AssertionError("a duplicated engine id passed the census")
finally:
    shutil.rmtree(tmp)
PY

run_test "fits() happy path: Qwen dual on 2x3090" <<'PY'
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
r = fits(
    hardware=[p.hardware["rtx-3090"], p.hardware["rtx-3090"]],
    model=p.models["qwen3.6-27b"],
    workload=p.workloads["long-ctx-single"],
    engine=p.engines["vllm-nightly-mtp"],
    drafter=p.drafters["qwen-mtp-builtin"],
    tp=2,
    pp=1,
    project_vram=False,
)
assert r.valid, r.reasons
assert r.recommended_kv_format == "turboquant_3bit_nc"
assert r.diagnostics["constraints_skipped"] == ["C12"]
PY

run_test "topology: single card classified" <<'PY'
from scripts.lib.profiles.compat import load_profiles, classify_hardware_topology, TopologyClass
p = load_profiles()
r = classify_hardware_topology([p.hardware["rtx-3090"]])
assert r == TopologyClass.SINGLE_CARD
PY

run_test "topology: 2x3090 classified homogeneous" <<'PY'
from scripts.lib.profiles.compat import load_profiles, classify_hardware_topology, TopologyClass
p = load_profiles()
r = classify_hardware_topology([p.hardware["rtx-3090"], p.hardware["rtx-3090"]])
assert r == TopologyClass.HOMOGENEOUS
PY

run_test "topology: 3090+4090 classified compute-mismatched" <<'PY'
from scripts.lib.profiles.compat import load_profiles, classify_hardware_topology, TopologyClass
p = load_profiles()
r = classify_hardware_topology([p.hardware["rtx-3090"], p.hardware["rtx-4090"]])
assert r == TopologyClass.VRAM_MATCHED_COMPUTE_MISMATCHED
PY

run_test "topology: 3090+3060 classified VRAM-mismatched" <<'PY'
from scripts.lib.profiles.compat import load_profiles, classify_hardware_topology, TopologyClass
p = load_profiles()
r = classify_hardware_topology([p.hardware["rtx-3090"], p.hardware["rtx-3060-12gb"]])
assert r == TopologyClass.VRAM_MISMATCHED
PY

run_test "topology: VRAM cluster wins over mixed compute" <<'PY'
from scripts.lib.profiles.compat import load_profiles, classify_hardware_topology, TopologyClass
p = load_profiles()
r = classify_hardware_topology([p.hardware["rtx-3090"], p.hardware["rtx-3060-12gb"], p.hardware["rtx-4090"]])
assert r == TopologyClass.VRAM_MISMATCHED
PY

run_test "C16 topology advisory emits note for compute mismatch" <<'PY'
from scripts.lib.profiles.compat import load_profiles, fits, TopologyClass
p = load_profiles()
r = fits(
    hardware=[p.hardware["rtx-3090"], p.hardware["rtx-4090"]],
    model=p.models["qwen3.6-27b"],
    workload=p.workloads["long-ctx-single"],
    engine=p.engines["vllm-nightly-mtp"],
    drafter=p.drafters["qwen-mtp-builtin"],
    tp=2,
    pp=1,
    project_vram=False,
)
assert r.topology_class == TopologyClass.VRAM_MATCHED_COMPUTE_MISMATCHED
assert "C16" in r.diagnostics["constraints_passed"]
assert any("C16" in n and "vram_matched_compute_mismatched" in n for n in r.notes), r.notes
PY

run_test "C16 topology advisory is silent for homogeneous GPUs" <<'PY'
from scripts.lib.profiles.compat import load_profiles, fits, TopologyClass
p = load_profiles()
r = fits(
    hardware=[p.hardware["rtx-3090"], p.hardware["rtx-3090"]],
    model=p.models["qwen3.6-27b"],
    workload=p.workloads["long-ctx-single"],
    engine=p.engines["vllm-nightly-mtp"],
    drafter=p.drafters["qwen-mtp-builtin"],
    tp=2,
    pp=1,
    project_vram=False,
)
assert r.topology_class == TopologyClass.HOMOGENEOUS
assert "C16" in r.diagnostics["constraints_passed"]
assert not any("C16" in n for n in r.notes), r.notes
PY

run_test "C1 card count: world size mismatch rejected" <<'PY'
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
r = fits([p.hardware["rtx-3090"]], p.models["qwen3.6-27b"], p.workloads["long-ctx-single"], p.engines["vllm-nightly-mtp"], tp=2, project_vram=False)
assert not r.valid
assert any(reason.startswith("C1:") for reason in r.reasons), r.reasons
PY

run_test "C2 head divisibility: invalid TP rejected" <<'PY'
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
hw = [p.hardware["h100-80gb"]] * 8
r = fits(hw, p.models["qwen3.6-27b"], p.workloads["long-ctx-single"], p.engines["vllm-nightly-mtp"], tp=8, project_vram=False)
assert not r.valid
assert any(reason.startswith("C2:") for reason in r.reasons), r.reasons
PY

run_test "C2 engine TP list: QEngine runs three cards, vLLM still may not" <<'PY'
# An engine's valid_tp_by_family replaces the model's valid_tp (vLLM's list) for
# that family only. Positive: QEngine at tp=3 passes C2 for both of its models.
# Negative: the same model at tp=3 on vLLM is still refused, and QEngine at a
# size its own list leaves out (Flash-Next on one card) is refused too.
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
qe = p.engines["qengine"]
assert qe.valid_tp_by_family == {"qwen35-dense": (1, 2, 3, 4), "qwen4exp": (2, 3, 4), "inkling2-loop-moe": (1, 2), "qwen4-moe": (1, 2), "deepseek41-moe": (3, 4), "muse-glimmer-swa-dense": (1, 2, 3)}, qe.valid_tp_by_family
hw3 = [p.hardware["rtx-3090"]] * 3
wl = p.workloads["multi-stream-tenant"]
def c2(model, engine, tp, hw):
    r = fits(hw, p.models[model], wl, p.engines[engine], tp=tp, project_vram=False)
    return [x for x in r.reasons if x.startswith("C2:")]
for model in ("qwen3.8-27b", "qwen3.8-flash-next"):
    assert 3 not in p.models[model].valid_tp, f"{model}'s own valid_tp gained 3; this test no longer proves the engine list"
    assert not c2(model, "qengine", 3, hw3), c2(model, "qengine", 3, hw3)
    bad = c2(model, "vllm-stable", 3, hw3)
    assert bad and "model.valid_tp" in bad[0], bad
bad = c2("qwen3.8-flash-next", "qengine", 1, [p.hardware["rtx-3090"]])
assert bad and "valid_tp_by_family.qwen4exp" in bad[0], bad
# Inkling-2-Mini on QEngine: one card passes, three (outside its list) are refused
assert not c2("inkling-2-mini", "qengine", 1, [p.hardware["rtx-3090"]]), c2("inkling-2-mini", "qengine", 1, [p.hardware["rtx-3090"]])
bad = c2("inkling-2-mini", "qengine", 3, hw3)
assert bad and "valid_tp_by_family.inkling2-loop-moe" in bad[0], bad
# Muse-Glimmer 1.5 30B on QEngine: one, two and three cards pass (the model's own valid_tp is Strata's, which has no
# 3), four (more than the Glimmer engine uses) are refused
assert 3 not in p.models["muse-glimmer-1.5-30b"].valid_tp, "muse-glimmer-1.5-30b's own valid_tp gained 3; this test no longer proves the engine list"
for n in (1, 2, 3):
    assert not c2("muse-glimmer-1.5-30b", "qengine", n, [p.hardware["rtx-3090"]] * n), c2("muse-glimmer-1.5-30b", "qengine", n, [p.hardware["rtx-3090"]] * n)
bad = c2("muse-glimmer-1.5-30b", "qengine", 4, [p.hardware["rtx-3090"]] * 4)
assert bad and "valid_tp_by_family.muse-glimmer-swa-dense" in bad[0], bad
# Qwen4-35B-A3B on QEngine: one and two cards pass, three (outside its list) are refused
assert not c2("qwen4-35b-a3b", "qengine", 1, [p.hardware["rtx-3090"]]), c2("qwen4-35b-a3b", "qengine", 1, [p.hardware["rtx-3090"]])
assert not c2("qwen4-35b-a3b", "qengine", 2, hw3[:2]), c2("qwen4-35b-a3b", "qengine", 2, hw3[:2])
bad = c2("qwen4-35b-a3b", "qengine", 3, hw3)
assert bad and "valid_tp_by_family.qwen4-moe" in bad[0], bad
# DeepSeek-V4.1-Flash-1214 on QEngine: three and four cards pass, two (refused at start upstream) are refused
assert not c2("deepseek-v4.1-flash-1214", "qengine", 3, hw3), c2("deepseek-v4.1-flash-1214", "qengine", 3, hw3)
assert not c2("deepseek-v4.1-flash-1214", "qengine", 4, hw3 + hw3[:1]), c2("deepseek-v4.1-flash-1214", "qengine", 4, hw3 + hw3[:1])
bad = c2("deepseek-v4.1-flash-1214", "qengine", 2, hw3[:2])
assert bad and "valid_tp_by_family.deepseek41-moe" in bad[0], bad
# an engine with no list keeps the model's: vLLM at tp=2 passes C2
assert not c2("qwen3.8-27b", "vllm-stable", 2, hw3[:2])
PY

run_test "C2 engine TP list: a malformed valid_tp_by_family fails at load" <<'PY'
from pathlib import Path
from scripts.lib.profiles.compat import _valid_tp_by_family, ProfileError
fams = ("qwen35-dense", "qwen4exp")
assert _valid_tp_by_family(None, fams, Path("x.yml")) == {}
assert _valid_tp_by_family({"qwen4exp": [2, 3]}, fams, Path("x.yml")) == {"qwen4exp": (2, 3)}
for raw in ({"gemma4-swa-dense": [2]}, {"qwen4exp": []}, {"qwen4exp": [0]}, {"qwen4exp": ["3"]},
            {"qwen4exp": [True]}, {"qwen4exp": 3}, [2, 3]):
    try:
        _valid_tp_by_family(raw, fams, Path("x.yml"))
    except ProfileError:
        continue
    raise AssertionError(f"accepted {raw!r}")
PY

run_test "C3 SM floor: low-SM card rejected" <<'PY'
from dataclasses import replace
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
bad_hw = replace(p.hardware["rtx-3090"], id="gtx-1080", sm=6.1)
r = fits([bad_hw], p.models["qwen3.6-27b"], p.workloads["long-ctx-single"], p.engines["vllm-nightly-mtp"], kv_format="fp8_e5m2", tp=1, project_vram=False)
assert not r.valid
assert any(reason.startswith("C3:") for reason in r.reasons), r.reasons
PY

run_test "C3 exact architecture set rejects higher unsupported SMs" <<'PY'
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
kwargs = dict(model=p.models["qwen3.8-27b"], workload=p.workloads["long-ctx-single"],
              engine=p.engines["vllm-stable"], tp=2, weights_variant="fp8",
              kv_format="fp8_e4m3", required_sm=8.6, project_vram=False)
for card, expected in [("rtx-3090", True), ("rtx-4090", False), ("rtx-5090", False)]:
    hardware = [p.hardware[card]] * 2
    result = fits(hardware, supported_sm=[8.6], **kwargs)
    assert ("C3" in result.diagnostics["constraints_passed"]) == expected, result.reasons
    floor_only = fits(hardware, **kwargs)
    assert "C3" in floor_only.diagnostics["constraints_passed"], floor_only.reasons
mixed = fits([p.hardware["rtx-3090"], p.hardware["rtx-4090"]], supported_sm=[8.6], **kwargs)
assert "C3" in mixed.diagnostics["constraints_failed"], mixed.reasons
explicit_ada = fits([p.hardware["rtx-4090"]] * 2, supported_sm=[8.6, 8.9], **kwargs)
assert "C3" in explicit_ada.diagnostics["constraints_passed"], explicit_ada.reasons
PY

run_test "registry supported_sm rejects malformed capability sets" <<'PY'
from scripts.lib.profiles.compose_registry import _entry
kwargs = dict(model="qwen3.8-27b", weights_variant="fp8", workload="long-ctx-single",
              engine="vllm-stable", drafter=None, kv_format="fp8_e4m3", tp=2,
              max_ctx=262144, max_num_seqs=1, mem_util=None,
              compose_path="models/example.yml", default_port=8110)
assert "supported_sm" not in _entry(**kwargs)
assert _entry(supported_sm=[8.6, 9], **kwargs)["supported_sm"] == [8.6, 9.0]
for value in ([], "8.6", [True], [0], [-1], [float("nan")], [float("inf")], ["8.6"]):
    try:
        _entry(supported_sm=value, **kwargs)
    except ValueError as error:
        assert "supported_sm" in str(error)
    else:
        raise AssertionError(f"invalid supported_sm accepted: {value!r}")
PY

run_test "C4 engine KV support: llama.cpp rejects bf16 KV" <<'PY'
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
r = fits([p.hardware["rtx-3090"]], p.models["qwen3.6-27b"], p.workloads["long-ctx-single"], p.engines["llama-cpp-local"], kv_format="bf16", weights_variant="gguf", tp=1, project_vram=False)
assert not r.valid
assert any(reason.startswith("C4:") for reason in r.reasons), r.reasons
PY

run_test "C5 hardware KV support: Ampere rejects fp8_e4m3 on the Triton path (gemma)" <<'PY'
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
# gemma-4 (W4A16 → Triton, whose fp8e4nv path needs sm_89+) is the Triton-path model:
# fp8_e4m3 KV is correctly REJECTED on Ampere. (Qwen3-Next routes to FlashInfer and is
# now allowed on Ampere — see the positive test below; changed 2026-07-14.)
r = fits([p.hardware["rtx-3090"]], p.models["gemma-4-31b"], p.workloads["long-ctx-single"], p.engines["vllm-gemma-stable"], kv_format="fp8_e4m3", tp=1, project_vram=False)
assert not r.valid
assert any(reason.startswith("C5:") for reason in r.reasons), r.reasons
PY

run_test "C5 hardware KV support: Ampere ALLOWS fp8_e4m3 for Qwen3-Next (FlashInfer path)" <<'PY'
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
# Qwen3-Next (DeltaNet hybrid attn) routes fp8_e4m3 KV to FlashInfer on sm_86 regardless of
# weight variant — live-verified 2026-07-14 (dual-fast autoround-int4 + 35b-a3b-dual both boot,
# FlashInfer selected, coherent). So C5 must PASS even with autoround-int4 weights on the 3090.
r = fits([p.hardware["rtx-3090"], p.hardware["rtx-3090"]], p.models["qwen3.6-27b"], p.workloads["long-ctx-single"], p.engines["vllm-stable"], p.drafters["qwen-mtp-builtin"], kv_format="fp8_e4m3", tp=2, weights_variant="autoround-int4", project_vram=False)
assert "C5" not in r.diagnostics["constraints_failed"], r.reasons
PY

run_test "C5 hardware KV support: Ampere ALLOWS fp8_e4m3 for a generic dense W4A16 (FlashInfer path)" <<'PY'
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
# A standard GQA decoder (head_dim 128) takes FlashInfer on sm_86 whatever its weights; the Triton
# fallback that rejects gemma above is head-dim driven. Live-verified 2026-10-26: nanbeige4.3-33b
# AutoRound W4A16, TP=2, vLLM v0.32.0 logged "Using FLASHINFER attention backend", verify-full pass.
r = fits([p.hardware["rtx-3090"], p.hardware["rtx-3090"]], p.models["nanbeige4.3-33b"], p.workloads["long-ctx-single"], p.engines["vllm-stable"], kv_format="fp8_e4m3", tp=2, weights_variant="autoround-int4", project_vram=False)
assert "C5" not in r.diagnostics["constraints_failed"], r.reasons
PY

run_test "C14 weights format: QEngine takes Qwen4-35B-A3B's AutoRound export (converted at the first start) and nothing else's" <<'PY'
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
hw1 = [p.hardware["rtx-3090"]]
# The qengine/qwen4-35b-a3b-*-autoround composes convert the AutoRound export at their first start; the allowance is
# keyed on the engine, the family AND the format.
r = fits(hw1, p.models["qwen4-35b-a3b"], p.workloads["long-ctx-single"], p.engines["qengine"], kv_format="fp8_e4m3", tp=1, weights_variant="autoround-int4-fp8ple", project_vram=False)
assert "C14" not in r.diagnostics["constraints_failed"], r.reasons
assert "autoround" not in p.engines["qengine"].supported_weight_formats, p.engines["qengine"].supported_weight_formats
# Negative controls: the same format on another engine of the family, and a GGUF on QEngine, stay refused.
r = fits(hw1, p.models["qwen4-35b-a3b"], p.workloads["long-ctx-single"], p.engines["strata"], kv_format="fp8_e4m3", tp=1, weights_variant="autoround-int4-fp8ple", project_vram=False)
assert "C14" in r.diagnostics["constraints_failed"], r.reasons
r = fits(hw1, p.models["qwen4-35b-a3b"], p.workloads["long-ctx-single"], p.engines["qengine"], kv_format="fp8_e4m3", tp=1, weights_variant="unsloth-ud-q4km", project_vram=False)
assert "C14" in r.diagnostics["constraints_failed"], r.reasons
# DeepSeek-V4.1-Flash-1214: QEngine's own GGUF set (qengine-gguf) passes, Maya's plain GGUF of the same model doesn't,
# and the set doesn't reach the Maya engine either
hw3 = [p.hardware["rtx-3090"]] * 3
ds = p.models["deepseek-v4.1-flash-1214"]
r = fits(hw3, ds, p.workloads["long-ctx-single"], p.engines["qengine"], kv_format="bf16", tp=3, weights_variant="qengine-ud-iq2xxs", project_vram=False)
assert "C14" not in r.diagnostics["constraints_failed"], r.reasons
assert "gguf" not in p.engines["qengine"].supported_weight_formats, p.engines["qengine"].supported_weight_formats
r = fits(hw3, ds, p.workloads["long-ctx-single"], p.engines["qengine"], kv_format="bf16", tp=3, weights_variant="maya-s", project_vram=False)
assert "C14" in r.diagnostics["constraints_failed"], r.reasons
r = fits(hw3, ds, p.workloads["long-ctx-single"], p.engines["strata-maya"], kv_format="fp16", tp=3, weights_variant="qengine-ud-iq2xxs", project_vram=False)
assert "C14" in r.diagnostics["constraints_failed"], r.reasons
PY

run_test "C5 hardware KV support: Ampere ALLOWS fp8_e4m3 for Qwen4-35B-A3B on QEngine only" <<'PY'
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
# QEngine's own kernels keep Qwen4-35B-A3B's attention KV in E4M3 bytes on sm_86 (1.7.0, libqflash_q35.so),
# validated 2026-12-05 on both qengine/qwen4-35b-a3b-* slugs. The allowance is keyed on the engine AND the
# family, so another engine with this family's fp8_e4m3 KV stays refused on the 3090.
hw1 = [p.hardware["rtx-3090"]]
r = fits(hw1, p.models["qwen4-35b-a3b"], p.workloads["long-ctx-single"], p.engines["qengine"], kv_format="fp8_e4m3", tp=1, weights_variant="qengine-int4-denseint8", project_vram=False)
assert "C5" not in r.diagnostics["constraints_failed"], r.reasons
r = fits(hw1, p.models["qwen4-35b-a3b"], p.workloads["long-ctx-single"], p.engines["llama-cpp-local"], kv_format="fp8_e4m3", tp=1, weights_variant="unsloth-ud-q4km", project_vram=False)
assert "C5" in r.diagnostics["constraints_failed"], r.reasons
PY

run_test "C6 Genesis one-way: TQ3 KV on non-Genesis engine rejected (via C15)" <<'PY'
# Under the TQ3-only Genesis policy, no model declares requires_genesis=true
# (so C6 has no current model-level trigger). Genesis is enforced at the
# *feature* level via C15: requesting turboquant_3bit_nc on an engine that
# doesn't expose it (e.g. vllm-stable-next) fails C15. The previous
# C6 assertion (Qwen on non-Genesis vLLM rejected) no longer holds —
# Qwen 27B with fp8 is valid on non-Genesis engines.
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
# Positive: Qwen 27B + fp8 on non-Genesis engine is now valid.
r = fits([p.hardware["rtx-3090"]], p.models["qwen3.6-27b"], p.workloads["long-ctx-single"], p.engines["vllm-stable-next"], kv_format="fp8_e5m2", tp=1, project_vram=False)
assert r.valid, r.reasons
# Negative: Qwen 27B + TQ3 on non-Genesis engine fails C15.
r = fits([p.hardware["rtx-3090"]], p.models["qwen3.6-27b"], p.workloads["long-ctx-single"], p.engines["vllm-stable-next"], kv_format="turboquant_3bit_nc", tp=1, project_vram=False, required_engine_features=["turboquant_3bit_nc"])
assert not r.valid
assert any(reason.startswith("C15:") for reason in r.reasons), r.reasons
PY

run_test "C7 drafter method: DFlash on MTP-only engine rejected" <<'PY'
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
r = fits([p.hardware["rtx-3090"], p.hardware["rtx-3090"]], p.models["qwen3.6-27b"], p.workloads["long-ctx-single"], p.engines["vllm-nightly-mtp"], p.drafters["zlab-qwen-dflash"], kv_format="fp8_e5m2", tp=2, project_vram=False)
assert not r.valid
assert any(reason.startswith("C7:") for reason in r.reasons), r.reasons
PY

run_test "C8 drafter model compatibility rejected" <<'PY'
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
r = fits([p.hardware["rtx-3090"]], p.models["qwen3.6-27b"], p.workloads["long-ctx-single"], p.engines["vllm-nightly-full"], p.drafters["gemma-it-assistant"], kv_format="fp8_e5m2", tp=1, project_vram=False)
assert not r.valid
assert any(reason.startswith("C8:") for reason in r.reasons), r.reasons
PY

run_test "C9 drafter engine type compatibility rejected" <<'PY'
from dataclasses import replace
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
engine = replace(p.engines["vllm-nightly-full"], supported_drafters=p.engines["vllm-nightly-full"].supported_drafters + ("mtp_gguf",))
r = fits([p.hardware["rtx-3090"]], p.models["qwen3.6-27b"], p.workloads["long-ctx-single"], engine, p.drafters["unsloth-mtp-gguf"], kv_format="fp8_e5m2", tp=1, project_vram=False)
assert not r.valid
assert any(reason.startswith("C9:") for reason in r.reasons), r.reasons
PY

run_test "C10 model family support rejected" <<'PY'
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
r = fits([p.hardware["rtx-3090"]], p.models["gemma-4-31b"], p.workloads["long-ctx-single"], p.engines["llama-cpp-local"], kv_format="q4_0", tp=1, project_vram=False)
assert not r.valid
assert any(reason.startswith("C10:") for reason in r.reasons), r.reasons
PY

run_test "C11 model max context rejected" <<'PY'
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
r = fits([p.hardware["rtx-3090"], p.hardware["rtx-3090"]], p.models["qwen3.6-27b"], p.workloads["long-ctx-single"], p.engines["vllm-nightly-mtp"], p.drafters["qwen-mtp-builtin"], kv_format="fp8_e5m2", tp=2, max_ctx=300000, project_vram=False)
assert not r.valid
assert any(reason.startswith("C11:") for reason in r.reasons), r.reasons
PY

run_test "C12 KV projection fail rejected" <<'PY'
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
r = fits([p.hardware["rtx-3090"]], p.models["gemma-4-31b"], p.workloads["fast-chat"], p.engines["vllm-nightly-mtp"], p.drafters["gemma-it-assistant"], kv_format="bf16", tp=1, max_ctx=8192, max_num_seqs=256, mem_util=0.95)
assert not r.valid
assert any(reason.startswith("C12:") for reason in r.reasons), r.reasons
assert r.diagnostics["kv_calc_invoked"] is True
PY

run_test "C12 PP estimate demotes hard failure to advisory" <<'PY'
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
r = fits([p.hardware["rtx-3090"], p.hardware["rtx-3090"]], p.models["gemma-4-31b"], p.workloads["fast-chat"], p.engines["vllm-nightly-mtp"], p.drafters["gemma-it-assistant"], kv_format="bf16", tp=1, pp=2, max_ctx=8192, max_num_seqs=256, mem_util=0.95)
assert r.valid, r.reasons
assert r.kv_projection["confidence"] == "PP_ESTIMATE"
assert r.kv_projection["verdict"] == "TIGHT"
PY

run_test "C12 skipped for non-vLLM engines" <<'PY'
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
r = fits([p.hardware["rtx-3090"]], p.models["qwen3.6-27b"], p.workloads["long-ctx-single"], p.engines["llama-cpp-local"], kv_format="q4_0", weights_variant="gguf", tp=1)
assert r.valid, r.reasons
assert "C12" in r.diagnostics["constraints_skipped"]
assert r.diagnostics["kv_calc_invoked"] is False
PY

# NOTE: the C13 "NVLink-required compose rejected" scenario was removed with the
# nvlink-* composes (vllm dual-nvlink prune, 2026-05-29). They were the only
# composes with requires_nvlink=True, so the C13/E3 estate-NVLink-gating code is
# now dormant (no compose users) — retained, cleanup tracked as a follow-up.

run_test "C14 explicit unsupported weight variant rejected" <<'PY'
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
r = fits([p.hardware["rtx-3090"]], p.models["qwen3.6-27b"], p.workloads["long-ctx-single"], p.engines["llama-cpp-local"], kv_format="q4_0", weights_variant="autoround-int4", tp=1, project_vram=False)
assert not r.valid
assert any(reason.startswith("C14:") for reason in r.reasons), r.reasons
PY

run_test "C15 compose-required engine feature rejected" <<'PY'
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
r = fits([p.hardware["rtx-3090"], p.hardware["rtx-3090"]], p.models["qwen3.6-27b"], p.workloads["long-ctx-single"], p.engines["vllm-nightly-mtp"], p.drafters["qwen-mtp-builtin"], kv_format="fp8_e5m2", tp=2, required_engine_features=["int8_per_token_head"], project_vram=False)
assert not r.valid
assert any(reason.startswith("C15:") for reason in r.reasons), r.reasons
PY

run_test "weight fallthrough: Qwen llama.cpp resolves GGUF" <<'PY'
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
r = fits([p.hardware["rtx-3090"]], p.models["qwen3.6-27b"], p.workloads["long-ctx-single"], p.engines["llama-cpp-local"], kv_format="q4_0", tp=1, project_vram=False)
assert r.valid, r.reasons
assert r.weights_variant == "gguf"
PY

run_test "helpers expose compatible engines, drafters, KV formats, TP values" <<'PY'
from scripts.lib.profiles.compat import load_profiles, compatible_engines, compatible_drafters, compatible_kv_formats, valid_tp_values
p = load_profiles()
hw = [p.hardware["rtx-3090"], p.hardware["rtx-3090"]]
engines = [e.id for e in compatible_engines(hw, p.models["qwen3.6-27b"], profiles=p)]
assert "vllm-stable" in engines and "vllm-nightly-mtp" not in engines   # archived: left out by default
engines = [e.id for e in compatible_engines(hw, p.models["qwen3.6-27b"], profiles=p, include_archived=True)]
assert "vllm-nightly-mtp" in engines
drafters = [d.id for d in compatible_drafters(p.models["qwen3.6-27b"], p.engines["vllm-nightly-mtp"], profiles=p)]
assert drafters == ["qwen-mtp-builtin"]
assert "turboquant_3bit_nc" in compatible_kv_formats(hw, p.engines["vllm-nightly-mtp"])
assert valid_tp_values(p.models["qwen3.6-27b"], 4) == [1, 2, 4]
PY

run_test "to_compose_name strict match resolves dual compose" <<'PY'
from scripts.lib.profiles.compat import load_profiles, to_compose_name
p = load_profiles()
name = to_compose_name(
    p.models["qwen3.6-27b"],
    p.engines["vllm-stable"],
    p.drafters["qwen-mtp-builtin"],
    "fp8_e4m3",
    2,
    1,
    workload=p.workloads["long-ctx-single"],
    weights_variant="autoround-int4",
    max_ctx=262144,
    max_num_seqs=2,
)
assert name == "vllm/dual", name
PY

run_test "FitsResult diagnostics populated on every call" <<'PY'
from scripts.lib.profiles.compat import load_profiles, fits
p = load_profiles()
r = fits([p.hardware["rtx-3090"]], p.models["qwen3.6-27b"], p.workloads["long-ctx-single"], p.engines["vllm-nightly-mtp"], tp=1, project_vram=False)
d = r.diagnostics
assert d["constraints_evaluated"] == [f"C{i}" for i in range(1, 17)]
assert "constraints_passed" in d and "constraints_failed" in d and "constraints_skipped" in d
assert isinstance(d["elapsed_ms"], float)
PY

run_test "canonical scenarios cover every registry tp" <<'PY'
# THE UNIFICATION GUARD (added 2026-08-15).
# CANONICAL_SCENARIOS is a hand-written enumeration; COMPOSE_REGISTRY grows
# independently. When vllm/qwen38-27b-multi8-max (tp=8) landed, the largest
# scenario was 4x -- so the self-test below reported 'no fitting canonical
# scenario' for a slug that diagnose-profile.sh passed at 15/16. The slug was
# fine; the scenario list simply could not describe an 8-card host.
#
# That failure mode is silent and MISLEADING (it reads as a broken compose), so
# assert coverage directly: every distinct tp in the registry must have at least
# one canonical scenario with that many GPUs.
#
# NOTE: diagnose_profile_cli.py deliberately does NOT read CANONICAL_SCENARIOS --
# it synthesises a scenario from the entry's own world size. The two answer
# different questions ('fits some real host' vs 'fits the host it implies'), so
# they are kept consistent by THIS test rather than by merging them.
from scripts.lib.profiles.compose_registry import COMPOSE_REGISTRY
from scripts.lib.profiles.canonical_scenarios import CANONICAL_SCENARIOS

sizes = {len(sc['hardware']) for sc in CANONICAL_SCENARIOS}
needed = {}
for name, e in COMPOSE_REGISTRY.items():
    tp = e.get('tp') if isinstance(e, dict) else getattr(e, 'tp', None)
    if tp:
        needed.setdefault(int(tp), []).append(name)
missing = {tp: slugs for tp, slugs in needed.items() if tp not in sizes}
for tp in sorted(needed):
    print(f"  tp={tp}: {len(needed[tp])} slug(s) -> canonical scenario " + ("MISSING" if tp in missing else "ok"))
assert not missing, (
    'registry uses tp values with no canonical scenario of that size: '
    + '; '.join(f"tp={tp} ({', '.join(sorted(s)[:3])})" for tp, s in sorted(missing.items()))
    + ' -- add a scenario to canonical_scenarios.py'
)
PY
run_test "self-test: all registry entries fit canonical scenarios" <<'PY'
from scripts.lib.profiles.compat import load_profiles, from_compose_name, calibration_status
from scripts.lib.profiles.compose_registry import COMPOSE_REGISTRY
from scripts.lib.profiles.canonical_scenarios import CANONICAL_SCENARIOS
p = load_profiles()
unfit = []
for compose_name in COMPOSE_REGISTRY:
    hit = None
    for sc in CANONICAL_SCENARIOS:
        hardware = [p.hardware[h] for h in sc["hardware"]]
        r = from_compose_name(compose_name, hardware=hardware, nvlink_active=sc["nvlink_active"], profiles=p)
        if r.valid:
            status, row = calibration_status(p, compose_name, hardware, r.effective_max_ctx)
            suffix = f"{status}"
            if row:
                suffix += f", {row.get('source')}"
            print(f"SELFTEST {compose_name} on {sc['name']}: PASS ({suffix})")
            hit = True
            break
    if not hit:
        unfit.append(compose_name)
assert not unfit, f"composes with no fitting canonical scenario: {unfit}"
PY

run_test "estate happy path: two disjoint instances on 4x3090" <<'PY'
from scripts.lib.profiles.compat import load_profiles, InstanceSpec, validate_estate
p = load_profiles()
instances = [
    InstanceSpec("qwen", "vllm/dual", (0, 1), 8010),
    InstanceSpec("gemma", "vllm/gemma-bf16-mtp", (2, 3), 8030),
]
r = validate_estate(instances, [p.hardware["rtx-3090"]] * 4, p, nvlink_active=False)
assert r.valid, (r.cross_instance_failures, {k: v.reasons for k, v in r.per_instance.items()})
PY

run_test "E1 estate GPU collision rejected" <<'PY'
from scripts.lib.profiles.compat import load_profiles, InstanceSpec, validate_estate
p = load_profiles()
instances = [
    InstanceSpec("a", "llamacpp/default", (0,), 8020),
    InstanceSpec("b", "llamacpp/default", (0,), 8021),
]
r = validate_estate(instances, [p.hardware["rtx-3090"], p.hardware["rtx-3090"]], p, nvlink_active=False)
assert not r.valid
assert any(msg.startswith("E1:") for msg in r.cross_instance_failures), r.cross_instance_failures
PY

run_test "E4 estate port collision rejected" <<'PY'
from scripts.lib.profiles.compat import load_profiles, InstanceSpec, validate_estate
p = load_profiles()
instances = [
    InstanceSpec("a", "llamacpp/default", (0,), 8020),
    InstanceSpec("b", "llamacpp/default", (1,), 8020),
]
r = validate_estate(instances, [p.hardware["rtx-3090"], p.hardware["rtx-3090"]], p, nvlink_active=False)
assert not r.valid
assert any(msg.startswith("E4:") for msg in r.cross_instance_failures), r.cross_instance_failures
PY

# (E3 estate NVLink-pairing scenarios removed with the nvlink-* composes —
#  see the C13 note above; the estate-NVLink machinery is dormant, follow-up tracked.)

run_test "estate per-instance failure bubbles up" <<'PY'
from scripts.lib.profiles.compat import load_profiles, InstanceSpec, validate_estate
p = load_profiles()
instances = [InstanceSpec("bad", "vllm/dual", (0,), 8010)]
r = validate_estate(instances, [p.hardware["rtx-3090"], p.hardware["rtx-3090"]], p, nvlink_active=False)
assert not r.valid
assert not r.per_instance["bad"].valid
PY

run_test "EstateResult diagnostics populated" <<'PY'
from scripts.lib.profiles.compat import load_profiles, InstanceSpec, validate_estate
p = load_profiles()
r = validate_estate([InstanceSpec("a", "llamacpp/default", (0,), 8020)], [p.hardware["rtx-3090"]], p, nvlink_active=False)
d = r.diagnostics
assert d["constraints_evaluated"] == ["E1", "E2", "E3", "E4"]
assert "constraints_passed" in d and "constraints_failed" in d
assert isinstance(d["elapsed_ms"], float)
PY

run_test "estate self-test: two llama.cpp instances on 2x3090" <<'PY'
from scripts.lib.profiles.compat import load_profiles, InstanceSpec, validate_estate
p = load_profiles()
instances = [
    InstanceSpec("llama-a", "llamacpp/default", (0,), 8020),
    InstanceSpec("llama-b", "llamacpp/mtp", (1,), 8021),
]
r = validate_estate(instances, [p.hardware["rtx-3090"], p.hardware["rtx-3090"]], p, nvlink_active=False)
assert r.valid, (r.cross_instance_failures, {k: v.reasons for k, v in r.per_instance.items()})
PY

run_test "estate self-test: Qwen plus Gemma on 4x3090" <<'PY'
from scripts.lib.profiles.compat import load_profiles, InstanceSpec, validate_estate
p = load_profiles()
instances = [
    InstanceSpec("qwen", "vllm/dual", (0, 1), 8010),
    InstanceSpec("gemma", "vllm/gemma-int8-mtp", (2, 3), 8032),
]
r = validate_estate(instances, [p.hardware["rtx-3090"]] * 4, p, nvlink_active=False)
assert r.valid, (r.cross_instance_failures, {k: v.reasons for k, v in r.per_instance.items()})
PY

run_test "estate self-test: official Google Gemma QAT TP=4 on 4x3090" <<'PY'
from pathlib import Path
from scripts.lib.profiles.compat import load_profiles, InstanceSpec, validate_estate
from scripts.lib.profiles.compose_registry import COMPOSE_REGISTRY
p = load_profiles()
entry = COMPOSE_REGISTRY["vllm/gemma-31b-multi-google-qat-w4a16"]
assert entry["drafter"] == "gemma-it-assistant", entry  # n=2 wins the measured n=1..4 sweep
compose = Path(entry["compose_path"]).read_text()
assert "${SPEC_N_MAX:-2}" in compose, "production MTP depth drifted from measured n=2"
assert "MTP_ACCEPT_MIN=${MTP_ACCEPT_MIN:-1.8}" in compose, "Gemma-specific AL floor missing"
instances = [
    InstanceSpec("gemma", "vllm/gemma-31b-multi-google-qat-w4a16", (0, 1, 2, 3), 8034),
]
r = validate_estate(instances, [p.hardware["rtx-3090"]] * 4, p, nvlink_active=False)
assert r.valid, (r.cross_instance_failures, {k: v.reasons for k, v in r.per_instance.items()})
PY

run_test "estate self-test: three-instance mix on 6x3090" <<'PY'
from scripts.lib.profiles.compat import load_profiles, InstanceSpec, validate_estate
p = load_profiles()
instances = [
    InstanceSpec("qwen", "vllm/dual", (0, 1), 8010),
    InstanceSpec("gemma", "vllm/gemma-bf16-mtp", (2, 3), 8030),
    InstanceSpec("llama", "llamacpp/default", (4,), 8020),
]
r = validate_estate(instances, [p.hardware["rtx-3090"]] * 6, p, nvlink_active=False)
assert r.valid, (r.cross_instance_failures, {k: v.reasons for k, v in r.per_instance.items()})
PY

run_test "strict keys: every shipped profile group loads under validation" <<'PY'
from scripts.lib.profiles.compat import load_profiles
p = load_profiles()  # raises UnknownProfileKeyError on any unknown key
import pathlib, yaml
want = {yaml.safe_load(f.read_text(encoding="utf-8"))["id"]
        for d in ("scripts/lib/profiles/models", "scripts/lib/profiles-local/models.d")
        for f in sorted(pathlib.Path(d).glob("*.yml"))}
assert want and set(p.models) == want, sorted(set(p.models) ^ want)
PY

run_test "strict keys: typo'd top-level model key fails naming file + closest key" <<'PY'
import shutil, tempfile
from pathlib import Path
from scripts.lib.profiles.compat import load_profiles, UnknownProfileKeyError
tmp = Path(tempfile.mkdtemp())
shutil.copytree("scripts/lib/profiles", tmp / "profiles")
(tmp / "profiles/models/typo.yml").write_text("""schema_version: 1
id: typo-model
display_name: Typo
family: qwen
hidden_size: 1
num_hidden_layers: 1
num_attn_heads: 1
num_kv_heads: 1
max_ctx_supported: 1
attention_k_eq_v: false
weights: {default: {path: /x, size_gb: 1, format: gguf, status: verified}}
default_weight_variant: default
valid_tp: [1]
descrition: oops
""")
try:
    load_profiles(tmp / "profiles")
except UnknownProfileKeyError as e:
    msg = str(e)
    assert "models/typo.yml" in msg, msg          # names the file
    assert "descrition" in msg, msg               # names the unexpected key
    assert "description" in msg, msg              # suggests the closest valid key
else:
    raise AssertionError("typo'd top-level key loaded silently")
PY

run_test "strict keys: typo'd weights-variant verify_glob fails with suggestion" <<'PY'
import shutil, tempfile
from pathlib import Path
from scripts.lib.profiles.compat import load_profiles, UnknownProfileKeyError
tmp = Path(tempfile.mkdtemp())
shutil.copytree("scripts/lib/profiles", tmp / "profiles")
(tmp / "profiles/models/typo.yml").write_text("""schema_version: 1
id: typo-model
display_name: Typo
family: qwen
hidden_size: 1
num_hidden_layers: 1
num_attn_heads: 1
num_kv_heads: 1
max_ctx_supported: 1
attention_k_eq_v: false
weights:
  default:
    path: /x
    size_gb: 1
    format: gguf
    status: verified
    verify_glb: '*.gguf'
default_weight_variant: default
valid_tp: [1]
""")
try:
    load_profiles(tmp / "profiles")
except UnknownProfileKeyError as e:
    msg = str(e)
    assert "models/typo.yml" in msg, msg
    assert "weights.default" in msg, msg
    assert "`verify_glb`" in msg and "verify_glob" in msg, msg
else:
    raise AssertionError("typo'd verify_glob loaded silently")
PY

run_test "strict keys: typo'd setup subkey fails with suggestion" <<'PY'
import shutil, tempfile
from pathlib import Path
from scripts.lib.profiles.compat import load_profiles, UnknownProfileKeyError
tmp = Path(tempfile.mkdtemp())
shutil.copytree("scripts/lib/profiles", tmp / "profiles")
(tmp / "profiles/models/typo.yml").write_text("""schema_version: 1
id: typo-model
display_name: Typo
family: qwen
hidden_size: 1
num_hidden_layers: 1
num_attn_heads: 1
num_kv_heads: 1
max_ctx_supported: 1
attention_k_eq_v: false
weights: {default: {path: /x, size_gb: 1, format: gguf, status: verified}}
default_weight_variant: default
valid_tp: [1]
setup:
  primarry: default
""")
try:
    load_profiles(tmp / "profiles")
except UnknownProfileKeyError as e:
    msg = str(e)
    assert "setup: unknown key `primarry`" in msg, msg
    assert "primary" in msg, msg
else:
    raise AssertionError("typo'd setup subkey loaded silently")
PY
run_test "engine schema: the nested checks inspect every curated engine (positive control)" <<'PY'
# The counts are derived from the YAML here, never written down: a pinned count
# makes every PR that adds an engine edit this test.
import pathlib, yaml
from scripts.lib.profiles import compat
files = sorted(pathlib.Path("scripts/lib/profiles/engines").glob("*.yml"))
docs = [yaml.safe_load(f.read_text(encoding="utf-8")) for f in files]
want = {
    "install": sum(isinstance(d.get("install"), dict) for d in docs),
    "vendored_overlays": sum(isinstance(e, dict) for d in docs for e in d.get("vendored_overlays") or []),
    "feature_provenance": sum(isinstance(v, dict) for d in docs
                              for v in (d.get("feature_provenance") or {}).values()),
}
scalar_provenance = sum(isinstance(v, str) for d in docs for v in (d.get("feature_provenance") or {}).values())
seen = {k: 0 for k in want}
real = compat._check_profile_keys
def spy(path, data, allowed, nested=None):
    if path.parent.name == "engines":
        for label, (block, _allowed) in (nested or {}).items():
            kind = label.split("[")[0].split(".")[0]
            if kind in seen and isinstance(block, dict):
                seen[kind] += 1
    return real(path, data, allowed, nested)
compat._check_profile_keys = spy
try:
    p = compat.load_profiles()
finally:
    compat._check_profile_keys = real
print(f"  {len(files)} engine profiles; nested blocks checked {seen}; "
      f"{scalar_provenance} string-form provenance entries accepted")
assert len(files) > 0 and len([e for e in p.engines if (pathlib.Path('scripts/lib/profiles/engines') / f'{e}.yml').is_file()]) == len(files)
assert all(n > 0 for n in want.values()), want      # the checks have real targets
assert seen == want, (seen, want)                   # and every one of them is visited
assert scalar_provenance > 0                         # the str form is in use and loads
for d in docs:
    assert d["type"] in compat.ENGINE_TYPES, d["id"]
    assert d["stability"] in compat.VALID_ENGINE_STABILITIES, d["id"]
PY

run_test "engine schema: a curated engine's bad nested key or value fails the load" <<'PY'
import shutil, tempfile
from pathlib import Path
import yaml
from scripts.lib.profiles.compat import load_profiles, ProfileError, UnknownProfileKeyError

base = Path(tempfile.mkdtemp())
shutil.copytree("scripts/lib/profiles", base / "clean" / "profiles")
load_profiles(base / "clean" / "profiles")   # the untouched copy loads, so each failure below is its plant

overlay_engine = next(f.name for f in sorted(Path("scripts/lib/profiles/engines").glob("*.yml"))
                      if (yaml.safe_load(f.read_text(encoding="utf-8")).get("vendored_overlays") or []))

def plant(name, engine, edit):
    root = base / name / "profiles"
    shutil.copytree("scripts/lib/profiles", root)
    f = root / "engines" / engine
    d = yaml.safe_load(f.read_text(encoding="utf-8"))
    edit(d)
    f.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True), encoding="utf-8")
    try:
        load_profiles(root)
    except ProfileError as exc:
        return exc
    raise AssertionError(f"{name}: planted violation in {engine} loaded silently")

e = plant("sepc", "vllm-stable.yml", lambda d: d["install"].update(sepc="x"))
assert isinstance(e, UnknownProfileKeyError), type(e)
assert "engines/vllm-stable.yml" in str(e) and "install: unknown key `sepc`" in str(e) and "`spec`" in str(e), e

e = plant("overlay", overlay_engine, lambda d: d["vendored_overlays"][0].update(purpse="x"))
assert isinstance(e, UnknownProfileKeyError), type(e)
assert f"engines/{overlay_engine}" in str(e) and "vendored_overlays[0]: unknown key `purpse`" in str(e), e

e = plant("provenance", "vllm-stable.yml",
          lambda d: d.setdefault("feature_provenance", {}).update(x={"author": "a", "statsu": "b"}))
assert isinstance(e, UnknownProfileKeyError) and "feature_provenance.x: unknown key `statsu`" in str(e), e

e = plant("type", "vllm-stable.yml", lambda d: d.update(type="vllm-typo"))
assert type(e) is ProfileError, type(e)               # a bad value, not an unknown key
assert "engines/vllm-stable.yml" in str(e) and "`type: vllm-typo`" in str(e), e

e = plant("stability", "vllm-stable.yml", lambda d: d.update(stability="preview"))
assert type(e) is ProfileError and "`stability: preview`" in str(e), e

# Wrong shapes: a clean ProfileError, never a raw ValueError / TypeError or a silent pass.
e = plant("stability-list", "vllm-stable.yml", lambda d: d.update(stability=["stable"]))
assert type(e) is ProfileError and "`stability: ['stable']`" in str(e), e     # unhashable: no TypeError
e = plant("install-shape", "vllm-stable.yml", lambda d: d.update(install="docker_image"))
assert type(e) is ProfileError and "`install` must be a mapping, got str" in str(e), e
e = plant("provenance-shape", "vllm-stable.yml", lambda d: d.update(feature_provenance=["x"]))
assert type(e) is ProfileError and "`feature_provenance` must be a mapping, got list" in str(e), e
e = plant("overlays-shape", "vllm-stable.yml", lambda d: d.update(vendored_overlays={"id": "x"}))
assert type(e) is ProfileError and "`vendored_overlays` must be a list, got dict" in str(e), e
e = plant("overlay-entry-shape", overlay_engine, lambda d: d["vendored_overlays"].append("bare-id"))
assert type(e) is ProfileError and "must be a mapping, got str" in str(e), e
shutil.rmtree(base)
PY

run_test "engine schema: a local engine's bad nested key or value only warns (warn-first)" <<'PY'
import os, shutil, subprocess, sys, tempfile
from pathlib import Path
tmp = Path(tempfile.mkdtemp())
shutil.copytree("scripts/lib/profiles", tmp / "profiles")
local = tmp / "profiles-local" / "engines.d"
local.mkdir(parents=True)
(local / "my-local-engine.yml").write_text("""schema_version: 1
id: my-local-engine
display_name: My local engine
type: llama-cpp
stability: preview
min_sm: 8.6
install:
  method: docker_image
  spec: example/image:tag
  sepc: typo
vendored_overlays:
  - id: my-patch
    purpse: typo
feature_provenance:
  my_feature:
    author: someone
    statsu: typo
""", encoding="utf-8")
code = (
    "import sys\n"
    "from scripts.lib.profiles.compat import load_profiles\n"
    "for _ in range(2):\n"
    "    p = load_profiles(__import__('pathlib').Path(sys.argv[1]))\n"
    "print('LOADED', 'my-local-engine' in p.engines, p.engines['my-local-engine'].type)\n")
res = subprocess.run([sys.executable, "-c", code, str(tmp / "profiles")], capture_output=True,
                     text=True, encoding="utf-8", env=dict(os.environ, CLUB3090_LOG_LEVEL="INFO"))
assert res.returncode == 0, res.stderr[-2000:]
assert res.stdout.strip().splitlines()[-1] == "LOADED True llama-cpp", res.stdout
warn = [ln for ln in res.stderr.splitlines() if "WARNING" in ln]
expect = ["`type: llama-cpp`", "(use `llama.cpp`)", "`stability: preview`",
          "install: unknown key `sepc`", "vendored_overlays[0]: unknown key `purpse`",
          "feature_provenance.my_feature: unknown key `statsu`"]
for frag in expect:
    hits = [ln for ln in warn if frag in ln]
    assert len(hits) == 1, (frag, warn)           # warned, and once although loaded twice
    assert "my-local-engine.yml" in hits[0] and "next minor release" in hits[0], hits[0]
assert all(ln.startswith("[compat] ") for ln in warn), warn   # one line each: grep -v '^\[compat\]' drops them

# The launchers load at CLUB3090_LOG_LEVEL=ERROR, so the loader's warning never shows
# there; switch.sh prints them through this subcommand instead, outside its capture.
res = subprocess.run([sys.executable, "scripts/lib/profiles/launch_compat.py", "local-engine-warnings",
                      "--profiles-root", str(tmp / "profiles")], capture_output=True, text=True,
                     encoding="utf-8", env=dict(os.environ, CLUB3090_LOG_LEVEL="ERROR"))
assert res.returncode == 0 and res.stdout == "", (res.returncode, res.stdout)
launch_warn = res.stderr.splitlines()
for frag in expect:
    assert sum(frag in ln for ln in launch_warn) == 1, (frag, launch_warn)
assert all(ln.startswith("[launch] WARNING ") for ln in launch_warn), launch_warn
import re
up = open("scripts/switch.sh", encoding="utf-8").read().split("\nup_variant() {", 1)[1]
call = up.index('python3 "$LAUNCH_PROFILE" local-engine-warnings')
assert call < up.index('export_variant_engine_pin "$v"'), "switch.sh: warnings after the pin export"
assert not re.search(r'\$\([^)]*local-engine-warnings', up), "switch.sh: warnings inside a capture"

# diagnose-profile prints the same as ⚠ lines for the engine it diagnoses.
from scripts.lib.profiles.diagnose_profile_cli import local_engine_warning_lines
lines = local_engine_warning_lines("my-local-engine", tmp / "profiles")
assert len(lines) == len(expect) - 1 and all(ln.startswith("  ⚠ local engine profile my-local-engine.yml") for ln in lines), lines
assert local_engine_warning_lines("vllm-stable", tmp / "profiles") == []
shutil.rmtree(tmp)
PY

echo ""
echo "test-profiles-compat: ok"
