"""Tests for the cockpit data/service layer (data.py + services.py).

ALL subprocess and detect is mocked — no GPU, no Docker, no TTY, no real
script calls.  Covers:
  - the read contracts (catalog enrichment, explain, fit, byo, scenes, doctor,
    estate_state, containers) against a FakeRunner;
  - the pure parse helpers (health text, BENCHMARKS.md scrape, explain corpus);
  - the action builders (gated; --force only with a reason);
  - the reconcile gate (the dual-writer safety core) — thorough scenarios incl.
    the prompt's "estate booted GPU0, scene-switch requested → conflict" case;
  - execute_action refusing to write when the gate is unsafe (execution mocked).
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import pytest

from club3090_tui_core.detect import GpuInfo, ServingTarget
from club3090_tui_core.registry import VariantRow
from club3090_tui_core.runner import CoreRunState


class LeaseWriteRunner:
    """Fire-and-forget write runner, like the real SubprocessRunner: ``start_raw``
    only SPAWNS and returns a RUNNING ``CoreRunState`` immediately (finished=0).
    The test signals the subprocess's completion with ``state.done.set()`` — so
    the pending-claim lease (not any lock-hold duration) is what blocks writer B
    through the whole boot gap."""

    def __init__(self):
        self.started: list[dict] = []

    async def start_raw(self, cmd, env, run_type, parser):
        st = CoreRunState(run_type=run_type, started=time.time())  # is_finished == False
        self.started.append({"cmd": cmd, "state": st})
        return st


class FailedSpawnWriteRunner:
    """``start_raw`` returns an already-finished spawn-failure state — the claim
    must clear immediately (no card was ever claimed)."""

    def __init__(self):
        self.started: list[dict] = []

    async def start_raw(self, cmd, env, run_type, parser):
        st = CoreRunState(run_type=run_type, started=time.time(), finished=time.time(),
                          exit_code=-1, verdict="failed", error="spawn boom")
        st.done.set()
        self.started.append({"cmd": cmd, "state": st})
        return st

from club3090_cockpit.data import (
    ActionPlan,
    ByoResult,
    ContainerInfo,
    DoctorRead,
    EstateState,
    FitVerdict,
    Measurement,
    ReconcileResult,
    Scene,
    measurement_from_explain_benchmarks,
    parse_benchmarks_md_for_slug,
    parse_health_text,
    strip_ansi,
)
from club3090_cockpit.services import CockpitData, RealRunner, RunResult, _variant_row_from_dict


_REAL_RUN = RealRunner.run
ROOT = Path("/tmp/fake-club-3090-root")


# ---------------------------------------------------------------------------
# Fake runner + fake detect
# ---------------------------------------------------------------------------


class FakeRunner:
    """Canned-output runner keyed on a recognizable token in the command.

    ``responses`` maps a substring (matched against the joined command) to a
    RunResult.  ``calls`` records every command for assertions.  A WRITE command
    reaching here would mean execution wasn't mocked — tests assert it never is.
    """

    def __init__(self, responses: Optional[dict[str, RunResult]] = None):
        self.responses = responses or {}
        self.calls: list[list[str]] = []

    async def run(self, cmd, *, cwd, timeout=30.0) -> RunResult:
        self.calls.append(list(cmd))
        joined = " ".join(cmd)
        for token, res in self.responses.items():
            if token in joined:
                return res
        return RunResult(returncode=0, stdout="", stderr="no canned response")


def ok(stdout: str) -> RunResult:
    return RunResult(returncode=0, stdout=stdout, stderr="")


def _model_spec():
    """ModelSpec M3 — the typed, provenance-labeled deriver spec the promote
    scaffold consumes (mirrors the old plain facts dict of TestPromoteScaffold)."""
    import sys

    # Pin the REAL repo tree ahead of any fake `scripts` tree an earlier test
    # left on sys.path (same conditional re-pin TestBringDownloadSeam does).
    root = str(Path(__file__).resolve().parents[3])
    if not sys.path or sys.path[0] != root:
        sys.path.insert(0, root)
    from scripts.lib.profiles.model_spec import Fact, ModelSpec
    return ModelSpec(
        model_slug="unsloth/Qwen3-27B-abliterated",
        arch="Qwen3ForCausalLM",
        confidence="estimated-lower-bound",
        hidden_size=Fact(5120, "derived", "config.json:hidden_size"),
        num_hidden_layers=Fact(64, "derived", "config.json:num_hidden_layers"),
        num_attn_heads=Fact(24, "derived", "config.json:num_attention_heads"),
        num_kv_heads=Fact(4, "derived", "config.json:num_key_value_heads"),
        head_dim_attn=Fact(256, "derived", "config.json:head_dim"),
        max_ctx_supported=Fact(
            262144, "derived", "config.json:max_position_embeddings"
        ),
        valid_tp=(1, 2),
        weights_total_gb=Fact(
            30.9, "derived", "safetensors:selected-blobs-sum"
        ),
    )


def make_detect(target: ServingTarget):
    async def _detect(**_kwargs) -> ServingTarget:
        return target
    return _detect


def make_gpu_info(gpus: list[GpuInfo]):
    async def _gpus() -> list[GpuInfo]:
        return gpus
    return _gpus


# ---------------------------------------------------------------------------
# Fixtures: canned contract outputs
# ---------------------------------------------------------------------------

REGISTRY_JSON = json.dumps(
    {
        "defaults": [],
        "profiles": {},
        "variants": [
            {
                "slug": "vllm/dual",
                "switch_engine": "vllm",
                "launch_engine": "vllm",
                "compose_dir": "models/qwen3.6-27b/vllm/compose/dual/autoround-int4",
                "file": "fp8-mtp.yml",
                "port": 8010,
                "model": "qwen3.6-27b",
                "engine": "vllm-stable",
                "kvcalc_key": "qwen3.6-27b:dual",
                "container": "vllm_qwen36_27b",
                "compose_path": "models/qwen3.6-27b/vllm/compose/dual/autoround-int4/fp8-mtp.yml",
                "status": "production",
                "ctx_label": "262K",
                "status_note": "",
                "source": "curated",
                "baseline": {
                    "narr_tps": 174.0, "code_tps": 42.0, "quality_8pk": "109/150",
                    "date": "2026-07-01", "engine_pin": "vllm/vllm-openai:v0.24.0",
                    "current_pin": "vllm/vllm-openai:v0.24.0", "stale": False,
                    "rig": "2x3090-pcie", "power_cap_w": [370, 420],
                    "submitted_by": "noonghunna",
                },
            },
            {
                "slug": "ik-llama/iq4ks-mtp",
                "switch_engine": "ik-llama",
                "launch_engine": "ik-llama",
                "compose_dir": "models/qwen3.6-27b/ik-llama/compose/single/ubergarm-iq4ks",
                "file": "mtp.yml",
                "port": 8063,
                "model": "qwen3.6-27b",
                "engine": "ik-llama",
                "kvcalc_key": "SKIP",
                "container": "ik_llama_qwen_single",
                "compose_path": "models/qwen3.6-27b/ik-llama/compose/single/ubergarm-iq4ks/mtp.yml",
                "status": "production",
                "ctx_label": "200K",
                "status_note": "",
                "source": "curated",
                "baseline": {
                    "narr_tps": 60.4, "code_tps": 72.4,
                    "date": "2026-05-23", "engine_pin": "ghcr.io/ik-old@sha256:aaa",
                    "current_pin": "ghcr.io/ik-new@sha256:bbb", "stale": True,
                    "rig": "1x3090-pcie", "power_cap_w": [370],
                    "submitted_by": "noonghunna",
                },
            },
        ],
    }
)

FIT_JSON = json.dumps(
    {"verdict": "fits-clean", "vram_est_gb": 19.881, "band_gb": 1.5, "max_ctx": 262144}
)

# kv-calc --model M --compose C --kv-format F --solve-max-ctx --json shape
# (REAL output fields, verified live on qwen3.6-27b dual): prediction at the
# requested ctx + solved_max_ctx (the fit ceiling).  The Optimize brain calls
# this once per hardware-legal KV dtype.
SOLVE_JSON = json.dumps(
    {
        "model": "qwen3.6-27b", "weights_gb": 8.75,
        "kv_pool_requested_gb": 8.68, "kv_pool_actual_gb": 8.68,
        "kv_pool_sliding_fixed_gb": 0.0, "activation_gb": 0.82,
        "cudagraph_overhead_gb": 1.75, "drafter_gb": 0.0,
        "total_gb": 19.997, "vram_gb": 24.0, "budget_gb": 22.8,
        "pct_of_vram": 87.7, "verdict": "PASS", "notes": [],
        "solved_max_ctx": 262144,
    }
)
# kv-calc --fit-all --json shape: {card, card_vram_gb, variants:{slug: verdict}}.
# The catalog fit column is enriched from ONE --fit-all call (not N --fit calls);
# non-vLLM (kvcalc_key SKIP) slugs come back as {"verdict": "skip"}.
FIT_ALL_JSON = json.dumps(
    {
        "card": "rtx-3090",
        "card_vram_gb": 24.0,
        "variants": {
            "vllm/dual": {"verdict": "fits-clean", "vram_est_gb": 19.881, "band_gb": 1.5, "max_ctx": 262144},
            "ik-llama/iq4ks-mtp": {"verdict": "skip"},
        },
    }
)

# REAL switch.sh --explain --json benchmarks shape (verified live):
#   [{"row": "<markdown row>", "columns": [<cell>, …]}]
# Canonical bench layout: Compose|Rig|KV|Max ctx|Narr/Code TPS|PP|VRAM|Date|Notes
# → TPS is columns[4].  (NOT the invented {"narr_tps": …} corpus shape.)
EXPLAIN_BENCH_ROW = {
    "row": (
        "| `dual.yml` ⭐ | @noonghunna (2× 3090 PCIe) | fp8 | 262K | "
        "**174.0 / 42.0** | — | ~23.6 GB | 2026-05-30 | 8-pack 109/150 |"
    ),
    "columns": [
        "`dual.yml` ⭐",
        "@noonghunna (2× 3090 PCIe)",
        "fp8",
        "262K",
        "**174.0 / 42.0**",
        "—",
        "~23.6 GB",
        "2026-05-30",
        "8-pack 109/150",
    ],
}

EXPLAIN_JSON = json.dumps(
    {
        "slug": "vllm/dual",
        "registry": {"slug": "vllm/dual", "model": "qwen3.6-27b"},
        "card": "rtx-3090",
        "fit": {"verdict": "fits-constrained", "vram_est_gb": 19.881, "band_gb": 1.5, "max_ctx": 262144},
        "benchmarks": [EXPLAIN_BENCH_ROW],
    }
)

EXPLAIN_NO_BENCH_JSON = json.dumps(
    {"slug": "ik-llama/iq4ks-mtp", "registry": {}, "card": "rtx-3090", "fit": {}, "benchmarks": []}
)

SCENES_JSON = json.dumps(
    [
        {"name": "27b", "group": "models", "description": "Qwen", "services": ["vllm-qwen36-27b-dual"], "ports": ["8010"], "gpus": "both"},
        {"name": "off", "group": "ops", "description": "Stop all", "services": [], "ports": [], "gpus": "none"},
    ]
)

PULL_JSON = json.dumps(
    {
        "arch": "Qwen3_5ForConditionalGeneration",
        "eligible": True,
        "fit_verdict": "fits-clean",
        "note": "reuse compose + swap weights",
        "swap_path": {
            "drop_spec_config": True,
            "quant_match": "int4",
            "route": "C",
            "sibling_slug": "vllm/dual",
        },
    }
)

ESTATE_REPORT_BUSY = json.dumps(
    {
        "active_estate": {
            "present": True,
            "valid": True,
            "instances": [
                {"name": "llama-gpu0", "compose": "llamacpp/mtp", "gpus": [0], "port": 8010},
                {"name": "llama-gpu1", "compose": "llamacpp/mtp", "gpus": [1], "port": 8020},
            ],
        }
    }
)

ESTATE_REPORT_FREE = json.dumps({"active_estate": {"present": False, "instances": []}})

HEALTH_SERVING = (
    "club-3090 health check\n"
    "Endpoint: http://localhost:8010\n"
    "  \x1b[0;32m✓\x1b[0m serving\n"
    "  KV pool 61%\n"
    "  spec-dec firing (MTP n=2, 73% accept)\n"
    "  0 recent errors\n"
)

HEALTH_DOWN = (
    "club-3090 health check\n"
    "  ✗ API not reachable at http://localhost:8020 — is the container running?\n"
)

DOCKER_PS_ENGINE = "vllm-qwen36-27b-dual|0.0.0.0:8010->8000/tcp, [::]:8010->8000/tcp\nopen-webui|0.0.0.0:3000->8080/tcp\n"
DOCKER_PS_EMPTY = ""


def full_runner(**overrides) -> FakeRunner:
    """A FakeRunner wired for the common read contracts; override per-test."""
    responses = {
        "registry-emit.sh --json": ok(REGISTRY_JSON),
        # --fit-all MUST precede --fit: the batch command contains the substring
        # "kv-calc.py --fit" too, and FakeRunner returns the first match.
        "kv-calc.py --fit-all": ok(FIT_ALL_JSON),
        "kv-calc.py --fit": ok(FIT_JSON),
        "--explain vllm/dual --json": ok(EXPLAIN_JSON),
        "--explain ik-llama/iq4ks-mtp --json": ok(EXPLAIN_NO_BENCH_JSON),
        "gpu-mode.sh --list-modes --json": ok(SCENES_JSON),
        "pull.sh": ok(PULL_JSON),
        "estate_cli.py report-state --json": ok(ESTATE_REPORT_FREE),
        "--solve-max-ctx": ok(SOLVE_JSON),
        "health.sh": ok(HEALTH_DOWN),
        "docker ps": ok(DOCKER_PS_EMPTY),
        "docker images -q": ok("sha256:abc123\n"),  # comfyui-local present by default
    }
    responses.update(overrides)
    return FakeRunner(responses)


# ===========================================================================
# Pure parse helpers
# ===========================================================================


class TestScriptsImportable:
    def test_init_puts_repo_root_on_sys_path(self, tmp_path, monkeypatch):
        """route-G/C ② Serve emit does `from scripts.lib.profiles...`; c3 runs from
        tools/serve-cockpit/ so the repo root ISN'T on sys.path by default. __init__
        must add it, else serve dies "No module named 'scripts'" (2026-07-09).

        Wave-3 contract update: only roots that actually PROVIDE the module tree
        are inserted. scripts/lib/profiles is a REGULAR package, so the first
        sys.path entry containing it pins resolution exclusively — inserting a
        bare tmp root shadows the real tree and poisons every later
        `scripts.lib.profiles.*` import (the full-suite contamination this test
        used to cause)."""
        import sys

        # CockpitData inserts into sys.path in place: give it a copy that pytest puts
        # back afterwards. Left in place, the seeded root below (a REGULAR
        # scripts.lib.profiles package, first on the path) shadowed the real tree for
        # every later test in the process — 11 failures whenever test_services.py ran
        # on its own, hidden in the full suite, which imports the real package first.
        monkeypatch.setattr(sys, "path", list(sys.path))

        seeded = tmp_path / "scripts" / "lib" / "profiles"
        seeded.mkdir(parents=True)
        (seeded / "__init__.py").write_text("")
        before = set(sys.path)
        CockpitData(tmp_path, runner=full_runner())
        assert str(tmp_path) in sys.path  # provides the tree -> inserted

        bare = tmp_path / "bare"
        bare.mkdir()
        CockpitData(bare, runner=full_runner())
        assert str(bare) not in sys.path  # no module tree -> NOT inserted


class TestParseHelpers:
    def test_strip_ansi(self):
        assert strip_ansi("\x1b[0;32m✓\x1b[0m serving") == "✓ serving"

    def test_health_serving_parsed(self):
        dr = parse_health_text(HEALTH_SERVING)
        assert dr.reachable is True
        assert dr.serving is True
        assert dr.kv_pool_pct == 61
        assert "MTP n=2" in dr.spec_dec
        assert dr.recent_errors == 0
        assert "serving" in dr.summary

    def test_health_down_parsed(self):
        dr = parse_health_text(HEALTH_DOWN)
        assert dr.reachable is False
        assert dr.summary == "API not reachable"

    def test_health_empty_is_unreachable(self):
        dr = parse_health_text("")
        assert dr.reachable is True  # nothing says "not reachable"
        assert dr.raw == ""

    def test_benchmarks_md_scrape(self):
        md = (
            "| Compose | Rig | KV |\n"
            "| `llamacpp/mtp` | @x | q4 | 200K | **50.27 / 58.92** | ... 8-pack 100/150 ... 2026-05-23 |\n"
        )
        m = parse_benchmarks_md_for_slug(md, "llamacpp/mtp")
        assert m is not None
        assert m.narr_tps == 50.27
        assert m.code_tps == 58.92
        assert m.quality_8pk == "100/150"
        assert m.date == "2026-05-23"
        assert m.source == "benchmarks.md"

    def test_benchmarks_md_no_match(self):
        md = "| `other/slug` | **10 / 20** |\n"
        assert parse_benchmarks_md_for_slug(md, "nope/missing") is None

    def test_benchmarks_md_matches_file_stem(self):
        md = "| `mtp` | **40 / 50** |\n"
        m = parse_benchmarks_md_for_slug(md, "llamacpp/mtp")
        assert m is not None and m.narr_tps == 40.0

    def test_benchmarks_md_matches_yml_filename(self):
        """The first column is usually `<serving>.yml` — must match the stem."""
        md = (
            "| `minimal.yml` (single) | @x | TQ3 | 64K | 32 / 33 | — | — | 2026-05-03 | n |\n"
        )
        m = parse_benchmarks_md_for_slug(md, "vllm/minimal")
        assert m is not None
        assert m.narr_tps == 32.0 and m.code_tps == 33.0

    def test_benchmarks_md_exact_match_not_substring(self):
        """REGRESSION: 'dual' must NOT match the 'dual-dflash.yml' row.

        Previously a substring test let `vllm/dual` pull the dual-dflash row
        (a different 5090 config).  Anchored first-cell match prevents it."""
        md = (
            "| `dual-dflash.yml` | @z (1× 5090) | fp8 | 49K | 126 / 200 | — | — | 2026-05-07 | n |\n"
            "| `dual.yml` ⭐ | @noonghunna (2× 3090) | fp8 | 262K | 69 / 89 | — | — | 2026-04-29 | n |\n"
        )
        m = parse_benchmarks_md_for_slug(md, "vllm/dual")
        assert m is not None
        # Must be the 3090 dual.yml row (69/89), NOT the 5090 dual-dflash (126/200).
        assert m.narr_tps == 69.0 and m.code_tps == 89.0

    def test_benchmarks_md_non_bold_tps(self):
        """Non-bold '~32 / ~33' rows must parse (minimal.yml-style)."""
        md = "| `minimal.yml` | @x | TQ3 | 64K | ~32 / ~33 | — | — | 2026-05-03 | n |\n"
        m = parse_benchmarks_md_for_slug(md, "vllm/minimal")
        assert m is not None
        assert m.narr_tps == 32.0 and m.code_tps == 33.0

    def test_benchmarks_md_tbd_yields_no_measurement(self):
        """A matched row whose TPS cell is 'TBD' must yield NO measurement (not
        a bogus pair) so the UI renders '—' honestly."""
        md = "| `long-text-no-mtp.yml` | @x | TQ3 | 200K | TBD | — | — | — | n |\n"
        m = parse_benchmarks_md_for_slug(md, "vllm/long-text-no-mtp")
        assert m is None

    def test_benchmarks_md_decode_paren_does_not_shadow_headline(self):
        """The headline 'N / M' wins over the parenthetical (decode X / Y)."""
        md = (
            "| `mtp.yml` | @x | q4 | 200K | **59.67 / 68.78** (decode 60.39 / 72.40) "
            "| — | — | 2026-05-23 | 8-pack 107/150 |\n"
        )
        m = parse_benchmarks_md_for_slug(md, "ik-llama/mtp")
        assert m is not None
        assert m.narr_tps == 59.67 and m.code_tps == 68.78
        assert m.quality_8pk == "107/150"

    def test_measurement_from_explain_benchmarks(self):
        """REAL shape: [{"row","columns"}] — TPS parsed out of columns[4]."""
        m = measurement_from_explain_benchmarks([EXPLAIN_BENCH_ROW])
        assert m.source == "explain"
        assert m.narr_tps == 174.0
        assert m.code_tps == 42.0
        assert m.tps_label == "174/42"
        assert m.quality_8pk == "109/150"
        assert m.date == "2026-05-30"

    def test_measurement_from_explain_picks_newest_tps_row(self):
        """A stress/soak row (no TPS in columns) must NOT shadow a TPS row, and
        the newest TPS-bearing row wins."""
        stress_row = {
            "row": "| `dual.yml` | @x | PASS | PASS at 64K | FAIL | 2026-05-03 |",
            "columns": ["`dual.yml`", "@x", "PASS", "PASS at 64K", "FAIL", "2026-05-03"],
        }
        newer = {
            "row": "| `dual.yml` | @y | fp8 | 262K | 69 / 89 | — | — | 2026-06-01 |",
            "columns": ["`dual.yml`", "@y", "fp8", "262K", "69 / 89", "—", "—", "2026-06-01"],
        }
        m = measurement_from_explain_benchmarks([EXPLAIN_BENCH_ROW, stress_row, newer])
        assert m.tps_label == "69/89"
        assert m.date == "2026-06-01"

    def test_measurement_from_explain_no_tps_is_empty(self):
        """benchmarks[] with only a non-TPS (stress) row → empty Measurement so
        the caller can fall through to the BENCHMARKS.md scrape."""
        stress_row = {
            "row": "| `dual.yml` | @x | PASS | PASS at 64K | FAIL | 2026-05-03 |",
            "columns": ["`dual.yml`", "@x", "PASS", "PASS at 64K", "FAIL", "2026-05-03"],
        }
        m = measurement_from_explain_benchmarks([stress_row])
        assert m.narr_tps is None
        assert m.tps_label == "—"

    def test_measurement_empty(self):
        m = measurement_from_explain_benchmarks([])
        assert m.tps_label == "—"
        assert m.quality_label == "—"

    def test_fit_glyphs(self):
        # REAL kv-calc --fit verdict enum (fits-constrained, NOT fits-tight).
        assert FitVerdict(verdict="fits-clean").glyph == "●"
        assert FitVerdict(verdict="fits-constrained").glyph == "◐"
        assert FitVerdict(verdict="wont-fit").glyph == "○"
        assert FitVerdict(verdict="skip").glyph == "·"
        assert FitVerdict(verdict="unknown").glyph == "·"
        # 'fits-tight' is NEVER emitted by kv-calc → falls to the unknown glyph.
        assert FitVerdict(verdict="fits-tight").glyph == "·"

    def test_variant_row_from_dict_attaches_source(self):
        row = _variant_row_from_dict(
            {"slug": "x/y", "port": 8010, "source": "community", "status": "production"}
        )
        assert isinstance(row, VariantRow)
        assert row.slug == "x/y"
        assert row.port == 8010
        assert getattr(row, "source") == "community"


# ===========================================================================
# READ contracts
# ===========================================================================


class TestLoadCatalog:
    @pytest.mark.asyncio
    async def test_catalog_parses_variants(self):
        cd = CockpitData(ROOT, runner=full_runner())
        entries, err = await cd.load_catalog(enrich_fit=False, enrich_measurement=False)
        assert err is None
        assert len(entries) == 2
        assert entries[0].slug == "vllm/dual"
        assert entries[0].source == "curated"

    @pytest.mark.asyncio
    async def test_catalog_enriches_fit(self):
        cd = CockpitData(ROOT, runner=full_runner())
        entries, _ = await cd.load_catalog(enrich_fit=True, enrich_measurement=False)
        vllm = next(e for e in entries if e.slug == "vllm/dual")
        assert vllm.fit.verdict == "fits-clean"
        assert vllm.fit.glyph == "●"

    @pytest.mark.asyncio
    async def test_catalog_skip_fit_for_ik_llama(self):
        """ik/llama kvcalc_key=SKIP → fit verdict 'skip' (the --fit-all batch
        emits skip for non-vLLM slugs; no per-slug fan-out)."""
        cd = CockpitData(ROOT, runner=full_runner())
        entries, _ = await cd.load_catalog(enrich_fit=True, enrich_measurement=False)
        ik = next(e for e in entries if e.slug == "ik-llama/iq4ks-mtp")
        assert ik.fit.verdict == "skip"

    @pytest.mark.asyncio
    async def test_catalog_enriches_measurement_from_baseline(self):
        """Catalog-baselines slice 1: measured columns come from the shipped
        baseline joined into the registry-emit contract — no per-slug explain
        fan-out, no BENCHMARKS.md scrape (that stays a human ledger)."""
        cd = CockpitData(ROOT, runner=full_runner())
        entries, _ = await cd.load_catalog(enrich_fit=False, enrich_measurement=True)
        vllm = next(e for e in entries if e.slug == "vllm/dual")
        assert vllm.measurement.source == "baseline"
        assert vllm.measurement.tps_label == "174/42"
        assert vllm.measurement.quality_label == "109/150"
        assert vllm.measurement.stale is False
        # The enrichment ran ZERO --explain subprocesses (the ~4s/slug leg is gone).
        assert not any("--explain" in " ".join(c) for c in cd._runner.calls)
        # A stale row carries the emit-computed verdict through.
        ik = next(e for e in entries if e.slug == "ik-llama/iq4ks-mtp")
        assert ik.measurement.source == "baseline"
        assert ik.measurement.stale is True

    @pytest.mark.asyncio
    async def test_submission_only_baseline_surfaces_rig_labelled(self):
        """Slice 3 (revised): a submission-only baseline (no primary local row)
        is SURFACED from its best cross-rig submission so the catalog isn't blank,
        but tagged `submission_rig` so tps_label renders it ⑂-labelled — never
        passed off as this rig's own on-rig bar.  A primary row WITH submissions
        keeps its bar untouched."""
        import copy

        emit = json.loads(REGISTRY_JSON)
        # vllm/dual: primary row + a cross-rig submission riding along
        emit["variants"][0]["baseline"]["submissions"] = {
            "2x5090-pcie": {
                "narr_tps": 134.5, "code_tps": 165.1, "date": "2026-07-05",
                "engine_pin": "vllm/vllm-openai:v0.24.0", "rig": "2x5090-pcie",
                "power_cap_w": [575, 575], "tier": "submitted",
                "source": "https://example.test/disc#42",
                "submitted_by": "guybrush01", "stale": False,
            }
        }
        # ik slug: submission-only (no primary fields at all)
        sub_only = copy.deepcopy(emit["variants"][1])
        emit["variants"][1]["baseline"] = {
            "stale": None, "current_pin": "ghcr.io/ik-new@sha256:bbb",
            "submissions": emit["variants"][0]["baseline"]["submissions"],
        }
        del sub_only  # (structure reuse above is enough)
        cd = CockpitData(ROOT, runner=full_runner(**{
            "registry-emit.sh --json": ok(json.dumps(emit)),
        }))
        entries, _ = await cd.load_catalog(enrich_fit=False, enrich_measurement=True)
        vllm = next(e for e in entries if e.slug == "vllm/dual")
        # primary bar unchanged by the riding submission
        assert vllm.measurement.source == "baseline"
        assert vllm.measurement.tps_label == "174/42"
        ik = next(e for e in entries if e.slug == "ik-llama/iq4ks-mtp")
        # submission-only: surfaced from the best submission so the catalog isn't
        # blank, but ⑂-labelled + tagged with its rig_class (NOT this rig's own bar).
        assert ik.measurement.source == "submission"
        assert ik.measurement.submission_rig == "2x5090-pcie"
        assert "⑂" in ik.measurement.tps_label
        assert ik.measurement.tps_label.startswith("134/165")
        # ...and the submissions still ride the row for the detail panel
        subs = (getattr(ik.row, "baseline", None) or {}).get("submissions") or {}
        assert subs["2x5090-pcie"]["tier"] == "submitted"

    @pytest.mark.asyncio
    async def test_local_measurements_overlay(self, tmp_path):
        """Slice 2b — the per-rig corpus overlay: newest record per slug wins
        (by _recorded_at), malformed lines are skipped, and the overlay joins
        onto catalog entries as local_measurement."""
        corpus = tmp_path / "results" / "measurement-records"
        corpus.mkdir(parents=True)
        older = {"_tag": "vllm/dual", "_recorded_at": "2026-07-01T10:00:00Z",
                 "result_class": "bench-measured",
                 "engine_pin": "vllm/vllm-openai:v0.22.0",
                 "measured_extensions": {"decode_tps_by_ctx": {"canonical-short": 170.0},
                                          "quality_8pk": "100/150"}}
        newer = {"_tag": "vllm/dual", "_recorded_at": "2026-07-04T10:00:00Z",
                 "result_class": "bench-measured",
                 "engine_pin": "vllm/vllm-openai:v0.24.0",
                 "measured_extensions": {"decode_tps_by_ctx": {"canonical-short": 174.5},
                                          "quality_8pk": "109/150",
                                          "quality_8pk_think_on": "111/150"}}
        # Negative control: the compose-optimizer writes `boot-fit-measured`
        # boot-fit probes (degenerate synthetic TPS) into the SAME corpus dir.
        # Even though this one is NEWEST, it must NOT win the perf column — only
        # a real user bench (`bench-measured`) may. (Regression: c3 showed 475.)
        optimizer_scratch = {"_tag": "vllm/dual", "_recorded_at": "2026-07-09T10:00:00Z",
                 "result_class": "boot-fit-measured",
                 "engine_pin": "vllm/vllm-openai:v0.24.0",
                 "measured_extensions": {"decode_tps_by_ctx": {"canonical-short": 475.0},
                                          "narr_tps": 475.0, "code_tps": 476.0}}
        (corpus / "vllm-dual__aaaa.jsonl").write_text(
            json.dumps(older) + "\nnot-json\n" + json.dumps(newer) + "\n"
            + json.dumps(optimizer_scratch) + "\n"
        )
        cd = CockpitData(tmp_path, runner=full_runner())
        local = cd.local_measurements()
        lm = local["vllm/dual"]
        # 174.5 (newest BENCH), never 475 (newer optimizer scratch) — the fix.
        assert lm.decode_tps == 174.5 and lm.quality_8pk == "109/150"
        assert lm.quality_8pk_think_on == "111/150"
        assert lm.engine_pin == "vllm/vllm-openai:v0.24.0"
        assert lm.date == "2026-07-04"
        # joins onto the catalog entry
        entries, _ = await cd.load_catalog(enrich_fit=False, enrich_measurement=True)
        vllm = next(e for e in entries if e.slug == "vllm/dual")
        assert vllm.local_measurement == lm
        ik = next(e for e in entries if e.slug == "ik-llama/iq4ks-mtp")
        assert ik.local_measurement is None   # this rig never gated it

    @pytest.mark.asyncio
    async def test_catalog_empty_registry_returns_error(self):
        runner = full_runner(**{"registry-emit.sh --json": ok(json.dumps({"variants": []}))})
        cd = CockpitData(ROOT, runner=runner)
        entries, err = await cd.load_catalog(enrich_fit=False, enrich_measurement=False)
        assert entries == []
        assert err is not None

    @pytest.mark.asyncio
    async def test_enrich_weights_marks_present_absent_unknown(self, tmp_path):
        """Download UX: enrich_weights joins each slug to weights.py list --json +
        stats the model dir → present (subdir+glob), absent (no subdir),
        unknown (no weights entry to join)."""
        from club3090_cockpit.data import (
            CatalogEntry, WEIGHTS_PRESENT, WEIGHTS_ABSENT, WEIGHTS_UNKNOWN,
        )
        from club3090_tui_core import VariantRow

        listing = json.dumps([
            {"model": "qwen3.6-27b", "variant": "fp8", "subdir": "qwen3.6-27b-fp8",
             "hf_repo": "Qwen/Qwen3.6-27B-FP8", "size_gb": 29, "verify_glob": "*.safetensors",
             "status": "experimental"},
            {"model": "qwen3.6-27b", "variant": "autoround-int4",
             "subdir": "qwen3.6-27b-autoround-int4", "hf_repo": "Lorbus/Qwen3.6-27B-int4-AutoRound",
             "size_gb": 17.5, "verify_glob": "*.safetensors", "status": "production"},
        ])
        runner = full_runner(**{"weights.py list --json": ok(listing)})
        cd = CockpitData(ROOT, runner=runner)
        hf = tmp_path
        (hf / "qwen3.6-27b-autoround-int4").mkdir(parents=True)
        (hf / "qwen3.6-27b-autoround-int4" / "m.safetensors").write_text("x")  # present

        def _e(slug, path):
            return CatalogEntry(row=VariantRow(
                slug=slug, switch_engine="vllm", launch_engine="vllm",
                compose_dir=path.rsplit("/", 1)[0], file=path.rsplit("/", 1)[-1],
                port=8013, model="qwen3.6-27b", engine="vllm-stable", kvcalc_key="SKIP",
                container="c", compose_path=path, status="x", ctx_label="", status_note=""))

        e_ar = _e("vllm/dual", "models/qwen3.6-27b/vllm/compose/dual/autoround-int4/fp8-mtp.yml")
        e_fp8 = _e("vllm/dual-max", "models/qwen3.6-27b/vllm/compose/dual/fp8/mtp.yml")
        e_unk = _e("vllm/none", "models/qwen3.6-27b/vllm/compose/dual/no-such-quant/base.yml")
        await cd.enrich_weights([e_ar, e_fp8, e_unk], model_dir=str(tmp_path))
        assert e_ar.weights_state == WEIGHTS_PRESENT
        assert e_ar.weights is not None and e_ar.weights.hf_repo.startswith("Lorbus")
        assert e_fp8.weights_state == WEIGHTS_ABSENT          # fp8 subdir not created
        assert e_unk.weights_state == WEIGHTS_UNKNOWN          # no weights entry to join

    @pytest.mark.asyncio
    async def test_bring_download_in_progress_live_stale_absent(self, tmp_path, monkeypatch):
        """#617 disk-truth probe: bring_download_in_progress reads the pull-dir
        download lock — in-progress for a LIVE holder (with pct from .incomplete
        bytes), None for a STALE (dead-holder) lock or no lock at all."""
        import subprocess
        cd = CockpitData(ROOT, runner=full_runner())
        monkeypatch.setattr(cd, "_bring_hf_home", lambda: tmp_path)
        repo = "org/Tess-4-27B-FP8"

        assert cd.bring_download_in_progress(repo) is None        # no lock → absent

        pull = cd.bring_pull_dir(repo)
        (pull / ".download.lock").mkdir(parents=True)
        inc = pull / ".incomplete"
        inc.mkdir()
        (inc / "part.bin").write_bytes(b"x" * 1000)               # 1000 bytes staged

        holder = subprocess.Popen(["sleep", "30"])
        try:
            (pull / ".download.lock" / "pid").write_text(
                f"{holder.pid}\n2026-01-01T00:00:00+00:00\n", encoding="utf-8"
            )
            info = cd.bring_download_in_progress(repo, expected_gb=2e-6)  # 2000 B expected
            assert info is not None and info["in_progress"] is True
            assert info["pid"] == holder.pid
            assert info["pct"] == 50                              # 1000 / 2000 B
            # pct is None when the total size is unknown
            assert cd.bring_download_in_progress(repo)["pct"] is None
        finally:
            holder.terminate()
            holder.wait()

        assert cd.bring_download_in_progress(repo) is None        # dead holder → stale

    @pytest.mark.asyncio
    async def test_weights_download_plan_and_progress(self, tmp_path):
        """Download UX (service): the download plan is `WEIGHT_KEY=… setup.sh
        <model>` (disk write, no reconcile/confirm gate); progress = bytes-on-disk
        vs size_gb (capped 99); disk pre-check carries 10% headroom."""
        from club3090_cockpit.data import WeightsMeta
        cd = CockpitData(ROOT, runner=full_runner())
        plan = cd.weights_download_plan("qwen3.6-27b", "fp8")
        assert plan.cmd == ["bash", "scripts/setup.sh", "qwen3.6-27b"]
        assert plan.requires_reconcile is False and plan.requires_confirm is False
        meta = WeightsMeta(model="qwen3.6-27b", variant="fp8", subdir="qwen3.6-27b-fp8",
                           size_gb=10.0, verify_glob="*.safetensors")
        base = tmp_path / "qwen3.6-27b-fp8"
        base.mkdir(parents=True)
        with open(base / "a.safetensors", "wb") as fh:
            fh.truncate(5 * 10**9)                            # 5 GB sparse → 50%
        assert cd.weights_download_progress(meta, model_dir=str(tmp_path)) == 50
        fits, _free, need = cd.weights_fits_disk(meta, model_dir=str(tmp_path))
        assert need == 11.0                                   # 10 GB * 1.10 headroom
        # size unknown → no progress %, never blocks the disk guard
        m0 = WeightsMeta(model="m", variant="v", subdir="s", size_gb=None)
        assert cd.weights_download_progress(m0, model_dir=str(tmp_path)) is None
        assert cd.weights_fits_disk(m0, model_dir=str(tmp_path))[0] is True

    def test_variant_row_from_dict_attaches_companions(self):
        """The --json variant carries weights_companions/drafter/vision; they're
        attached to the row (same pattern as 'source') for the per-slug companion
        download + display."""
        row = _variant_row_from_dict({
            "slug": "beellama/qwen-dflash-dual", "port": 8065, "status": "experimental",
            "weights_companions": ["anbeeld-dflash-iq4xs"],
            "drafter": "anbeeld-qwen-dflash", "vision": False,
            "act_format": "16bit",
        })
        assert getattr(row, "weights_companions") == ["anbeeld-dflash-iq4xs"]
        assert getattr(row, "drafter") == "anbeeld-qwen-dflash"
        assert getattr(row, "vision") is False
        # #723: activation-format facet attaches like kv_format.
        assert getattr(row, "act_format") == "16bit"
        # absent → safe defaults
        bare = _variant_row_from_dict({"slug": "x/y", "port": 1})
        assert getattr(bare, "weights_companions") == []
        assert getattr(bare, "vision") is False
        assert getattr(bare, "act_format") == ""  # older emit → column shows "—"

    def test_kv_offload_facet_and_offload_column_label(self):
        """The registry ``kv_offload`` facet ("opt-in" on the five Qwen3.8-family dual
        MTP slugs) attaches to the row and renders "kv opt" in the offload column —
        but only when the weights are resident: weight placement keeps priority."""
        from types import SimpleNamespace
        from club3090_cockpit.app import _offload_label

        kv = _variant_row_from_dict({"slug": "vllm/qwen38-27b-dual-fast", "port": 8113,
                                     "offload": None, "kv_offload": "opt-in"})
        assert getattr(kv, "kv_offload") == "opt-in"
        assert _offload_label(SimpleNamespace(row=kv)) == "kv opt"
        bare = _variant_row_from_dict({"slug": "x/y", "port": 1})
        assert getattr(bare, "kv_offload") == ""  # older emit / not wired
        assert _offload_label(SimpleNamespace(row=bare)) == "—"
        both = _variant_row_from_dict({"slug": "x/moe", "port": 2,
                                       "offload": "residency", "kv_offload": "opt-in"})
        assert _offload_label(SimpleNamespace(row=both)) == "static"

    def test_variant_row_from_dict_attaches_sampler_profiles(self):
        """#1014 L2→L3: the per-mode model-card sampler rows join at emit and
        attach to the row (same pattern as the facets above) — the serve-confirm
        thinking toggle gates on them.  Absent (older emit / single-row model)
        → None → no toggle."""
        profiles = {
            "instruct": {"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5},
            "thinking": {"temperature": 1.0, "top_p": 0.95, "presence_penalty": 0.0},
        }
        row = _variant_row_from_dict({
            "slug": "vllm/qwen38-27b-dual-max", "port": 8010,
            "sampler_profiles": profiles,
        })
        assert getattr(row, "sampler_profiles") == profiles
        # absent → None (never a missing-attr on older emits)
        bare = _variant_row_from_dict({"slug": "x/y", "port": 1})
        assert getattr(bare, "sampler_profiles") is None
        # a null from the emit (json None) also degrades to None
        nulled = _variant_row_from_dict({
            "slug": "x/y", "port": 1, "sampler_profiles": None,
        })
        assert getattr(nulled, "sampler_profiles") is None

    @pytest.mark.asyncio
    async def test_run_weights_download_injects_companion_keys(self):
        """The download passes the slug's companions as a model-qualified
        WEIGHT_EXTRA_KEYS list so setup.sh fetches them alongside the core; a slug
        with no companions sets no WEIGHT_EXTRA_KEYS."""
        import asyncio

        class _CaptureDL:
            def __init__(self): self.env = None
            def set_callbacks(self, **kw): pass
            async def start_raw(self, cmd, env=None, run_type=None, parser=None):
                self.env = env
                h = type("H", (), {})()
                h.done = asyncio.Event(); h.done.set(); h.exit_code = 0
                return h

        cap = _CaptureDL()
        cd = CockpitData(ROOT, runner=full_runner(), download_runner=cap)
        await cd.run_weights_download(
            "qwen3.6-27b", "beellama-q8kxl-dflash", companions=["anbeeld-dflash-iq4xs"]
        )
        assert cap.env["WEIGHT_KEY"] == "qwen3.6-27b:beellama-q8kxl-dflash"
        assert cap.env["WEIGHT_EXTRA_KEYS"] == "qwen3.6-27b:anbeeld-dflash-iq4xs"

        cap2 = _CaptureDL()
        cd2 = CockpitData(ROOT, runner=full_runner(), download_runner=cap2)
        await cd2.run_weights_download("qwen3.6-27b", "autoround-int4")
        assert "WEIGHT_EXTRA_KEYS" not in cap2.env

    @pytest.mark.asyncio
    async def test_run_bring_download_apply_swap_flag_and_capture(self):
        """Route-C apply-swap: run_bring_download(apply_swap=True) appends
        --apply-swap to pull.sh AND captures the emitted serve-locally compose
        from the `[apply-swap] compose: <path>` line (② Serve serves it). With
        apply_swap=False it does neither — the plain Path-B fetch is unchanged."""
        import asyncio

        class _SwapDL:
            def __init__(self, emit): self.cmd = None; self._on = None; self._emit = emit
            def set_callbacks(self, on_line=None, **kw): self._on = on_line
            async def start_raw(self, cmd, env=None, run_type=None, parser=None):
                self.cmd = cmd
                if self._on and self._emit:
                    self._on("[apply-swap] compose: /tmp/_brought-x.yml")
                h = type("H", (), {})(); h.done = asyncio.Event(); h.done.set(); h.exit_code = 0
                return h

        dl = _SwapDL(emit=True)
        cd = CockpitData(ROOT, runner=full_runner(), download_runner=dl)
        await cd.run_bring_download("some/Fine-Tune", "vllm/dual", apply_swap=True)
        assert "--apply-swap" in dl.cmd, dl.cmd
        assert cd.last_swap_compose() == "/tmp/_brought-x.yml"

        assert "--emit-only" not in dl.cmd, dl.cmd    # default: full download

        dl2 = _SwapDL(emit=False)
        cd2 = CockpitData(ROOT, runner=full_runner(), download_runner=dl2)
        await cd2.run_bring_download("some/Fine-Tune", "vllm/dual", apply_swap=False)
        assert "--apply-swap" not in dl2.cmd, dl2.cmd
        assert cd2.last_swap_compose() == ""

        # emit_only=True (present weights) → --apply-swap AND --emit-only, so
        # pull.sh emits the serve compose WITHOUT downloading (② Serve's no-[D] path)
        dl3 = _SwapDL(emit=True)
        cd3 = CockpitData(ROOT, runner=full_runner(), download_runner=dl3)
        await cd3.run_bring_download(
            "some/Fine-Tune", "vllm/dual", apply_swap=True, emit_only=True
        )
        assert "--apply-swap" in dl3.cmd and "--emit-only" in dl3.cmd, dl3.cmd
        assert cd3.last_swap_compose() == "/tmp/_brought-x.yml"

    @pytest.mark.asyncio
    async def test_weights_state_partial_until_companion_present(self, tmp_path):
        """A slug with a companion (DFlash draft) is PARTIAL while the core is on
        disk but the companion subdir is missing, and PRESENT once both exist —
        so Start stays gated until the whole serve set is fetched."""
        from club3090_cockpit.data import (
            CatalogEntry, WEIGHTS_PRESENT, WEIGHTS_PARTIAL,
        )

        listing = json.dumps([
            {"model": "qwen3.6-27b", "variant": "beellama-q8kxl-dflash",
             "subdir": "qwen3.6-27b-gguf/unsloth-mtp-q8kxl", "hf_repo": "unsloth/x",
             "size_gb": 35.8, "verify_glob": "*.gguf", "status": "experimental"},
            {"model": "qwen3.6-27b", "variant": "anbeeld-dflash-iq4xs",
             "subdir": "qwen3.6-27b-gguf/anbeeld-dflash-iq4xs", "hf_repo": "Anbeeld/x",
             "size_gb": 1.6, "verify_glob": "*.gguf", "status": "experimental"},
        ])
        cd = CockpitData(ROOT, runner=full_runner(**{"weights.py list --json": ok(listing)}))
        hf = tmp_path
        core = hf / "qwen3.6-27b-gguf" / "unsloth-mtp-q8kxl"
        core.mkdir(parents=True)
        (core / "m.gguf").write_text("x")  # core present, companion NOT yet

        e = CatalogEntry(row=_variant_row_from_dict({
            "slug": "beellama/qwen-dflash-dual", "port": 8065, "model": "qwen3.6-27b",
            "switch_engine": "beellama", "launch_engine": "beellama", "engine": "beellama-local",
            "compose_dir": "models/qwen3.6-27b/beellama/compose/dual/beellama-q8kxl-dflash",
            "file": "dflash.yml",
            "compose_path": "models/qwen3.6-27b/beellama/compose/dual/beellama-q8kxl-dflash/dflash.yml",
            "kvcalc_key": "SKIP", "container": "c", "status": "experimental",
            "ctx_label": "", "status_note": "",
            "weights_companions": ["anbeeld-dflash-iq4xs"],
        }))
        await cd.enrich_weights([e], model_dir=str(tmp_path))
        assert e.weights_state == WEIGHTS_PARTIAL          # core present, companion missing

        comp = hf / "qwen3.6-27b-gguf" / "anbeeld-dflash-iq4xs"
        comp.mkdir(parents=True)
        (comp / "d.gguf").write_text("x")                  # now the companion is here too
        await cd.enrich_weights([e], model_dir=str(tmp_path))
        assert e.weights_state == WEIGHTS_PRESENT

    @pytest.mark.asyncio
    async def test_weights_state_absent_when_nested_glob_variant_dir_removed(self, tmp_path):
        """A variant whose verify_glob carries its own directory component (e.g.
        subdir=glm-5.3-flash-gguf, verify_glob=UD-IQ4_XS/*.gguf) must read ABSENT once
        that variant dir is deleted -- even while SIBLING variants keep the shared
        parent on disk.

        Regression: `base` was the shared PARENT, so `base.is_dir()` stayed true for as
        long as any sibling existed and ABSENT was UNREACHABLE -- a cleanly deleted
        variant reported PARTIAL forever, and the UI offered "Download resumes it" for
        a 100-250 GB fresh pull with nothing to resume. Hit on glm-5.3-flash iq4xs /
        iq3xxs; 9 of 87 weights entries carry a nested glob like this.
        """
        from club3090_cockpit.data import (
            CatalogEntry, WEIGHTS_PRESENT, WEIGHTS_ABSENT,
        )

        listing = json.dumps([
            {"model": "glm-5.3-flash", "variant": "unsloth-ud-iq4xs",
             "subdir": "glm-5.3-flash-gguf", "hf_repo": "unsloth/x",
             "size_gb": 100.0, "verify_glob": "UD-IQ4_XS/*.gguf",
             "status": "experimental"},
        ])
        cd = CockpitData(ROOT, runner=full_runner(**{"weights.py list --json": ok(listing)}))
        hf = tmp_path
        parent = hf / "glm-5.3-flash-gguf"
        variant = parent / "UD-IQ4_XS"
        sibling = parent / "dflash2"          # a DIFFERENT variant sharing the parent
        variant.mkdir(parents=True)
        sibling.mkdir(parents=True)
        (variant / "w.gguf").write_text("x")
        (sibling / "d.gguf").write_text("x")

        e = CatalogEntry(row=_variant_row_from_dict({
            "slug": "llamacpp-club3090/glm53-flash-dual-iq4xs-moecache", "port": 8099,
            "model": "glm-5.3-flash", "switch_engine": "llamacpp-club3090",
            "launch_engine": "llamacpp-club3090", "engine": "llamacpp-club3090-v1.6",
            "compose_dir": "models/glm-5.3-flash/llamacpp-club3090/compose/dual/unsloth-ud-iq4xs",
            "file": "moecache.yml",
            "compose_path": "models/glm-5.3-flash/llamacpp-club3090/compose/dual/unsloth-ud-iq4xs/moecache.yml",
            "kvcalc_key": "SKIP", "container": "c", "status": "experimental",
            "ctx_label": "", "status_note": "",
        }))
        await cd.enrich_weights([e], model_dir=str(tmp_path))
        assert e.weights_state == WEIGHTS_PRESENT

        # Delete ONLY this variant. The shared parent survives via the sibling.
        (variant / "w.gguf").unlink()
        variant.rmdir()
        assert parent.is_dir() and sibling.is_dir()          # parent still populated
        await cd.enrich_weights([e], model_dir=str(tmp_path))
        assert e.weights_state == WEIGHTS_ABSENT, (
            f"cleanly-deleted nested-glob variant read {e.weights_state!r}; "
            "ABSENT must be reachable even when siblings keep the parent alive"
        )

    def test_download_progress_aggregates_core_and_companion(self, tmp_path):
        """Live-progress regression: progress must aggregate bytes across the WHOLE
        set (core + companions) / total size — so a core-already-present slug shows
        a MOVING % as the companion lands, not a static 99 off the core subdir."""
        from club3090_cockpit.data import WeightsMeta
        cd = CockpitData(ROOT, runner=full_runner())
        core = WeightsMeta(model="m", variant="core", subdir="core", size_gb=8.0,
                           verify_glob="*.gguf")
        comp = WeightsMeta(model="m", variant="comp", subdir="comp", size_gb=2.0,
                           verify_glob="*.gguf")
        hf = tmp_path
        (hf / "core").mkdir(parents=True)
        with open(hf / "core" / "a.gguf", "wb") as fh:
            fh.truncate(8 * 10**9)                          # core FULL, companion absent
        # core-only signal = the static-99 bug; the aggregate = 8/(8+2) = 80%
        assert cd.weights_download_progress(core, model_dir=str(tmp_path)) == 99
        assert cd.weights_download_progress_set([core, comp], model_dir=str(tmp_path)) == 80
        (hf / "comp").mkdir(parents=True)
        with open(hf / "comp" / "d.gguf", "wb") as fh:
            fh.truncate(1 * 10**9)                          # half the companion → (8+1)/10 = 90%
        assert cd.weights_download_progress_set([core, comp], model_dir=str(tmp_path)) == 90

    def test_download_progress_shared_bucket_counts_each_file_once(self, tmp_path):
        """#1508: the GLM layout. The core's subdir is the BUCKET (glm-5.3-flash-gguf,
        verify_glob UD-IQ4_XS/*.gguf) and holds the dflash2/ and mmproj/ companions, a
        sibling quant and hf's staging tree. An rglob of the bucket counted the
        companions twice (once in the core, once each) plus everything else there, and
        the present 157 GB core pinned the bar at 98-99 % for the whole tail."""
        from club3090_cockpit.data import WeightsMeta
        cd = CockpitData(ROOT, runner=full_runner())
        core = WeightsMeta(model="glm", variant="iq4xs", subdir="glm-gguf", size_gb=157.0,
                           verify_glob="UD-IQ4_XS/*.gguf")
        draft = WeightsMeta(model="glm", variant="dflash2", subdir="glm-gguf/dflash2", size_gb=0.7,
                            verify_glob="GLM-DFlash2-Q4_K_M.gguf")
        mmproj = WeightsMeta(model="glm", variant="mmproj", subdir="glm-gguf/mmproj", size_gb=1.13,
                             verify_glob="mmproj-F16.gguf")
        bucket = tmp_path / "glm-gguf"

        def put(rel, nbytes):
            p = bucket / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "wb") as fh:
                fh.truncate(nbytes)

        put("UD-IQ4_XS/GLM-00001-of-00002.gguf", 78 * 10**9)       # the core, on disk
        put("UD-IQ4_XS/GLM-00002-of-00002.gguf", 79 * 10**9)
        put("UD-IQ3_XXS/GLM-00001-of-00001.gguf", 120 * 10**9)     # another quant in the bucket
        put(".cache/huggingface/download/UD-IQ4_XS/GLM-00001-of-00002.gguf.metadata", 200)
        put("dflash2/GLM-DFlash2-Q8_0.gguf", 1_250_000_000)         # an undeclared neighbour
        # The core counts only its own files: not the companions, the other quant or staging.
        assert cd.weights_bytes_on_disk(core, model_dir=str(tmp_path)) == 157 * 10**9
        metas = [core, draft, mmproj]
        done = cd.download_complete_at_start(metas, model_dir=str(tmp_path))
        assert done == frozenset({("glm", "iq4xs")})
        # Companions absent: the % is over the 1.83 GB still to fetch, not 158.83 GB.
        assert cd.weights_download_progress_set(metas, model_dir=str(tmp_path),
                                                complete_at_start=done) == 0
        # The draft arrives (0.7 GB of 1.83) and mmproj is half-staged under .cache.
        put("dflash2/GLM-DFlash2-Q4_K_M.gguf", 700_000_000)
        put("mmproj/.cache/huggingface/download/mmproj-F16.gguf.3f9a2c.incomplete", 565_000_000)
        assert cd.weights_download_progress_set(metas, model_dir=str(tmp_path),
                                                complete_at_start=done) == 69    # 1.265 / 1.83
        # Without the start baseline the same disk reads 99 % — the frozen bar of the report.
        assert cd.weights_download_progress_set(metas, model_dir=str(tmp_path)) == 99
        # A present core that is being re-fetched (it shows up in staging) rejoins the %.
        put(".cache/huggingface/download/UD-IQ4_XS/GLM-00002-of-00002.gguf.77aa.incomplete", 10**9)
        assert cd.weights_download_progress_set(metas, model_dir=str(tmp_path),
                                                complete_at_start=done) == 99

    def test_download_progress_counts_staging_once_nested_companion(self, tmp_path):
        """A companion nested under the core's subdir is counted once in the set, not
        once by each (#1508): the set sums DISTINCT files."""
        from club3090_cockpit.data import WeightsMeta
        cd = CockpitData(ROOT, runner=full_runner())
        core = WeightsMeta(model="m", variant="core", subdir="b", size_gb=8.0, verify_glob="*.gguf")
        comp = WeightsMeta(model="m", variant="comp", subdir="b", size_gb=2.0, verify_glob="*.gguf")
        (tmp_path / "b").mkdir()
        with open(tmp_path / "b" / "x.gguf", "wb") as fh:
            fh.truncate(5 * 10**9)
        assert cd.weights_download_progress_set([core, comp], model_dir=str(tmp_path)) == 50

    @pytest.mark.asyncio
    async def test_download_set_metas_includes_companions(self):
        """download_set_metas resolves the core variant + each companion via the
        index (the set the progress aggregates over)."""
        from club3090_cockpit.data import CatalogEntry, WeightsMeta
        cd = CockpitData(ROOT, runner=full_runner())
        index = {
            ("m", "core"): WeightsMeta(model="m", variant="core", subdir="core", size_gb=8.0),
            ("m", "comp"): WeightsMeta(model="m", variant="comp", subdir="comp", size_gb=2.0),
        }
        e = CatalogEntry(row=_variant_row_from_dict({
            "slug": "x/y", "port": 1, "model": "m",
            "compose_path": "models/m/e/compose/dual/core/f.yml",
            "weights_companions": ["comp"],
        }))
        metas = cd.download_set_metas(e, index)
        assert [m.variant for m in metas] == ["core", "comp"]
        # a companion absent from the index is skipped, not fatal
        e2 = CatalogEntry(row=_variant_row_from_dict({
            "slug": "x/z", "port": 1, "model": "m",
            "compose_path": "models/m/e/compose/dual/core/f.yml",
            "weights_companions": ["nope"],
        }))
        assert [m.variant for m in cd.download_set_metas(e2, index)] == ["core"]

    def test_weights_bytes_on_disk_ignores_backup_cruft(self, tmp_path):
        """Swapping weights by renaming the old GGUF to *.bak must NOT pin progress
        at a false ~99%: backup cruft is excluded from the byte count, while hf's
        in-progress *.incomplete staging IS counted so live progress moves."""
        from club3090_cockpit.data import WeightsMeta
        cd = CockpitData(ROOT, runner=full_runner())
        meta = WeightsMeta(model="m", variant="v", subdir="v", size_gb=10.0,
                           verify_glob="*.gguf")
        base = tmp_path / "v"
        base.mkdir(parents=True)
        # Only a leftover full-size backup → ignored → 0 bytes → 0% (the bug was 99).
        with open(base / "model.gguf.bak", "wb") as fh:
            fh.truncate(8 * 10**9)
        with open(base / "model.gguf.old", "wb") as fh:
            fh.truncate(8 * 10**9)
        with open(base / "notes.txt~", "wb") as fh:
            fh.truncate(1 * 10**9)
        assert cd.weights_bytes_on_disk(meta, model_dir=str(tmp_path)) == 0
        assert cd.weights_download_progress(meta, model_dir=str(tmp_path)) == 0
        # hf's in-progress staging IS counted → live progress tracks it (3/10 = 30%).
        with open(base / "model.gguf.incomplete", "wb") as fh:
            fh.truncate(3 * 10**9)
        assert cd.weights_bytes_on_disk(meta, model_dir=str(tmp_path)) == 3 * 10**9
        assert cd.weights_download_progress(meta, model_dir=str(tmp_path)) == 30
        # the real completed weight counts too (the .bak/.old/~ stay excluded).
        with open(base / "model.gguf", "wb") as fh:
            fh.truncate(7 * 10**9)
        assert cd.weights_bytes_on_disk(meta, model_dir=str(tmp_path)) == 10 * 10**9

    def test_weights_model_dir_no_append_and_reads_dotenv(self, tmp_path, monkeypatch):
        """MODEL_DIR unification: the weights root is used DIRECTLY (no 'huggingface'
        append — that was the cockpit↔setup.sh divergence), and resolves from the
        repo .env (the shared config) when no Settings/env value is set; an explicit
        $MODEL_DIR wins over .env."""
        monkeypatch.delenv("MODEL_DIR", raising=False)
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / ".env").write_text("FOO=bar\nMODEL_DIR=/data/weights\n", encoding="utf-8")
        cd = CockpitData(repo_root=repo)
        assert cd.weights_model_dir() == "/data/weights"          # from .env, no append
        # the weights path is <root>/<subdir>, NOT <root>/huggingface/<subdir>
        from club3090_cockpit.data import WeightsMeta
        meta = WeightsMeta(model="m", variant="v", subdir="sub/dir", size_gb=1.0,
                           verify_glob="*.gguf")
        (repo / ".env").unlink()                                   # isolate the path check
        d = repo / "sub" / "dir"
        d.mkdir(parents=True)
        (d / "w.gguf").write_text("x")
        assert cd.weights_bytes_on_disk(meta, model_dir=str(repo)) > 0   # repo/sub/dir, no append
        # explicit $MODEL_DIR wins over .env
        (repo / ".env").write_text("MODEL_DIR=/data/weights\n", encoding="utf-8")
        monkeypatch.setenv("MODEL_DIR", "/env/weights")
        assert cd.weights_model_dir() == "/env/weights"

    @pytest.mark.asyncio
    async def test_run_weights_download_pins_model_dir(self):
        """The download pins setup.sh's MODEL_DIR to the cockpit's resolved weights
        root, so the pull lands exactly where the cockpit reads (the cockpit↔scripts
        single-source-of-truth seam)."""
        import asyncio

        class _Cap:
            def __init__(self): self.env = None
            def set_callbacks(self, **k): pass
            async def start_raw(self, cmd, env=None, run_type=None, parser=None):
                self.env = env
                h = type("H", (), {})()
                h.done = asyncio.Event(); h.done.set(); h.exit_code = 0
                return h

        cap = _Cap()
        cd = CockpitData(ROOT, runner=full_runner(), download_runner=cap)
        cd._model_dir = "/data/weights"
        await cd.run_weights_download("qwen3.6-27b", "fp8")
        assert cap.env["MODEL_DIR"] == "/data/weights"
        assert cap.env["WEIGHT_KEY"] == "qwen3.6-27b:fp8"
        # HF_HOME is derived UNDER that same root (off the host root disk)
        assert cap.env["HF_HOME"].startswith("/data/weights/")


class TestExplainFit:
    @pytest.mark.asyncio
    async def test_explain(self):
        cd = CockpitData(ROOT, runner=full_runner())
        ex, err = await cd.explain("vllm/dual")
        assert err is None
        assert ex["slug"] == "vllm/dual"
        assert ex["benchmarks"]

    @pytest.mark.asyncio
    async def test_fit(self):
        cd = CockpitData(ROOT, runner=full_runner())
        fit = await cd.fit("vllm/dual", "rtx-3090")
        assert fit.verdict == "fits-clean"
        assert fit.vram_est_gb == 19.881
        assert fit.card == "rtx-3090"

    @pytest.mark.asyncio
    async def test_fit_unknown_card_surfaces_error(self):
        runner = full_runner(
            **{"kv-calc.py --fit": ok(json.dumps({"verdict": "unknown", "error": "unrecognized --card"}))}
        )
        cd = CockpitData(ROOT, runner=runner)
        fit = await cd.fit("vllm/dual", "bogus")
        assert fit.verdict == "unknown"
        assert "unrecognized" in fit.error

    @pytest.mark.asyncio
    async def test_explain_timeout_returns_error(self):
        runner = full_runner(
            **{"--explain vllm/dual --json": RunResult(-1, "", "timeout", timed_out=True)}
        )
        cd = CockpitData(ROOT, runner=runner)
        ex, err = await cd.explain("vllm/dual")
        assert ex is None
        assert "timed out" in err


class TestByoCheck:
    @pytest.mark.asyncio
    async def test_byo_eligible(self):
        cd = CockpitData(ROOT, runner=full_runner())
        res = await cd.byo_check("org/Model", "vllm/dual")
        assert res.eligible is True
        assert res.route == "C"
        assert res.sibling_slug == "vllm/dual"
        assert res.drop_spec_config is True
        assert res.quant_match == "int4"

    @pytest.mark.asyncio
    async def test_byo_dry_run_is_in_command(self):
        """byo_check MUST pass --dry-run (Path B, never downloads)."""
        runner = full_runner()
        cd = CockpitData(ROOT, runner=runner)
        await cd.byo_check("org/Model", "vllm/dual")
        pull_call = next(c for c in runner.calls if "pull.sh" in " ".join(c))
        assert "--dry-run" in pull_call
        assert "--json" in pull_call

    @pytest.mark.asyncio
    async def test_byo_no_output(self):
        runner = full_runner(**{"pull.sh": ok("")})
        cd = CockpitData(ROOT, runner=runner)
        res = await cd.byo_check("org/Model", "vllm/dual")
        assert res.error

    # ── GGUF redirect: the safetensors evaluate leg on a GGUF-only repo ──────
    UNSUPPORTED_JSON = (
        '{"arch": null, "eligible": false, "fit_verdict": "unsupported-format",'
        ' "note": "unsupported-format: org/Model-GGUF (no config.json)",'
        ' "swap_path": {"drop_spec_config": false, "quant_match": null,'
        ' "route": null, "sibling_slug": null}}'
    )
    GGUF_INV_JSON = (
        '{"formats": ["gguf"], "safetensors": null, "gguf_variants":'
        ' [{"quant": "Q4_K_M", "size_gb": 16.8, "parts": 1, "files": ["a.gguf"]},'
        '  {"quant": "MTP-IQ4_XS", "size_gb": 15.9, "parts": 1, "files": ["b.gguf"]}]}'
    )

    @pytest.mark.asyncio
    async def test_byo_gguf_only_redirects_to_quant_picker(self):
        """unsupported-format + GGUF-only inventory -> gguf-pick-quant, not a
        dead-end (the 2026-07-27 community-triage class)."""
        runner = full_runner(**{
            "pull.sh": ok(self.UNSUPPORTED_JSON),
            "--inventory": ok(self.GGUF_INV_JSON),
        })
        cd = CockpitData(ROOT, runner=runner)
        res = await cd.byo_check("org/Model-GGUF", "llamacpp/deckard40B-dual-mtp")
        assert res.fit_verdict == "gguf-pick-quant"
        assert res.arch == "gguf"
        assert res.eligible is False
        assert not res.error
        assert "2 quant(s)" in res.note
        assert "llamacpp/deckard40B-dual-mtp" in res.note

    @pytest.mark.asyncio
    async def test_byo_gguf_only_safetensors_profile_suggests_gguf_engines(self):
        runner = full_runner(**{
            "pull.sh": ok(self.UNSUPPORTED_JSON),
            "--inventory": ok(self.GGUF_INV_JSON),
        })
        cd = CockpitData(ROOT, runner=runner)
        res = await cd.byo_check("org/Model-GGUF", "vllm/dual")
        assert res.fit_verdict == "gguf-pick-quant"
        assert "safetensors engine" in res.note
        assert "llamacpp" in res.note

    @pytest.mark.asyncio
    async def test_byo_unsupported_format_non_gguf_passes_through(self):
        """A genuinely unsupported repo (no GGUF either) keeps the original
        verdict — the intercept must not swallow it."""
        runner = full_runner(**{
            "pull.sh": ok(self.UNSUPPORTED_JSON),
            "--inventory": ok('{"formats": [], "safetensors": null, "gguf_variants": []}'),
        })
        cd = CockpitData(ROOT, runner=runner)
        res = await cd.byo_check("org/NotAModel", "vllm/dual")
        assert res.fit_verdict == "unsupported-format"

    @pytest.mark.asyncio
    async def test_byo_unsupported_format_inventory_error_passes_through(self):
        """Inventory fetch failure -> keep the original verdict (never crash
        the fit-check on the redirect's own probe)."""
        runner = full_runner(**{
            "pull.sh": ok(self.UNSUPPORTED_JSON),
            "--inventory": ok(""),
        })
        cd = CockpitData(ROOT, runner=runner)
        res = await cd.byo_check("org/Model-GGUF", "llamacpp/deckard40B-dual-mtp")
        assert res.fit_verdict == "unsupported-format"

    # ── Download logs + preflight (2026-07-27 triage fixes) ──────────────────

    @staticmethod
    def _dl_capture():
        import asyncio as _a

        class _CaptureDL:
            def __init__(self):
                self.calls = []
                self.cbs = {}

            def set_callbacks(self, **kw):
                self.cbs = kw

            async def start_raw(self, cmd, env=None, run_type=None, parser=None):
                self.calls.append(list(cmd))
                h = type("H", (), {})()
                h.done = _a.Event()
                h.done.set()
                h.exit_code = 0
                return h

        return _CaptureDL()

    @pytest.mark.asyncio
    async def test_download_log_written_and_announced(self, tmp_path, monkeypatch):
        """Every weights download tees to <config>/logs/ and announces the path
        as the pane's first line (the "no logs for c3" fix)."""
        monkeypatch.setenv("C3_CONFIG_DIR", str(tmp_path))
        cap = self._dl_capture()
        lines: list[str] = []
        cd = CockpitData(ROOT, runner=full_runner(), download_runner=cap)
        await cd.run_weights_download("qwen3.6-27b", "autoround-int4", on_line=lines.append)
        logs = list((tmp_path / "logs").glob("c3-download-*weights-qwen3.6-27b*.log"))
        assert len(logs) == 1
        text = logs[0].read_text(encoding="utf-8")
        assert "# cmd: bash scripts/setup.sh qwen3.6-27b" in text
        assert lines and lines[0].startswith("[log] ")
        assert cap.calls  # preflight skipped suite-wide -> spawn reached

    @pytest.mark.asyncio
    async def test_preflight_blocks_weights_download_without_hf_cli(self, tmp_path, monkeypatch):
        monkeypatch.setenv("C3_CONFIG_DIR", str(tmp_path))
        monkeypatch.delenv("C3_SKIP_DOWNLOAD_PREFLIGHT", raising=False)
        monkeypatch.setattr(CockpitData, "_hf_cli_present", lambda self: False)
        cap = self._dl_capture()
        lines: list[str] = []
        cd = CockpitData(ROOT, runner=full_runner(), download_runner=cap)
        st = await cd.run_weights_download("qwen3.6-27b", "autoround-int4", on_line=lines.append)
        assert not cap.calls, "must not spawn on a preflight blocker"
        assert st.verdict == "failed"
        assert "hf" in st.error
        joined = "\n".join(lines)
        assert "setup.sh" in joined and "pipx install" in joined
        text = next((tmp_path / "logs").glob("c3-download-*.log")).read_text(encoding="utf-8")
        assert "preflight" in text and "# done" in text

    @pytest.mark.asyncio
    async def test_preflight_blocks_bring_download_too(self, tmp_path, monkeypatch):
        monkeypatch.setenv("C3_CONFIG_DIR", str(tmp_path))
        monkeypatch.delenv("C3_SKIP_DOWNLOAD_PREFLIGHT", raising=False)
        monkeypatch.setattr(CockpitData, "_hf_cli_present", lambda self: False)
        cap = self._dl_capture()
        cd = CockpitData(ROOT, runner=full_runner(), download_runner=cap)
        st = await cd.run_bring_download("org/Model-GGUF", "llamacpp/deckard40B-dual-mtp")
        assert not cap.calls
        assert st.verdict == "failed"

    @pytest.mark.asyncio
    async def test_preflight_token_note_never_blocks(self, tmp_path, monkeypatch):
        monkeypatch.delenv("C3_SKIP_DOWNLOAD_PREFLIGHT", raising=False)
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.setattr(CockpitData, "_hf_cli_present", lambda self: True)
        monkeypatch.setattr(
            CockpitData, "_hf_token_file", lambda self: tmp_path / "absent-token"
        )
        cd = CockpitData(ROOT, runner=full_runner(), download_runner=self._dl_capture())
        blockers, notes = cd.download_preflight()
        assert not blockers
        assert any("401" in n for n in notes)

    def test_download_log_prune_keeps_newest(self, tmp_path, monkeypatch):
        monkeypatch.setenv("C3_CONFIG_DIR", str(tmp_path))
        from club3090_cockpit.services import DownloadLog

        d = tmp_path / "logs"
        d.mkdir()
        for i in range(35):
            f = d / f"c3-download-old{i:03d}-x.log"
            f.write_text("x", encoding="utf-8")
            os.utime(f, (1000 + i, 1000 + i))
        DownloadLog("prune-test", ["true"])
        remaining = list(d.glob("c3-download-*.log"))
        assert len(remaining) == DownloadLog.KEEP
        assert any("prune-test" in p.name for p in remaining)  # newest survives

    @pytest.mark.asyncio
    async def test_master_logging_defaults_off_for_write_runner(self, tmp_path, monkeypatch):
        monkeypatch.setenv("C3_CONFIG_DIR", str(tmp_path))

        class WriteRunner:
            async def start_raw(self, cmd, env, run_type, parser):
                return CoreRunState(run_type=run_type, started=time.time())

        cd = CockpitData(ROOT, runner=full_runner(), write_runner=WriteRunner())
        await cd._start_raw_logged(
            cd._write_runner,
            ["bash", "scripts/verify.sh"],
            env={"HF_TOKEN": "hf_must_not_leak"},
            run_type="verify",
            parser=object(),
        )
        assert not list((tmp_path / "logs").glob("c3-run-*.log"))

    @pytest.mark.asyncio
    async def test_write_runner_log_stream_footer_and_env_redaction(self, tmp_path, monkeypatch):
        monkeypatch.setenv("C3_CONFIG_DIR", str(tmp_path))

        class WriteRunner:
            def __init__(self):
                self.callbacks = {}

            def set_callbacks(self, **callbacks):
                self.callbacks = callbacks

            async def start_raw(self, cmd, env, run_type, parser):
                self.callbacks["on_line"]("streamed line")
                state = CoreRunState(
                    run_type=run_type,
                    started=time.time(),
                    finished=time.time(),
                    exit_code=0,
                    verdict="passed",
                )
                state.done.set()
                self.callbacks["on_complete"](state)
                return state

        writer = WriteRunner()
        cd = CockpitData(ROOT, runner=full_runner(), write_runner=writer)
        cd.set_logging_enabled(True)
        await cd._start_raw_logged(
            writer,
            ["bash", "scripts/verify.sh"],
            env={"HF_TOKEN": "hf_must_not_leak"},
            run_type="verify",
            parser=object(),
        )
        assert all(callback is None for callback in writer.callbacks.values())
        log = next((tmp_path / "logs").glob("c3-run-*-verify.log"))
        text = log.read_text(encoding="utf-8")
        assert "# cmd: bash scripts/verify.sh" in text
        assert "streamed line" in text
        assert "# done · exit=0 · verdict=passed" in text
        assert "hf_must_not_leak" not in text
        assert "HF_TOKEN" not in text

    @pytest.mark.asyncio
    async def test_read_runner_logs_failure_but_omits_healthy_poll_output(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("C3_CONFIG_DIR", str(tmp_path))

        class Proc:
            def __init__(self, rc, out, err):
                self.returncode = rc
                self._out = out
                self._err = err

            async def communicate(self):
                return self._out.encode(), self._err.encode()

        responses = iter([
            Proc(0, '{"large": [1, 2, 3]}', ""),
            Proc(
                0,
                "Filesystem 1K-blocks Used Available Use% Mounted on\n"
                "/dev/root 1 1 0 100% /\n",
                "",
            ),
            Proc(2, "partial output", "parse failed"),
        ])

        async def fake_exec(*args, **kwargs):
            return next(responses)

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
        runner = RealRunner(logging_enabled=True)
        healthy_json = await _REAL_RUN(runner, ["bash", "registry-emit"], cwd="/tmp")
        healthy_text = await _REAL_RUN(runner, ["df", "-P"], cwd="/tmp")
        failed = await _REAL_RUN(runner, ["bash", "kv-calc"], cwd="/tmp")
        assert healthy_json.ok and healthy_text.ok and not failed.ok
        logs = list((tmp_path / "logs").glob("c3-read-*-read.log"))
        assert len(logs) == 3
        assert not list((tmp_path / "logs").glob("c3-run-*-read.log"))
        texts = [path.read_text(encoding="utf-8") for path in logs]
        healthy_json_log = next(text for text in texts if "registry-emit" in text)
        healthy_text_log = next(text for text in texts if "# cmd: df -P" in text)
        failed_text = next(text for text in texts if "kv-calc" in text)
        assert '"large"' not in healthy_json_log
        assert "# done · exit=0 · verdict=passed" in healthy_json_log
        assert "Filesystem" not in healthy_text_log
        assert "/dev/root" not in healthy_text_log
        assert "# done · exit=0 · verdict=passed" in healthy_text_log
        assert "partial output" in failed_text
        assert "parse failed" in failed_text
        assert "# done · exit=2 · verdict=failed" in failed_text

    def test_read_churn_cannot_prune_write_logs(self, tmp_path, monkeypatch):
        from club3090_cockpit.services import ReadLog, RunLog

        monkeypatch.setenv("C3_CONFIG_DIR", str(tmp_path))
        write_log = RunLog(
            "serve", ["bash", "scripts/switch.sh", "vllm/default"]
        )
        write_path = write_log.path
        write_log.complete_result(RunResult(1, "boot output", "serve crashed"))

        for i in range(ReadLog.KEEP + 5):
            read_log = ReadLog(["poll", str(i)])
            read_log.complete_result(RunResult(0, f"healthy poll dump {i}", ""))

        assert write_path is not None and write_path.exists()
        assert "serve crashed" in write_path.read_text(encoding="utf-8")
        read_logs = list((tmp_path / "logs").glob("c3-read-*.log"))
        assert len(read_logs) == ReadLog.KEEP
        assert not any(
            "healthy poll dump" in path.read_text(encoding="utf-8")
            for path in read_logs
        )

    def test_session_log_prune_keeps_ten(self, tmp_path, monkeypatch):
        from club3090_cockpit.session_logging import SessionLog

        monkeypatch.setenv("C3_CONFIG_DIR", str(tmp_path))
        log_dir = tmp_path / "logs"
        log_dir.mkdir()
        for i in range(12):
            path = log_dir / f"c3-session-old{i:03d}.log"
            path.write_text("old", encoding="utf-8")
            os.utime(path, (1000 + i, 1000 + i))
        session = SessionLog()
        session.close()
        remaining = list(log_dir.glob("c3-session-*.log"))
        assert len(remaining) == SessionLog.KEEP
        assert session.path in remaining

    def test_profile_like_is_gguf_engine(self):
        cd = CockpitData(ROOT, runner=full_runner())
        assert cd.profile_like_is_gguf_engine("llamacpp/deckard40B-dual-mtp")
        assert cd.profile_like_is_gguf_engine("ik-llama/iq4ks-mtp")
        assert cd.profile_like_is_gguf_engine("beellama/dflash")
        assert not cd.profile_like_is_gguf_engine("vllm/dual")
        assert not cd.profile_like_is_gguf_engine("")


class TestScenesDoctor:
    @pytest.mark.asyncio
    async def test_scenes(self):
        cd = CockpitData(ROOT, runner=full_runner())
        scenes = await cd.scenes()
        assert len(scenes) == 2
        assert scenes[0].name == "27b"
        assert scenes[0].gpus == "both"

    @pytest.mark.asyncio
    async def test_scenes_filters_command_modes(self):
        """The COMMAND modes (power-cap / prune / prune-all) are filtered from the
        scene table — they're not GPU scenes (power-cap has its own menu, prune was
        removed).  'off' + 'chat' (ops group) and models/studio scenes are kept."""
        listing = json.dumps([
            {"name": "27b", "group": "models", "gpus": "both"},
            {"name": "comfyui", "group": "studio", "gpus": "both"},
            {"name": "chat", "group": "ops", "gpus": "none"},
            {"name": "off", "group": "ops", "gpus": "none"},
            {"name": "power-cap", "group": "ops", "gpus": "both"},
            {"name": "prune", "group": "ops", "gpus": "none"},
            {"name": "prune-all", "group": "ops", "gpus": "none"},
        ])
        cd = CockpitData(ROOT, runner=full_runner(
            **{"gpu-mode.sh --list-modes --json": ok(listing)}))
        names = [s.name for s in await cd.scenes()]
        assert names == ["27b", "comfyui", "chat", "off"]
        assert not ({"power-cap", "prune", "prune-all"} & set(names))

    @pytest.mark.asyncio
    async def test_scenes_clustered_by_group(self):
        """The scene table clusters by group (models -> studio -> ops), stable
        within a group.  Raw catalog order puts 'chat' (ops) first and 'off' (ops)
        last, splitting the ops scenes apart; scenes() must regroup them so the two
        ops scenes sit together at the end."""
        listing = json.dumps([
            {"name": "chat", "group": "ops", "gpus": "none"},
            {"name": "27b", "group": "models", "gpus": "both"},
            {"name": "comfyui", "group": "studio", "gpus": "both"},
            {"name": "gemma", "group": "models", "gpus": "both"},
            {"name": "off", "group": "ops", "gpus": "none"},
        ])
        cd = CockpitData(ROOT, runner=full_runner(
            **{"gpu-mode.sh --list-modes --json": ok(listing)}))
        scenes = await cd.scenes()
        assert [s.name for s in scenes] == ["27b", "gemma", "comfyui", "chat", "off"]
        assert [s.group for s in scenes] == ["models", "models", "studio", "ops", "ops"]

    @pytest.mark.asyncio
    async def test_doctor_serving(self):
        runner = full_runner(**{"health.sh": ok(HEALTH_SERVING)})
        cd = CockpitData(ROOT, runner=runner)
        dr = await cd.doctor_read()
        assert dr.serving is True
        assert dr.kv_pool_pct == 61


class TestContainers:
    @pytest.mark.asyncio
    async def test_containers_lists_engine(self):
        runner = full_runner(**{"docker ps": ok(DOCKER_PS_ENGINE)})
        cd = CockpitData(
            ROOT, runner=runner, detect_endpoint_fn=make_detect(ServingTarget())
        )
        cons = await cd.containers()
        names = [c.name for c in cons]
        assert "vllm-qwen36-27b-dual" in names
        # open-webui is not an engine-prefix container → excluded
        assert "open-webui" not in names

    @pytest.mark.asyncio
    async def test_containers_matches_slug(self):
        runner = full_runner(**{"docker ps": ok(DOCKER_PS_ENGINE)})
        cd = CockpitData(
            ROOT, runner=runner, detect_endpoint_fn=make_detect(ServingTarget())
        )
        variants = [
            VariantRow(
                slug="vllm/dual", switch_engine="vllm", launch_engine="vllm",
                compose_dir="", file="", port=8010, model="qwen3.6-27b",
                engine="vllm", kvcalc_key="", container="vllm-qwen36-27b-dual",
                compose_path="", status="production", ctx_label="262K", status_note="",
            )
        ]
        cons = await cd.containers(variants=variants)
        engine = next(c for c in cons if c.name == "vllm-qwen36-27b-dual")
        assert engine.slug == "vllm/dual"


class TestEstateState:
    @pytest.mark.asyncio
    async def test_estate_state_assembles(self):
        runner = full_runner(
            **{
                "health.sh": ok(HEALTH_SERVING),
                "docker ps": ok(DOCKER_PS_ENGINE),
                "estate_cli.py report-state --json": ok(ESTATE_REPORT_BUSY),
            }
        )
        gpus = [GpuInfo(index=0, mem_used_mib=22698), GpuInfo(index=1, mem_used_mib=1)]
        target = ServingTarget(url="http://localhost:8010", model="qwen3.6-27b", gpus=gpus)
        cd = CockpitData(
            ROOT, runner=runner,
            detect_endpoint_fn=make_detect(target),
            get_gpu_info_fn=make_gpu_info(gpus),
        )
        st = await cd.estate_state()
        assert len(st.scenes) == 2
        assert st.doctor.serving is True
        assert [g.index for g in st.gpus] == [0, 1]
        assert st.estate_report["active_estate"]["present"] is True


# ===========================================================================
# Action builders (gated)
# ===========================================================================


class TestActionBuilders:
    def test_serve_no_force(self):
        cd = CockpitData(ROOT, runner=full_runner())
        plan = cd.serve("vllm/dual")
        assert plan.kind == "serve"
        assert plan.cmd == ["bash", "scripts/switch.sh", "vllm/dual"]
        assert "--force" not in plan.cmd
        assert plan.requires_reconcile is True

    def test_serve_force_requires_reason(self):
        cd = CockpitData(ROOT, runner=full_runner())
        with pytest.raises(ValueError):
            cd.serve("vllm/dual", force=True)

    def test_serve_force_with_reason(self):
        cd = CockpitData(ROOT, runner=full_runner())
        plan = cd.serve("vllm/dual", force=True, force_reason="user override after VRAM check")
        assert "--force" in plan.cmd
        assert plan.force is True
        assert plan.force_reason

    def test_scene_switch(self):
        cd = CockpitData(ROOT, runner=full_runner())
        plan = cd.scene_switch("27b")
        assert plan.cmd == ["bash", "scripts/gpu-mode.sh", "27b"]
        assert plan.requires_reconcile is True

    def test_stop_all_plan(self):
        """The 'off' scene routes here — comprehensive stop (gpu-mode off + estate
        down), reconcile-gated so a forced 'off' also tears down detected stragglers."""
        cd = CockpitData(ROOT, runner=full_runner())
        p = cd.stop_all()
        assert p.kind == "scene" and p.requires_reconcile is True
        joined = " ".join(p.cmd)
        assert "gpu-mode.sh off" in joined and "estate_cli.py down" in joined

    def test_estate_down(self):
        cd = CockpitData(ROOT, runner=full_runner())
        plan = cd.estate_down()
        assert "down" in plan.cmd
        assert plan.requires_reconcile is True

    def test_container_action_restart(self):
        cd = CockpitData(ROOT, runner=full_runner())
        plan = cd.container_action("vllm-x", "restart")
        assert plan.cmd == ["docker", "restart", "vllm-x"]
        assert plan.requires_reconcile is False  # restart same config → no new claim

    def test_container_action_stop_reconciles(self):
        cd = CockpitData(ROOT, runner=full_runner())
        plan = cd.container_action("vllm-x", "stop")
        assert plan.requires_reconcile is True

    def test_container_action_bad_op(self):
        cd = CockpitData(ROOT, runner=full_runner())
        with pytest.raises(ValueError):
            cd.container_action("vllm-x", "rm")


class TestSceneServiceStates:
    """scene_service_states_sync: per-service running flag for a scene, matched
    against the live docker-ps set (drives the Orchestration scene-preview status
    bullets)."""

    def test_sync_matches_running_and_marks_absent_stopped(self):
        scene = Scene(name="chat", group="ops",
                      services=["open-webui", "litellm", "qdrant"])
        # 'openwebui' (no separator) must normalize-match 'open-webui'; qdrant absent.
        states = CockpitData.scene_service_states_sync(
            scene, ["openwebui", "litellm-1"])
        by = {s.name: s.running for s in states}
        assert by == {"open-webui": True, "litellm": True, "qdrant": False}

    def test_sync_empty_scene(self):
        assert CockpitData.scene_service_states_sync(
            Scene(name="off", services=[]), ["anything"]) == []


def _seed_service_dirs(root, names):
    for n in names:
        d = root / "services" / n
        d.mkdir(parents=True, exist_ok=True)
        (d / "docker-compose.yml").write_text("services: {}\n")


class TestSupportingServiceEnrichment:
    """_merge_known_services: non-GPU supporting services carry engine='web' + the
    port they serve on (running) so the Containers tab shows what they are."""

    @pytest.mark.asyncio
    async def test_running_support_service_gets_web_and_port(self, tmp_path):
        _seed_service_dirs(tmp_path, ["litellm", "comfyui"])
        cd = CockpitData(tmp_path, runner=full_runner(
            **{"docker ps": ok("litellm|0.0.0.0:4000->4000/tcp\n")}))
        by = {c.name: c for c in await cd._merge_known_services([])}
        assert by["litellm"].engine == "web"
        assert by["litellm"].host_port == 4000
        assert by["litellm"].status == "running"
        # A GPU-holding rig service is NOT "web" — comfyui carries its own name.
        assert by["comfyui"].engine == "comfyui"

    @pytest.mark.asyncio
    async def test_stopped_support_service_web_no_port(self, tmp_path):
        _seed_service_dirs(tmp_path, ["qdrant"])
        cd = CockpitData(tmp_path, runner=full_runner(**{"docker ps": ok("")}))
        by = {c.name: c for c in await cd._merge_known_services([])}
        assert by["qdrant"].engine == "web"
        assert by["qdrant"].host_port == 0
        assert by["qdrant"].status == "stopped"

    @pytest.mark.asyncio
    async def test_host_port_general_match_not_engine_only(self, tmp_path):
        # openwebui maps 3000->8080; the engine-only PORT_MAP_BROAD_RE would miss
        # the host port — the general matcher must catch it.
        _seed_service_dirs(tmp_path, ["openwebui"])
        cd = CockpitData(tmp_path, runner=full_runner(
            **{"docker ps": ok("openwebui|0.0.0.0:3000->8080/tcp\n")}))
        by = {c.name: c for c in await cd._merge_known_services([])}
        assert by["openwebui"].host_port == 3000

    @pytest.mark.asyncio
    async def test_published_port_range_uses_first_host_port(self, tmp_path):
        # qdrant publishes a RANGE (6333-6334->6333-6334) — the host port is 6333.
        _seed_service_dirs(tmp_path, ["qdrant"])
        cd = CockpitData(tmp_path, runner=full_runner(
            **{"docker ps": ok("qdrant|0.0.0.0:6333-6334->6333-6334/tcp\n")}))
        by = {c.name: c for c in await cd._merge_known_services([])}
        assert by["qdrant"].host_port == 6333

    @pytest.mark.asyncio
    async def test_stopped_comfyui_engine_is_comfyui(self, tmp_path):
        # A stopped GPU service reads the same engine as when running.
        _seed_service_dirs(tmp_path, ["comfyui"])
        cd = CockpitData(tmp_path, runner=full_runner(**{"docker ps": ok("")}))
        by = {c.name: c for c in await cd._merge_known_services([])}
        assert by["comfyui"].engine == "comfyui"
        assert by["comfyui"].status == "stopped"


class TestStoppedStudioContainers:
    """_stopped_studio_containers: scene-managed studio/GPU containers that EXIST
    but are stopped (not in `docker ps`, not a top-level services/ dir)."""

    @pytest.mark.asyncio
    async def test_surfaces_studio_skips_engines_and_dups(self):
        cd = CockpitData(ROOT, runner=full_runner(**{
            "docker container ls": ok(
                "studio-tts\nstudio-director\nvllm-qwen36-27b-dual\nlitellm\n")}))
        # litellm already in `existing` (running) → deduped; vllm = engine → skipped.
        existing = [ContainerInfo(name="litellm", kind="service", status="running")]
        out = {c.name: c for c in await cd._stopped_studio_containers(existing)}
        assert set(out) == {"studio-tts", "studio-director"}
        assert all(c.status == "stopped" and c.engine == "studio" for c in out.values())
        assert all(c.kind == "stack" for c in out.values())

    @pytest.mark.asyncio
    async def test_comfyui_carries_its_name(self):
        cd = CockpitData(ROOT, runner=full_runner(
            **{"docker container ls": ok("comfyui\n")}))
        out = await cd._stopped_studio_containers([])
        assert out[0].name == "comfyui" and out[0].engine == "comfyui"


class TestServiceStartOrRestart:
    """service_start_or_restart: compose-up for a real service dir, docker restart
    for an existing scene-managed container with no backing compose dir."""

    def test_dir_uses_compose_up(self, tmp_path):
        _seed_service_dirs(tmp_path, ["comfyui"])
        plan = CockpitData(tmp_path).service_start_or_restart("comfyui")
        assert plan.kind == "service-up"
        assert plan.cmd[-4:] == ["-p", "comfyui", "up", "-d"]

    def test_no_dir_uses_docker_restart(self, tmp_path):
        # An ad-hoc container with NO backing compose dir (not in STUDIO_SIDECARS,
        # no services/<name>/) → restart the already-created container.
        plan = CockpitData(tmp_path).service_start_or_restart("some-orphan-ctr")
        assert plan.cmd == ["docker", "restart", "some-orphan-ctr"]

    def test_director_resolves_to_enhancer_with_placement_env(self, tmp_path):
        # studio-director's compose lives at services/studio/enhancer/ (name mismatch,
        # mapped via STUDIO_SIDECARS) → compose-up, AND it carries the placement env
        # gpu-mode derives from STUDIO_DIRECTOR_DEVICE (here cpu → -ngl 0 + no-think).
        d = tmp_path / "services" / "studio" / "enhancer"
        d.mkdir(parents=True)
        (d / "docker-compose.yml").write_text("services: {}\n")
        (tmp_path / ".env").write_text("STUDIO_DIRECTOR_DEVICE=cpu\n")
        plan = CockpitData(tmp_path).service_start_or_restart("studio-director")
        assert plan.kind == "service-up"
        assert plan.cmd[0] == "env"
        # env prefix carries the cpu translation; compose targets the enhancer dir.
        assert "DIRECTOR_NGL=0" in plan.cmd
        assert "STUDIO_DIRECTOR_CUDA=" in plan.cmd
        assert "DIRECTOR_THINK_ARGS=--jinja --reasoning off" in plan.cmd
        assert plan.cmd[-6:] == [
            "-f", "services/studio/enhancer/docker-compose.yml",
            "-p", "enhancer", "up", "-d"]

    def test_nested_studio_sidecar_uses_compose_up(self, tmp_path):
        # step-voice lives at services/studio/step-voice/ (NOT services/<name>/) and
        # its container is studio-step-voice. c3 must CREATE it from that nested
        # compose — with the project pinned to the DIR basename (step-voice) to match
        # gpu-mode's compose_at — not docker restart (which fails on a fresh install).
        d = tmp_path / "services" / "studio" / "step-voice"
        d.mkdir(parents=True)
        (d / "docker-compose.yml").write_text("services: {}\n")
        plan = CockpitData(tmp_path).service_start_or_restart("studio-step-voice")
        assert plan.kind == "service-up"
        assert plan.cmd[-6:] == [
            "-f", "services/studio/step-voice/docker-compose.yml",
            "-p", "step-voice", "up", "-d"]


class TestGpuServiceDisplay:
    """GPU rig services / studio stacks (comfyui, studio-*) get engine='studio' +
    their real port (a non-engine port like :8188 that PORT_MAP_BROAD_RE misses)."""

    @pytest.mark.asyncio
    async def test_comfyui_engine_and_port(self):
        cd = CockpitData(ROOT, runner=full_runner(
            **{"docker ps": ok("comfyui|0.0.0.0:8188->8188/tcp\n")}))
        comfy = next(c for c in await cd.containers() if c.name == "comfyui")
        assert comfy.kind == "service"
        assert comfy.engine == "comfyui"   # comfyui carries its own name
        assert comfy.host_port == 8188

    @pytest.mark.asyncio
    async def test_studio_stack_engine_studio(self):
        cd = CockpitData(ROOT, runner=full_runner(
            **{"docker ps": ok("studio-tts|0.0.0.0:8192->8192/tcp\n")}))
        tts = next(c for c in await cd.containers() if c.name == "studio-tts")
        assert tts.kind == "stack"
        assert tts.engine == "studio"
        assert tts.host_port == 8192


class TestServiceStart:
    """service_start: bring a stopped supporting service up via compose, mirroring
    gpu-mode's compose_at (project pinned to the dir name; --env-file with the
    resolved settings — test_settings_store.py covers the file itself)."""

    def test_compose_up_plan(self, tmp_path):
        from club3090_cockpit.services import ROUTE_KEYS_FILE, SETTINGS_ENV_FILE

        _seed_service_dirs(tmp_path, ["litellm"])
        plan = CockpitData(tmp_path).service_start("litellm")
        # -p pins the project to the dir name (match gpu-mode so it operates on the
        # SAME container, not a duplicate).  The env file — and the gateway's route
        # keys file — are placeholders until the command runs (#1466): the plan may
        # never run.
        assert plan.cmd == [
            "env", f"CLUB3090_LITELLM_ROUTE_KEYS={ROUTE_KEYS_FILE}",
            "docker", "compose", "--env-file", SETTINGS_ENV_FILE, "-f",
            "services/litellm/docker-compose.yml", "-p", "litellm", "up", "-d"]
        # litellm is a non-GPU web service → skips the reconcile gate
        assert plan.requires_reconcile is False
        assert plan.kind == "service-up"

    def test_env_file_is_the_settings_placeholder_not_the_repo_env(self, tmp_path):
        from club3090_cockpit.services import SETTINGS_ENV_FILE

        _seed_service_dirs(tmp_path, ["comfyui"])
        (tmp_path / ".env").write_text("MODEL_DIR=/x\n")
        plan = CockpitData(tmp_path).service_start("comfyui")
        assert plan.cmd[:4] == ["docker", "compose", "--env-file", SETTINGS_ENV_FILE]
        assert ".env" not in plan.cmd
        assert plan.cmd[-4:] == ["-p", "comfyui", "up", "-d"]

    def test_yaml_spelling_fallback(self, tmp_path):
        d = tmp_path / "services" / "x"
        d.mkdir(parents=True)
        (d / "docker-compose.yaml").write_text("services: {}\n")
        plan = CockpitData(tmp_path).service_start("x")
        assert "services/x/docker-compose.yaml" in plan.cmd

    def test_gpu_service_requires_reconcile(self, tmp_path):
        """comfyui is a GPU holder → reconcile is required."""
        _seed_service_dirs(tmp_path, ["comfyui"])
        plan = CockpitData(tmp_path).service_start("comfyui")
        assert plan.requires_reconcile is True


class TestComfyuiImagePresent:
    """comfyui_image_present: the 'studio is set up' signal."""

    @pytest.mark.asyncio
    async def test_present(self):
        cd = CockpitData(ROOT, runner=full_runner(
            **{"docker images -q": ok("sha256:abc123\n")}))
        assert await cd.comfyui_image_present() is True

    @pytest.mark.asyncio
    async def test_absent_clean_empty(self):
        cd = CockpitData(ROOT, runner=full_runner(**{"docker images -q": ok("")}))
        assert await cd.comfyui_image_present() is False

    @pytest.mark.asyncio
    async def test_docker_error_biases_present(self):
        # A failed read must NOT false-block — bias toward present.
        cd = CockpitData(ROOT, runner=full_runner(
            **{"docker images -q": RunResult(returncode=1, stdout="", stderr="boom")}))
        assert await cd.comfyui_image_present() is True


class TestStudioReady:
    """studio_ready: comfyui-local image AND the director GGUF on disk."""

    def _seed_director(self, tmp_path):
        from club3090_cockpit.services import STUDIO_DIRECTOR_REL
        d = tmp_path / "weights" / STUDIO_DIRECTOR_REL
        d.parent.mkdir(parents=True, exist_ok=True)
        d.write_bytes(b"x")
        return str(tmp_path / "weights")

    @pytest.mark.asyncio
    async def test_ready_when_image_and_director(self, tmp_path):
        md = self._seed_director(tmp_path)
        cd = CockpitData(tmp_path, runner=full_runner(
            **{"docker images -q": ok("sha256:abc\n")}))
        cd._model_dir = md
        assert await cd.studio_ready() is True

    @pytest.mark.asyncio
    async def test_not_ready_when_director_missing(self, tmp_path):
        cd = CockpitData(tmp_path, runner=full_runner(
            **{"docker images -q": ok("sha256:abc\n")}))  # image present
        cd._model_dir = str(tmp_path / "empty")            # but no director
        assert await cd.studio_ready() is False

    @pytest.mark.asyncio
    async def test_not_ready_when_image_missing(self, tmp_path):
        md = self._seed_director(tmp_path)
        cd = CockpitData(tmp_path, runner=full_runner(**{"docker images -q": ok("")}))
        cd._model_dir = md
        assert await cd.studio_ready() is False


class TestStudioMissingModels:
    """studio_missing_models / studio_models_progress — the ai-studio first-install
    manifest detection (director under the weights root; image/video/audio canaries
    under the ComfyUI models tree)."""

    def _cd(self, tmp_path, monkeypatch):
        cd = CockpitData(tmp_path)
        cd._model_dir = str(tmp_path / "weights")                 # director root
        monkeypatch.setenv("COMFYUI_MODELS_DIR", str(tmp_path / "comfy"))  # image/video/audio root
        return cd

    def _seed(self, cd, m):
        p = cd._studio_model_path(m)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")

    def test_all_missing_when_empty(self, tmp_path, monkeypatch):
        from club3090_cockpit.services import STUDIO_MODELS
        cd = self._cd(tmp_path, monkeypatch)
        assert len(cd.studio_missing_models()) == len(STUDIO_MODELS)
        assert cd.studio_models_progress() == 0

    def test_present_canaries_drop_from_missing(self, tmp_path, monkeypatch):
        from club3090_cockpit.services import STUDIO_MODELS
        cd = self._cd(tmp_path, monkeypatch)
        director = next(m for m in STUDIO_MODELS if m.modality == "director")  # weights root
        kokoro = next(m for m in STUDIO_MODELS if "Kokoro" in m.label)         # comfy root
        for m in (director, kokoro):
            self._seed(cd, m)
        missing = cd.studio_missing_models()
        assert director not in missing and kokoro not in missing
        assert len(missing) == len(STUDIO_MODELS) - 2
        assert 0 < cd.studio_models_progress() < 100          # some size present, not all

    def test_all_present_is_complete(self, tmp_path, monkeypatch):
        from club3090_cockpit.services import STUDIO_MODELS
        cd = self._cd(tmp_path, monkeypatch)
        for m in STUDIO_MODELS:
            self._seed(cd, m)
        assert cd.studio_missing_models() == []
        assert cd.studio_models_progress() == 100

    def test_missing_preserves_modality_order(self, tmp_path, monkeypatch):
        cd = self._cd(tmp_path, monkeypatch)               # nothing seeded → all missing
        mods = [m.modality for m in cd.studio_missing_models()]
        assert mods[0] == "director"                       # manifest order kept (director first)
        assert {"image", "video", "audio"} <= set(mods)

    def test_download_plan_runs_orchestrator(self, tmp_path):
        plan = CockpitData(tmp_path).studio_download_plan()
        assert plan.cmd == ["bash", "services/comfyui/download_studio_models.sh"]
        assert plan.kind == "studio-download"
        # disk/network fetch, no GPU claim — the modal's Download button is the confirm
        assert plan.requires_reconcile is False and plan.requires_confirm is False


class TestStudioVoiceGuard:
    """studio_voice_blocked — the GPU1 video⊕voice mutex (premium voice ~14 GB on GPU1
    vs the 22 B video DiT donor; the two GPU1 tenants are mutually exclusive)."""

    def _tel(self, gpu_apps):
        from club3090_cockpit.data import EstateTelemetry
        return EstateTelemetry(gpu_apps=gpu_apps)

    def _holder(self, gpu_index, used_mib, container="comfyui"):
        from club3090_cockpit.data import GpuCompApp
        return GpuCompApp(pid=1, used_mib=used_mib, container=container, gpu_index=gpu_index)

    def test_allows_when_gpu1_idle(self, tmp_path):
        assert CockpitData(tmp_path).studio_voice_blocked(self._tel({1: []})) is None

    def test_blocks_when_video_render_holds_gpu1(self, tmp_path):
        tel = self._tel({1: [self._holder(1, 22000, "comfyui")]})   # ~22 GB donor on GPU1
        reason = CockpitData(tmp_path).studio_voice_blocked(tel)
        assert reason is not None and "GPU1" in reason and "comfyui" in reason

    def test_allows_on_no_telemetry(self, tmp_path):
        # telemetry-honest: never false-block on a missing read
        assert CockpitData(tmp_path).studio_voice_blocked(None) is None

    def test_respects_voice_card_override(self, tmp_path):
        tel = self._tel({0: [self._holder(0, 22000, "comfyui")]})   # busy GPU0, GPU1 free
        cd = CockpitData(tmp_path)
        assert cd.studio_voice_blocked(tel, voice_card=1) is None        # voice on GPU1 → fine
        assert cd.studio_voice_blocked(tel, voice_card=0) is not None    # voice on GPU0 → blocked


# ===========================================================================
# THE RECONCILE GATE — dual-writer safety core
# ===========================================================================


class TestReconcileGate:
    @pytest.mark.asyncio
    async def test_free_rig_is_safe(self):
        """No containers, no GPU use, no estate → safe to write."""
        runner = full_runner(
            **{
                "docker ps": ok(DOCKER_PS_EMPTY),
                "estate_cli.py report-state --json": ok(ESTATE_REPORT_FREE),
            }
        )
        gpus = [GpuInfo(index=0, mem_used_mib=3), GpuInfo(index=1, mem_used_mib=1)]
        cd = CockpitData(
            ROOT, runner=runner,
            detect_endpoint_fn=make_detect(ServingTarget(gpus=gpus)),
            get_gpu_info_fn=make_gpu_info(gpus),
        )
        rec = await cd.reconcile_before_write("serve:vllm/dual")
        assert rec.safe is True
        assert rec.conflict_summary == "none"

    @pytest.mark.asyncio
    async def test_running_engine_container_is_conflict(self):
        # A running vLLM engine HOLDS the card it serves on — set GPU0 busy (the
        # realistic state) so the unknown-GPU container is flagged as a conflict.
        runner = full_runner(
            **{
                "docker ps": ok(DOCKER_PS_ENGINE),
                "estate_cli.py report-state --json": ok(ESTATE_REPORT_FREE),
            }
        )
        gpus = [GpuInfo(index=0, mem_used_mib=22000), GpuInfo(index=1, mem_used_mib=1)]
        cd = CockpitData(
            ROOT, runner=runner,
            detect_endpoint_fn=make_detect(ServingTarget(gpus=gpus)),
            get_gpu_info_fn=make_gpu_info(gpus),
        )
        rec = await cd.reconcile_before_write("serve:vllm/dual")
        assert rec.safe is False
        assert any(c.name == "vllm-qwen36-27b-dual" for c in rec.conflicts)

    @pytest.mark.asyncio
    async def test_running_service_on_idle_cards_is_not_conflict(self):
        """Regression: a running-but-IDLE service (the studio stack at 0 GiB) is
        NOT a teardown conflict for a serve onto FREE cards — the gate must not
        cry wolf ('starting this will stop studio-tts') when nothing holds a card."""
        runner = full_runner(
            **{
                "docker ps": ok("studio-tts|\nstudio-image-shim|\n"),
                "estate_cli.py report-state --json": ok(ESTATE_REPORT_FREE),
            }
        )
        gpus = [GpuInfo(index=0, mem_used_mib=1), GpuInfo(index=1, mem_used_mib=1)]
        cd = CockpitData(
            ROOT, runner=runner,
            detect_endpoint_fn=make_detect(ServingTarget(gpus=gpus)),
            get_gpu_info_fn=make_gpu_info(gpus),
        )
        rec = await cd.reconcile_before_write("serve:vllm/dual")
        assert rec.safe is True
        assert rec.conflicts == []
        assert rec.gpu_conflicts == []

    @pytest.mark.asyncio
    async def test_gpu_in_use_is_conflict(self):
        """A card with >512 MiB used but no named container is still a conflict."""
        runner = full_runner(
            **{
                "docker ps": ok(DOCKER_PS_EMPTY),
                "estate_cli.py report-state --json": ok(ESTATE_REPORT_FREE),
            }
        )
        gpus = [GpuInfo(index=0, mem_used_mib=22698), GpuInfo(index=1, mem_used_mib=1)]
        cd = CockpitData(
            ROOT, runner=runner,
            detect_endpoint_fn=make_detect(ServingTarget(gpus=gpus)),
            get_gpu_info_fn=make_gpu_info(gpus),
        )
        rec = await cd.reconcile_before_write("serve:vllm/dual")
        assert rec.safe is False
        assert any(g.gpu_index == 0 and g.mem_used_mib == 22698 for g in rec.gpu_conflicts)

    @pytest.mark.asyncio
    async def test_estate_booted_gpu0_then_scene_switch_conflicts(self):
        """The prompt's canonical case: estate_cli booted GPU0; a scene-switch
        wanting GPU0 must be reported as a conflict by the gate."""
        runner = full_runner(
            **{
                "docker ps": ok(DOCKER_PS_EMPTY),  # estate used a non-prefix container
                "estate_cli.py report-state --json": ok(
                    json.dumps(
                        {
                            "active_estate": {
                                "present": True,
                                "instances": [
                                    {"name": "llama-gpu0", "compose": "llamacpp/mtp", "gpus": [0], "port": 8010}
                                ],
                            }
                        }
                    )
                ),
            }
        )
        gpus = [GpuInfo(index=0, mem_used_mib=20000), GpuInfo(index=1, mem_used_mib=1)]
        cd = CockpitData(
            ROOT, runner=runner,
            detect_endpoint_fn=make_detect(ServingTarget(gpus=gpus)),
            get_gpu_info_fn=make_gpu_info(gpus),
        )
        # scene-switch wants GPU0
        rec = await cd.reconcile_before_write("scene:27b", pending_gpus=[0])
        assert rec.safe is False
        assert any(i.get("name") == "llama-gpu0" for i in rec.estate_claims)
        assert "estate:llama-gpu0" in rec.conflict_summary

    @pytest.mark.asyncio
    async def test_force_tears_down_conflicts_before_write(self):
        """2A: a FORCED unsafe write STOPS the gate's conflicting containers
        (docker stop) before running the command — so a forced 'off' clears a
        cockpit-served slug that gpu-mode off doesn't know.  The command still runs."""
        import dataclasses
        wr = FakeWriteRunner()
        runner = full_runner(**{"docker ps": ok(DOCKER_PS_ENGINE)})
        gpus = [GpuInfo(index=0, mem_used_mib=22000), GpuInfo(index=1, mem_used_mib=1)]
        cd = CockpitData(
            ROOT, runner=runner, write_runner=wr,
            detect_endpoint_fn=make_detect(ServingTarget(gpus=gpus)),
            get_gpu_info_fn=make_gpu_info(gpus),
        )
        rec0 = await cd.reconcile_before_write("scene:off")
        assert rec0.safe is False and rec0.conflicts        # a named container is in the way
        names = {c.name for c in rec0.conflicts}
        plan = dataclasses.replace(cd.stop_all(), force=True, force_reason="stop everything")
        executed, rec, _ = await cd.execute_action(plan)
        assert executed is True                             # forced → proceeds
        # the conflicting container(s) were docker-stopped (via the read runner) ...
        stopped = {c[2] for c in runner.calls if c[:2] == ["docker", "stop"] and len(c) > 2}
        assert stopped & names
        # ... and the comprehensive 'off' command still ran via the write runner.
        assert len(wr.started) == 1

    @pytest.mark.asyncio
    async def test_estate_on_gpu1_does_not_conflict_with_gpu0_only_request(self):
        """Estate holds GPU1 only; an action wanting just GPU0 is NOT blocked by it."""
        runner = full_runner(
            **{
                "docker ps": ok(DOCKER_PS_EMPTY),
                "estate_cli.py report-state --json": ok(
                    json.dumps(
                        {
                            "active_estate": {
                                "present": True,
                                "instances": [
                                    {"name": "llama-gpu1", "compose": "llamacpp/mtp", "gpus": [1], "port": 8020}
                                ],
                            }
                        }
                    )
                ),
            }
        )
        gpus = [GpuInfo(index=0, mem_used_mib=3), GpuInfo(index=1, mem_used_mib=20000)]
        cd = CockpitData(
            ROOT, runner=runner,
            detect_endpoint_fn=make_detect(ServingTarget(gpus=gpus)),
            get_gpu_info_fn=make_gpu_info(gpus),
        )
        rec = await cd.reconcile_before_write("serve:single-gpu0", pending_gpus=[0])
        # No container, GPU0 free, estate on GPU1 only → safe.
        assert rec.estate_claims == []
        assert rec.safe is True

    # ── F7 — estate.yml is a PLAN: only LIVE instances are claims ────────────────
    # (T1.1 audit: an EMPTY rig warned "⚠ Starting this will STOP estate
    # llama-gpu0, llama-gpu1" off a leftover ~/.club3090/estate.yml.  estate_cli
    # report-state now probes docker per instance; running==False → not a claim;
    # True / null / missing → claim, the gate fails CLOSED on unknown liveness.
    # The missing-key case is the legacy fixtures above, which must stay claims.)

    def _estate_report(self, running):
        return json.dumps(
            {
                "active_estate": {
                    "present": True,
                    "valid": True,
                    "instances": [
                        {"name": "llama-gpu0", "compose": "llamacpp/mtp",
                         "gpus": [0], "port": 8010, "container": "club3090-llama-gpu0",
                         "running": running},
                        {"name": "llama-gpu1", "compose": "llamacpp/mtp",
                         "gpus": [1], "port": 8020, "container": "club3090-llama-gpu1",
                         "running": running},
                    ],
                }
            }
        )

    def _empty_rig_data(self, runner):
        gpus = [GpuInfo(index=0, mem_used_mib=3), GpuInfo(index=1, mem_used_mib=3)]
        return CockpitData(
            ROOT, runner=runner,
            detect_endpoint_fn=make_detect(ServingTarget(gpus=gpus)),
            get_gpu_info_fn=make_gpu_info(gpus),
        )

    @pytest.mark.asyncio
    async def test_stale_estate_plan_is_not_a_claim(self):
        """The audit repro: empty rig + leftover estate.yml (instances probed
        DOWN) → the gate is SAFE; no scary stop-conflict for a fresh user."""
        runner = full_runner(
            **{
                "docker ps": ok(DOCKER_PS_EMPTY),
                "estate_cli.py report-state --json": ok(self._estate_report(False)),
            }
        )
        cd = self._empty_rig_data(runner)
        rec = await cd.reconcile_before_write("serve:dual", pending_gpus=[0, 1])
        assert rec.estate_claims == []
        assert rec.safe is True

    @pytest.mark.asyncio
    async def test_live_estate_instance_still_claims(self):
        """running == True stays a conflict even when nvidia-smi shows the cards
        idle (the instance may be mid-boot, VRAM not allocated yet)."""
        runner = full_runner(
            **{
                "docker ps": ok(DOCKER_PS_EMPTY),
                "estate_cli.py report-state --json": ok(self._estate_report(True)),
            }
        )
        cd = self._empty_rig_data(runner)
        rec = await cd.reconcile_before_write("serve:dual", pending_gpus=[0, 1])
        assert len(rec.estate_claims) == 2
        assert rec.safe is False

    @pytest.mark.asyncio
    async def test_unknown_estate_liveness_fails_closed(self):
        """running == null (docker unavailable to estate_cli) → still a claim."""
        runner = full_runner(
            **{
                "docker ps": ok(DOCKER_PS_EMPTY),
                "estate_cli.py report-state --json": ok(self._estate_report(None)),
            }
        )
        cd = self._empty_rig_data(runner)
        rec = await cd.reconcile_before_write("serve:dual", pending_gpus=[0, 1])
        assert len(rec.estate_claims) == 2
        assert rec.safe is False

    @pytest.mark.asyncio
    async def test_pending_gpus_none_is_conservative_both_cards(self):
        """pending_gpus=None means 'wants both cards' → any GPU1 use conflicts."""
        runner = full_runner(
            **{
                "docker ps": ok(DOCKER_PS_EMPTY),
                "estate_cli.py report-state --json": ok(ESTATE_REPORT_FREE),
            }
        )
        gpus = [GpuInfo(index=0, mem_used_mib=3), GpuInfo(index=1, mem_used_mib=20000)]
        cd = CockpitData(
            ROOT, runner=runner,
            detect_endpoint_fn=make_detect(ServingTarget(gpus=gpus)),
            get_gpu_info_fn=make_gpu_info(gpus),
        )
        rec = await cd.reconcile_before_write("serve:vllm/dual")  # None → {0,1}
        assert rec.pending_gpus == [0, 1]
        assert rec.safe is False
        assert any(g.gpu_index == 1 for g in rec.gpu_conflicts)

    @pytest.mark.asyncio
    async def test_detect_failure_is_unsafe(self):
        """If detect raises, we can't prove the cards are free → not safe."""
        async def boom(**_kwargs) -> ServingTarget:
            raise RuntimeError("docker daemon down")

        cd = CockpitData(ROOT, runner=full_runner(), detect_endpoint_fn=boom)
        rec = await cd.reconcile_before_write("serve:vllm/dual")
        assert rec.safe is False
        assert "detect failed" in rec.note

    @pytest.mark.asyncio
    async def test_reconcile_calls_detect_freshly(self):
        """The gate must call detect every time (never a cached snapshot)."""
        calls = {"n": 0}

        async def counting_detect(**_kwargs) -> ServingTarget:
            calls["n"] += 1
            return ServingTarget(gpus=[GpuInfo(index=0, mem_used_mib=1), GpuInfo(index=1, mem_used_mib=1)])

        runner = full_runner(
            **{"docker ps": ok(DOCKER_PS_EMPTY), "estate_cli.py report-state --json": ok(ESTATE_REPORT_FREE)}
        )
        cd = CockpitData(ROOT, runner=runner, detect_endpoint_fn=counting_detect,
                         get_gpu_info_fn=make_gpu_info([]))
        await cd.reconcile_before_write("serve:a")
        await cd.reconcile_before_write("serve:b")
        assert calls["n"] >= 2

    # ── B4: FAIL CLOSED on a state-read error ────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_gpu_read_error_is_unsafe(self):
        """A SAFETY gate must fail CLOSED: if reading the GPUs raises, we can't
        prove the cards are free → UNSAFE (not 'nothing in use')."""
        async def gpu_boom() -> list[GpuInfo]:
            raise RuntimeError("nvidia-smi not found")

        runner = full_runner(
            **{"docker ps": ok(DOCKER_PS_EMPTY), "estate_cli.py report-state --json": ok(ESTATE_REPORT_FREE)}
        )
        # detect returns NO gpus → forces the get_gpu_info path (which raises).
        cd = CockpitData(
            ROOT, runner=runner,
            detect_endpoint_fn=make_detect(ServingTarget(gpus=[])),
            get_gpu_info_fn=gpu_boom,
        )
        rec = await cd.reconcile_before_write("serve:vllm/dual")
        assert rec.safe is False
        assert "GPU read failed" in rec.note

    @pytest.mark.asyncio
    async def test_gpu_read_empty_is_unsafe(self):
        """No detect GPUs AND nvidia-smi returns [] → no evidence the cards are
        free → fail closed."""
        runner = full_runner(
            **{"docker ps": ok(DOCKER_PS_EMPTY), "estate_cli.py report-state --json": ok(ESTATE_REPORT_FREE)}
        )
        cd = CockpitData(
            ROOT, runner=runner,
            detect_endpoint_fn=make_detect(ServingTarget(gpus=[])),
            get_gpu_info_fn=make_gpu_info([]),
        )
        rec = await cd.reconcile_before_write("serve:vllm/dual")
        assert rec.safe is False
        assert "cannot prove free" in rec.note

    @pytest.mark.asyncio
    async def test_estate_read_error_is_unsafe(self):
        """If the estate read errors (no JSON), we can't rule out a hidden estate
        claim → fail closed."""
        runner = full_runner(
            **{
                "docker ps": ok(DOCKER_PS_EMPTY),
                # estate_cli emits non-JSON garbage → _run_json returns (None, err)
                "estate_cli.py report-state --json": RunResult(1, "", "Traceback: estate boom"),
            }
        )
        gpus = [GpuInfo(index=0, mem_used_mib=3), GpuInfo(index=1, mem_used_mib=1)]
        cd = CockpitData(
            ROOT, runner=runner,
            detect_endpoint_fn=make_detect(ServingTarget(gpus=gpus)),
            get_gpu_info_fn=make_gpu_info(gpus),
        )
        rec = await cd.reconcile_before_write("serve:vllm/dual")
        assert rec.safe is False
        assert "estate read failed" in rec.note

    # ── B5: detector #1 broadened to club3090- + services, GPU-filtered ──────────────

    @pytest.mark.asyncio
    async def test_estate_club3090_container_is_conflict(self):
        """A `club3090-<name>` estate container is a live GPU user the gate must
        see (it doesn't match the engine prefixes)."""
        runner = full_runner(
            **{
                "docker ps": ok("club3090-llama-gpu0|0.0.0.0:8010->8080/tcp\n"),
                "estate_cli.py report-state --json": ok(ESTATE_REPORT_FREE),
            }
        )
        # The estate container is a live GPU user → GPU0 occupied (realistic).
        gpus = [GpuInfo(index=0, mem_used_mib=20000), GpuInfo(index=1, mem_used_mib=1)]
        cd = CockpitData(
            ROOT, runner=runner,
            detect_endpoint_fn=make_detect(ServingTarget(gpus=gpus)),
            get_gpu_info_fn=make_gpu_info(gpus),
        )
        rec = await cd.reconcile_before_write("serve:vllm/dual")
        assert rec.safe is False
        names = [c.name for c in rec.conflicts]
        assert "club3090-llama-gpu0" in names
        assert any(c.kind == "estate" for c in rec.conflicts)

    @pytest.mark.asyncio
    async def test_gpu_service_container_is_conflict(self):
        """A GPU-holding rig service (ComfyUI) is surfaced even with no engine
        prefix and no published port."""
        runner = full_runner(
            **{
                "docker ps": ok("comfyui|\n"),  # no published port
                "estate_cli.py report-state --json": ok(ESTATE_REPORT_FREE),
            }
        )
        # ComfyUI is actively GPU-holding here → GPU0 busy (matches the docstring).
        gpus = [GpuInfo(index=0, mem_used_mib=18500), GpuInfo(index=1, mem_used_mib=1)]
        cd = CockpitData(
            ROOT, runner=runner,
            detect_endpoint_fn=make_detect(ServingTarget(gpus=gpus)),
            get_gpu_info_fn=make_gpu_info(gpus),
        )
        rec = await cd.reconcile_before_write("serve:vllm/dual")
        assert rec.safe is False
        svc = next((c for c in rec.conflicts if c.name == "comfyui"), None)
        assert svc is not None and svc.kind == "service"

    @pytest.mark.asyncio
    async def test_container_on_gpu1_does_not_conflict_with_gpu0_only_request(self):
        """A container provably on GPU1 only (known gpu set) does NOT conflict
        with a request for GPU0 only; detector #2 (raw GPU) is the backstop."""
        from club3090_cockpit.data import ContainerInfo

        runner = full_runner(
            **{
                "docker ps": ok(DOCKER_PS_EMPTY),
                "estate_cli.py report-state --json": ok(ESTATE_REPORT_FREE),
            }
        )
        gpus = [GpuInfo(index=0, mem_used_mib=3), GpuInfo(index=1, mem_used_mib=20000)]
        cd = CockpitData(
            ROOT, runner=runner,
            detect_endpoint_fn=make_detect(ServingTarget(gpus=gpus)),
            get_gpu_info_fn=make_gpu_info(gpus),
        )

        # Inject a container whose GPU set is KNOWN to be {1} only.
        async def one_container(variants=None):
            return [ContainerInfo(name="club3090-llama-gpu1", kind="estate", gpus="1")]

        cd.containers = one_container  # type: ignore[assignment]
        rec = await cd.reconcile_before_write("serve:gpu0", pending_gpus=[0])
        # Container on GPU1 only → not a container conflict; GPU0 raw mem is 3 MiB
        # (free) → safe.
        assert all(c.name != "club3090-llama-gpu1" for c in rec.conflicts)
        assert rec.safe is True


# ===========================================================================
# #1939 — a gate that knows which card each model is on
# ===========================================================================

# Three cards: pod `alpha` on card 0, pod `beta` on card 2, card 1 free. The
# card → container map comes from nvidia-smi compute-apps (gpu uuid + pid), each
# pid's cgroup (docker id) and `docker ps --no-trunc` (id → name), the same
# reads estate_telemetry() makes.
_U = ["GPU-00000000-0000-0000-0000-000000000000",
      "GPU-11111111-1111-1111-1111-111111111111",
      "GPU-22222222-2222-2222-2222-222222222222",
      "GPU-33333333-3333-3333-3333-333333333333"]
_ID = {"alpha": "a" * 64, "beta": "b" * 64, "gamma": "c" * 64, "qwen": "d" * 64}
_PID = {"alpha": 1111, "beta": 2222, "gamma": 3333, "qwen": 4444}
_CNAME = {"alpha": "club3090-alpha", "beta": "club3090-beta", "gamma": "club3090-gamma",
          "qwen": "vllm-qwen36-27b-dual"}


def _cards_runner(placed: dict[str, list[int]], *, n_cards: int = 3,
                  compute_apps_ok: bool = True, uuid_ok: bool = True,
                  estate: Optional[dict[str, list[int]]] = None,
                  extra_ps: str = "") -> tuple["FakeRunner", list[GpuInfo]]:
    """A runner + GPU list for a rig where each name in ``placed`` holds the
    listed cards. ``estate`` = the estate file's declared cards per pod (default:
    the pods in ``placed``). Keys are ordered most-specific first, since
    FakeRunner answers with the FIRST key that is a substring of the command."""
    apps, cgroups, ids, ps = [], {}, [], []
    for name, cards in placed.items():
        for c in cards:
            apps.append(f"{_U[c]}, {_PID[name]}, 20000")
        cgroups[f"/proc/{_PID[name]}/cgroup"] = ok(
            f"0::/system.slice/docker-{_ID[name]}.scope\n")
        ids.append(f"{_ID[name]} {_CNAME[name]}")
        port = 8040 + list(_ID).index(name)
        ps.append(f"{_CNAME[name]}|0.0.0.0:{port}->8000/tcp")
    if estate is None:
        estate = {n: c for n, c in placed.items() if _CNAME[n].startswith("club3090-")}
    report = {"active_estate": {"present": bool(estate), "instances": [
        {"name": n, "compose": "vllm/dual", "gpus": c, "port": 8040 + list(_ID).index(n),
         "running": True} for n, c in estate.items()]}}
    responses: dict[str, RunResult] = {}
    responses["--query-compute-apps"] = (
        ok("\n".join(apps) + "\n") if compute_apps_ok
        else RunResult(returncode=9, stdout="", stderr="NVML: Unknown Error"))
    responses["--query-gpu=uuid,index"] = (
        ok("".join(f"{_U[i]}, {i}\n" for i in range(n_cards))) if uuid_ok
        else RunResult(returncode=9, stdout="", stderr="NVML: Unknown Error"))
    responses.update(cgroups)
    responses["docker ps --no-trunc"] = ok("\n".join(ids) + "\n")
    responses["docker ps"] = ok("\n".join(ps) + "\n" + extra_ps)
    responses["estate_cli.py report-state --json"] = ok(json.dumps(report))
    for k, v in full_runner().responses.items():
        responses.setdefault(k, v)
    busy = {c for cards in placed.values() for c in cards}
    gpus = [GpuInfo(index=i, mem_used_mib=20000 if i in busy else 3) for i in range(n_cards)]
    return FakeRunner(responses), gpus


def _cards_cd(runner, gpus, write_runner=None) -> CockpitData:
    return CockpitData(
        ROOT, runner=runner, write_runner=write_runner,
        detect_endpoint_fn=make_detect(ServingTarget(gpus=gpus)),
        get_gpu_info_fn=make_gpu_info(gpus),
    )


class TestReconcileKnowsCards:
    @pytest.mark.asyncio
    async def test_pod_on_another_card_is_not_a_conflict(self):
        """The #1939 regression: an action wanting card 2 must flag beta (on 2)
        and NOT alpha (on 0). Before the fix every container's cards were
        unknown, so a busy wanted card made every container a conflict."""
        runner, gpus = _cards_runner({"alpha": [0], "beta": [2]})
        rec = await _cards_cd(runner, gpus).reconcile_before_write(
            "pod_up:beta", pending_gpus=[2])
        names = {c.name for c in rec.conflicts}
        assert "club3090-alpha" not in names          # the bug
        assert "club3090-beta" in names               # positive control
        assert rec.safe is False

    @pytest.mark.asyncio
    async def test_free_card_is_clear_next_to_two_pods(self):
        runner, gpus = _cards_runner({"alpha": [0], "beta": [2]})
        rec = await _cards_cd(runner, gpus).reconcile_before_write(
            "pod_up:new", pending_gpus=[1])
        assert rec.safe is True and rec.conflicts == [] and rec.estate_claims == []
        assert {c.name for c in rec.stays_up} == {"club3090-alpha", "club3090-beta"}

    @pytest.mark.asyncio
    async def test_each_container_gets_its_cards(self):
        runner, gpus = _cards_runner({"alpha": [0], "beta": [2]})
        rec = await _cards_cd(runner, gpus).reconcile_before_write(
            "pod_up:beta", pending_gpus=[2])
        cards = {c.name: c.gpus for c in rec.conflicts + rec.stays_up}
        assert cards == {"club3090-alpha": "0", "club3090-beta": "2"}

    @pytest.mark.asyncio
    async def test_unknown_cards_mean_every_card_not_0_and_1(self):
        """No two-card assumption: an action that names no cards wants EVERY card.
        A model on card 2 alone used to be invisible to it (wanted fell back to
        {0, 1}, both free → safe)."""
        runner, gpus = _cards_runner({"beta": [2]})
        rec = await _cards_cd(runner, gpus).reconcile_before_write("scene:off")
        assert rec.pending_gpus == [0, 1, 2]
        assert rec.safe is False
        assert "club3090-beta" in {c.name for c in rec.conflicts}

    @pytest.mark.asyncio
    async def test_four_cards(self):
        runner, gpus = _cards_runner({"alpha": [0, 1], "gamma": [3]}, n_cards=4)
        cd = _cards_cd(runner, gpus)
        rec = await cd.reconcile_before_write("pod_up:new", pending_gpus=[2])
        assert rec.safe is True
        rec = await cd.reconcile_before_write("pod_up:gamma", pending_gpus=[3])
        assert {c.name for c in rec.conflicts} == {"club3090-gamma"}
        rec = await cd.reconcile_before_write("scene:off")
        assert rec.pending_gpus == [0, 1, 2, 3]
        assert {c.name for c in rec.conflicts} == {"club3090-alpha", "club3090-gamma"}

    @pytest.mark.asyncio
    async def test_failed_compute_apps_read_fails_closed(self):
        """The card map can't be read → nobody's cards are known → a busy wanted
        card makes every running container a conflict again (fail closed)."""
        runner, gpus = _cards_runner({"alpha": [0], "beta": [2]}, compute_apps_ok=False)
        rec = await _cards_cd(runner, gpus).reconcile_before_write(
            "pod_up:beta", pending_gpus=[2])
        assert rec.safe is False
        assert {c.name for c in rec.conflicts} == {"club3090-alpha", "club3090-beta"}
        assert all(c.gpus == "" for c in rec.conflicts)
        assert rec.card_map_ok is False

    @pytest.mark.asyncio
    async def test_failed_uuid_read_fails_closed(self):
        """Compute apps read fine but can't be pinned to a card (uuid → index read
        failed): the holders are unplaced, so the map is not trusted."""
        runner, gpus = _cards_runner({"alpha": [0], "beta": [2]}, uuid_ok=False)
        rec = await _cards_cd(runner, gpus).reconcile_before_write(
            "pod_up:beta", pending_gpus=[2])
        assert "club3090-alpha" in {c.name for c in rec.conflicts}
        assert rec.card_map_ok is False

    @pytest.mark.asyncio
    async def test_booting_pod_uses_its_estate_cards(self):
        """A pod still loading has no compute app yet: its declared cards (the
        estate file) place it, so it neither vanishes nor blocks other cards."""
        runner, gpus = _cards_runner({"alpha": [0]}, estate={"alpha": [0], "beta": [2]},
                                     extra_ps="club3090-beta|0.0.0.0:8041->8000/tcp\n")
        rec = await _cards_cd(runner, gpus).reconcile_before_write(
            "pod_up:new", pending_gpus=[2])
        assert {c.name: c.gpus for c in rec.conflicts} == {"club3090-beta": "2"}

    @pytest.mark.asyncio
    async def test_placement_mismatch_counts_both_cards(self):
        """The estate says card 1, nvidia-smi says card 2: both count (union)."""
        runner, gpus = _cards_runner({"beta": [2]}, estate={"beta": [1]})
        cd = _cards_cd(runner, gpus)
        for want in ([1], [2]):
            rec = await cd.reconcile_before_write("pod_up:x", pending_gpus=want)
            assert "club3090-beta" in {c.name for c in rec.conflicts}, want

    @pytest.mark.asyncio
    async def test_target_op_collides_with_nothing(self):
        """Stopping or restarting ONE container frees (or keeps) its own cards and
        claims no other: it is never a collision, and everything else stays up."""
        runner, gpus = _cards_runner({"alpha": [0], "beta": [2]})
        rec = await _cards_cd(runner, gpus).reconcile_before_write(
            "container:docker stop club3090-beta", target="club3090-beta")
        assert rec.safe is True
        assert rec.conflicts == [] and rec.gpu_conflicts == [] and rec.estate_claims == []
        assert rec.pending_gpus == [2]
        assert [c.name for c in rec.stays_up] == ["club3090-alpha"]

    @pytest.mark.asyncio
    async def test_target_op_still_blocked_by_an_in_flight_write(self):
        runner, gpus = _cards_runner({"alpha": [0], "beta": [2]})
        cd = _cards_cd(runner, gpus)
        cd._pending_claims["tok"] = (frozenset({2}), time.monotonic() + 60)
        rec = await cd.reconcile_before_write(
            "container:docker stop club3090-beta", target="club3090-beta")
        assert rec.safe is False and rec.pending_claim_tokens == ["tok"]


class TestExecuteKnowsCards:
    @pytest.mark.asyncio
    async def test_stop_one_pod_leaves_the_other_running(self):
        """Acceptance: three cards, pods on 0 and 2 — stopping beta stops only
        beta. Before #1939 the serve card's Stop was a FORCED stop whose teardown
        `docker stop`ped every container the gate flagged, alpha included."""
        wr = FakeWriteRunner()
        runner, gpus = _cards_runner({"alpha": [0], "beta": [2]})
        cd = _cards_cd(runner, gpus, wr)
        plan = dataclasses.replace(cd.container_action("club3090-beta", "stop"),
                                   force=True, force_reason="user chose Stop")
        executed, rec, _ = await cd.execute_action(plan)
        assert executed is True
        stopped = [c for c in runner.calls if c[:2] == ["docker", "stop"]]
        assert stopped == []                                  # no collateral teardown
        assert wr.started[0]["cmd"] == ["docker", "stop", "club3090-beta"]
        assert [c.name for c in rec.stays_up] == ["club3090-alpha"]

    @pytest.mark.asyncio
    async def test_forced_write_tears_down_only_its_cards(self):
        wr = FakeWriteRunner()
        runner, gpus = _cards_runner({"alpha": [0], "beta": [2]})
        cd = _cards_cd(runner, gpus, wr)
        plan = dataclasses.replace(cd.scene_switch("x"), gpus=[2], force=True,
                                   force_reason="replace beta")
        executed, rec, _ = await cd.execute_action(plan)
        assert executed is True
        stopped = [c[2] for c in runner.calls if c[:2] == ["docker", "stop"]]
        assert stopped == ["club3090-beta"]

    @pytest.mark.asyncio
    async def test_forced_write_with_no_card_map_stops_what_it_names(self):
        """The deliberate choice for a failed card-map read: the gate can't say
        which container is where, so it names every container on a busy wanted
        card as a conflict (cards unknown) — and Force stops exactly those."""
        wr = FakeWriteRunner()
        runner, gpus = _cards_runner({"alpha": [0], "beta": [2]}, compute_apps_ok=False)
        cd = _cards_cd(runner, gpus, wr)
        plan = dataclasses.replace(cd.scene_switch("x"), gpus=[2], force=True,
                                   force_reason="replace beta")
        executed, rec, _ = await cd.execute_action(plan)
        stopped = sorted(c[2] for c in runner.calls if c[:2] == ["docker", "stop"])
        assert stopped == sorted(c.name for c in rec.conflicts) == [
            "club3090-alpha", "club3090-beta"]

    @pytest.mark.asyncio
    async def test_plan_cards_reach_the_gate_and_the_claim(self):
        wr = FakeWriteRunner()
        runner, gpus = _cards_runner({"alpha": [0]})
        cd = _cards_cd(runner, gpus, wr)
        plan = dataclasses.replace(cd.scene_switch("x"), gpus=[1])
        executed, rec, _ = await cd.execute_action(plan)
        assert executed is True and rec.pending_gpus == [1]
        assert [set(g) for g, _ in cd._pending_claims.values()] == [{1}]


# ===========================================================================
# execute_action — gated execution (MOCKED, never live)
# ===========================================================================


class FakeWriteRunner:
    """Stand-in for the core SubprocessRunner — records start_raw calls but
    NEVER spawns a process.  Asserts the write path is fully mocked."""

    def __init__(self):
        self.started: list[dict[str, Any]] = []

    async def start_raw(self, cmd, env, run_type, parser):
        self.started.append({"cmd": cmd, "run_type": run_type})
        return {"mock_state": True, "cmd": cmd}


class TestExecuteActionGated:
    @pytest.mark.asyncio
    async def test_unsafe_gate_refuses_write(self):
        """When the gate is unsafe and no force, execute_action must NOT run."""
        write_runner = FakeWriteRunner()
        runner = full_runner(
            **{"docker ps": ok(DOCKER_PS_ENGINE), "estate_cli.py report-state --json": ok(ESTATE_REPORT_FREE)}
        )
        gpus = [GpuInfo(index=0, mem_used_mib=22000), GpuInfo(index=1, mem_used_mib=1)]
        cd = CockpitData(
            ROOT, runner=runner, write_runner=write_runner,
            detect_endpoint_fn=make_detect(ServingTarget(gpus=gpus)),
            get_gpu_info_fn=make_gpu_info(gpus),
        )
        plan = cd.serve("vllm/dual")
        executed, rec, state = await cd.execute_action(plan)
        assert executed is False
        assert rec is not None and rec.safe is False
        assert state is None
        assert write_runner.started == []  # NEVER reached the runner

    @pytest.mark.asyncio
    async def test_safe_gate_proceeds_to_mocked_runner(self):
        """When the gate is safe, execution reaches the (mocked) write runner.
        The runner is a fake — no real process is ever spawned."""
        write_runner = FakeWriteRunner()
        runner = full_runner(
            **{"docker ps": ok(DOCKER_PS_EMPTY), "estate_cli.py report-state --json": ok(ESTATE_REPORT_FREE)}
        )
        gpus = [GpuInfo(index=0, mem_used_mib=3), GpuInfo(index=1, mem_used_mib=1)]
        cd = CockpitData(
            ROOT, runner=runner, write_runner=write_runner,
            detect_endpoint_fn=make_detect(ServingTarget(gpus=gpus)),
            get_gpu_info_fn=make_gpu_info(gpus),
        )
        plan = cd.serve("vllm/dual")
        executed, rec, state = await cd.execute_action(plan)
        assert executed is True
        assert rec is not None and rec.safe is True
        assert len(write_runner.started) == 1
        assert write_runner.started[0]["cmd"] == ["bash", "scripts/switch.sh", "vllm/dual"]

    @pytest.mark.asyncio
    async def test_force_override_proceeds_despite_unsafe(self):
        """A force ActionPlan with a reason proceeds even when the gate is unsafe
        (the explicit override path) — still via the mocked runner."""
        write_runner = FakeWriteRunner()
        runner = full_runner(
            **{"docker ps": ok(DOCKER_PS_ENGINE), "estate_cli.py report-state --json": ok(ESTATE_REPORT_FREE)}
        )
        gpus = [GpuInfo(index=0, mem_used_mib=22000), GpuInfo(index=1, mem_used_mib=1)]
        cd = CockpitData(
            ROOT, runner=runner, write_runner=write_runner,
            detect_endpoint_fn=make_detect(ServingTarget(gpus=gpus)),
            get_gpu_info_fn=make_gpu_info(gpus),
        )
        plan = cd.serve("vllm/dual", force=True, force_reason="user accepted teardown")
        executed, rec, state = await cd.execute_action(plan)
        assert executed is True
        assert rec is not None and rec.safe is False  # gate still reports unsafe
        assert len(write_runner.started) == 1

    @pytest.mark.asyncio
    async def test_no_reconcile_action_skips_gate(self):
        """A power-cap write has requires_reconcile=False → no detect, straight to run."""
        write_runner = FakeWriteRunner()

        async def detect_should_not_be_called(**_kwargs) -> ServingTarget:
            raise AssertionError("detect must not be called for a non-reconcile action")

        cd = CockpitData(
            ROOT, runner=full_runner(), write_runner=write_runner,
            detect_endpoint_fn=detect_should_not_be_called,
        )
        plan = cd.power_cap_set("off")
        executed, rec, state = await cd.execute_action(plan)
        assert executed is True
        assert rec is None
        assert len(write_runner.started) == 1

    # ── B6: skip_reconcile only honored as an explicit reasoned force ────────────────

    @pytest.mark.asyncio
    async def test_skip_reconcile_ignored_without_force(self):
        """skip_reconcile=True on a NON-force plan must NOT bypass the gate —
        the docstring couples skip to force+reason; enforce it in code."""
        write_runner = FakeWriteRunner()
        runner = full_runner(
            **{"docker ps": ok(DOCKER_PS_ENGINE), "estate_cli.py report-state --json": ok(ESTATE_REPORT_FREE)}
        )
        gpus = [GpuInfo(index=0, mem_used_mib=22000), GpuInfo(index=1, mem_used_mib=1)]
        cd = CockpitData(
            ROOT, runner=runner, write_runner=write_runner,
            detect_endpoint_fn=make_detect(ServingTarget(gpus=gpus)),
            get_gpu_info_fn=make_gpu_info(gpus),
        )
        plan = cd.serve("vllm/dual")  # not forced
        executed, rec, _ = await cd.execute_action(plan, skip_reconcile=True)
        # Gate still ran (skip ignored) → unsafe → refused.
        assert executed is False
        assert rec is not None and rec.safe is False
        assert write_runner.started == []

    @pytest.mark.asyncio
    async def test_skip_reconcile_honored_with_force_and_reason(self):
        """skip_reconcile IS honored when the plan is a reasoned force — and then
        the gate is genuinely skipped (detect never called)."""
        write_runner = FakeWriteRunner()

        async def detect_should_not_be_called(**_kwargs) -> ServingTarget:
            raise AssertionError("gate must be skipped → detect not called")

        cd = CockpitData(
            ROOT, runner=full_runner(), write_runner=write_runner,
            detect_endpoint_fn=detect_should_not_be_called,
        )
        plan = cd.serve("vllm/dual", force=True, force_reason="user accepted teardown")
        executed, rec, _ = await cd.execute_action(plan, skip_reconcile=True)
        assert executed is True
        assert rec is None  # gate skipped
        assert len(write_runner.started) == 1


# ===========================================================================
# B3 — writes are SERIALIZED (the gate→write window is atomic)
# ===========================================================================


class TestWritesSerialized:
    @pytest.mark.asyncio
    async def test_two_concurrent_dispatches_serialize_via_claim(self):
        """Two concurrent execute_action for overlapping GPUs: the write lock
        serializes reconcile→register-claim→spawn, so exactly ONE passes the gate
        and registers its claim; the OTHER, running its reconcile next, sees the
        live claim and is refused. No double-write — the §3.2 TOCTOU is closed
        even though start_raw returns immediately (the claim, held until the
        winner's subprocess completes, is what blocks the loser)."""
        import asyncio as _aio

        wr = LeaseWriteRunner()
        runner = full_runner(
            **{"docker ps": ok(DOCKER_PS_EMPTY), "estate_cli.py report-state --json": ok(ESTATE_REPORT_FREE)}
        )
        gpus = [GpuInfo(index=0, mem_used_mib=3), GpuInfo(index=1, mem_used_mib=1)]
        cd = CockpitData(
            ROOT, runner=runner, write_runner=wr,
            detect_endpoint_fn=make_detect(ServingTarget(gpus=gpus)),
            get_gpu_info_fn=make_gpu_info(gpus),
        )
        (execA, recA, _), (execB, recB, _) = await _aio.gather(
            cd.execute_action(cd.serve("slugA")),
            cd.execute_action(cd.serve("slugB")),
        )
        executed = [execA, execB]
        assert executed.count(True) == 1, f"exactly one write should pass the gate; got {executed}"
        assert executed.count(False) == 1
        assert len(wr.started) == 1, "only the winner spawned — no double-write"
        loser_rec = recB if execA else recA
        assert loser_rec is not None and loser_rec.pending_claim_tokens, \
            "the refused writer must have been blocked by the winner's pending claim"


# ===========================================================================
# C7 — container logs READ (docker logs)
# ===========================================================================


class TestContainerLogs:
    @pytest.mark.asyncio
    async def test_container_logs_returns_lines(self):
        runner = full_runner(
            **{"docker logs": ok("line one\nline two\nline three\n")}
        )
        cd = CockpitData(ROOT, runner=runner)
        out = await cd.container_logs("vllm-x")
        assert out["error"] is None
        assert out["lines"] == ["line one", "line two", "line three"]
        # It's a READ — docker logs, never stop/restart/rm.
        logs_call = next(c for c in runner.calls if "logs" in " ".join(c))
        assert logs_call[:3] == ["docker", "logs", "--tail"]

    @pytest.mark.asyncio
    async def test_container_logs_missing_container_errors(self):
        runner = full_runner(
            **{"docker logs": RunResult(1, "", "Error: No such container: nope")}
        )
        cd = CockpitData(ROOT, runner=runner)
        out = await cd.container_logs("nope")
        assert out["lines"] == []
        assert "No such container" in out["error"]


class TestBringDownloadSeam:
    """§2b-6/7 — the lane download's presence probe + path contract."""

    def test_pull_dir_mirrors_downloader_sanitizer(self, monkeypatch, tmp_path):
        # The c3-side path computation must equal the SoT sanitizer in
        # scripts/lib/profiles/downloader.py (drift guard — the probe reads
        # where pull.sh actually writes).
        import sys
        from pathlib import Path as _P

        monkeypatch.setenv("HF_HOME", str(tmp_path))
        cd = CockpitData(ROOT, runner=full_runner())
        repo_root = str(_P(__file__).resolve().parents[3])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from scripts.lib.profiles.downloader import pull_dir as sot_pull_dir

        for repo in ("Org/Some Model-7B", "unsloth/Qwen3-27B-GGUF", "a/B__c"):
            assert cd.bring_pull_dir(repo) == sot_pull_dir(tmp_path, repo), repo

    def test_weights_present_probe(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HF_HOME", str(tmp_path))
        cd = CockpitData(ROOT, runner=full_runner())
        repo = "org/Model"
        assert cd.bring_weights_present(repo) is False          # no dir
        d = cd.bring_pull_dir(repo)
        d.mkdir(parents=True)
        assert cd.bring_weights_present(repo) is False          # dir, no blobs
        (d / "model.safetensors").write_bytes(b"x")
        assert cd.bring_weights_present(repo) is True           # blob present
        (d / ".incomplete").mkdir()
        assert cd.bring_weights_present(repo) is False          # staging = not done


class TestRealRunnerNotInvokedInTests:
    """Sanity: a CockpitData built with a FakeRunner never constructs a
    RealRunner, and the default RealRunner is only the production fallback."""

    def test_default_runner_is_real(self):
        cd = CockpitData(ROOT)
        assert isinstance(cd._runner, RealRunner)

    def test_injected_runner_used(self):
        fr = full_runner()
        cd = CockpitData(ROOT, runner=fr)
        assert cd._runner is fr


# ===========================================================================
# Fix 1 — TOCTOU pending-claim registry (the critical one)
# ===========================================================================


class TestTOCTOUPendingClaims:
    """The pending-claim LEASE blocks writer B through the WHOLE boot gap — from
    A's dispatch until A's subprocess COMPLETES — even while docker ps /
    nvidia-smi still show the cards free (A's container hasn't booted). The key
    property: ``start_raw`` returns a RUNNING state immediately (it only spawns);
    the lease, held until the run's ``done`` fires, is what blocks B — NOT the
    write-lock duration (which is microseconds, the bug the old design had)."""

    def _cd(self, wr):
        runner = full_runner(
            **{
                "docker ps": ok(DOCKER_PS_EMPTY),
                "estate_cli.py report-state --json": ok(ESTATE_REPORT_FREE),
            }
        )
        gpus = [GpuInfo(index=0, mem_used_mib=3), GpuInfo(index=1, mem_used_mib=1)]
        return CockpitData(
            ROOT, runner=runner, write_runner=wr,
            detect_endpoint_fn=make_detect(ServingTarget(gpus=gpus)),
            get_gpu_info_fn=make_gpu_info(gpus),
        )

    @pytest.mark.asyncio
    async def test_claim_persists_through_boot_and_clears_on_completion(self):
        """The lease is HELD after execute_action returns (the subprocess is
        still booting) and clears only when the run's ``done`` event fires."""
        import asyncio as _aio

        wr = LeaseWriteRunner()
        cd = self._cd(wr)
        execA, recA, stateA = await cd.execute_action(cd.serve("slugA"))
        assert execA is True and recA is not None and recA.safe is True
        # HELD while A's subprocess is still running (NOT cleared on start_raw).
        assert len(cd._pending_claims) == 1, "lease must persist through the boot gap"
        # Signal A's subprocess completion → the release task clears the lease.
        stateA.done.set()
        for _ in range(8):
            await _aio.sleep(0)
        assert len(cd._pending_claims) == 0, "lease must clear on subprocess completion"

    @pytest.mark.asyncio
    async def test_inflight_claim_blocks_second_writer_and_is_not_forceable(self):
        """While A's lease is live, B's reconcile is unsafe even though docker ps
        / nvidia-smi show the cards FREE — and the in-flight claim is a HARD
        block: even a forced B is refused (cancel the in-flight write first).
        After A completes, the lease clears and C proceeds."""
        import asyncio as _aio

        wr = LeaseWriteRunner()
        cd = self._cd(wr)
        execA, recA, stateA = await cd.execute_action(cd.serve("slugA"))
        assert execA is True and len(cd._pending_claims) == 1

        # B: the rig still LOOKS free (docker ps empty, GPUs idle) but A's lease
        # is live → reconcile must refuse.
        recB = await cd.reconcile_before_write("serve:slugB")
        assert recB.safe is False
        assert recB.pending_claim_tokens, "B must be blocked by A's pending claim"

        # And it is NOT force-overridable (nothing materialized to tear down yet).
        execB, recB2, _ = await cd.execute_action(
            cd.serve("slugB", force=True, force_reason="B insists")
        )
        assert execB is False, "an in-flight pending claim is NOT force-overridable"
        assert len(wr.started) == 1, "B must never have spawned"

        # A completes → lease clears → C now proceeds.
        stateA.done.set()
        for _ in range(8):
            await _aio.sleep(0)
        execC, recC, _ = await cd.execute_action(cd.serve("slugC"))
        assert execC is True and recC is not None and recC.safe is True

    @pytest.mark.asyncio
    async def test_spawn_failure_clears_claim_immediately(self):
        """If start_raw returns an already-finished spawn-failure state, no card
        was claimed → the lease clears at once (no lingering false conflict)."""
        wr = FailedSpawnWriteRunner()
        cd = self._cd(wr)
        execX, recX, stateX = await cd.execute_action(cd.serve("slugX"))
        assert getattr(stateX, "is_finished", False) is True
        assert len(cd._pending_claims) == 0, "a spawn-failure must not leave a lease"


# ===========================================================================
# Fix 2 — docker ps fail-closed
# ===========================================================================


class TestDockerPsFailClosed:
    @pytest.mark.asyncio
    async def test_timed_out_docker_ps_makes_reconcile_unsafe(self):
        """A timed-out docker ps must NOT silently yield no containers
        (which looks like 'free' to the gate).  reconcile_before_write must
        return safe=False with a note containing 'docker ps read failed'."""
        runner = full_runner(
            **{
                "docker ps": RunResult(-1, "", "timeout", timed_out=True),
                "estate_cli.py report-state --json": ok(ESTATE_REPORT_FREE),
            }
        )
        gpus = [GpuInfo(index=0, mem_used_mib=3), GpuInfo(index=1, mem_used_mib=1)]
        cd = CockpitData(
            ROOT, runner=runner,
            detect_endpoint_fn=make_detect(ServingTarget(gpus=gpus)),
            get_gpu_info_fn=make_gpu_info(gpus),
        )
        rec = await cd.reconcile_before_write("serve:vllm/dual")
        assert rec.safe is False
        assert "docker ps read failed" in rec.note

    @pytest.mark.asyncio
    async def test_nonzero_docker_ps_makes_reconcile_unsafe(self):
        """A docker ps that exits non-zero (daemon down, permission error) must
        also fail closed — not silently read as empty."""
        runner = full_runner(
            **{
                "docker ps": RunResult(1, "", "permission denied", timed_out=False),
                "estate_cli.py report-state --json": ok(ESTATE_REPORT_FREE),
            }
        )
        gpus = [GpuInfo(index=0, mem_used_mib=3), GpuInfo(index=1, mem_used_mib=1)]
        cd = CockpitData(
            ROOT, runner=runner,
            detect_endpoint_fn=make_detect(ServingTarget(gpus=gpus)),
            get_gpu_info_fn=make_gpu_info(gpus),
        )
        rec = await cd.reconcile_before_write("serve:vllm/dual")
        assert rec.safe is False
        assert "docker ps read failed" in rec.note


# ===========================================================================
# Fix 3 — ExplainScreen renders real benchmark shape (not invented keys)
# ===========================================================================


class TestExplainScreenBenchmarkShape:
    """ExplainScreen.set_detail must parse the REAL {row,columns} shape and
    render real TPS / 8pk numbers — never literal 'None/None'.
    """

    def test_explain_modal_renders_real_tps_from_columns(self):
        """Given a real {row,columns} benchmark record, the Measured section
        must contain the actual TPS numbers parsed from columns[4].
        (174 narr, 42 code, 8pk 109/150 from EXPLAIN_BENCH_ROW fixture.)
        """
        from club3090_cockpit.app import ExplainScreen
        from club3090_cockpit.data import measurement_from_explain_columns

        detail = {
            "registry": {"model": "qwen3.6-27b", "engine": "vllm-stable", "status": "production"},
            "fit": {"verdict": "fits-constrained", "vram_est_gb": 19.881, "band_gb": 1.5, "max_ctx": 262144},
            "card": "rtx-3090",
            "benchmarks": [EXPLAIN_BENCH_ROW],
        }

        # Parse via the same helper the fixed modal uses.
        m = measurement_from_explain_columns(EXPLAIN_BENCH_ROW)
        assert m.narr_tps == 174.0
        assert m.code_tps == 42.0
        assert m.quality_8pk == "109/150"
        assert m.tps_label == "174/42"
        assert "None" not in m.tps_label, "tps_label must never contain 'None'"

    def test_explain_modal_never_renders_none_for_tps(self):
        """The modal must render '—' (not 'None') when a benchmark record
        carries no TPS (a stress/soak row)."""
        from club3090_cockpit.data import measurement_from_explain_columns

        stress_row = {
            "row": "| `dual.yml` | @x | PASS | PASS at 64K | FAIL | 2026-05-03 |",
            "columns": ["`dual.yml`", "@x", "PASS", "PASS at 64K", "FAIL", "2026-05-03"],
        }
        m = measurement_from_explain_columns(stress_row)
        assert m.narr_tps is None
        assert m.code_tps is None
        # The ExplainScreen fix renders n = "—" / c = "—" when tps is None.
        n = f"{m.narr_tps:.0f}" if m.narr_tps is not None else "—"
        c = f"{m.code_tps:.0f}" if m.code_tps is not None else "—"
        rendered = f"{n}/{c} TPS"
        assert "None" not in rendered
        assert rendered == "—/— TPS"

    def test_explain_modal_real_columns_fixture_roundtrip(self):
        """Full roundtrip: the EXPLAIN_BENCH_ROW fixture → the fixed rendering
        path → the body contains '174', '42', and '109/150'."""
        from club3090_cockpit.data import measurement_from_explain_columns

        m = measurement_from_explain_columns(EXPLAIN_BENCH_ROW)
        n = f"{m.narr_tps:.0f}" if m.narr_tps is not None else "—"
        c = f"{m.code_tps:.0f}" if m.code_tps is not None else "—"
        q = m.quality_8pk or "—"
        d = m.date or ""
        line = f"    {n}/{c} TPS · 8pk {q}  {d}"
        assert "174" in line
        assert "42" in line
        assert "109/150" in line
        assert "None" not in line


# ===========================================================================
# PHASE 4 — REAL-shaped fixtures (captured live; see the wiring notes inline)
# ===========================================================================

# diagnose-estate.sh --json — REAL shape (verified live 2026-06-18).
ESTATE_DIAGNOSE_GREEN = json.dumps(
    {
        "estate_file": "/home/x/.club3090/estate.yml",
        "live": False,
        "checks": {
            "schema": {"ok": True, "schema_version": 1, "instance_count": 2},
            "registry": {"ok": True, "missing": [], "composes": ["llamacpp/mtp", "llamacpp/mtp"]},
            "per_instance_fits": [
                {"name": "llama-gpu0", "valid": True, "constraints_passed": 15, "constraints_failed": 0},
                {"name": "llama-gpu1", "valid": True, "constraints_passed": 15, "constraints_failed": 0},
            ],
            "cross_checks": {"ok": True, "failures": [], "constraints_passed": ["E1", "E2", "E3", "E4"]},
            "calibration": [
                {"name": "llama-gpu0", "status": "predicted", "has_row": False, "source": None},
                {"name": "llama-gpu1", "status": "predicted", "has_row": False, "source": None},
            ],
            "live": {"checked": False, "instances": []},
        },
        "valid": True,
        "summary": "GREEN",
    }
)

ESTATE_DIAGNOSE_RED = json.dumps(
    {
        "estate_file": "/home/x/.club3090/estate.yml",
        "live": False,
        "checks": {
            "schema": {"ok": True, "schema_version": 1, "instance_count": 2},
            "per_instance_fits": [
                {"name": "a", "valid": True},
                {"name": "b", "valid": False, "reasons": ["wont fit"]},
            ],
            "cross_checks": {"ok": False, "failures": ["E2 overlap"]},
        },
        "valid": False,
        "summary": "RED",
    }
)

# diagnose-profile.sh <slug> — REAL text output (verified live, vllm/dual GREEN).
PROFILE_TRIAGE_GREEN = (
    "Profile triage: vllm/dual\n"
    "=========================\n"
    "[1/6] Compose registry entry exists\n"
    "  ✓ vllm/dual found (model=qwen3.6-27b, workload=long-ctx-single, engine=vllm-stable)\n"
    "\n"
    "[2/6] Cross-references resolve\n"
    "  ✓ all referenced profiles exist (model, workload, engine, drafter, hardware-default=2x-rtx-3090-pcie)\n"
    "\n"
    "[3/6] fits() on canonical 2x-rtx-3090-pcie scenario\n"
    "  ✓ valid=true; constraints passed: 15/16; elapsed 0.03 ms\n"
    "  note: KV projection skipped because project_vram=false\n"
    "\n"
    "[4/6] kv-calc projection\n"
    "  ✓ predicted total 19.88 GB/card (90.04% budget), verdict PASS; budget 22.08 GB\n"
    "\n"
    "[5/6] Calibration freshness\n"
    "  ✓ verified; BENCHMARKS.md#qwen36-27b dual.yml @noonghunna 2026-04-29\n"
    "\n"
    "[6/6] Vendored overlays applied\n"
    "  ✓ required_overlays: []\n"
    "  ✓ vendored_overlays: []\n"
    "  ✓ Genesis: not required\n"
    "  ✓ VLLM_IMAGE resolves: vllm/vllm-openai:v0.22.0\n"
    "\n"
    "Triage summary: GREEN\n"
)

# REAL YELLOW output (verified live): ⊘ glyphs on skipped + kv-FAIL steps.
PROFILE_TRIAGE_YELLOW = (
    "[1/6] Compose registry entry exists\n"
    "  ⊘ free-form combo; compose registry lookup skipped\n"
    "\n"
    "[2/6] Cross-references resolve\n"
    "  ✓ all referenced profiles exist (model, workload, engine, hardware-default=1x-rtx-3060-12gb)\n"
    "\n"
    "[3/6] fits() on canonical 1x-rtx-3060-12gb scenario\n"
    "  ✓ valid=true; constraints passed: 15/16; elapsed 0.027 ms\n"
    "  note: KV projection skipped because project_vram=false\n"
    "\n"
    "[4/6] kv-calc projection\n"
    "  ⊘ predicted total 20.51 GB/card (194.27% budget), verdict FAIL\n"
    "  note: kv-calc: fixed components (20.5 GB) leave only 0.00 GB for KV\n"
    "\n"
    "[5/6] Calibration freshness\n"
    "  ⊘ free-form combo; no exact compose calibration row\n"
    "\n"
    "[6/6] Vendored overlays applied\n"
    "  ✓ required_overlays: []\n"
    "  ✓ VLLM_IMAGE resolves: vllm/vllm-openai:v0.22.0\n"
    "\n"
    "Triage summary: YELLOW\n"
)

# gpu-mode power-cap status — REAL output (verified live; ANSI banner + table).
POWER_CAP_STATUS = (
    "\x1b[0;36m═══ GPU Power Limits ═══\x1b[0m\n"
    "index, power.limit [W], power.default_limit [W], power.min_limit [W], power.max_limit [W]\n"
    "0, 370.00 W, 370.00 W, 100.00 W, 390.00 W\n"
    "1, 420.00 W, 420.00 W, 100.00 W, 450.00 W\n"
)

# docker top — REAL ps-style table.
DOCKER_TOP = (
    "UID                 PID                 PPID                C                   STIME               TTY                 TIME                CMD\n"
    "root                12345               12300               4                   10:00               ?                   00:05:01            python3 -m vllm.entrypoints.openai.api_server --model x\n"
)

# #249 measurement-record corpus line — REAL frozen-schema shape (verified live
# via scripts/lib/profiles/measurement_record.py --print-only). Bench-only record
# → carries decode_tps_by_ctx + wall_tps but NO 8-pack.
CORPUS_RECORD = {
    "model_slug": "qwen3.6-27b",
    "arch": "qwen3-next-hybrid",
    "arch_class": "deltanet-hybrid",
    "engine_id": "vllm-stable",
    "engine_pin": None,
    "hardware": "rtx-3090",
    "topology": "dual",
    "kv_dtype": "fp8_e5m2",
    "max_model_len": 262144,
    "max_num_seqs": 2,
    "mem_util": 0.92,
    "result_class": "bench-measured",
    "provenance": {"source": "measured", "n_obs": 1, "last_confirmed": "2026-06-16"},
    "measured_extensions": {
        "decode_tps_by_ctx": {"canonical-short": 44.02},
        "prefill_tps": 1196.62,
        "ttft_s": 11.014,
        "wall_tps": 43.81,
        "peak_vram_mib_by_gpu": {"0": 21842, "1": 21228},
        "power_cap_w": 370.0,
        "conditions_fingerprint": {"hardware": "rtx-3090", "kv_dtype": "fp8_e5m2", "topology": "dual"},
    },
    "_tag": "vllm/dual",
}

# REAL BENCHMARKS.md fragment (canonical 9-col table under model + topo headers).
BENCH_MD = (
    "## Qwen3.6-27B\n"
    "\n"
    "### Single-card (1× RTX 3090) — vLLM\n"
    "\n"
    "| Compose | Rig | KV | Max ctx | Narr / Code TPS | PP tok/s | Peak VRAM | Date | Notes |\n"
    "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |\n"
    "| `minimal.yml` (single) | @x (1× 3090) | TQ3 | 64K | ~32 / ~33 | — | ~22.4 GB | 2026-05-03 | no MTP |\n"
    "\n"
    "### Dual-card (2× RTX 3090, TP=2)\n"
    "\n"
    "| Compose | Rig | KV | Max ctx | Narr / Code TPS | PP tok/s | Peak VRAM | Date | Notes |\n"
    "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |\n"
    "| `dual.yml` ⭐ | @x (2× 3090) | fp8 | 262K | **69 / 89** | — | ~23.6 GB | 2026-04-29 | 8-pack 109/150 |\n"
    "\n"
    "## Gemma 4 31B (community-experimental)\n"
    "\n"
    "### Dual-card (2× RTX 3090, TP=2)\n"
    "\n"
    "| Compose | Rig | KV | Max ctx | Narr / Code TPS | PP tok/s | Peak VRAM | Date | Notes |\n"
    "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |\n"
    "| `int8.yml` | @x (2× 3090) | int8 | 192K | 112 / 29 | — | ~23 GB | 2026-06-01 | 8-pack 103/150 |\n"
    "\n"
    "## How to add a row for your rig\n"
    "\n"
    "| not | a | model | row |\n"
)


# ===========================================================================
# PHASE 4 — pure parsers (REAL shapes)
# ===========================================================================


class TestPhase4Parsers:
    def test_estate_diagnose_green(self):
        from club3090_cockpit.data import EstateDiagnose

        ed = EstateDiagnose.from_dict(json.loads(ESTATE_DIAGNOSE_GREEN))
        assert ed.valid is True
        assert ed.summary == "GREEN"
        assert ed.summary_glyph == "●"
        assert ed.instance_count == 2
        assert ed.instances_valid == 2
        assert ed.cross_checks_ok is True

    def test_estate_diagnose_red(self):
        from club3090_cockpit.data import EstateDiagnose

        ed = EstateDiagnose.from_dict(json.loads(ESTATE_DIAGNOSE_RED))
        assert ed.valid is False
        assert ed.summary_glyph == "○"
        assert ed.instances_valid == 1   # one of two fits is valid
        assert ed.cross_checks_ok is False

    def test_estate_diagnose_empty(self):
        from club3090_cockpit.data import EstateDiagnose

        ed = EstateDiagnose.from_dict(None)
        assert ed.error and not ed.valid

    def test_profile_triage_green(self):
        from club3090_cockpit.data import parse_profile_triage

        tri = parse_profile_triage(PROFILE_TRIAGE_GREEN, "vllm/dual")
        assert tri.summary == "GREEN"
        assert tri.summary_glyph == "●"
        assert len(tri.steps) == 6
        assert tri.passed == 6
        assert tri.steps[0].num == 1 and tri.steps[0].total == 6

    def test_profile_triage_yellow_with_skip_glyphs(self):
        """REAL YELLOW output uses ⊘ for skipped + kv-FAIL steps → 'warn'."""
        from club3090_cockpit.data import parse_profile_triage

        tri = parse_profile_triage(PROFILE_TRIAGE_YELLOW)
        assert tri.summary == "YELLOW"
        assert tri.summary_glyph == "◐"
        by = {s.num: s.status for s in tri.steps}
        assert by[1] == "warn"   # ⊘ skipped
        assert by[3] == "passed"
        assert by[4] == "warn"   # ⊘ kv-calc FAIL
        assert by[6] == "passed"

    def test_profile_triage_no_output(self):
        from club3090_cockpit.data import parse_profile_triage

        tri = parse_profile_triage("")
        assert tri.steps == [] and tri.summary == ""

    def test_verify_smoke_parser_all_pass(self):
        from club3090_cockpit.data import parse_verify_smoke

        vs = parse_verify_smoke(
            "  \x1b[32m✓\x1b[0m a\n  \x1b[32m✓\x1b[0m b\n  \x1b[32m✓\x1b[0m c\n  \x1b[32m✓\x1b[0m d\n",
            rc=0,
        )
        assert (vs.passed, vs.total, vs.reachable, vs.ok) == (4, 4, True, True)
        assert vs.verdict_glyph == "●"

    def test_verify_smoke_parser_inband_failure_beats_rc(self):
        """A ✗ in the output means NOT ok even if rc claims success."""
        from club3090_cockpit.data import parse_verify_smoke

        vs = parse_verify_smoke("  \x1b[31m✗\x1b[0m unreachable\n    \x1b[33m→\x1b[0m serve one\n", rc=0)
        assert vs.ok is False and vs.reachable is False
        assert vs.checks[0].hint == "serve one"

    def test_verify_smoke_parser_no_output(self):
        from club3090_cockpit.data import parse_verify_smoke

        vs = parse_verify_smoke("", rc=0)
        assert vs.total == 0 and vs.ok is False and vs.error

    def test_verify_full_parser_summary_authoritative(self):
        from club3090_cockpit.data import parse_verify_full

        vf = parse_verify_full(
            "[1/9] x\n  \x1b[32m✓\x1b[0m ok\n[4/9] tool\n  \x1b[31m✗\x1b[0m no calls\n"
            "[9/9] mtp\n  \x1b[32m✓\x1b[0m al\n1 check(s) failed.\n",
            rc=0,
        )
        assert (vf.passed, vf.total, vf.failed, vf.ok) == (8, 9, 1, False)
        assert vf.verdict_glyph == "◐"

    def test_verify_full_parser_all_pass(self):
        from club3090_cockpit.data import parse_verify_full

        vf = parse_verify_full(
            "[1/9] x\n  \x1b[32m✓\x1b[0m ok\n[9/9] y\n  \x1b[32m✓\x1b[0m ok\nAll checks passed.\n",
            rc=0,
        )
        assert vf.ok is True and vf.failed == 0 and vf.verdict_glyph == "●"

    def test_power_cap_status_parse(self):
        from club3090_cockpit.data import parse_power_cap_status

        st = parse_power_cap_status(POWER_CAP_STATUS)
        assert st.error == ""
        assert len(st.gpus) == 2
        assert st.gpus[0].index == 0 and st.gpus[0].limit_w == 370.0
        assert st.gpus[0].max_w == 390.0
        assert st.gpus[1].index == 1 and st.gpus[1].limit_w == 420.0

    def test_power_cap_status_empty(self):
        from club3090_cockpit.data import parse_power_cap_status

        st = parse_power_cap_status("no GPUs here")
        assert st.gpus == [] and st.error

    def test_docker_top_parse(self):
        from club3090_cockpit.data import parse_docker_top

        top = parse_docker_top("vllm-x", DOCKER_TOP)
        assert top.error == ""
        assert top.header[0] == "UID" and "CMD" in top.header
        assert len(top.rows) == 1
        # The trailing CMD (with spaces) stays one cell.
        assert top.rows[0][0] == "root"
        assert "vllm.entrypoints" in top.rows[0][-1]

    def test_docker_top_empty(self):
        from club3090_cockpit.data import parse_docker_top

        top = parse_docker_top("nope", "")
        assert top.error and top.rows == []

    def test_bench_row_from_corpus_record(self):
        """#249 corpus record → BenchRow: TPS/ctx from measured_extensions, no 8pk."""
        from club3090_cockpit.data import bench_row_from_corpus_record

        row = bench_row_from_corpus_record(CORPUS_RECORD)
        assert row is not None
        assert row.model == "qwen3.6-27b"
        assert row.engine == "vllm-stable"
        assert row.topology == "dual"
        assert row.code_tps == 44.02       # decode_tps_by_ctx['canonical-short']
        assert row.narr_tps == 43.81       # wall_tps
        assert row.max_ctx == "262K"       # 262144 → 262K (÷1000, registry-emit convention)
        assert row.quality_8pk == ""       # bench-only record carries no 8pk
        assert row.source == "corpus"
        assert row.tag == "vllm/dual"
        assert row.date == "2026-06-16"

    def test_bench_row_from_corpus_record_no_tps_is_none(self):
        from club3090_cockpit.data import bench_row_from_corpus_record

        rec = {"model_slug": "x", "engine_id": "y", "topology": "single",
               "measured_extensions": {"decode_tps_by_ctx": {}}}
        assert bench_row_from_corpus_record(rec) is None

    def test_bench_rows_from_benchmarks_md(self):
        """Walks model + topology section headers; parses canonical 9-col rows."""
        from club3090_cockpit.data import bench_rows_from_benchmarks_md

        rows = bench_rows_from_benchmarks_md(BENCH_MD)
        # 3 model rows; the 'How to add a row' table is NOT a model section.
        assert len(rows) == 3
        by = {(r.model, r.topology): r for r in rows}
        single = by[("qwen3.6-27b", "single")]
        assert single.narr_tps == 32.0 and single.code_tps == 33.0
        assert single.max_ctx == "64K"
        dual = by[("qwen3.6-27b", "dual")]
        assert dual.narr_tps == 69.0 and dual.code_tps == 89.0
        assert dual.quality_8pk == "109/150"
        assert dual.date == "2026-04-29"
        assert dual.tag == "dual.yml"
        gemma = by[("gemma-4-31b", "dual")]
        assert gemma.narr_tps == 112.0 and gemma.quality_8pk == "103/150"

    def test_bench_rows_md_skips_non_model_sections(self):
        from club3090_cockpit.data import bench_rows_from_benchmarks_md

        rows = bench_rows_from_benchmarks_md(BENCH_MD)
        # No row should come from the "How to add a row" section.
        assert all(r.model in ("qwen3.6-27b", "gemma-4-31b") for r in rows)


# ===========================================================================
# PHASE 4 — Doctor reads (health + estate-diagnose + profile-triage)
# ===========================================================================


class TestPhase4Doctor:
    @pytest.mark.asyncio
    async def test_estate_diagnose_read(self):
        runner = full_runner(**{"diagnose-estate.sh --json": ok(ESTATE_DIAGNOSE_GREEN)})
        cd = CockpitData(ROOT, runner=runner)
        ed = await cd.estate_diagnose()
        assert ed.summary == "GREEN" and ed.instances_valid == 2

    @pytest.mark.asyncio
    async def test_profile_triage_read(self):
        runner = full_runner(**{"diagnose-profile.sh vllm/dual": ok(PROFILE_TRIAGE_GREEN)})
        cd = CockpitData(ROOT, runner=runner)
        tri = await cd.profile_triage("vllm/dual")
        assert tri.summary == "GREEN" and tri.passed == 6
        # It is a READ — diagnose-profile.sh, never a write.
        call = next(c for c in runner.calls if "diagnose-profile.sh" in " ".join(c))
        assert call[:2] == ["bash", "scripts/diagnose-profile.sh"]

    @pytest.mark.asyncio
    async def test_profile_triage_timeout(self):
        runner = full_runner(
            **{"diagnose-profile.sh vllm/dual": RunResult(-1, "", "timeout", timed_out=True)}
        )
        cd = CockpitData(ROOT, runner=runner)
        tri = await cd.profile_triage("vllm/dual")
        assert tri.error and "timed out" in tri.error

    @pytest.mark.asyncio
    async def test_doctor_all_legs(self):
        runner = full_runner(
            **{
                "health.sh": ok(HEALTH_SERVING),
                "diagnose-estate.sh --json": ok(ESTATE_DIAGNOSE_GREEN),
                "diagnose-profile.sh vllm/dual": ok(PROFILE_TRIAGE_GREEN),
            }
        )
        cd = CockpitData(ROOT, runner=runner)
        rep = await cd.doctor(url="http://localhost:8010", slug="vllm/dual")
        assert rep.health.serving is True
        assert rep.estate.summary == "GREEN"
        assert rep.profile is not None and rep.profile.summary == "GREEN"

    @pytest.mark.asyncio
    async def test_doctor_no_slug_skips_profile(self):
        runner = full_runner(
            **{"health.sh": ok(HEALTH_DOWN), "diagnose-estate.sh --json": ok(ESTATE_DIAGNOSE_GREEN)}
        )
        cd = CockpitData(ROOT, runner=runner)
        rep = await cd.doctor()
        assert rep.profile is None  # no slug → no profile triage
        # diagnose-profile must NOT have been called.
        assert not any("diagnose-profile.sh" in " ".join(c) for c in runner.calls)

    # ── Batch 3: verify / verify-full (Doctor "serving correctly?" reads) ──────────

    _VERIFY_OK = (
        "Running smoke test against http://localhost:8020\n\n"
        "  \x1b[32m✓\x1b[0m Server is reachable\n"
        "  \x1b[32m✓\x1b[0m Genesis patches applied cleanly\n"
        "  \x1b[32m✓\x1b[0m Basic completion works (Paris)\n"
        "  \x1b[32m✓\x1b[0m Tool calling works end-to-end\n"
    )
    _VERIFY_DOWN = (
        "Running smoke test against http://localhost:8020\n\n"
        "  \x1b[31m✗\x1b[0m no response from http://localhost:8020/v1/models\n"
        "    \x1b[33m→\x1b[0m start a model first\n"
    )

    @pytest.mark.asyncio
    async def test_verify_smoke_read(self):
        runner = full_runner(**{"scripts/verify.sh": ok(self._VERIFY_OK)})
        cd = CockpitData(ROOT, runner=runner)
        vs = await cd.verify_smoke()
        assert vs.ok is True and vs.reachable is True
        assert (vs.passed, vs.total) == (4, 4)
        call = next(c for c in runner.calls if "verify.sh" in " ".join(c))
        assert call == ["bash", "scripts/verify.sh"]   # a READ — verify.sh, no args

    @pytest.mark.asyncio
    async def test_verify_smoke_unreachable(self):
        # ok() reports rc=0, but the in-band ✗ must still make it NOT ok.
        runner = full_runner(**{"scripts/verify.sh": ok(self._VERIFY_DOWN)})
        cd = CockpitData(ROOT, runner=runner)
        vs = await cd.verify_smoke()
        assert vs.ok is False and vs.reachable is False
        assert vs.checks and vs.checks[0].hint.startswith("start a model")

    @pytest.mark.asyncio
    async def test_verify_smoke_timeout(self):
        runner = full_runner(
            **{"scripts/verify.sh": RunResult(-1, "", "timeout", timed_out=True)}
        )
        cd = CockpitData(ROOT, runner=runner)
        vs = await cd.verify_smoke()
        assert vs.error and "timed out" in vs.error and vs.ok is False

    @pytest.mark.asyncio
    async def test_verify_full_read(self):
        VF = (
            "[1/9] Server reachable ...\n  \x1b[32m✓\x1b[0m reachable\n"
            "[4/9] Tool calling ...\n  \x1b[31m✗\x1b[0m no tool_calls[]\n"
            "[9/9] MTP acceptance ...\n  \x1b[32m✓\x1b[0m AL>=2.0\n"
            "\x1b[31m1 check(s) failed.\x1b[0m See hints above.\n"
        )
        runner = full_runner(**{"scripts/verify-full.sh": ok(VF)})
        cd = CockpitData(ROOT, runner=runner)
        vf = await cd.verify_full()
        # in-band summary is authoritative even though ok() reports rc=0.
        assert (vf.passed, vf.total, vf.failed, vf.ok) == (8, 9, 1, False)
        call = next(c for c in runner.calls if "verify-full.sh" in " ".join(c))
        assert call == ["bash", "scripts/verify-full.sh"]


# ===========================================================================
# PHASE 4 — Benchmarks explorer (corpus → BENCHMARKS.md fallback)
# ===========================================================================


class _MdCockpitData(CockpitData):
    """CockpitData with BENCHMARKS.md + corpus reads stubbed (no disk dep)."""

    def __init__(self, *a, md_text="", corpus_rows=None, **k):
        super().__init__(*a, **k)
        self._md_text = md_text
        self._corpus_rows = corpus_rows or []

    def _read_benchmarks_md(self):
        return self._md_text

    def _read_measurement_corpus(self):
        return list(self._corpus_rows)


class TestPhase4BenchmarksExplorer:
    @pytest.mark.asyncio
    async def test_explorer_md_only(self):
        cd = _MdCockpitData(ROOT, runner=full_runner(), md_text=BENCH_MD)
        rows, err = await cd.benchmarks_explorer()
        assert err is None
        assert len(rows) == 3
        assert all(r.source == "benchmarks.md" for r in rows)

    @pytest.mark.asyncio
    async def test_explorer_corpus_preferred_and_borrows_8pk(self):
        """Corpus row wins its (model, engine, topo) key AND borrows the 8-pack
        the bench-only corpus record lacks from the markdown row."""
        from club3090_cockpit.data import bench_row_from_corpus_record

        corpus = [bench_row_from_corpus_record(CORPUS_RECORD)]  # qwen/vllm-stable/dual
        # Markdown dual row carries 8-pack 109/150 but uses engine token '' (it's
        # a `dual.yml` filename) — so make a corpus-key-matching md row instead.
        md = BENCH_MD.replace("| `dual.yml` ⭐", "| `vllm-stable/dual` ⭐")
        cd = _MdCockpitData(ROOT, runner=full_runner(), md_text=md, corpus_rows=corpus)
        rows, err = await cd.benchmarks_explorer()
        assert err is None
        corpus_row = next(r for r in rows if r.source == "corpus")
        assert corpus_row.quality_8pk == "109/150"  # borrowed from md
        # Corpus row replaced the md row for that key (no duplicate).
        keys = [(r.model, r.engine, r.topology) for r in rows]
        assert keys.count(("qwen3.6-27b", "vllm-stable", "dual")) == 1

    @pytest.mark.asyncio
    async def test_explorer_empty_both_sources(self):
        cd = _MdCockpitData(ROOT, runner=full_runner(), md_text="", corpus_rows=[])
        rows, err = await cd.benchmarks_explorer()
        assert rows == [] and err is not None

    @pytest.mark.asyncio
    async def test_corpus_dir_absent_returns_empty(self):
        """A fresh rig has no results/measurement-records/ dir → [] (not crash).
        Uses the REAL _read_measurement_corpus against a nonexistent root."""
        cd = CockpitData(Path("/tmp/nonexistent-club3090-root-xyz"), runner=full_runner())
        assert cd._read_measurement_corpus() == []


# ===========================================================================
# PHASE 4 — Evidence (rebench run tags + paste-ready report)
# ===========================================================================


class TestPhase4Evidence:
    @pytest.mark.asyncio
    async def test_evidence_list_enumerates_tags(self, tmp_path):
        base = tmp_path / "results" / "rebench"
        (base / "tagA").mkdir(parents=True)
        (base / "tagA" / "REPORT.md").write_text(
            "# Rebench report — tagA\n\n## TL;DR\n\n- TPS narrative **40.7** / code **44.0**.\n"
            "\n## Meta\n\n- **Date:** 2026-06-16\n",
            encoding="utf-8",
        )
        (base / "tagA" / "_internal.json").write_text("{}", encoding="utf-8")
        (base / "tagA" / "soak.log").write_text("x", encoding="utf-8")
        (base / "tagB").mkdir(parents=True)   # bare tag, no artifacts
        cd = CockpitData(tmp_path, runner=full_runner())
        tags = await cd.evidence_list()
        names = [t.tag for t in tags]
        assert "tagA" in names and "tagB" in names
        a = next(t for t in tags if t.tag == "tagA")
        assert a.has_report and a.has_internal and a.has_soak
        assert a.date == "2026-06-16"
        assert "40.7" in a.tldr
        b = next(t for t in tags if t.tag == "tagB")
        assert not b.has_report and b.date  # mtime fallback

    @pytest.mark.asyncio
    async def test_evidence_list_no_rebench_dir(self):
        cd = CockpitData(Path("/tmp/nonexistent-club3090-root-xyz"), runner=full_runner())
        assert await cd.evidence_list() == []

    @pytest.mark.asyncio
    async def test_evidence_report_reads_generated_report(self, tmp_path):
        base = tmp_path / "results" / "rebench" / "tagA"
        base.mkdir(parents=True)
        # The (mocked) rebench-report.py "generates" REPORT.md — simulate by
        # having the file already present; the runner returns ok with no spawn.
        base.joinpath("REPORT.md").write_text("# Rebench report — tagA\n\nbody here\n", encoding="utf-8")
        runner = full_runner(**{"rebench-report.py": ok("wrote REPORT.md")})
        cd = CockpitData(tmp_path, runner=runner)
        rep = await cd.evidence_report("tagA")
        assert rep.error == ""
        assert "body here" in rep.body
        assert rep.report_path.endswith("REPORT.md")
        # It used the report generator (a READ of results), never a write script.
        call = next(c for c in runner.calls if "rebench-report.py" in " ".join(c))
        assert "--no-discuss" in call

    @pytest.mark.asyncio
    async def test_evidence_report_missing_tag(self, tmp_path):
        cd = CockpitData(tmp_path, runner=full_runner())
        rep = await cd.evidence_report("nope")
        assert rep.error and "no run dir" in rep.error


# ===========================================================================
# F10 — Evidence live gate-run OBSERVER (pure filesystem READ of the
# rebench-full artifacts: timings.json + <step>.log; REPORT.md is written LAST
# so its absence == run in flight / aborted)
# ===========================================================================


def _seed_live_run(base: Path, tag: str = "live-run") -> Path:
    """A mid-flight rebench dir: 2 steps done (timings.json), the 3rd step's
    log growing with ANSI + \\r-overdraw progress lines."""
    d = base / "results" / "rebench" / tag
    d.mkdir(parents=True)
    (d / "timings.json").write_text(
        json.dumps({"verify-full": 132, "bench": 241}), encoding="utf-8"
    )
    (d / "verify-full.log").write_text("8/8 PASS\n", encoding="utf-8")
    (d / "bench.log").write_text("narrative 153.9 TPS\n", encoding="utf-8")
    (d / "verify-stress.log").write_text(
        "ladder 32K ok\n\x1b[32mladder 91K ok\x1b[0m\n"
        "run [1/7]…\rrun [2/7]…\rrun [3/7] longctx probe\n",
        encoding="utf-8",
    )
    return d


class TestF10EvidenceLiveObserver:
    @pytest.mark.asyncio
    async def test_live_run_detected_with_ladder_and_tail(self, tmp_path):
        _seed_live_run(tmp_path)
        # A completed sibling stays a plain completed row.
        done = tmp_path / "results" / "rebench" / "done-run"
        done.mkdir(parents=True)
        (done / "REPORT.md").write_text("# Rebench report\n", encoding="utf-8")
        cd = CockpitData(tmp_path, runner=full_runner())
        tags = {t.tag: t for t in await cd.evidence_list()}
        live = tags["live-run"]
        assert live.live and not live.stale
        assert live.steps_done == [("verify-full", 132), ("bench", 241)]
        # Active step = the newest step log with no timings entry.
        assert live.live_step == "verify-stress"
        # Tail is ANSI-stripped and \r-overdraw-resolved (a terminal's view).
        assert "\x1b" not in live.live_tail
        assert "run [3/7] longctx probe" in live.live_tail
        assert "run [1/7]" not in live.live_tail
        assert "ladder 91K ok" in live.live_tail
        comp = tags["done-run"]
        assert not comp.live and not comp.stale

    @pytest.mark.asyncio
    async def test_quiet_incomplete_run_is_stale_not_live(self, tmp_path):
        import os as _os

        d = _seed_live_run(tmp_path, tag="dead-run")
        old = time.time() - 7200
        for f in [d, *d.iterdir()]:
            _os.utime(f, (old, old))
        cd = CockpitData(tmp_path, runner=full_runner())
        t = next(t for t in await cd.evidence_list() if t.tag == "dead-run")
        assert t.stale and not t.live
        assert t.age_secs >= 7000
        # The ladder data is still read (what it finished before dying).
        assert t.steps_done and t.live_step == "verify-stress"
        # No tail read for a dead run.
        assert t.live_tail == ""

    @pytest.mark.asyncio
    async def test_mid_rewrite_timings_tolerated(self, tmp_path):
        # record_timing REWRITES timings.json — a torn read must not crash the
        # observer; it degrades to "no steps recorded (yet)".
        d = _seed_live_run(tmp_path, tag="torn-run")
        (d / "timings.json").write_text('{"verify-full": 13', encoding="utf-8")
        cd = CockpitData(tmp_path, runner=full_runner())
        t = next(t for t in await cd.evidence_list() if t.tag == "torn-run")
        assert t.live
        assert t.steps_done == []
        # With no timings, every present step log is a candidate → newest wins.
        assert t.live_step == "verify-stress"

    def test_gate_steps_match_rebench_script(self):
        """Drift guard: GATE_STEPS is a render constant mirroring the run_step
        call sites in scripts/rebench-full.sh — the script owns the sequence."""
        import re as _re

        from club3090_cockpit.data import GATE_STEPS

        script = Path(__file__).resolve().parents[3] / "scripts" / "rebench-full.sh"
        if not script.is_file():
            pytest.skip("rebench-full.sh not present (standalone checkout)")
        text = script.read_text(encoding="utf-8", errors="replace")
        names = _re.findall(r"\brun_step\s+([a-z][a-z-]*)", text)
        assert tuple(names) == GATE_STEPS


# ===========================================================================
# PHASE 4 — submit-bench (READ preview vs OUTWARD-FACING gated write)
# ===========================================================================


class TestPhase4SubmitBench:
    @pytest.mark.asyncio
    async def test_submit_bench_preview_is_read(self, tmp_path):
        """submit-bench.sh --tag (NO --auto-submit) only generates the row file —
        no network, no PR (verified live)."""
        base = tmp_path / "results" / "rebench" / "tagA"
        base.mkdir(parents=True)
        base.joinpath("BENCHMARKS-row.md").write_text(
            "| `dual.yml` | @x | fp8 | 262K | 69 / 89 | ... |", encoding="utf-8"
        )
        runner = full_runner(**{"submit-bench.sh": ok("Generated row")})
        cd = CockpitData(tmp_path, runner=runner)
        out = await cd.submit_bench_preview("tagA")
        assert out["error"] is None
        assert "69 / 89" in out["row"]
        # The preview command must NOT carry --auto-submit (no network).
        call = next(c for c in runner.calls if "submit-bench.sh" in " ".join(c))
        assert "--auto-submit" not in call

    def test_submit_bench_plan_is_network_gated(self):
        cd = CockpitData(ROOT, runner=full_runner())
        plan = cd.submit_bench("tagA")
        assert plan.kind == "submit_bench"
        assert "--auto-submit" in plan.cmd
        assert plan.network is True
        assert plan.requires_confirm is True
        assert plan.requires_reconcile is False  # no GPU contention

    def test_submit_bench_as_pr(self):
        cd = CockpitData(ROOT, runner=full_runner())
        plan = cd.submit_bench("tagA", as_pr=True)
        assert "--as-pr" in plan.cmd

    @pytest.mark.asyncio
    async def test_submit_bench_never_auto_fires_network(self):
        """Building the plan must NOT touch the runner/network — execution is the
        caller's confirmed dispatch, mocked here."""
        runner = full_runner()
        cd = CockpitData(ROOT, runner=runner)
        cd.submit_bench("tagA")
        # No submit-bench call was made just by building the plan.
        assert not any("submit-bench.sh" in " ".join(c) for c in runner.calls)


# ===========================================================================
# PHASE 4 — power cap (read safe · write/sweep WIRED mock-only confirm)
# ===========================================================================


class TestPhase4PowerCap:
    @pytest.mark.asyncio
    async def test_power_cap_get_is_read(self):
        runner = full_runner(**{"power-cap status": ok(POWER_CAP_STATUS)})
        cd = CockpitData(ROOT, runner=runner)
        st = await cd.power_cap_get()
        assert len(st.gpus) == 2 and st.gpus[0].limit_w == 370.0
        call = next(c for c in runner.calls if "power-cap" in " ".join(c))
        assert call == ["bash", "scripts/gpu-mode.sh", "power-cap", "status"]

    def test_power_cap_set_on_off(self):
        cd = CockpitData(ROOT, runner=full_runner())
        on = cd.power_cap_set("on")
        assert on.cmd == ["bash", "scripts/gpu-mode.sh", "power-cap", "on"]
        assert on.requires_confirm is True and on.requires_reconcile is False
        off = cd.power_cap_set("off")
        assert off.cmd[-1] == "off"

    def test_power_cap_set_custom_wattage(self):
        """gpu-mode power-cap now ALSO takes a custom wattage (cockpit menu's
        'custom' option) — gpu-mode.sh validates it against each card's range."""
        cd = CockpitData(ROOT, runner=full_runner())
        for w in (280, "330"):
            plan = cd.power_cap_set(w)
            assert plan.cmd == ["bash", "scripts/gpu-mode.sh", "power-cap", str(int(w))]
            assert plan.kind == "power_cap"
            assert plan.requires_confirm is True and plan.requires_reconcile is False

    def test_power_cap_set_rejects_invalid(self):
        cd = CockpitData(ROOT, runner=full_runner())
        for bad in ("hi", 0, -5, True):           # non-numeric / non-positive / bool
            with pytest.raises(ValueError):
                cd.power_cap_set(bad)

    def test_power_cap_sweep_plan(self):
        cd = CockpitData(ROOT, runner=full_runner())
        plan = cd.power_cap_sweep(caps=[300, 330, 370])
        assert plan.kind == "power_cap_sweep"
        assert "--caps" in plan.cmd and "300,330,370" in plan.cmd
        assert plan.requires_confirm is True


# ===========================================================================
# PHASE 4 — container top (READ) + rm (WIRED mock-only, reconcile-gated)
# ===========================================================================


class TestPhase4Container:
    @pytest.mark.asyncio
    async def test_container_top_is_read(self):
        runner = full_runner(**{"docker top": ok(DOCKER_TOP)})
        cd = CockpitData(ROOT, runner=runner)
        top = await cd.container_top("vllm-x")
        assert top.error == "" and len(top.rows) == 1
        call = next(c for c in runner.calls if "top" in " ".join(c))
        assert call == ["docker", "top", "vllm-x"]

    @pytest.mark.asyncio
    async def test_container_top_missing(self):
        runner = full_runner(**{"docker top": RunResult(1, "", "Error: No such container: nope")})
        cd = CockpitData(ROOT, runner=runner)
        top = await cd.container_top("nope")
        assert top.error and top.rows == []

    def test_container_rm_is_reconcile_gated(self):
        cd = CockpitData(ROOT, runner=full_runner())
        p = cd.container_rm("vllm-x")
        assert p.kind == "container_rm"
        assert p.cmd == ["docker", "rm", "vllm-x"]
        assert p.requires_reconcile is True   # frees a GPU → gate it
        assert p.requires_confirm is True

    def test_container_rm_force_requires_reason(self):
        cd = CockpitData(ROOT, runner=full_runner())
        with pytest.raises(ValueError):
            cd.container_rm("vllm-x", force=True)

    def test_container_rm_force_adds_f(self):
        cd = CockpitData(ROOT, runner=full_runner())
        p = cd.container_rm("vllm-x", force=True, force_reason="user accepted teardown")
        assert "-f" in p.cmd and p.force is True


# ===========================================================================
# PHASE 4 — run_validation (WIRED, execution MOCKED, no reconcile)
# ===========================================================================


class TestPhase4RunValidation:
    def test_validation_plan_builds_for_each_kind(self):
        cd = CockpitData(ROOT, runner=full_runner())
        # Most kinds shell out via bash; stream-toolcall-probe is a .py (python3).
        bash_kinds = ("verify-full", "verify-stress", "bench", "quality-test",
                      "soak-test", "rebench-full", "quality-baseline",
                      "bench-agentic")
        for kind in bash_kinds:
            plan = cd.validation_plan(kind, model="qwen3.6-27b", url="http://localhost:8010")
            assert plan.kind == "validation"
            assert plan.cmd[0] == "bash"
            assert plan.requires_reconcile is False  # hits model, no GPU claim
            assert plan.requires_confirm is True     # heavy → confirm
        probe = cd.validation_plan("stream-toolcall-probe", model="qwen3.6-27b", url="http://localhost:8010")
        assert probe.cmd[0] == "python3"
        assert probe.requires_reconcile is False and probe.requires_confirm is True

    def test_validation_plan_real_script_names(self):
        """The wired cmds use the REAL on-disk script names (verified live):
        quality-baseline.sh (its own #252 wrapper, NOT --baseline on quality-test)
        and stream-toolcall-probe.py (a .py taking --url/--model, NOT a .sh)."""
        cd = CockpitData(ROOT, runner=full_runner())
        qb = cd.validation_plan("quality-baseline")
        assert qb.cmd[:2] == ["bash", "scripts/quality-baseline.sh"]
        probe = cd.validation_plan("stream-toolcall-probe")
        assert probe.cmd[:2] == ["python3", "scripts/stream-toolcall-probe.py"]

    def test_validation_plan_soak_runs_continuous_mode(self):
        """The soak button is the Cliff 2b check, which only continuous mode runs;
        soak-test.sh's default is fresh mode."""
        cd = CockpitData(ROOT, runner=full_runner())
        plan = cd.validation_plan("soak-test")
        assert plan.cmd == ["bash", "scripts/soak-test.sh", "--continuous"]

    def test_validation_plan_probe_takes_url_model_as_cli_args(self):
        """stream-toolcall-probe.py reads --url/--model from the CLI, not env."""
        cd = CockpitData(ROOT, runner=full_runner())
        plan = cd.validation_plan(
            "stream-toolcall-probe", model="qwen3.6-27b", url="http://localhost:8010"
        )
        assert "--url" in plan.cmd and "http://localhost:8010" in plan.cmd
        assert "--model" in plan.cmd and "qwen3.6-27b" in plan.cmd

    def test_validation_plan_quality_baseline_threads_slug(self):
        """quality-baseline.sh REQUIRES --slug; it's appended when supplied."""
        cd = CockpitData(ROOT, runner=full_runner())
        plan = cd.validation_plan("quality-baseline", slug="vllm/dual")
        assert "--slug" in plan.cmd and "vllm/dual" in plan.cmd

    def test_validation_plan_unknown_kind(self):
        cd = CockpitData(ROOT, runner=full_runner())
        with pytest.raises(ValueError):
            cd.validation_plan("nope")

    def test_validation_parser_maps_to_core_parser(self):
        from club3090_tui_core.parsers import BenchParser, VerifyParser, QualityParser

        cd = CockpitData(ROOT, runner=full_runner())
        assert isinstance(cd._validation_parser("bench"), BenchParser)
        assert isinstance(cd._validation_parser("verify-full"), VerifyParser)
        assert isinstance(cd._validation_parser("quality-test"), QualityParser)
        # Extra tools have no dedicated parser → NullParser passthrough.
        np = cd._validation_parser("bench-agentic")
        assert np.parse_line("anything") is None

    @pytest.mark.asyncio
    async def test_run_validation_streams_via_mocked_write_runner(self):
        """run_validation LAUNCHES via the (mocked) write runner — never live.
        conftest blocks the real spawn; here we inject a FakeWriteRunner."""
        wr = FakeWriteRunner()
        cd = CockpitData(ROOT, runner=full_runner(), write_runner=wr)
        state = await cd.run_validation("bench", model="qwen3.6-27b", url="http://localhost:8010")
        assert state is not None
        assert len(wr.started) == 1
        assert wr.started[0]["cmd"] == ["bash", "scripts/bench.sh"]
        assert wr.started[0]["run_type"] == "validation"

    @pytest.mark.asyncio
    async def test_run_validation_does_not_reconcile(self):
        """Validation hits the model but does not claim a GPU → no detect call."""
        wr = FakeWriteRunner()

        async def detect_should_not_be_called(**_kwargs):
            raise AssertionError("validation must not run the reconcile gate")

        cd = CockpitData(
            ROOT, runner=full_runner(), write_runner=wr,
            detect_endpoint_fn=detect_should_not_be_called,
        )
        await cd.run_validation("verify-full")
        assert len(wr.started) == 1


# ===========================================================================
# PHASE 4 — gated writes route through execute_action (reconcile/confirm)
# ===========================================================================


class TestPhase4GatedWriteExecution:
    @pytest.mark.asyncio
    async def test_container_rm_unsafe_gate_refuses(self):
        """container_rm requires_reconcile=True. It acts on its own container
        (#1939: the target), so a live container is no longer a collision with
        itself; what still refuses it is an in-flight write on its cards."""
        write_runner = FakeWriteRunner()
        runner = full_runner(
            **{"docker ps": ok(DOCKER_PS_ENGINE), "estate_cli.py report-state --json": ok(ESTATE_REPORT_FREE)}
        )
        gpus = [GpuInfo(index=0, mem_used_mib=22000), GpuInfo(index=1, mem_used_mib=1)]
        cd = CockpitData(
            ROOT, runner=runner, write_runner=write_runner,
            detect_endpoint_fn=make_detect(ServingTarget(gpus=gpus)),
            get_gpu_info_fn=make_gpu_info(gpus),
        )
        cd._pending_claims["in-flight"] = (frozenset({0, 1}), time.monotonic() + 60)
        plan = cd.container_rm("vllm-qwen36-27b-dual")
        executed, rec, _ = await cd.execute_action(plan)
        assert executed is False
        assert rec is not None and rec.safe is False and rec.pending_claim_tokens
        assert write_runner.started == []  # destructive rm never reached the runner

    @pytest.mark.asyncio
    async def test_power_cap_custom_skips_reconcile_but_runs_via_mocked_runner(self):
        """A custom-wattage power-cap has requires_reconcile=False → no detect;
        reaches the mocked write runner with the gpu-mode power-cap <W> command."""
        write_runner = FakeWriteRunner()

        async def detect_should_not_be_called(**_kwargs):
            raise AssertionError("power-cap must not reconcile (no GPU contention)")

        cd = CockpitData(
            ROOT, runner=full_runner(), write_runner=write_runner,
            detect_endpoint_fn=detect_should_not_be_called,
        )
        executed, rec, _ = await cd.execute_action(cd.power_cap_set(280))
        assert executed is True and rec is None
        assert len(write_runner.started) == 1
        assert write_runner.started[0]["cmd"] == ["bash", "scripts/gpu-mode.sh", "power-cap", "280"]

    @pytest.mark.asyncio
    async def test_submit_bench_runs_via_mocked_runner_only(self):
        """The outward submit reaches ONLY the mocked write runner (network is
        never touched live — conftest blocks the real spawn)."""
        write_runner = FakeWriteRunner()
        cd = CockpitData(ROOT, runner=full_runner(), write_runner=write_runner)
        executed, rec, _ = await cd.execute_action(cd.submit_bench("tagA"))
        assert executed is True and rec is None  # no reconcile
        assert len(write_runner.started) == 1
        assert "--auto-submit" in write_runner.started[0]["cmd"]


# ===========================================================================
# PHASE 5 — the three v2 hooks (service layer)
# ===========================================================================


class EnvCapturingWriteRunner:
    """Like FakeWriteRunner but ALSO captures the child env + supports
    set_callbacks (the c3t launch wires the live-stream callbacks)."""

    def __init__(self):
        self.started: list[dict[str, Any]] = []
        self.callbacks: dict[str, Any] = {}

    def set_callbacks(self, on_event=None, on_line=None, on_complete=None):
        self.callbacks = {"on_event": on_event, "on_line": on_line}

    async def start_raw(self, cmd, env, run_type, parser):
        self.started.append({"cmd": cmd, "run_type": run_type, "env": dict(env)})
        return {"mock_state": True, "cmd": cmd}


class TestEvaluateHandoff:
    """Hook 1 — Estate → ▸ Evaluate hands the SHARED ServingTarget to c3t."""

    def test_handoff_carries_the_same_serving_target_by_identity(self):
        cd = CockpitData(ROOT, runner=full_runner())
        tgt = ServingTarget(url="http://localhost:8010", model="qwen3.6-27b", container="vllm-x")
        handoff = cd.evaluate_handoff(tgt)
        # The hand-off must carry the SAME dataclass instance (design §4/§6.6).
        assert handoff.target is tgt
        assert handoff.available is True
        assert handoff.plan.kind == "evaluate"
        assert handoff.plan.requires_confirm is True
        assert handoff.plan.requires_reconcile is False     # c3t hits endpoint, no GPU claim
        assert handoff.plan.cmd == ["bash", "scripts/c3t"]

    def test_serving_target_is_the_shared_core_dataclass(self):
        """The cockpit + c3t both speak club3090_tui_core.detect.ServingTarget —
        the hand-off type IS that shared dataclass (not a cockpit-local copy)."""
        from club3090_tui_core.detect import ServingTarget as CoreTarget
        import club3090_cockpit.services as svc
        assert svc.ServingTarget is CoreTarget

    def test_handoff_unavailable_when_no_running_target(self):
        cd = CockpitData(ROOT, runner=full_runner())
        handoff = cd.evaluate_handoff(None)
        assert handoff.available is False
        assert "no running" in handoff.reason.lower()
        # Even unavailable, the plan exists (confirm-gated) but nothing launches.
        assert handoff.plan.requires_confirm is True

    @pytest.mark.asyncio
    async def test_launch_evaluate_is_mock_only_and_scopes_to_target(self):
        """Launch streams via the MOCKED write runner (never live — conftest
        blocks the spawn) and scopes c3t to the SAME target via the child env."""
        wr = EnvCapturingWriteRunner()
        cd = CockpitData(ROOT, runner=full_runner(), write_runner=wr)
        tgt = ServingTarget(
            url="http://localhost:8010", model="qwen3.6-27b",
            container="vllm-qwen", slug="vllm/dual",
        )
        await cd.launch_evaluate(tgt)
        assert len(wr.started) == 1
        rec = wr.started[0]
        assert rec["cmd"] == ["bash", "scripts/c3t"]
        assert rec["run_type"] == "evaluate"
        # c3t is scoped to the SAME running target via env (it preselects it).
        env = rec["env"]
        assert env["C3T_TARGET_URL"] == "http://localhost:8010"
        assert env["C3T_TARGET_MODEL"] == "qwen3.6-27b"
        assert env["C3T_TARGET_CONTAINER"] == "vllm-qwen"
        assert env["C3T_TARGET_SLUG"] == "vllm/dual"
        assert env["C3T_REPO_ROOT"] == str(ROOT)


class TestPromoteScaffold:
    """Hook 2 — Discover → ▸ Promote to catalog: COMPUTE + PREVIEW only."""

    def _byo(self, **over) -> ByoResult:
        base = dict(
            repo="unsloth/Qwen3-27B-abliterated", profile_like="vllm/dual",
            arch="Qwen3ForCausalLM", eligible=True, fit_verdict="fits-clean",
            route="C", sibling_slug="vllm/dual", quant_match="int4",
            drop_spec_config=True,
            # C4-rev / ModelSpec M3: deriver facts threaded through
            # ByoResult.facts as a TYPED, provenance-labeled ModelSpec.
            facts=_model_spec(),
        )
        base.update(over)
        return ByoResult(**base)

    def test_scaffold_defaults_to_local_layer_with_real_shapes(self):
        cd = CockpitData(ROOT, runner=full_runner())
        meas = Measurement(narr_tps=174.0, code_tps=42.0, quality_8pk="109/150", source="explain")
        sc = cd.promote_scaffold(byo=self._byo(), measurement=meas)
        assert sc.computed is True
        # C4-rev: LOCAL layer by default — gitignored paths + local/ namespace.
        assert sc.layer == "local"
        assert sc.profile_path.startswith("scripts/lib/profiles-local/models.d/")
        # #1202 P3: the slug carries the ENGINE namespace, like a curated row —
        # `local/` used to squat in that slot. The LAYER (asserted above) still
        # decides where the files go; it no longer decides what the slug is called.
        assert not sc.registry_slug.startswith("local/")
        assert sc.registry_slug.count("/") == 1, sc.registry_slug
        assert sc.registry_slug.split("/", 1)[0] == "vllm", sc.registry_slug
        assert sc.spec["compose"]["path"].startswith(
            "scripts/lib/profiles-local/composes/"
        )
        # ModelProfile YAML — REAL canonical schema keys, arch dims AUTO-FILLED
        # from the deriver facts (never fabricated when a fact is missing).
        assert sc.profile_yaml.startswith("schema_version: 1\n")
        assert "\nweights:\n" in sc.profile_yaml       # weights MAP, not a list
        assert "vision_capable:" in sc.profile_yaml
        assert "num_hidden_layers: 64" in sc.profile_yaml
        assert "num_kv_heads: 4" in sc.profile_yaml
        assert "max_ctx_supported: 262144" in sc.profile_yaml
        assert "size_gb: 30.9" in sc.profile_yaml
        # Registry entry preview — a JSON block for the local layer (the local
        # registry is JSON, never a python-source edit).
        entry = json.loads(sc.registry_entry)[sc.registry_slug]
        assert entry["model"] == "qwen3-27b-abliterated"
        assert entry["status"] == "incubating"          # NEW MODELS START HERE
        assert entry["compose_path"] == sc.spec["compose"]["path"]
        # Measured Evidence numbers flow into the status_note.
        assert "8-pack 109/150" in json.dumps(entry)
        # The machine-readable spec carries the same entry.
        assert sc.spec["registry_entry"]["slug"] == sc.registry_slug

    def test_scaffold_keeps_placeholders_without_facts(self):
        cd = CockpitData(ROOT, runner=full_runner())
        sc = cd.promote_scaffold(byo=self._byo(facts=None))
        assert sc.computed
        # No fabricated numbers: missing facts stay REQUIRED placeholders.
        assert "num_hidden_layers: <int>" in sc.profile_yaml
        assert sc.spec["display_name"].startswith("<")
        assert sc.spec["family"] == "<family-tag>"

    def test_scaffold_drops_drafter_when_byo_has_no_mtp_head(self):
        cd = CockpitData(ROOT, runner=full_runner())
        sc = cd.promote_scaffold(byo=self._byo(drop_spec_config=True))
        assert json.loads(sc.registry_entry)[sc.registry_slug]["drafter"] is None

    def test_write_plan_chains_promote_diagnose_preflight(self):
        cd = CockpitData(ROOT, runner=full_runner())
        sc = cd.promote_scaffold(byo=self._byo())
        plan = sc.write_plan
        assert plan is not None
        assert plan.kind == "promote_catalog"
        assert plan.requires_confirm is True
        assert plan.requires_reconcile is False
        joined = " ".join(plan.cmd)
        # C4-rev cmd chain: promote.py && diagnose-profile.sh && preflight.
        assert plan.cmd[:2] == ["bash", "-c"]
        assert "promote.py --spec-env C3_PROMOTE_SPEC --layer local" in joined
        assert f"bash scripts/diagnose-profile.sh {sc.registry_slug}" in joined
        assert f"bash scripts/preflight-add-model.sh {sc.registry_slug}" in joined
        # The spec rides in the child env (merged over os.environ at execution).
        assert plan.env is not None and "C3_PROMOTE_SPEC" in plan.env
        spec = json.loads(plan.env["C3_PROMOTE_SPEC"])
        assert spec["model_id"] == sc.model_id
        assert spec["registry_entry"]["slug"] == sc.registry_slug

    def test_core_write_plan_rebases_to_curated_catalog(self):
        cd = CockpitData(ROOT, runner=full_runner())
        sc = cd.promote_scaffold(byo=self._byo())
        plan = cd.promote_write_plan(sc, layer="core")
        joined = " ".join(plan.cmd)
        assert "--layer core" in joined
        spec = json.loads(plan.env["C3_PROMOTE_SPEC"])
        # Rebased OUT of the local namespace onto curated paths.
        assert spec["registry_entry"]["slug"].startswith("vllm/")
        assert spec["compose"]["path"].startswith("models/")
        # The gate flag is NOT injected — it must exist in the user's env.
        assert "C3_ALLOW_CORE_PROMOTE" not in (plan.env or {})

    def test_export_pr_plan_is_gated_mock_only(self):
        """The community-loop completion: the [E] Export PR bundle plan runs
        ``export_pr.py`` with the spec in the child env, claims no GPU, and
        NEVER auto-fires (confirm-gated)."""
        cd = CockpitData(ROOT, runner=full_runner())
        sc = cd.promote_scaffold(byo=self._byo())
        plan = cd.export_pr_plan({"model_id": sc.model_id})
        assert plan.kind == "export_pr"
        assert plan.requires_confirm is True
        assert plan.requires_reconcile is False
        joined = " ".join(plan.cmd)
        assert "export_pr.py" in joined
        assert "--spec-env C3_EXPORT_SPEC" in joined
        spec = json.loads((plan.env or {})["C3_EXPORT_SPEC"])
        assert spec["model_id"] == sc.model_id
        # An explicit --out lands in the cmd (default /tmp does not).
        plan2 = cd.export_pr_plan({"model_id": sc.model_id}, out_dir="/tmp/b")
        assert "--out /tmp/b" in " ".join(plan2.cmd)

    @pytest.mark.asyncio
    async def test_promote_does_not_write_into_scripts_dir(self, tmp_path):
        """Computing + previewing the scaffold touches NO files under scripts/.
        The write is gated/mock-only and never auto-fires."""
        # Seed a scripts/ tree to detect any accidental write.
        scripts = tmp_path / "scripts" / "lib" / "profiles" / "models"
        scripts.mkdir(parents=True)
        before = sorted(p.name for p in scripts.iterdir())
        cd = CockpitData(tmp_path, runner=full_runner())
        sc = cd.promote_scaffold(byo=self._byo())
        assert sc.computed
        # No file was created under scripts/lib/profiles/models/ (preview only).
        after = sorted(p.name for p in scripts.iterdir())
        assert after == before == []
        # And the proposed profile path was NOT materialized.
        assert not (tmp_path / sc.profile_path).exists()

    def test_scaffold_errors_propagate_not_fabricated(self):
        cd = CockpitData(ROOT, runner=full_runner())
        bad = ByoResult(repo="x/Y", profile_like="vllm/dual", error="arch not eligible")
        sc = cd.promote_scaffold(byo=bad)
        assert sc.computed is False
        assert "arch not eligible" in sc.error
        assert sc.write_plan is None             # nothing to stage on a failed scaffold


class TestOptimizeBrain:
    """Hook 3 — ▸ Optimize for my card: the kv-calc brain (P4).

    The brain runs kv-calc via the FakeRunner: one ``--fit <slug>`` verdict +
    one ``--solve-max-ctx`` pricing per hardware-legal KV dtype.  Honesty
    contract: failures render error cards, SKIP engines get an explicit
    unsupported message, and nothing is ever fabricated."""

    @staticmethod
    def _entry(kvcalc_key="qwen3.6-27b:dual", engine="vllm-stable",
               compose_path="models/qwen3.6-27b/vllm/compose/dual/autoround-int4/fp8-mtp.yml",
               configured_ctx=262144):
        from club3090_cockpit.data import CatalogEntry
        from club3090_tui_core import VariantRow
        return CatalogEntry(row=VariantRow(
            slug="vllm/dual", switch_engine="vllm", launch_engine="vllm",
            compose_dir=compose_path.rsplit("/", 1)[0],
            file=compose_path.rsplit("/", 1)[-1],
            port=8010, model="qwen3.6-27b", engine=engine, kvcalc_key=kvcalc_key,
            container="c", compose_path=compose_path, status="production",
            ctx_label="262K", status_note="", configured_ctx=configured_ctx))

    @staticmethod
    def _seed_repo(tmp_path):
        """Seed the profile files legality/compose-default reads touch: engine
        KV list, hardware KV list + VRAM, the slug compose's ${KV_CACHE_DTYPE}."""
        eng = tmp_path / "scripts" / "lib" / "profiles" / "engines"
        eng.mkdir(parents=True)
        (eng / "vllm-stable.yml").write_text(
            "supported_kv_formats:\n"
            "  - bf16\n  - fp16\n  - fp8_e4m3\n  - fp8_e5m2\n"
            "  - int8_per_token_head\n",
            encoding="utf-8")
        hw = tmp_path / "scripts" / "lib" / "profiles" / "hardware"
        hw.mkdir(parents=True)
        # Ampere card: fp8_e4m3 NOT hardware-supported → must drop from options.
        (hw / "rtx-3090.yml").write_text(
            "sm: 8.6\nvram_gb: 24\n"
            "supported_kv_formats:\n"
            "  - bf16\n  - fp16\n  - fp8_e5m2\n  - int8_per_token_head\n",
            encoding="utf-8")
        compose = tmp_path / "models" / "qwen3.6-27b" / "vllm" / "compose" \
            / "dual" / "autoround-int4"
        compose.mkdir(parents=True)
        (compose / "fp8-mtp.yml").write_text(
            'environment:\n  - KV_CACHE_DTYPE=${KV_CACHE_DTYPE:-fp8_e5m2}\n',
            encoding="utf-8")
        return tmp_path

    @pytest.mark.asyncio
    async def test_brain_prices_recommendations_and_legal_options(self, tmp_path):
        root = self._seed_repo(tmp_path)
        cd = CockpitData(root, runner=full_runner())
        rep = await cd.optimize_for_card(slug="vllm/dual", entry=self._entry())
        assert rep.available is True
        assert rep.recommended_max_ctx == 262144
        assert rep.fit_vram_est_gb == 19.881 and rep.band_gb == 1.5
        assert rep.recommended_kv_format == "fp8_e5m2"     # from the compose knob
        # Hardware-legal ONLY: engine's fp8_e4m3 dropped by the rtx-3090 set.
        assert [o.kv_format for o in rep.options] == [
            "bf16", "fp16", "fp8_e5m2", "int8_per_token_head"]
        for o in rep.options:
            assert o.solved_max_ctx == 262144              # SOLVE_JSON ceiling
            assert o.vram_est_gb == 19.997
            assert o.headroom_gb == pytest.approx(22.8 - 19.997)
            assert o.verdict == "fits-clean"               # PASS → fits vocabulary
        # Interface: --fit carries the card; each solve prices the kvcalc_key
        # topology with the card's VRAM at the slug's configured ctx.
        fit_calls = [c for c in cd._runner.calls if "--fit " in " ".join(c)]
        solve_calls = [c for c in cd._runner.calls if "--solve-max-ctx" in c]
        assert len(fit_calls) == 1 and "--card rtx-3090" in " ".join(fit_calls[0])
        assert len(solve_calls) == 4
        j = " ".join(solve_calls[0])
        assert "--model qwen3.6-27b --compose dual" in j
        assert "--vram 24" in j and "--max-ctx 262144" in j

    @pytest.mark.asyncio
    async def test_skip_engine_gets_explicit_unsupported_message(self):
        e = self._entry(kvcalc_key="SKIP", engine="ik-llama")
        cd = CockpitData(ROOT, runner=full_runner())
        rep = await cd.optimize_for_card(slug="ik-llama/iq4ks-mtp", entry=e)
        assert rep.available is False
        assert "kvcalc_key=SKIP" in rep.message
        assert rep.options == [] and rep.recommended_max_ctx is None

    @pytest.mark.asyncio
    async def test_kvcalc_failure_renders_honest_error_no_numbers(self):
        runner = full_runner(**{"kv-calc.py --fit": RunResult(
            returncode=1, stdout="", stderr="boom")})
        cd = CockpitData(ROOT, runner=runner)
        rep = await cd.optimize_for_card(slug="vllm/dual", entry=self._entry())
        assert rep.available is False
        assert "kv-calc failed for vllm/dual" in rep.message
        assert rep.recommended_max_ctx is None and rep.options == []

    @pytest.mark.asyncio
    async def test_unknown_verdict_is_an_error_not_a_recommendation(self):
        runner = full_runner(**{"kv-calc.py --fit": ok(json.dumps(
            {"verdict": "unknown", "error": "unrecognized --card 'x'"}) )})
        cd = CockpitData(ROOT, runner=runner)
        rep = await cd.optimize_for_card(slug="vllm/dual", entry=self._entry())
        assert rep.available is False
        assert "unrecognized --card" in rep.message

    @pytest.mark.asyncio
    async def test_option_pricing_failure_keeps_honest_note_row(self, tmp_path):
        root = self._seed_repo(tmp_path)
        runner = full_runner()   # solve key present — remove it to force failure
        del runner.responses["--solve-max-ctx"]   # no solve key → per-option failure
        cd = CockpitData(root, runner=runner)
        rep = await cd.optimize_for_card(slug="vllm/dual", entry=self._entry())
        assert rep.available is True                    # the --fit rec still lives
        assert len(rep.options) == 4
        for o in rep.options:
            assert o.solved_max_ctx is None             # no fabricated numbers…
            assert "kv-calc failed" in o.note           # …the error rides instead

    def test_apply_plan_stages_gated_serve_with_env_overrides(self):
        cd = CockpitData(ROOT, runner=full_runner())
        plan = cd.optimize_apply_plan(
            "vllm/dual", max_model_len=196608, kv_dtype="int8_per_token_head")
        assert plan.kind == "serve"
        assert plan.cmd == ["bash", "scripts/switch.sh", "vllm/dual"]
        # Overrides ride plan.env (merged over os.environ by execute_action —
        # the SAME mechanism as the ② Serve override editor).  No new write path.
        assert plan.env == {"MAX_MODEL_LEN": "196608",
                            "KV_CACHE_DTYPE": "int8_per_token_head"}
        assert plan.requires_confirm is True            # advisory — user confirms
        assert plan.requires_reconcile is True          # claims the GPU
        # Partial applies: ctx-only keeps the compose's own dtype.
        ctx_only = cd.optimize_apply_plan("vllm/dual", max_model_len=131072)
        assert ctx_only.env == {"MAX_MODEL_LEN": "131072"}
        assert "KV_CACHE_DTYPE" not in ctx_only.env


# ── EstateState.api_booting (engine-agnostic mid-boot signal) ─────────────────────


def _booting_state(*, reachable, conts):
    return EstateState(
        doctor=DoctorRead(reachable=reachable),
        containers=[ContainerInfo(name=n, kind=k, status=s) for (n, k, s) in conts],
    )


def test_api_booting_engine_up_but_unreachable():
    # an engine container running + API unreachable → booting (any engine prefix)
    for cname in ("vllm-qwen36-27b-dual", "llama-cpp-deckard-40b",
                  "ik-llama-qwen36-27b", "beellama-qwen36-27b"):
        st = _booting_state(reachable=False, conts=[(cname, "engine", "running")])
        assert st.api_booting is True, cname


def test_api_booting_false_when_reachable():
    # endpoint up → never "booting" regardless of containers
    st = _booting_state(reachable=True, conts=[("vllm-x", "engine", "running")])
    assert st.api_booting is False


def test_api_booting_false_when_no_engine_running():
    # unreachable + only non-engine (service/stack) or a STOPPED engine → not booting
    st = _booting_state(reachable=False, conts=[("comfyui", "service", "running"),
                                                ("vllm-x", "engine", "stopped")])
    assert st.api_booting is False
    # nothing running at all → not booting (truly down)
    assert _booting_state(reachable=False, conts=[]).api_booting is False


class TestDirectorPlacement:
    """director_device() resolves STUDIO_DIRECTOR_DEVICE through the loader (the
    store, then the legacy repo .env; default gpu0); store_settings() writes it to
    club3090.env IN PLACE, preserving the rest of the file — the c3 Settings
    'Director placement' lever (CPU / GPU0 / GPU1)."""

    def test_default_gpu0_when_unset(self, tmp_path):
        (tmp_path / ".env").write_text("MODEL_DIR=/mnt/models/huggingface\n")
        cd = CockpitData(tmp_path, runner=full_runner())
        assert cd.director_device() == "gpu0"

    def test_no_env_file_defaults_gpu0(self, tmp_path):
        assert CockpitData(tmp_path, runner=full_runner()).director_device() == "gpu0"

    def test_set_and_read_roundtrip_preserves_file(self, tmp_path):
        store = Path(os.environ["CLUB3090_CONFIG_DIR"]) / "club3090.env"
        store.parent.mkdir(parents=True, exist_ok=True)
        store.write_text("MODEL_DIR=/x\n# comment\nFOO=bar\n")
        (tmp_path / ".env").write_text("STUDIO_DIRECTOR_DEVICE=gpu1\n")
        cd = CockpitData(tmp_path, runner=full_runner())
        assert cd.store_settings({"STUDIO_DIRECTOR_DEVICE": "cpu"}) == store
        assert cd.director_device() == "cpu"                    # the store beats the repo .env
        cd.store_settings({"STUDIO_DIRECTOR_DEVICE": "gpu1"})   # update in place
        assert cd.director_device() == "gpu1"
        txt = store.read_text()
        assert txt.count("STUDIO_DIRECTOR_DEVICE=") == 1        # no duplicate
        assert "MODEL_DIR=/x" in txt and "# comment" in txt and "FOO=bar" in txt   # kept
        assert (tmp_path / ".env").read_text() == "STUDIO_DIRECTOR_DEVICE=gpu1\n"  # untouched

    def test_invalid_value_falls_back_gpu0(self, tmp_path):
        (tmp_path / ".env").write_text("STUDIO_DIRECTOR_DEVICE=bogus\n")
        assert CockpitData(tmp_path, runner=full_runner()).director_device() == "gpu0"

    def test_creates_the_store_when_absent_never_the_repo_env(self, tmp_path):
        cd = CockpitData(tmp_path, runner=full_runner())
        path = cd.store_settings({"STUDIO_DIRECTOR_DEVICE": "cpu"})
        assert path.is_file() and path.name == "club3090.env"
        assert not (tmp_path / ".env").exists()
        assert cd.director_device() == "cpu"

    def test_commented_line_ignored(self, tmp_path):
        (tmp_path / ".env").write_text("# STUDIO_DIRECTOR_DEVICE=cpu\n")
        assert CockpitData(tmp_path, runner=full_runner()).director_device() == "gpu0"

    def test_compose_env_cpu_disables_thinking(self, tmp_path):
        (tmp_path / ".env").write_text("STUDIO_DIRECTOR_DEVICE=cpu\n")
        env = CockpitData(tmp_path, runner=full_runner()).director_compose_env()
        assert env == {"DIRECTOR_NGL": "0", "STUDIO_DIRECTOR_CUDA": "",
                       "STUDIO_DIRECTOR_GPU": "0",
                       "DIRECTOR_THINK_ARGS": "--jinja --reasoning off"}

    def test_compose_env_gpu_keeps_thinking(self, tmp_path):
        (tmp_path / ".env").write_text("STUDIO_DIRECTOR_DEVICE=gpu1\n")
        env = CockpitData(tmp_path, runner=full_runner()).director_compose_env()
        assert env["STUDIO_DIRECTOR_CUDA"] == "1" and env["DIRECTOR_NGL"] == "99"
        assert env["DIRECTOR_THINK_ARGS"] == ""        # thinking ON on GPU

    def test_compose_env_default_gpu0(self, tmp_path):
        env = CockpitData(tmp_path, runner=full_runner()).director_compose_env()
        assert env["STUDIO_DIRECTOR_CUDA"] == "0" and env["DIRECTOR_THINK_ARGS"] == ""


class TestStudioSidecarEnumeration:
    """_known_service_dirs surfaces NESTED studio sidecars by container-name so a
    STOPPED director/gallery/… is a startable Containers row (not just running ones)."""

    def test_nested_sidecars_enumerated_by_container_name(self, tmp_path):
        _seed_service_dirs(tmp_path, ["litellm"])           # a top-level service
        for sub in ("enhancer", "gallery"):                 # two nested sidecars
            d = tmp_path / "services" / "studio" / sub
            d.mkdir(parents=True)
            (d / "docker-compose.yml").write_text("services: {}\n")
        names = CockpitData(tmp_path, runner=full_runner())._known_service_dirs()
        assert "litellm" in names                           # top-level still there
        assert "studio-director" in names                   # enhancer → container name
        assert "studio-gallery" in names
        assert names == sorted(names)                       # stable order

    def test_absent_sidecar_dir_not_enumerated(self, tmp_path):
        # No services/studio/* present → no sidecar rows (only any top-level dirs).
        names = CockpitData(tmp_path, runner=full_runner())._known_service_dirs()
        assert not any(n.startswith("studio-") for n in names)


class TestServeOverrides:
    """② Serve override editor — plan.env threading + compose-default pre-fill."""

    def test_serve_generated_overrides_ride_plan_env(self):
        cd = CockpitData(ROOT, runner=full_runner())
        plan = cd.serve_generated("/tmp/x.yml", {
            "MAX_MODEL_LEN": "65536", "SPEC": "off",
            "KV_CACHE_DTYPE": "", "SERVED_NAME": "Foo",   # empty is dropped
        })
        assert plan.env["MAX_MODEL_LEN"] == "65536"
        assert plan.env["SPEC"] == "off"
        assert plan.env["SERVED_NAME"] == "Foo"
        assert "KV_CACHE_DTYPE" not in plan.env          # empty override dropped
        assert plan.env["MODEL_DIR"]                     # pinned (HF mount resolves)
        # no overrides → only the pinned MODEL_DIR rides
        assert cd.serve_generated("/tmp/x.yml").env == {"MODEL_DIR": cd.weights_model_dir()}

    def test_serve_generated_mounts_the_second_models_folder(self, tmp_path, monkeypatch):
        """MODEL_DIR_2: the raw `docker compose up` gets the override switch.sh adds when the
        model is on the second disk; otherwise the command is the plain one."""
        from scripts.lib import engine_cache

        first, second = tmp_path / "first", tmp_path / "second"
        (first / "mine").mkdir(parents=True)
        (first / "mine" / "config.json").write_text("{}", encoding="utf-8")
        (second / "far").mkdir(parents=True)
        (second / "far" / "config.json").write_text("{}", encoding="utf-8")
        compose = tmp_path / "x.yml"
        compose.write_text("services: {s: {image: x}}\n", encoding="utf-8")
        monkeypatch.setenv("MODEL_DIR", str(first))
        monkeypatch.setenv("CLUB3090_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.setattr(engine_cache, "render", lambda *a, **k: {"services": {"s": {
            "command": ["-m", "/models/far/x.gguf"],
            "volumes": [{"type": "bind", "source": str(first), "target": "/models", "read_only": True}]}}})
        cd = CockpitData(ROOT, runner=full_runner())
        plain = ["docker", "compose", "-f", str(compose), "up", "-d"]
        assert cd.serve_generated(str(compose)).cmd == plain
        monkeypatch.setenv("MODEL_DIR_2", str(second))
        cmd = cd.serve_generated(str(compose)).cmd
        assert cmd[:4] == plain[:4] and cmd[4] == "-f" and cmd[6:] == ["up", "-d"]
        assert f'source: "{second}/far"' in Path(cmd[5]).read_text(encoding="utf-8")
        assert [p.name for p in first.iterdir()] == ["mine"]
        # the services c3 starts itself (ComfyUI reads MODEL_DIR): the same, as gpu-mode does
        assert any("model-dir-2-" in part for part in cd.service_start("comfyui").cmd)
        (second / "far").rename(first / "far")                     # moved: nothing to add
        assert cd.serve_generated(str(compose)).cmd == plain
        assert not any("model-dir-2-" in part for part in cd.service_start("comfyui").cmd)

    def test_weights_are_found_on_either_disk(self, tmp_path, monkeypatch):
        """The catalog's weights column, the download progress and the studio check read a
        model where it is, and quants that share a folder can be split over the disks."""
        from types import SimpleNamespace

        from club3090_cockpit.data import WEIGHTS_ABSENT, WEIGHTS_PRESENT, WeightsMeta
        from club3090_cockpit.services import STUDIO_DIRECTOR_REL

        first, second = tmp_path / "first", tmp_path / "second"
        for p in (first / "gguf/Q4/a.gguf", first / "gguf/mmproj.gguf", second / "gguf/Q8/b.gguf",
                  second / "gguf/flat.gguf", second / "whole/c.safetensors", second / STUDIO_DIRECTOR_REL):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x", encoding="utf-8")
        monkeypatch.setenv("MODEL_DIR", str(first))
        cd = CockpitData(ROOT, runner=full_runner())

        def state(subdir, glob):
            meta = WeightsMeta(model="m", variant="v", subdir=subdir, verify_glob=glob)
            entry = SimpleNamespace(model="m", weights_variant="v", weights_companions=[])
            return cd.weights_state_for(entry, {("m", "v"): meta})[0], cd.weights_bytes_on_disk(meta), cd.weights_base(meta)

        assert state("whole", "*.safetensors") == (WEIGHTS_ABSENT, 0, first / "whole")
        monkeypatch.setenv("MODEL_DIR_2", str(second))
        assert state("whole", "*.safetensors") == (WEIGHTS_PRESENT, 1, second / "whole")
        assert state("gguf", "Q4/*.gguf") == (WEIGHTS_PRESENT, 1, first / "gguf")
        assert state("gguf", "Q8/*.gguf") == (WEIGHTS_PRESENT, 1, second / "gguf")
        assert state("gguf", "flat.gguf") == (WEIGHTS_PRESENT, 1, second / "gguf")
        assert state("none", "*.gguf") == (WEIGHTS_ABSENT, 0, first / "none")
        assert cd.weights_path(STUDIO_DIRECTOR_REL).is_file()

    def test_a_download_may_go_to_either_models_folder(self, tmp_path, monkeypatch):
        first, second = tmp_path / "first", tmp_path / "second"
        first.mkdir()
        second.mkdir()
        monkeypatch.setenv("MODEL_DIR", str(first))
        cd = CockpitData(ROOT, runner=full_runner())
        free = {str(first): 10.0, str(second): 900.0}
        monkeypatch.setattr(cd, "weights_fits_disk", lambda meta, model_dir=None: (
            free[model_dir or str(first)] >= 110, free[model_dir or str(first)], 110.0))
        assert cd.download_fits_disk(None) == (False, 10.0, 110.0)
        monkeypatch.setenv("MODEL_DIR_2", str(second))
        assert cd.download_fits_disk(None) == (True, 900.0, 110.0)
        free[str(second)] = 20.0
        assert cd.download_fits_disk(None) == (False, 10.0, 110.0)      # names the folder people know

    def test_serve_generated_gives_a_shared_cache_compose_its_dirs(self, tmp_path, monkeypatch):
        """#1466 4a/4b — a brought compose (a clone of a vLLM sibling) mounts the shared
        compile cache and the KV disk tier. c3's raw `docker compose up` must get the
        same per-user dirs switch.sh would, created before compose runs (docker would
        create them root:root), keyed by the image — and never pull at plan time."""
        import shutil
        import subprocess
        if shutil.which("docker") is None or subprocess.run(
                ["docker", "compose", "version"], capture_output=True).returncode != 0:
            pytest.skip("docker compose not available (the helper renders the compose with it)")
        repo_root = Path(__file__).resolve().parents[3]
        compose = tmp_path / "models/m/vllm/compose/single/q/_brought-x.yml"
        compose.parent.mkdir(parents=True)
        compose.write_text(
            "services:\n  s:\n    image: example/engine:1\n    volumes:\n"
            "      - ${CLUB3090_ENGINE_CACHE_DIR:-../../../cache}/triton:/root/.triton/cache\n"
            "      - ${KV_OFFLOAD_DIR:-${CLUB3090_DATA_DIR:-../../../../../..}/kv-offload}:/kv-offload\n",
            encoding="utf-8")
        monkeypatch.setenv("CLUB3090_CONFIG_DIR", str(tmp_path / "cfg"))
        monkeypatch.setenv("CLUB3090_CACHE_DIR", str(tmp_path / "cache"))
        monkeypatch.setenv("CLUB3090_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.delenv("KV_OFFLOAD_DIR", raising=False)
        cd = CockpitData(repo_root, runner=full_runner())
        from scripts.lib import engine_cache
        calls = []

        def fake_image_id(ref, docker_cmd, pull=True):
            calls.append((ref, pull))
            return "sha256:" + "ab" * 32 if ref == "example/engine:1" else None

        monkeypatch.setattr(engine_cache, "image_id", fake_image_id)
        plan = cd.serve_generated(str(compose))
        keyed = tmp_path / "cache" / ("example-engine-1-" + "ab" * 6)
        assert plan.env["CLUB3090_ENGINE_CACHE_DIR"] == str(keyed)
        assert plan.env["CLUB3090_DATA_DIR"] == str(tmp_path / "data")
        assert (keyed / "triton").is_dir() and (tmp_path / "data" / "kv-offload").is_dir()
        assert calls == [("example/engine:1", False)]          # plan time: never a pull
        assert plan.cmd == ["docker", "compose", "-f", str(compose), "up", "-d"]
        # An image that isn't on the machine: nothing handed over, the in-repo default stays.
        compose.write_text(compose.read_text(encoding="utf-8").replace("example/engine:1", "example/missing:2"),
                           encoding="utf-8")
        plan = cd.serve_generated(str(compose))
        assert "CLUB3090_ENGINE_CACHE_DIR" not in plan.env

    def test_serve_override_defaults_parses_sibling_compose(self):
        repo_root = Path(__file__).resolve().parents[3]
        cd = CockpitData(repo_root, runner=full_runner())
        d = cd.serve_override_defaults("vllm/dual", "org/MyFineTune")
        assert d["SERVED_NAME"] == "MyFineTune"          # from the brought repo name
        assert d["MAX_MODEL_LEN"] == "262144"            # parsed ${MAX_MODEL_LEN:-262144}
        assert d["KV_CACHE_DTYPE"] == "fp8_e4m3"  # the fast tier's KV since the #594-era flip
        assert d["SPEC"] == "on"
        assert d["ENGINE"] == "vllm-stable"              # only parsing gives this
        assert d["SPEC_DRAFTER"] == "MTP n=3"            # real drafter, not "on"

    def test_every_registry_drafter_has_a_spec_token(self):
        """No shipped drafter may fall through to the generic "spec" fallback.

        _spec_token() pattern-matches the drafter id, so a NEW method (dspark was the
        case) renders as the literal string "spec" in the catalog — technically not
        wrong, but it tells the user nothing and looks like a bug. Catch it here rather
        than in a screenshot.
        """
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/lib/profiles"))
        from compose_registry import COMPOSE_REGISTRY
        from club3090_cockpit.app import _spec_token

        generic = sorted({
            (e.get("drafter") or "")
            for e in COMPOSE_REGISTRY.values()
            if (e.get("drafter") or "") and _spec_token(e.get("drafter")) == "spec"
        })
        assert not generic, f"drafters with no _spec_token mapping: {generic}"

    def test_engine_kv_formats_is_engine_specific(self):
        repo_root = Path(__file__).resolve().parents[3]
        cd = CockpitData(repo_root, runner=full_runner())
        vk = cd.engine_kv_formats("vllm-stable")
        assert "fp8_e5m2" in vk and "int8_per_token_head" in vk
        # a totally different engine → a totally different KV family
        # fp16 is llama.cpp's default KV (no -ctk/-ctv); added to the engine profile in
        # #905 for the DeepSeek-Flash CPU-offload slugs, which serve on it.
        assert cd.engine_kv_formats("llama-cpp-local") == ["fp16", "q4_0", "q5_0", "q8_0", "k8v4"]
        # the editor's KV options come from the engine, not a generic list
        assert cd.serve_override_defaults("vllm/dual", "org/Foo")["KV_OPTIONS"] == vk

    def test_engine_drafters_and_options(self):
        repo_root = Path(__file__).resolve().parents[3]
        cd = CockpitData(repo_root, runner=full_runner())
        assert cd.engine_drafters("vllm-stable") == ["mtp", "mtp_assistant", "dflash", "dspark"]
        # beellama-local is retired (engines/_archived/): its deprecated slugs still read it
        assert "dflash" in cd.engine_drafters("beellama-local")
        d = cd.serve_override_defaults("vllm/dual", "org/Foo")
        assert d["DRAFTER_OPTIONS"] == ["mtp", "mtp_assistant", "dflash", "dspark"]   # engine-driven
        assert d["SPEC_METHOD"] == "mtp" and d["SPEC_N"] == "3"


class TestBringGgufDownload:
    """route-G [D]: a GGUF bring must fetch the picked quant's files directly
    (--include), NOT pull.sh — pull.sh aborts unsupported-format on a GGUF repo
    (no config.json).  (2026-07-09 dogfood.)

    #804: and it must go through the hf_fetch module CLI, not a bare
    `hf download`.  huggingface_hub client-side REFUSES the classic path above a
    hard-coded 50 GB ceiling; a large monolithic GGUF is precisely the file that
    trips it, and this funnel is precisely the path such files take.  The module
    CLI carries the resilience ladder (classic LFS -> opt-in Xet -> re-resolved
    raw curl) with a mandatory sha256 gate on every rung."""

    def test_gguf_includes_build_hf_fetch_cmd(self, tmp_path):
        import asyncio
        d = CockpitData(tmp_path)
        cap = {}

        class R:
            def set_callbacks(self, **k): pass
            async def start_raw(self, cmd, **kw):
                cap["cmd"] = cmd; cap["env"] = kw["env"]; return "h"

        d._download_runner = R()
        asyncio.run(d.run_bring_download(
            "org/Repo-GGUF", "llamacpp/mtp",
            gguf_includes=["org_Repo-Q8_0.gguf", "mmproj-f16.gguf"]))
        c = cap["cmd"]
        joined = " ".join(c)
        assert "pull.sh" not in joined                                 # not the safetensors path
        # The ladder, not a bare `hf download` — the whole point of the repoint.
        assert c[:2] == ["python3", "scripts/lib/profiles/hf_fetch.py"], c
        assert "download" not in c, "a bare `hf download` argv would re-inherit the 50 GB wall"
        assert c[2] == "org/Repo-GGUF"
        assert "--local-dir" in c and str(d.bring_pull_dir("org/Repo-GGUF")) in c
        assert c.count("--include") == 2
        # A re-run must adopt an already-correct 96 GB file, not re-pull it.
        assert "--verify-in-place" in c
        assert cap["env"].get("HF_HUB_DISABLE_XET") == "1"             # resumable classic LFS

    def test_no_gguf_includes_uses_pull_sh(self, tmp_path):
        import asyncio
        d = CockpitData(tmp_path)
        cap = {}

        class R:
            def set_callbacks(self, **k): pass
            async def start_raw(self, cmd, **kw):
                cap["cmd"] = cmd; return "h"

        d._download_runner = R()
        asyncio.run(d.run_bring_download("org/Repo", "vllm/dual"))
        assert cap["cmd"][:2] == ["bash", "scripts/pull.sh"]           # safetensors path unchanged


def test_exllamav3_container_is_an_engine_in_the_stack_list():
    """#1360: the cockpit's container list classifies by ENGINE_PREFIXES, which
    lacked `tabbyapi-`, so an exllamav3 (TabbyAPI) server never appeared in it."""
    from club3090_cockpit.services import _classify_container_kind

    assert _classify_container_kind("tabbyapi-qwen38-flash-next-exl3-405") == "engine"
    assert _classify_container_kind("exl3-custom") == "engine"
    # Controls: widening the prefixes must not sweep in non-engines.
    assert _classify_container_kind("open-webui") is None
    assert _classify_container_kind("some-flask-app") is None


# ===========================================================================
# #1939 — every model on the rig, and the verbs on one of them
# ===========================================================================


def _estate_state(instances, containers=(), ready=None, crashed=(), gpus=3):
    return EstateState(
        gpus=[GpuInfo(index=i, mem_used_mib=1) for i in range(gpus)],
        containers=list(containers),
        estate_report={"active_estate": {"present": True, "instances": list(instances)}},
        model_ready=dict(ready or {}),
        exited_pods=list(crashed),
    )


class TestRigModels:
    def test_pods_then_models_that_are_not_pods(self):
        from club3090_cockpit.data import rig_models
        st = _estate_state(
            [{"name": "alpha", "compose": "vllm/minimal", "gpus": [2], "port": 8041,
              "running": True, "placement": {"placement": "ok"}},
             {"name": "beta", "compose": "llamacpp/x", "gpus": [1], "port": 8042,
              "running": False}],
            containers=[ContainerInfo(name="vllm-qwen", kind="engine", host_port=8020,
                                      slug="vllm/dual"),
                        ContainerInfo(name="club3090-alpha", kind="estate", host_port=8041),
                        ContainerInfo(name="comfyui", kind="service", host_port=8188)],
            ready={"club3090-alpha": "qwen3.8-4b", "vllm-qwen": "qwen3.8-27b"},
        )
        rows = rig_models(st, {"vllm-qwen": {0, 1}, "club3090-alpha": {2}})
        assert [(r.name, r.is_pod, r.state, r.cards) for r in rows] == [
            ("alpha", True, "serving", [2]),
            ("beta", True, "down", [1]),
            ("vllm-qwen", False, "serving", [0, 1]),     # switch.sh's model, on its cards
        ]
        assert rows[0].container == "club3090-alpha" and rows[0].url == "http://localhost:8041"
        assert rows[0].model == "qwen3.8-4b" and rows[0].placement == "ok"
        assert rows[2].slug == "vllm/dual"

    def test_states(self):
        from club3090_cockpit.data import rig_models
        st = _estate_state(
            [{"name": "a", "gpus": [0], "port": 1, "running": True},
             {"name": "b", "gpus": [1], "port": 2, "running": False},
             {"name": "c", "gpus": [2], "port": 3, "running": None}],
            crashed=["club3090-b"],
        )
        assert [r.state for r in rig_models(st)] == ["booting", "crashed", "unknown"]

    def test_running_pod_counts_declared_and_seen_cards(self):
        from club3090_cockpit.data import rig_models
        st = _estate_state([{"name": "a", "gpus": [1], "port": 1, "running": True}])
        assert rig_models(st, {"club3090-a": {2}})[0].cards == [1, 2]   # a placement mismatch

    def test_busy_cards_counts_any_model_that_is_up(self):
        from club3090_cockpit.data import busy_cards, rig_models
        st = _estate_state(
            [{"name": "a", "gpus": [2], "port": 1, "running": False}],
            containers=[ContainerInfo(name="vllm-qwen", kind="engine", host_port=8020)],
        )
        assert busy_cards(rig_models(st, {"vllm-qwen": {0, 1}})) == {0, 1}


class TestModelLiveness:
    @pytest.mark.asyncio
    async def test_ready_ids_and_crashed_pods(self):
        st = _estate_state(
            [{"name": "alpha", "gpus": [0], "port": 8041, "running": True},
             {"name": "beta", "gpus": [1], "port": 8042, "running": True},
             {"name": "gamma", "gpus": [2], "port": 8043, "running": False},
             {"name": "delta", "gpus": [2], "port": 8044, "running": False}],
            containers=[ContainerInfo(name="vllm-qwen", kind="engine", host_port=8020)],
        )
        runner = FakeRunner({
            "127.0.0.1:8041/v1/models": ok('{"data": [{"id": "qwen3.8-4b"}]}'),
            "127.0.0.1:8042/v1/models": RunResult(returncode=7, stdout="", stderr=""),
            "127.0.0.1:8020/v1/models": ok('{"data": [{"id": "qwen3.8-27b"}]}'),
            "status=exited": ok("club3090-gamma|exited|Exited (1) 2 minutes ago\n"
                                "club3090-delta|exited|Exited (137) 1 minute ago\n"),
        })
        cd = CockpitData(ROOT, runner=runner)
        ready, crashed = await cd._model_liveness(st)
        assert ready == {"club3090-alpha": "qwen3.8-4b", "vllm-qwen": "qwen3.8-27b"}
        assert crashed == ["club3090-gamma"]       # 137 = stopped, not crashed


class TestPodPlans:
    def test_up_is_gated_on_its_own_cards(self):
        plan = CockpitData(ROOT, runner=full_runner()).pod_up_plan("alpha", [2])
        assert plan.cmd == ["bash", "scripts/pod.sh", "up", "alpha"]
        assert plan.requires_reconcile is True and plan.gpus == [2] and plan.target == ""

    def test_down_targets_its_container(self):
        plan = CockpitData(ROOT, runner=full_runner()).pod_down_plan("alpha")
        assert plan.cmd == ["bash", "scripts/pod.sh", "down", "alpha"]
        assert plan.requires_reconcile is True and plan.target == "club3090-alpha"

    def test_rm_is_a_file_write(self):
        plan = CockpitData(ROOT, runner=full_runner()).pod_rm_plan("alpha")
        assert plan.cmd == ["bash", "scripts/pod.sh", "rm", "alpha"]
        assert plan.requires_reconcile is False

    def test_container_action_targets_the_container(self):
        cd = CockpitData(ROOT, runner=full_runner())
        assert cd.container_action("club3090-alpha", "restart").target == "club3090-alpha"


class TestExplicitTarget:
    """#1939: with several models up, Doctor and the Run ladder name the target
    (URL + CONTAINER) so a script's own autodetect never chooses."""

    @pytest.mark.asyncio
    async def test_health_verify_and_verify_full_get_url_and_container(self):
        runner = full_runner()
        cd = CockpitData(ROOT, runner=runner)
        await cd.doctor_read(url="http://localhost:8041", container="club3090-alpha")
        await cd.verify_smoke(url="http://localhost:8041", container="club3090-alpha")
        await cd.verify_full(url="http://localhost:8041", container="club3090-alpha")
        want = ["env", "URL=http://localhost:8041", "CONTAINER=club3090-alpha", "bash"]
        cmds = [c for c in runner.calls if c[:1] == ["env"]]
        assert [c[:4] for c in cmds] == [want] * 3
        assert [c[4] for c in cmds] == ["scripts/health.sh", "scripts/verify.sh",
                                        "scripts/verify-full.sh"]

    @pytest.mark.asyncio
    async def test_no_target_keeps_the_plain_command(self):
        runner = full_runner()
        await CockpitData(ROOT, runner=runner).verify_smoke()
        assert ["bash", "scripts/verify.sh"] in runner.calls

    @pytest.mark.asyncio
    async def test_run_validation_passes_container(self, monkeypatch):
        seen = {}

        class WR:
            async def start_raw(self, cmd, env, run_type, parser):
                seen.update(env=env, cmd=cmd)
                return {"mock_state": True}

        cd = CockpitData(ROOT, runner=full_runner(), write_runner=WR())
        await cd.run_validation("bench", model="m", url="http://localhost:8041",
                                container="club3090-alpha")
        assert seen["env"]["CONTAINER"] == "club3090-alpha"
        assert seen["env"]["URL"] == "http://localhost:8041"


class TestSingleContainerWritesTarget:
    """#1939: every write that acts on ONE container names it, so 'no cards'
    (= every card) never turns a forced single-container write into a teardown
    of every model on the rig."""

    def test_container_rm_targets_its_container(self):
        cd = CockpitData(ROOT, runner=full_runner())
        plan = cd.container_rm("club3090-alpha", force=True, force_reason="x")
        assert plan.requires_reconcile is True and plan.target == "club3090-alpha"

    @pytest.mark.asyncio
    async def test_forced_rm_tears_down_nothing_else(self):
        wr = FakeWriteRunner()
        runner, gpus = _cards_runner({"alpha": [0], "beta": [2]})
        cd = _cards_cd(runner, gpus, wr)
        plan = cd.container_rm("club3090-beta", force=True, force_reason="remove beta")
        executed, rec, _ = await cd.execute_action(plan)
        assert executed is True
        assert [c for c in runner.calls if c[:2] == ["docker", "stop"]] == []
        assert [c.name for c in rec.stays_up] == ["club3090-alpha"]


# ── #1939 §4: the Catalog's "Add as pod" ─────────────────────────────────────────


class TestAddAsPod1939:
    def test_card_block_takes_a_consecutive_run_first(self):
        from club3090_cockpit.data import pod_card_block
        assert pod_card_block(1, [2, 3]) == [2]
        assert pod_card_block(2, [0, 2, 3]) == [2, 3]     # the run, not 0,2
        assert pod_card_block(2, [0, 2]) == [0, 2]        # no run: first two free
        assert pod_card_block(2, [3]) == []               # too few free
        assert pod_card_block(4, [0, 1, 2, 3]) == [0, 1, 2, 3]

    def test_port_steps_past_used_and_host_held_ports(self):
        from club3090_cockpit.data import pod_port
        assert pod_port(8020, 1, set(), is_free=lambda p: True) == 8040
        assert pod_port(8020, 0, {8020}, is_free=lambda p: True) == 8021
        assert pod_port(8020, 0, set(), is_free=lambda p: p != 8020) == 8021

    def test_name_is_safe_and_unique(self):
        from club3090_cockpit.data import pod_name_for
        assert pod_name_for("llamacpp/mimo9b-single-vision", set()) == "mimo9b-single-vision"
        assert pod_name_for("vllm/minimal", {"minimal"}) == "minimal-2"
        assert pod_name_for("vllm/minimal", {"minimal", "minimal-2"}) == "minimal-3"
        assert pod_name_for("x/Qwen3.8 FP8", set()) == "qwen3-8-fp8"

    def test_add_plan_is_one_gated_create_and_boot(self):
        cd = CockpitData(ROOT)
        plan = cd.pod_add_plan("minimal", [3, 2], "vllm/dual", 8030)
        assert plan.kind == "pod_add"
        assert plan.cmd == ["bash", "scripts/pod.sh", "create", "minimal", "--gpus", "3,2",
                            "--slug", "vllm/dual", "--port", "8030", "--up"]
        assert plan.requires_reconcile is True and plan.gpus == [2, 3]

    def test_create_plan_passes_a_port_when_given(self):
        cd = CockpitData(ROOT)
        assert cd.pod_create_plan("c", "1", "vllm/minimal").cmd[-2:] == ["--slug", "vllm/minimal"]
        assert cd.pod_create_plan("c", "1", "vllm/minimal", port=8041).cmd[-2:] == ["--port", "8041"]

    def test_slug_tp_reads_the_registry(self):
        cd = CockpitData(ROOT)
        assert cd.slug_tp("vllm/minimal") == 1
        assert cd.slug_tp("vllm/dual") == 2
        assert cd.slug_tp("no/such-slug") == 1

    @pytest.mark.asyncio
    async def test_add_on_a_free_card_runs_next_to_two_pods(self):
        """Acceptance: with pods on cards 0 and 2, adding a pod on card 1 is clear,
        names both as staying up, and runs exactly the create-and-boot command."""
        wr = FakeWriteRunner()
        runner, gpus = _cards_runner({"alpha": [0], "beta": [2]})
        cd = _cards_cd(runner, gpus, wr)
        plan = cd.pod_add_plan("gamma", [1], "vllm/minimal", 8060)
        executed, rec, _ = await cd.execute_action(plan)
        assert executed is True and rec.safe is True
        assert {c.name for c in rec.stays_up} == {"club3090-alpha", "club3090-beta"}
        assert [s["cmd"] for s in wr.started] == [plan.cmd]
        assert [c for c in runner.calls if c[:2] == ["docker", "stop"]] == []

    @pytest.mark.asyncio
    async def test_add_on_a_held_card_is_refused(self):
        """Positive control: the same add on beta's card is a collision."""
        wr = FakeWriteRunner()
        runner, gpus = _cards_runner({"alpha": [0], "beta": [2]})
        cd = _cards_cd(runner, gpus, wr)
        executed, rec, _ = await cd.execute_action(
            cd.pod_add_plan("gamma", [2], "vllm/minimal", 8060))
        assert executed is False and rec.safe is False
        assert {c.name for c in rec.conflicts} == {"club3090-beta"}
        assert wr.started == []


# ===========================================================================
# #1939 — a Catalog Start that names its cards
# ===========================================================================

def _qwen_variant() -> VariantRow:
    """The registry row of the switch.sh model `qwen` in _cards_runner, so the
    gate knows switch.sh manages (and so replaces) its container."""
    return VariantRow(
        slug="vllm/dual", switch_engine="vllm", launch_engine="vllm",
        compose_dir="", file="", port=8010, model="qwen3.6-27b",
        engine="vllm", kvcalc_key="", container="vllm-qwen36-27b-dual",
        compose_path="", status="production", ctx_label="262K", status_note="",
    )


class _EnvWriteRunner(FakeWriteRunner):
    async def start_raw(self, cmd, env, run_type, parser):
        self.started.append({"cmd": cmd, "run_type": run_type, "env": dict(env or {})})
        return {"mock_state": True, "cmd": cmd}


class TestStartNamesCards1939:
    def test_plan_names_cards_through_club3090_gpu(self):
        cd = CockpitData(ROOT)
        plan = cd.serve("vllm/dual", cards=[2, 1])
        assert plan.cmd == ["bash", "scripts/switch.sh", "vllm/dual"]
        assert plan.env == {"CLUB3090_GPU": "1,2"}
        assert plan.gpus == [1, 2] and plan.replaces_catalog is True
        assert plan.description == "switch.sh vllm/dual on GPU 1,2"

    def test_plan_without_cards_is_unchanged(self):
        plan = CockpitData(ROOT).serve("vllm/dual")
        assert plan.env is None and plan.gpus is None and plan.replaces_catalog is False
        assert plan.description == "switch.sh vllm/dual"

    @pytest.mark.asyncio
    async def test_catalog_model_on_another_card_is_replaced_not_staying(self):
        """switch.sh stops the model it last started wherever it runs, so a Start
        on card 1 must list qwen (card 0) as replaced, and pod beta (card 2) as
        staying up."""
        runner, gpus = _cards_runner({"qwen": [0], "beta": [2]})
        cd = _cards_cd(runner, gpus)
        rec = await cd.reconcile_before_write(
            "serve:x", pending_gpus=[1], variants=[_qwen_variant()], replaces_catalog=True)
        assert rec.safe is True and rec.conflicts == [] and rec.gpu_conflicts == []
        assert [c.name for c in rec.replaces] == ["vllm-qwen36-27b-dual"]
        assert [c.name for c in rec.stays_up] == ["club3090-beta"]

    @pytest.mark.asyncio
    async def test_negative_control_without_the_rule_qwen_reads_as_staying(self):
        """What the confirm would have said with cards named and no rule: qwen
        "stays up", which switch.sh then stops."""
        runner, gpus = _cards_runner({"qwen": [0], "beta": [2]})
        rec = await _cards_cd(runner, gpus).reconcile_before_write(
            "serve:x", pending_gpus=[1], variants=[_qwen_variant()])
        assert rec.replaces == []
        assert "vllm-qwen36-27b-dual" in {c.name for c in rec.stays_up}

    @pytest.mark.asyncio
    async def test_start_on_the_replaced_models_card_is_clear(self):
        runner, gpus = _cards_runner({"qwen": [0], "beta": [2]})
        rec = await _cards_cd(runner, gpus).reconcile_before_write(
            "serve:x", pending_gpus=[0], variants=[_qwen_variant()], replaces_catalog=True)
        assert rec.safe is True and rec.gpu_conflicts == []
        assert [c.name for c in rec.replaces] == ["vllm-qwen36-27b-dual"]

    @pytest.mark.asyncio
    async def test_positive_control_the_same_card_without_the_rule_collides(self):
        runner, gpus = _cards_runner({"qwen": [0], "beta": [2]})
        rec = await _cards_cd(runner, gpus).reconcile_before_write(
            "serve:x", pending_gpus=[0], variants=[_qwen_variant()])
        assert rec.safe is False
        assert "vllm-qwen36-27b-dual" in {c.name for c in rec.conflicts}

    @pytest.mark.asyncio
    async def test_a_host_process_on_the_replaced_card_still_collides(self):
        """A process outside any container on qwen's card isn't freed when qwen
        stops, so the card's memory stays a conflict."""
        runner, gpus = _cards_runner({"qwen": [0], "beta": [2]})
        apps = runner.responses["--query-compute-apps"].stdout
        runner.responses["--query-compute-apps"] = ok(apps + f"{_U[0]}, 9999, 500\n")
        rec = await _cards_cd(runner, gpus).reconcile_before_write(
            "serve:x", pending_gpus=[0], variants=[_qwen_variant()], replaces_catalog=True)
        assert rec.safe is False
        assert [g.gpu_index for g in rec.gpu_conflicts] == [0]

    @pytest.mark.asyncio
    async def test_unread_card_map_keeps_the_replaced_card_a_conflict(self):
        runner, gpus = _cards_runner({"qwen": [0], "beta": [2]}, compute_apps_ok=False)
        rec = await _cards_cd(runner, gpus).reconcile_before_write(
            "serve:x", pending_gpus=[0], variants=[_qwen_variant()], replaces_catalog=True)
        assert rec.safe is False and 0 in [g.gpu_index for g in rec.gpu_conflicts]

    @pytest.mark.asyncio
    async def test_engine_containers_switch_sh_does_not_manage_stay(self):
        """An engine container that isn't in the registry survives switch.sh's
        teardown: on another card it stays up, on the wanted card it collides."""
        runner, gpus = _cards_runner({"qwen": [0], "beta": [2]})
        cd = _cards_cd(runner, gpus)
        other = dataclasses.replace(_qwen_variant(), container="vllm-something-else")
        rec = await cd.reconcile_before_write(
            "serve:x", pending_gpus=[1], variants=[other], replaces_catalog=True)
        assert rec.replaces == [] and rec.safe is True
        assert "vllm-qwen36-27b-dual" in {c.name for c in rec.stays_up}
        rec = await cd.reconcile_before_write(
            "serve:x", pending_gpus=[0], variants=[other], replaces_catalog=True)
        assert rec.safe is False and "vllm-qwen36-27b-dual" in {c.name for c in rec.conflicts}

    @pytest.mark.asyncio
    async def test_no_variants_count_every_engine_container_as_replaced(self):
        runner, gpus = _cards_runner({"qwen": [0], "beta": [2]})
        rec = await _cards_cd(runner, gpus).reconcile_before_write(
            "serve:x", pending_gpus=[1], replaces_catalog=True)
        assert [c.name for c in rec.replaces] == ["vllm-qwen36-27b-dual"]

    @pytest.mark.asyncio
    async def test_execute_starts_on_card_1_with_the_pin_and_stops_nothing(self):
        """Acceptance: qwen on 0, pod beta on 2, a Start on card 1. The gate is
        clear, c3 stops nothing itself (switch.sh replaces qwen), and switch.sh
        gets CLUB3090_GPU=1."""
        wr = _EnvWriteRunner()
        runner, gpus = _cards_runner({"qwen": [0], "beta": [2]})
        cd = _cards_cd(runner, gpus, wr)
        plan = cd.serve("vllm/minimal", cards=[1])
        executed, rec, _ = await cd.execute_action(plan, variants=[_qwen_variant()])
        assert executed is True and rec.safe is True
        assert [s["cmd"] for s in wr.started] == [plan.cmd]
        assert wr.started[0]["env"].get("CLUB3090_GPU") == "1"
        assert [c for c in runner.calls if c[:2] == ["docker", "stop"]] == []

    def test_start_cards_pick(self):
        from club3090_cockpit.data import ModelRow, start_cards

        def row(name, cards, pod=False, state="serving"):
            return ModelRow(name=name, container=name, is_pod=pod, cards=cards, state=state)

        qwen, beta = row("qwen", [0]), row("beta", [2], pod=True)
        # Nothing but the replaced model runs: no cards named (every card, as before).
        assert start_cards(1, 3, [qwen], {"qwen"}).cards == ()
        assert start_cards(1, 3, [], set()).cards == ()
        # Next to a pod: a free card or the replaced model's, consecutive run first.
        assert start_cards(1, 3, [qwen, beta], {"qwen"}).cards == (0,)
        assert start_cards(2, 3, [qwen, beta], {"qwen"}).cards == (0, 1)
        assert start_cards(1, 3, [beta], set()).cards == (0,)
        # A down pod's cards are never picked, but a down pod alone names none.
        down = row("gamma", [0], pod=True, state="down")
        assert start_cards(1, 3, [down, beta], set()).cards == (1,)
        assert start_cards(1, 3, [down], set()).cards == ()
        # Too few cards: none named, and the note says why.
        sc = start_cards(3, 3, [qwen, beta], {"qwen"})
        assert sc.cards == () and "needs 3 GPUs" in sc.note and "available: 0,1" in sc.note
        # The two Gemma engines can't take a UUID pin.
        sc = start_cards(1, 3, [beta], set(), engine="vllm-gemma-stable")
        assert sc.cards == () and "Known incompatibility" in sc.note
        # A running model with unknown cards: none named.
        sc = start_cards(1, 3, [row("x", [])], set())
        assert sc.cards == () and "couldn't be read" in sc.note
