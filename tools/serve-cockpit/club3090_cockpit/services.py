"""Cockpit service layer — the data/service API the panes call.

Wraps the Phase-2 ``--json`` contracts + the shared-core detect into a clean,
dependency-injectable Python API.  Panes (and the Wire step) call ``CockpitData``
methods; tests construct it with a ``FakeRunner`` so no subprocess / GPU / docker
is ever touched.

Contracts wrapped (all READ-only, safe to call live):
  - ``scripts/lib/registry-emit.sh --json``           → load_catalog / containers
  - ``scripts/switch.sh --explain <slug> --json``      → explain / fit + measurement join
  - ``tools/kv-calc.py --fit <slug> --card <c> --json``→ fit
  - ``scripts/pull.sh <repo> --profile-like <k> --dry-run --json`` → byo_check
  - ``scripts/lib/profiles/estate_cli.py report-state --json`` → estate_state
  - ``scripts/gpu-mode.sh --list-modes --json``        → estate_state (scene catalog)
  - ``scripts/health.sh`` (text)                       → estate_state (Doctor read)
  - core ``detect_endpoint`` / ``get_gpu_info``        → estate_state / containers / reconcile
  - ``scripts/lib/launch_settings.py`` (in-process)     → launch_settings (the form's rows)
    + ``docker ps`` / ``docker inspect`` (knob env only) → what a running container got

WRITES (serve / scene_switch / estate_down / container_action) are WIRED as ``ActionPlan`` builders + an ``execute_action``
that streams via the core SubprocessRunner.  In this phase they are NEVER run
live; tests mock execution.  ``execute_action`` always re-runs the reconcile
gate first and refuses if unsafe (unless an explicit, reasoned force override
is supplied).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Awaitable, Callable, Optional, Protocol

from club3090_tui_core.detect import (
    GpuInfo,
    ServingTarget,
    detect_endpoint as core_detect_endpoint,
    get_gpu_info as core_get_gpu_info,
    match_target_to_registry,
)
from club3090_tui_core.engine_auth import get_with_engine_key
from club3090_tui_core.registry import VariantRow, parse_variant_rows
from club3090_tui_core.runner import CoreRunState, SubprocessRunner

from . import launch_settings_store as _launch
from . import settings_store as _settings
from . import steering_store as _steering
from .data import (
    ActionPlan,
    ArtifactInventory,
    BenchRow,
    ByoResult,
    CatalogEntry,
    ContainerInfo,
    ContainerTop,
    DiskUsage,
    DoctorRead,
    DoctorReport,
    EstateDiagnose,
    EstateState,
    EstateTelemetry,
    EvaluateHandoff,
    EvidenceReport,
    EvidenceTag,
    FitVerdict,
    GATE_STEPS,
    GpuCompApp,
    GpuConflict,
    KvOption,
    LocalMeasured,
    Measurement,
    MeasuredNumbers,
    MeasureVsBar,
    OptimizerReport,
    PowerCapState,
    ProfileTriage,
    PromoteScaffold,
    RamUsage,
    ReconcileResult,
    Scene,
    SceneServiceState,
    ServedProbe,
    StudioModel,
    VerifyFull,
    VerifySmoke,
    WEIGHTS_ABSENT,
    WEIGHTS_PARTIAL,
    WEIGHTS_PRESENT,
    WEIGHTS_UNKNOWN,
    WeightsMeta,
    _bench_row_matches,
    _canon_engine_family,
    _canon_model_key,
    _measure_verdict,
    attribute_gpu_apps,
    bench_row_from_corpus_record,
    bench_rows_from_benchmarks_md,
    compute_promote_scaffold,
    rebase_spec_to_core,
    measured_from_internal_json,
    measured_from_report_md,
    parse_compute_apps,
    parse_df_output,
    parse_docker_ps_id_names,
    parse_docker_top,
    parse_health_text,
    parse_meminfo,
    parse_power_cap_status,
    parse_profile_triage,
    parse_verify_full,
    parse_verify_smoke,
)

# ── Local card name (this rig) ──────────────────────────────────────────────────

# The locally-detected per-card name used for fit joins.  RTX 3090 is the rig
# default; ``CockpitData(card=...)`` overrides it.  Detection from nvidia-smi is
# done lazily in ``detect_local_card`` so headless tests never shell out.
DEFAULT_CARD = "rtx-3090"

# The default WEIGHTS ROOT — the dir that DIRECTLY holds the model subdirs
# (``<root>/<subdir>``), the SAME convention setup.sh uses for ``${MODEL_DIR}``
# (NO extra ``huggingface`` segment appended by us).  On this rig that's
# ``/mnt/models/huggingface`` (``/mnt/models`` is the volume; ``/mnt/models/gguf``
# is a back-compat symlink → ``huggingface``).  Resolution prefers the club-3090
# settings (MODEL_DIR, the value setup.sh / switch.sh read) over this default —
# see weights_model_dir.
# SAFE to surface (it's the model dir, not a secret).
MODEL_DIR = "/mnt/models/huggingface"

# The studio director GGUF, relative to the weights root (weights_model_dir) — its
# presence (+ the comfyui-local image) is the "studio is set up" signal.  Kept in
# lock-step with setup-image-studio.sh's download + gpu-mode's preflight_studio_models.
STUDIO_DIRECTOR_REL = (
    "qwen3.5-4b-gguf/hauhaucs-uncensored-q4km/"
    "Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf"
)

# The ComfyUI models tree — image/video/audio checkpoints live here (alongside the
# HF weights root that holds the director).  On this rig /mnt/models/comfyui/models.
# Env COMFYUI_MODELS_DIR overrides (the same var gpu-mode + the download scripts honour).
COMFYUI_MODELS_DIR = "/mnt/models/comfyui/models"

# ── ai-studio model manifest — loaded from the SHARED SoT ──────────────────────────
# scripts/lib/studio-models.tsv is read by BOTH c3 (here) AND gpu-mode's
# preflight_studio_models, so "what ai-studio needs" is defined once (no canary drift).
# Loaded relative to the repo this code ships in (__file__) — the manifest is code data;
# only the model ROOTS (weights vs comfy) are per-rig (resolved at call time).  Roster
# note: the uncensored picks (Krea / Z-Image / Wan) get appended in the TSV after the
# bake-off — the detection/progress machinery here is roster-independent.
STUDIO_MANIFEST_REL = "scripts/lib/studio-models.tsv"


def _load_studio_models() -> "list[StudioModel]":
    tsv = Path(__file__).resolve().parents[3] / STUDIO_MANIFEST_REL
    models: list[StudioModel] = []
    try:
        text = tsv.read_text()
    except OSError:
        return models  # defensive — manifest absent (e.g. non-editable install)
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 6:
            continue
        modality, label, root, rel_path, size_s, installer = (p.strip() for p in parts[:6])
        try:
            size = float(size_s)
        except ValueError:
            size = 0.0
        models.append(StudioModel(modality, label, root, rel_path, size, installer))
    return models


STUDIO_MODELS = _load_studio_models()

# Premium-voice (Step-Audio-EditX) container + its GPU need — for the GPU1 video⊕voice
# mutex guard: voice is ~14 GB on GPU1, and the 22B video DiT donor is the OTHER GPU1
# tenant, so they're mutually exclusive (§ ai-studio-consolidation-design).
STUDIO_VOICE_CONTAINER = "studio-step-voice"
STUDIO_VOICE_GPU_NEED_MIB = 14000

# The director container — placement-aware (STUDIO_DIRECTOR_DEVICE); a Containers-pane
# start must honor that knob, not the GPU0 compose default. See director_compose_env.
STUDIO_DIRECTOR_CONTAINER = "studio-director"

# `docker compose --env-file <this>` in a plan's cmd stands for the resolved
# club-3090 settings (club-3090#1466). A plan is built when it is shown and may
# never run, so the file is written only when the command starts
# (_start_raw_logged): a 0600 temp file from the loader, removed when the run
# ends — or the flag is dropped when nothing is configured, as gpu-mode.sh does.
SETTINGS_ENV_FILE = "<club-3090-settings>"
# `env CLUB3090_LITELLM_ROUTE_KEYS=<this>` before the gateway's compose stands for a
# 0600 file of the keys this rig's own gateway routes use (scripts/lib/litellm_local.py:
# only those, not all of secrets.env). Written when the command starts and removed
# when it ends, like SETTINGS_ENV_FILE; dropped when no route needs a saved key.
ROUTE_KEYS_VAR = "CLUB3090_LITELLM_ROUTE_KEYS"
ROUTE_KEYS_FILE = "<club-3090-gateway-route-keys>"

# Nested studio sidecars: container-name → services/studio/<subdir> basename. The
# container suffix usually equals the subdir, EXCEPT the director (container
# 'studio-director' lives in 'enhancer/'). Single SoT for BOTH resolving the nested
# compose project AND enumerating a STOPPED sidecar in the Containers tab — gpu-mode
# runs these from services/studio/<sub>/, so project == <sub> keeps the two in sync.
STUDIO_SIDECARS = {
    "studio-director": "enhancer",
    "studio-gallery": "gallery",
    "studio-image-shim": "image-shim",
    "studio-orchestrator": "orchestrator",
    "studio-step-voice": "step-voice",
    "studio-tts": "tts",
}


# ── Subprocess runner protocol (dependency injection seam) ───────────────────────


class RunResult:
    """Result of a read-only subprocess call."""

    def __init__(self, returncode: int, stdout: str, stderr: str, timed_out: bool = False):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.timed_out = timed_out

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out


class Runner(Protocol):
    """Async subprocess seam.  Real impl shells out; fake impl returns canned
    output keyed on the command.  All READ contracts go through ``run``."""

    async def run(
        self, cmd: list[str], *, cwd: str, timeout: float = 30.0
    ) -> RunResult: ...


async def _reap(proc: Any) -> None:
    """Kill and await a subprocess so its transport is closed while the loop lives.

    Idempotent and never raises: called from exception paths, where a second
    failure would mask the original one. A process that already exited raises
    ProcessLookupError from kill() -- that is the success case, not an error.
    """
    if proc is None:
        return
    try:
        if proc.returncode is None:
            proc.kill()
    except (ProcessLookupError, AttributeError):
        pass
    except Exception:
        pass
    try:
        await proc.wait()
    except Exception:
        pass


class RealRunner:
    """Production runner — actually shells out (READ contracts only)."""

    def __init__(self, *, logging_enabled: bool = False):
        self.logging_enabled = logging_enabled

    async def run(
        self, cmd: list[str], *, cwd: str, timeout: float = 30.0
    ) -> RunResult:
        log = ReadLog(cmd) if self.logging_enabled else None
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=cwd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            result = RunResult(
                returncode=proc.returncode if proc.returncode is not None else -1,
                stdout=out.decode("utf-8", errors="replace"),
                stderr=err.decode("utf-8", errors="replace"),
            )
        except asyncio.TimeoutError:
            # `wait_for` cancels communicate() but does NOT touch the CHILD. Without
            # reaping it here the process keeps running and its transport stays
            # alive; when `proc` is later GC'd -- at interpreter shutdown, AFTER the
            # loop is closed -- BaseSubprocessTransport.__del__ calls loop.call_soon
            # and raises "RuntimeError: Event loop is closed" as an ignored exception
            # on quit. One orphan per timed-out probe, across 26 call sites.
            await _reap(proc)
            result = RunResult(returncode=-1, stdout="", stderr="timeout", timed_out=True)
        except FileNotFoundError as exc:
            result = RunResult(returncode=127, stdout="", stderr=str(exc))
        except Exception as exc:  # pragma: no cover - defensive
            # Same reasoning as the timeout arm: if the failure happened after the
            # child was spawned, it must still be reaped.
            await _reap(locals().get("proc"))
            result = RunResult(returncode=-1, stdout="", stderr=str(exc))
        if log is not None:
            log.complete_result(result)
        return result


# Detect seam: async callables matching the core signatures.
# Takes an optional ``variants=`` registry-rows kwarg (#1219: detection is
# registry-first), so an injected double MUST accept it — swallowing a TypeError
# here to retry without it would mask a genuine detect failure, and this callable
# feeds the fail-closed dual-writer gate where "I could not detect" must mean
# UNSAFE, never "nothing running".
DetectEndpointFn = Callable[..., Awaitable[ServingTarget]]
GetGpuInfoFn = Callable[[], Awaitable[list[GpuInfo]]]
# A7: probe the live engine for its ACTUAL running config (ctx + image).  Takes
# the detected ServingTarget (for url / container) and returns a ServedProbe.
ProbeServedFn = Callable[[Any], Awaitable["ServedProbe"]]


# ── The service class ───────────────────────────────────────────────────────────


class RunLog:
    """Persistent subprocess log — ``<config>/logs/c3-<category>-<ts>-<kind>.log``.

    Best-effort everywhere — a failed write must never break the underlying
    action.  The child ENV is never logged (it carries HF_TOKEN); the argv is
    safe to log.  ``DownloadLog`` below keeps the #793 always-on behavior while
    general runs are constructed only when the master logging switch is on.
    """

    KEEP = 30  # newest logs retained; older pruned at construction
    LOG_SUCCESS_OUTPUT = True

    def __init__(self, kind: str, cmd: list[str], *, category: str = "run"):
        self.path: Optional[Path] = None
        self._fh = None
        self.category = category
        try:
            base = os.environ.get("C3_CONFIG_DIR")
            d = (Path(base) if base else Path.home() / ".config" / "club-3090") / "logs"
            d.mkdir(parents=True, exist_ok=True)
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", kind).strip("-") or category
            self.path = d / f"c3-{category}-{ts}-{slug}.log"
            self._fh = self.path.open("a", encoding="utf-8")
            self._fh.write(f"# c3 {category} log · kind={kind} · started {ts}\n")
            self._fh.write(f"# cmd: {' '.join(map(str, cmd))}\n")
            self._fh.flush()
            self._prune(d)
        except OSError:
            self.path = None
            self._fh = None

    def _prune(self, d: Path) -> None:
        try:
            logs = sorted(
                d.glob(f"c3-{self.category}-*.log"),
                key=lambda p: p.stat().st_mtime,
            )
            for old in logs[: max(0, len(logs) - self.KEEP)]:
                old.unlink(missing_ok=True)
        except OSError:
            pass

    def line(self, s: str) -> None:
        if self._fh is None:
            return
        try:
            self._fh.write(s.rstrip("\n") + "\n")
            self._fh.flush()
        except (OSError, ValueError):
            self._fh = None

    def complete(self, state) -> None:
        """Footer from the run state (also fired by the runner's on_complete)."""
        if self._fh is None:
            return
        try:
            err = getattr(state, "error", "") or ""
            self._fh.write(
                f"# done · exit={getattr(state, 'exit_code', None)} · "
                f"verdict={getattr(state, 'verdict', '')}"
                + (f" · error={err}" if err else "")
                + "\n"
            )
            self._fh.close()
        except (OSError, ValueError):
            pass
        self._fh = None

    def complete_result(self, result: RunResult) -> None:
        """Footer for a read runner, with noisy output only when it is useful."""
        if self._fh is None:
            return
        stdout = result.stdout or ""
        stderr = result.stderr or ""
        parseable_json = False
        if self.LOG_SUCCESS_OUTPUT and result.ok and stdout.strip():
            try:
                json.loads(stdout)
                parseable_json = True
            except (TypeError, ValueError):
                pass
        try:
            nonparseable_output = bool(stderr.strip()) or bool(
                stdout.strip() and not parseable_json
            )
            if not result.ok or (self.LOG_SUCCESS_OUTPUT and nonparseable_output):
                if stdout:
                    self._fh.write("# stdout\n")
                    self._fh.write(stdout.rstrip("\n") + "\n")
                if stderr:
                    self._fh.write("# stderr\n")
                    self._fh.write(stderr.rstrip("\n") + "\n")
            self._fh.write(
                f"# done · exit={result.returncode} · "
                f"verdict={'passed' if result.ok else 'failed'}"
                + (" · error=timeout" if result.timed_out else "")
                + "\n"
            )
            self._fh.close()
        except (OSError, ValueError):
            pass
        self._fh = None


class ReadLog(RunLog):
    """High-churn read record pool, isolated from actionable write logs.

    Healthy poll bodies are intentionally omitted: argv + exit status retain
    the audit record without repeatedly dumping df/meminfo/nvidia-smi output.
    Failures still include stdout/stderr through ``RunLog.complete_result``.
    """

    KEEP = 100
    LOG_SUCCESS_OUTPUT = False

    def __init__(self, cmd: list[str]):
        super().__init__("read", cmd, category="read")


class DownloadLog(RunLog):
    """Always-on #793 download log; intentionally outside the master switch."""

    KEEP = 30

    def __init__(self, kind: str, cmd: list[str]):
        super().__init__(kind, cmd, category="download")


class CockpitData:
    """Clean, dependency-injectable data/service API for the cockpit panes.

    Injectable seams (all default to the real implementations):
      - ``runner``            : Runner  — read-only subprocess calls
      - ``detect_endpoint_fn``: core detect_endpoint (running container probe)
      - ``get_gpu_info_fn``   : core get_gpu_info (nvidia-smi)
      - ``write_runner``      : SubprocessRunner — streams WRITE actions (never
                                executed in tests / this phase)
    """

    def __init__(
        self,
        repo_root: Path,
        *,
        card: str = DEFAULT_CARD,
        runner: Optional[Runner] = None,
        detect_endpoint_fn: Optional[DetectEndpointFn] = None,
        get_gpu_info_fn: Optional[GetGpuInfoFn] = None,
        probe_served_fn: Optional[ProbeServedFn] = None,
        write_runner: Optional[SubprocessRunner] = None,
        download_runner: Optional[SubprocessRunner] = None,
    ):
        self.repo_root = Path(repo_root)
        # Make the repo's `scripts` package importable process-wide: c3 runs from
        # tools/serve-cockpit/, so the repo root ISN'T on sys.path, yet the emit
        # paths do `from scripts.lib.profiles.compose_registry import …`.  Without
        # this the ② Serve route-G/route-C emit dies with "No module named
        # 'scripts'" (and fit-check's topology detection silently degrades).
        # 2026-07-09 dogfood — previously only one call site guarded this.
        import sys as _sys
        # ⚠️ Only insert roots that actually provide the module tree:
        # scripts/lib/profiles is a REGULAR package (__init__.py), so the first
        # sys.path entry containing it pins resolution exclusively. Inserting a
        # tmp fixture root shadows the real tree and every later
        # `scripts.lib.profiles.*` import dies with ModuleNotFoundError
        # (surfaced by Wave-3 tests constructing CockpitData(tmp_path) early).
        if (
            str(self.repo_root) not in _sys.path
            and (self.repo_root / "scripts" / "lib" / "profiles" / "__init__.py").exists()
        ):
            _sys.path.insert(0, str(self.repo_root))
        self.card = card
        # FIX 2 — the registry's top-level ``defaults`` array (curated
        # per-(model,engine,topology) recommendations) from registry-emit --json.
        # Surfaced here (not on the per-row CatalogEntry) because it's a catalog
        # property; ``profile_templates`` reads it to pick a FUNCTIONAL,
        # registry-recommended representative per (family, topology).  Refreshed
        # on each ``load_catalog_rows``; empty on the raw-tab fallback path.
        self.catalog_defaults: list[dict] = []
        # Model-level metadata from the --json ``profiles.models`` section
        # (display_name / family / active_params_b / vision_capable / hf_repo),
        # keyed by model id — the model-info popup's local-data source.  Empty
        # on the raw-tab fallback path (degraded catalog).
        self.catalog_models: dict[str, dict] = {}
        self._runner: Runner = runner or RealRunner()
        self._logging_enabled = False
        self._detect_endpoint: DetectEndpointFn = detect_endpoint_fn or core_detect_endpoint
        self._get_gpu_info: GetGpuInfoFn = get_gpu_info_fn or core_get_gpu_info
        # A7: the live-config probe seam.  Defaults to the real httpx + docker
        # inspect probe; tests inject a fake so no network / docker is touched.
        self._probe_served: ProbeServedFn = probe_served_fn or self._real_probe_served
        # Write runner is constructed lazily and NEVER invoked in this phase.
        self._write_runner = write_runner or SubprocessRunner(self.repo_root)
        # SEPARATE runner for weight downloads (Download UX): a download streams
        # for minutes/hours, so it must NOT occupy the write-runner (which serves
        # GPU writes) — otherwise a serve couldn't run while a download is going,
        # and a second start_raw would clobber the download's process handle.
        # conftest blocks SubprocessRunner.start_raw at the class level, so this
        # default is test-safe; download tests inject a fake.
        self._download_runner = download_runner or SubprocessRunner(self.repo_root)
        # Dual-writer serialization (design §3.2): the reconcile→execute window
        # must be ATOMIC.  Without this, two confirmed plans can both reconcile
        # "safe" before either claims VRAM (TOCTOU).  Held across the whole gate
        # + dispatch in execute_action so a second write cannot run its gate
        # until the first has finished claiming the cards.
        self._write_lock = asyncio.Lock()
        # In-process pending-claim registry (§3.2 TOCTOU fix).
        # Maps token -> (gpu_set, expiry_monotonic).  Registered UNDER the lock
        # before start_raw is called; cleared when the write subprocess exits.
        # A TTL (600 s) ensures a leaked claim cannot block the gate forever.
        self._pending_claims: dict[str, tuple[frozenset[int], float]] = {}
        # Leak backstop ONLY — the real lifecycle is "clear on the write
        # subprocess's completion" (see _release_claim_when_done). switch.sh's
        # own READY_TIMEOUT is already 600s, so a TTL near that would prune a
        # still-booting claim; keep it well above a worst-case boot.
        self._claim_ttl = 1800.0  # seconds
        # True once c3 itself put the saved HF token into os.environ (launch or
        # Settings), so a later Settings save may replace it; a token the user's
        # shell exported is never overridden (the shell wins, as in every script).
        self._hf_token_injected = False
        # Removal tasks for the settings env files handed to docker compose.
        self._env_file_tasks: set = set()

    def set_logging_enabled(self, enabled: bool) -> None:
        """Apply the master switch to read and non-download write runners."""
        self._logging_enabled = bool(enabled)
        if isinstance(self._runner, RealRunner):
            self._runner.logging_enabled = self._logging_enabled

    async def _start_raw_logged(
        self,
        runner: SubprocessRunner,
        cmd: list[str],
        *,
        env: dict,
        run_type: str,
        parser: Any,
        on_event: Optional[Callable[[Any], None]] = None,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> Any:
        """Start a non-download stream, teeing it when master logging is on.

        Callback values are never serialized.  In particular, ``env`` is passed
        to the child only and is intentionally absent from the log.  A
        :data:`SETTINGS_ENV_FILE` placeholder in ``cmd`` becomes the settings
        env file here (its path is logged, never its contents).
        """
        cmd, env_file = self._materialize_settings_env_file(cmd)
        cmd, keys_file = self._materialize_route_keys_file(cmd)
        temp_files = [p for p in (env_file, keys_file) if p is not None]
        existing_event = getattr(runner, "_on_event", None)
        existing_line = getattr(runner, "_on_line", None)
        existing_complete = getattr(runner, "_on_complete", None)
        event_cb = on_event if on_event is not None else existing_event
        line_cb = on_line if on_line is not None else existing_line
        log = RunLog(run_type, cmd) if self._logging_enabled else None

        def emit(line: str) -> None:
            if log is not None:
                log.line(line)
            if line_cb is not None:
                line_cb(line)

        def complete(state: Any) -> None:
            try:
                if log is not None:
                    log.complete(state)
                if existing_complete is not None:
                    existing_complete(state)
            finally:
                # ``SubprocessRunner`` stores callbacks on the runner instance.
                # Restore the prior set after this asynchronous run finishes so
                # repeated launches do not build callback/log wrapper chains.
                runner.set_callbacks(
                    on_event=existing_event,
                    on_line=existing_line,
                    on_complete=existing_complete,
                )

        if log is not None or on_event is not None or on_line is not None:
            runner.set_callbacks(
                on_event=event_cb,
                on_line=emit if log is not None or line_cb is not None else None,
                on_complete=complete,
            )
        try:
            state = await runner.start_raw(cmd, env=env, run_type=run_type, parser=parser)
        except BaseException:
            runner.set_callbacks(
                on_event=existing_event,
                on_line=existing_line,
                on_complete=existing_complete,
            )
            for path in temp_files:
                self._remove_env_file(path)
            raise
        for path in temp_files:
            task = asyncio.create_task(self._remove_env_file_when_done(path, state))
            self._env_file_tasks.add(task)
            task.add_done_callback(self._env_file_tasks.discard)
        return state

    # ── the settings env file for `docker compose --env-file` (#1466) ───────────

    def _materialize_settings_env_file(self, cmd: list[str]) -> tuple[list[str], Optional[Path]]:
        """Replace the :data:`SETTINGS_ENV_FILE` placeholder with a fresh 0600
        file of the resolved settings (the loader's ``write_compose_env_file``),
        or drop it with its ``--env-file`` flag when nothing is configured or the
        file can't be written — docker compose then reads the compose dir's own
        ``.env``, as it would have without c3."""
        if SETTINGS_ENV_FILE not in cmd:
            return list(cmd), None
        out = list(cmd)
        i = out.index(SETTINGS_ENV_FILE)
        try:
            path = _settings.compose_env_file(self.repo_root)
        except Exception:
            path = None
        if path is None:
            del out[i - 1 if i > 0 and out[i - 1] == "--env-file" else i:i + 1]
        else:
            out[i] = str(path)
        return out, path

    def _materialize_route_keys_file(self, cmd: list[str]) -> tuple[list[str], Optional[Path]]:
        """Replace the :data:`ROUTE_KEYS_FILE` placeholder with a fresh 0600 file of
        the keys this rig's own gateway routes use, or drop the assignment (and an
        ``env`` it leaves bare) when no route needs a saved key or the file can't be
        written — compose then loads only the older services/litellm/local.env."""
        token = f"{ROUTE_KEYS_VAR}={ROUTE_KEYS_FILE}"
        if token not in cmd:
            return list(cmd), None
        out = list(cmd)
        i = out.index(token)
        try:
            path = _settings.route_keys_file(self.repo_root)
        except Exception:
            path = None
        if path is None:
            del out[i]
            if out[:1] == ["env"] and len(out) > 1 and "=" not in out[1]:
                del out[0]
        else:
            out[i] = f"{ROUTE_KEYS_VAR}={path}"
        return out, path

    @staticmethod
    def _remove_env_file(path: Optional[Path]) -> None:
        if path is not None:
            try:
                path.unlink()
            except OSError:
                pass

    async def _remove_env_file_when_done(self, path: Path, state: Any) -> None:
        """Delete the settings env file once the command that reads it has
        finished (it holds tokens). A state without a completion signal can't be
        waited on, so its file goes at once; the claim TTL bounds the wait."""
        done = getattr(state, "done", None)
        try:
            if done is not None and not getattr(state, "is_finished", False):
                await asyncio.wait_for(done.wait(), timeout=self._claim_ttl)
        except asyncio.TimeoutError:
            pass
        finally:
            self._remove_env_file(path)

    # ── small JSON helper ──────────────────────────────────────────────────────

    async def _run_json(
        self, cmd: list[str], *, timeout: float = 30.0
    ) -> tuple[Any, Optional[str]]:
        """Run a read contract, parse stdout as JSON.  Returns (data, error)."""
        res = await self._runner.run(cmd, cwd=str(self.repo_root), timeout=timeout)
        if res.timed_out:
            return None, f"timed out after {timeout:.0f}s: {' '.join(cmd[:2])}"
        if not res.stdout.strip():
            # Some contracts print diagnostics to stderr only on failure.
            return None, (res.stderr.strip()[:200] or f"empty output (rc={res.returncode})")
        try:
            return json.loads(res.stdout), None
        except json.JSONDecodeError as exc:
            # Contracts may prepend non-JSON banner lines on stderr only, but if
            # stdout itself is dirty, try to recover the first JSON value.
            recovered = _extract_first_json(res.stdout)
            if recovered is not None:
                return recovered, None
            return None, f"JSON parse error: {exc}"

    # ── READ: catalog ────────────────────────────────────────────────────────────

    async def load_catalog(
        self, *, enrich_fit: bool = True, enrich_measurement: bool = True
    ) -> tuple[list[CatalogEntry], Optional[str]]:
        """Fully-enriched variant rows: load_catalog_rows() + optional fit
        (batched kv-calc --fit-all) + measurement (parallel) enrichment.

        Enrichment is best-effort: a failed join leaves the stub glyph rather
        than failing the whole load. The cockpit paints load_catalog_rows()
        first and enriches in the background; this combined entry point is kept
        for callers/tests that want a fully-enriched result in one await.
        """
        entries, err = await self.load_catalog_rows()
        if err and not entries:
            return [], err

        if enrich_fit:
            await self.enrich_fits(entries)
        if enrich_measurement:
            await self.enrich_measurements(entries)

        if not entries:
            return [], "No variants returned — registry may be empty"
        return entries, None

    async def load_catalog_rows(self) -> tuple[list[CatalogEntry], Optional[str]]:
        """Registry rows ONLY — the fast first paint (no fit/measurement
        enrichment). One read of compose_registry.py via registry-emit.sh
        --json, with the raw-tab fallback if the --json wrapper regresses."""
        data, err = await self._run_json(
            ["bash", "scripts/lib/registry-emit.sh", "--json"], timeout=30.0
        )
        if err and not data:
            # Fall back to the raw tab emitter (registry_variant_rows) so the
            # catalog still loads even if the --json wrapper regresses.  The raw
            # emitter has no `defaults` array, so the profile-template picker
            # degrades to the status floor (still functional-only).
            self.catalog_defaults = []
            self.catalog_models = {}
            rows, ferr = await self._load_catalog_rows_fallback()
            if ferr:
                return [], err
            # The fallback saved the paint but LOST the --json-only facets
            # (defaults, model metadata).  Surface WHY instead of silently
            # degrading: the caller shows this note as a yellow banner while
            # the reduced-column rows still render.
            note = f"registry JSON emit failed, showing reduced columns: {err}"
            return [CatalogEntry(row=r) for r in rows], note[:300]
        else:
            data = data or {}
            rows = [_variant_row_from_dict(d) for d in data.get("variants", [])]
            # FIX 2 — surface the curated defaults so profile_templates can pick
            # the registry's own recommendation per (family, topology).
            d = data.get("defaults")
            self.catalog_defaults = list(d) if isinstance(d, list) else []
            models = (data.get("profiles") or {}).get("models")
            self.catalog_models = {
                mid: m for mid, m in (models or {}).items() if isinstance(m, dict)
            }
        return [CatalogEntry(row=r) for r in rows], None

    async def _load_catalog_rows_fallback(self) -> tuple[list[VariantRow], Optional[str]]:
        cmd = [
            "bash",
            "-c",
            'source "$1/scripts/lib/registry-emit.sh" && registry_variant_rows "$1"',
            "bash",
            str(self.repo_root),
        ]
        res = await self._runner.run(cmd, cwd=str(self.repo_root), timeout=30.0)
        if not res.stdout.strip():
            return [], res.stderr.strip()[:200] or "no rows"
        return parse_variant_rows(res.stdout), None

    # ── Download state (Download UX): which slugs' weights are on disk ────────────

    async def weights_index(self) -> dict[tuple[str, str], WeightsMeta]:
        """Static weights metadata for every ``(model, variant)`` — ONE
        ``weights.py list --json`` subprocess, cached for the process (the model
        profiles are static).  ``{}`` on error (download-state degrades to
        'unknown'; the catalog still renders)."""
        cache = getattr(self, "_weights_index_cache", None)
        if cache is not None:
            return cache
        index: dict[tuple[str, str], WeightsMeta] = {}
        try:
            res = await self._runner.run(
                ["python3", "scripts/lib/profiles/weights.py", "list", "--json"],
                cwd=str(self.repo_root),
                timeout=20.0,
            )
            rows = json.loads(res.stdout) if res.ok and res.stdout.strip() else []
        except Exception:
            rows = []
        for d in rows if isinstance(rows, list) else []:
            try:
                m = WeightsMeta.from_dict(d)
            except Exception:
                continue
            if m.model and m.variant:
                index[(m.model, m.variant)] = m
        self._weights_index_cache = index
        return index

    def weights_state_for(
        self,
        entry: CatalogEntry,
        index: dict[tuple[str, str], WeightsMeta],
        *,
        model_dir: Optional[str] = None,
    ) -> tuple[str, Optional[WeightsMeta]]:
        """Join ``entry`` to its weights meta + stat the model dir → ``(state,
        meta)``.  PRESENT = subdir has ≥1 verify_glob match; PARTIAL = subdir
        exists but no match (interrupted / wrong); ABSENT = subdir missing;
        UNKNOWN = no weights entry to join (e.g. a self-grabbed GGUF compose)."""
        meta = index.get((entry.model, entry.weights_variant))
        if meta is None or not meta.subdir:
            return WEIGHTS_UNKNOWN, meta
        base = self.weights_base(meta, model_dir=model_dir)
        try:
            # ABSENT must be probed at the directory the verify_glob ACTUALLY lives in,
            # not at `subdir`. 9 of 87 weights entries carry a nested glob whose first
            # segment is the variant dir under a SHARED parent -- e.g.
            # subdir=glm-5.3-flash-gguf + verify_glob=UD-IQ4_XS/*.gguf, with sibling
            # variants (devquasar-q2k, dflash2, mmproj) in that same parent. Probing
            # `subdir` there left `base.is_dir()` true for as long as ANY sibling was on
            # disk, so ABSENT was UNREACHABLE and a cleanly deleted variant reported
            # PARTIAL forever -- offering "Download resumes it" for a 100-250 GB fresh
            # pull with nothing to resume. For a flat glob PurePosixPath("*.gguf").parent
            # is "." so probe == base and the other 78 entries are unaffected.
            probe = base / PurePosixPath(meta.verify_glob or "").parent
            if not probe.is_dir():
                return WEIGHTS_ABSENT, meta
            if not base.is_dir():
                return WEIGHTS_ABSENT, meta
            if not any(base.glob(meta.verify_glob)):
                return WEIGHTS_PARTIAL, meta
            # Core is present — but a slug with companions (a DFlash draft / mmproj
            # projector its compose mounts) is only truly READY when those are on
            # disk too; otherwise Start would serve-fail.  Treat a present-core but
            # missing-companion as PARTIAL so the Download action still fires.  A
            # companion we can't resolve in the index doesn't block (degrade open).
            for ck in (getattr(entry, "weights_companions", None) or []):
                cvar = ck.split(":", 1)[1] if ":" in ck else ck
                cmeta = index.get((entry.model, cvar))
                if cmeta is None or not cmeta.subdir:
                    continue
                cbase = self.weights_base(cmeta, model_dir=model_dir)
                if not (cbase.is_dir() and any(cbase.glob(cmeta.verify_glob))):
                    return WEIGHTS_PARTIAL, meta
            return WEIGHTS_PRESENT, meta
        except OSError:
            return WEIGHTS_UNKNOWN, meta

    async def enrich_weights(
        self, entries: list[CatalogEntry], *, model_dir: Optional[str] = None
    ) -> None:
        """Set each entry's ``weights_state`` + ``weights`` from the index (ONE
        weights.py call + a stat per entry).  Best-effort — an error leaves the
        entry at its default 'unknown'.  Mirrors enrich_fits/enrich_measurements:
        a post-first-paint enrichment, NOT part of the fast registry-only paint."""
        index = await self.weights_index()
        for e in entries:
            try:
                e.weights_state, e.weights = self.weights_state_for(
                    e, index, model_dir=model_dir
                )
            except Exception:
                pass

    # ── Download plumbing: persistent logs + preflight ────────────────────────
    # 2026-07-27 community triage: a failed download left NOTHING on disk (pane
    # scrollback only), and a missing `hf` CLI surfaced as an opaque spawn error.
    # Every download now (a) tees its stream to <config>/logs/ and (b) preflights
    # its prerequisites with actionable pane lines BEFORE spawning.

    @staticmethod
    def _c3_config_dir() -> Path:
        """Mirror __main__.settings_path(): C3_CONFIG_DIR or ~/.config/club-3090."""
        base = os.environ.get("C3_CONFIG_DIR")
        return Path(base) if base else Path.home() / ".config" / "club-3090"

    def _hf_cli_present(self) -> bool:
        """The `hf` CLI every download path shells out to (route-G directly;
        setup.sh + pull.sh's HubFetcher underneath)."""
        return bool(shutil.which("hf")) or (
            Path.home() / ".local" / "bin" / "hf"
        ).exists()

    def _hf_token_file(self) -> Path:
        return Path.home() / ".cache" / "huggingface" / "token"

    def download_preflight(self, *, needs_hf_cli: bool = True) -> tuple[list[str], list[str]]:
        """(blockers, notes) checked BEFORE spawning a download.

        Blockers stop the spawn (the pane gets the fix, not a stack trace);
        notes are informational and never block.  ``C3_SKIP_DOWNLOAD_PREFLIGHT=1``
        bypasses both (tests; power users who know their rig)."""
        if os.environ.get("C3_SKIP_DOWNLOAD_PREFLIGHT") == "1":
            return [], []
        blockers: list[str] = []
        notes: list[str] = []
        if needs_hf_cli and not self._hf_cli_present():
            blockers += [
                "✗ preflight: the Hugging Face CLI ('hf') is not installed — the download can't start.",
                "  fix: run `bash scripts/setup.sh` once in a terminal (it offers an isolated install),",
                "  or:  pipx install 'huggingface-hub[hf_transfer]' && pipx ensurepath",
            ]
        if not self.hf_token() and not self._hf_token_file().exists():
            notes.append(
                "ℹ preflight: no HF token found (HF_TOKEN in the shell or your club-3090 "
                "settings, or ~/.cache/huggingface/token) — "
                "gated repos will fail with 401; set one in [S] Settings."
            )
        return blockers, notes

    def _preflight_failed_state(self, run_type: str, blockers: list[str]) -> CoreRunState:
        """A failed CoreRunState WITHOUT spawning — the same shape start_raw
        returns on a spawn failure, so panes handle it identically."""
        st = CoreRunState(run_type=run_type, started=time.time())
        st.finished = time.time()
        st.exit_code = -1
        st.verdict = "failed"
        st.error = blockers[0] if blockers else "preflight failed"
        st.done.set()
        return st

    @staticmethod
    def _tee(on_line: Optional[Callable[[str], None]], log: "DownloadLog") -> Callable[[str], None]:
        """One emitter: every line goes to the log AND (when set) the pane."""
        def emit(line: str) -> None:
            log.line(line)
            if on_line is not None:
                on_line(line)
        return emit

    # ── Download (Download UX): fetch a slug's weights via setup.sh ───────────────

    def weights_download_plan(self, model: str, variant: str) -> ActionPlan:
        """The download ActionPlan: ``WEIGHT_KEY=<model>:<variant> bash
        scripts/setup.sh <model>`` (the user's chosen in-repo fetch: whole-repo
        HF pull + per-file SHA verify).  setup.sh accepts ``WEIGHT_KEY`` directly
        for an exact catalog entry.  A DISK write, NOT a GPU write — no reconcile
        gate; the pop-up's Download button is itself the confirm.  ``WEIGHT_KEY``
        is injected into the child env at run time (run_weights_download), kept
        off ``cmd`` so the plan stays inspectable."""
        return ActionPlan(
            kind="download",
            cmd=["bash", "scripts/setup.sh", model],
            description=f"download {model}:{variant} weights (setup.sh)",
            requires_reconcile=False,
            requires_confirm=False,
        )

    async def run_weights_download(
        self,
        model: str,
        variant: str,
        *,
        companions: Optional[list[str]] = None,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> Any:
        """Launch the weights download, streamed via the core runner (no GPU
        claim).  ``WEIGHT_KEY`` selects the core variant; ``companions`` (the
        slug's registry ``weights_companions`` — a DFlash draft / mmproj projector)
        are passed as ``WEIGHT_EXTRA_KEYS`` so setup.sh fetches them ALONGSIDE the
        core (otherwise the slug reads "present" then fails to boot).  ``HF_HOME``
        is derived from the model dir so HF's staging cache lands on the big models
        disk (off root).  WIRED-BUT-MOCK-ONLY in tests (conftest blocks the real
        spawn); returns the streaming run handle."""
        plan = self.weights_download_plan(model, variant)
        env = dict(os.environ)
        env["WEIGHT_KEY"] = f"{model}:{variant}"
        # Pin setup.sh to the SAME weights root the cockpit reads, so the download
        # can't land somewhere the cockpit then can't see (setup.sh writes to
        # ``${MODEL_DIR}/<subdir>``, the same root convention weights_model_dir
        # now uses).  This is the cockpit↔scripts single-source-of-truth seam.
        root = self.weights_model_dir()
        env["MODEL_DIR"] = root
        self._apply_hf_token(env)
        comp_keys = [c if ":" in c else f"{model}:{c}" for c in (companions or []) if c]
        if comp_keys:
            env["WEIGHT_EXTRA_KEYS"] = " ".join(comp_keys)
        env.setdefault("HF_HOME", str(Path(root) / ".cache" / "huggingface"))
        log = DownloadLog(f"weights-{model}", plan.cmd)
        emit = self._tee(on_line, log)
        if log.path:
            emit(f"[log] {log.path}")
        blockers, notes = self.download_preflight()
        for n in notes:
            emit(n)
        if blockers:
            for b in blockers:
                emit(b)
            st = self._preflight_failed_state(plan.kind, blockers)
            log.complete(st)
            return st
        self._download_runner.set_callbacks(on_line=emit, on_complete=log.complete)
        return await self._download_runner.start_raw(
            plan.cmd, env=env, run_type=plan.kind, parser=None
        )

    async def run_studio_download(self, *, on_line=None):
        """Launch the "download all missing ai-studio models" orchestrator DETACHED;
        returns the streaming run handle (poll ``studio_models_progress`` for the bar,
        like the weights download).  Pins MODEL_DIR + COMFYUI_MODELS_DIR to the SAME
        roots the cockpit reads, so the fetch lands where the manifest is checked.
        Shares the single download runner (only one download runs at a time).
        WIRED-BUT-MOCK-ONLY in tests (conftest blocks the real spawn)."""
        plan = self.studio_download_plan()
        env = dict(os.environ)
        env["MODEL_DIR"] = self.weights_model_dir()
        env["COMFYUI_MODELS_DIR"] = self.comfyui_models_dir()
        self._apply_hf_token(env)
        env.setdefault("HF_HOME", str(Path(self.weights_model_dir()) / ".cache" / "huggingface"))
        log = DownloadLog("studio", plan.cmd)
        emit = self._tee(on_line, log)
        if log.path:
            emit(f"[log] {log.path}")
        self._download_runner.set_callbacks(on_line=emit, on_complete=log.complete)
        return await self._download_runner.start_raw(
            plan.cmd, env=env, run_type=plan.kind, parser=None
        )

    async def cancel_weights_download(self) -> None:
        """Cancel the in-flight download (kills the setup.sh/hf process group via
        the download runner's SIGINT→TERM→KILL).  Best-effort; safe to call when
        nothing is running."""
        try:
            await self._download_runner.cancel()
        except Exception:
            pass

    # ── settings (club-3090#1466) ────────────────────────────────────────────────
    # Every setting c3 reads or writes goes through the ONE loader
    # (scripts/lib/club_config.py, via settings_store): the shell > club3090.env >
    # secrets.env > the repo .env — the values switch.sh, setup.sh and gpu-mode
    # resolve. c3 no longer parses or rewrites the repo .env itself.

    def setting(self, key: str) -> Optional[str]:
        """One setting's effective value (the shell wins), or None."""
        return _settings.get(key, self.repo_root)

    def setting_source(self, key: str) -> Optional[str]:
        """Where :meth:`setting` comes from — ``shell``, ``club3090.env``,
        ``secrets.env`` or ``repo .env`` — or None when nothing sets it."""
        return _settings.source(key, self.repo_root)

    def saved_setting_source(self, key: str) -> str:
        """The FILE a setting is saved in (club3090.env / secrets.env / repo
        .env), ignoring the shell — "" when no file sets it."""
        hit = _settings.stored(key, self.repo_root)
        return hit[0] if hit else ""

    def store_settings(self, values: dict[str, str], *, secret: bool = False) -> Path:
        """WRITE — store settings in club3090.env (``secret`` → secrets.env, mode
        0600) through the one writer; returns the file. The repo .env is left
        alone: it is read last, so the stored value wins over an old copy there.
        Raises ``settings_store.SettingsError`` (names the key, never the value)."""
        return _settings.save(values, secret=secret)

    # ── launch settings (club-3090#1465, phase 3d) ───────────────────────────────
    # The per-slug launch knobs through the ONE resolver (scripts/lib/
    # launch_settings.py, via launch_settings_store) — the values, sources and
    # refusals of `switch.sh --explain / --set / --unset`. The resolver runs in a
    # worker thread (it reads the registry and asks engine-kind.sh); the running
    # container is read with docker ps / docker inspect through the READ runner.

    def loaded_settings(self) -> dict[str, str]:
        """{key: file} for every setting c3 itself put into its environment —
        the resolver's ``loaded`` (switch.sh passes CLUB3090_CONFIG_SOURCE), so
        such a key counts as its file's and not as the shell's. Today that is
        only the saved HF token applied at start-up / from Settings."""
        out: dict[str, str] = {}
        if self._hf_token_injected:
            hit = _settings.stored("HF_TOKEN", self.repo_root)
            if hit and os.environ.get("HF_TOKEN") == hit[1]:
                out["HF_TOKEN"] = hit[0]
        return out

    async def launch_settings(self, slug: str) -> "_launch.LaunchView":
        """READ — the slug's launch settings for its next launch, and what a
        running container of the slug was started with (docker, read-only)."""
        view = await asyncio.to_thread(
            _launch.view, slug, self.repo_root, None, self.loaded_settings()
        )
        if view.available and view.knobs:
            await self._attach_running_launch_settings(view)
        return view

    async def _attach_running_launch_settings(self, view: "_launch.LaunchView") -> None:
        res = await self._runner.run(
            ["docker", "ps", "--format", _launch.PS_FORMAT],
            cwd=str(self.repo_root), timeout=10.0,
        )
        if not res.ok:
            view.running_error = "docker ps failed — can't tell whether the slug is running"
            return
        checkable = [k.knob for k in view.knobs if k.in_container_env]
        for name in _launch.containers_for(view.compose_path, res.stdout, view.slug):
            if not checkable:
                view.running.append(_launch.running_state(view, name, ""))
                continue
            got = await self._runner.run(
                ["docker", "inspect", name, "--format", _launch.inspect_format(checkable)],
                cwd=str(self.repo_root), timeout=10.0,
            )
            if not got.ok:
                view.running.append(_launch.RunningContainer(
                    name=name, error="docker inspect failed — its settings can't be read"))
                continue
            view.running.append(_launch.running_state(view, name, got.stdout))

    async def save_launch_settings(self, slug: str, values: dict[str, str]) -> "_launch.Change":
        """WRITE — save KEY=VALUE for this slug (slugs.json), exactly as
        ``switch.sh --set <slug> KEY=VALUE``: the resolver checks every value and
        refuses in its own words (``Change.problems``). Raises
        ``launch_settings_store.LaunchSettingsError`` when it can't run at all."""
        return await asyncio.to_thread(_launch.save, slug, values, self.repo_root)

    async def remove_launch_settings(self, slug: str, keys: list[str]) -> "_launch.Change":
        """WRITE — remove this slug's own saved values (``switch.sh --unset``)."""
        return await asyncio.to_thread(_launch.remove, slug, keys, self.repo_root)

    # ── steering vectors (QEngine) ───────────────────────────────────────────────
    # scripts/lib/steering.py (what steering.sh and switch.sh use) through
    # steering_store: which vectors fit a slug, what is on disk, download / remove.
    # Turning one on is a launch setting: save_launch_settings(slug, {"STEERING": …}).

    async def steering(self, slug: str, *, running: bool = False) -> "_steering.SteeringView":
        """READ — the slug's vectors and what its next launch uses; with ``running``,
        also what a running container of the slug has loaded (GET /v1/steering)."""
        view = await asyncio.to_thread(
            _steering.view, slug, self.repo_root, None, self.loaded_settings()
        )
        if running and view.supported and view.compose_path:
            url = await self._steering_url(view.compose_path, slug)
            if url:
                view.running = await asyncio.to_thread(_steering.served, url)
        return view

    async def _steering_url(self, compose_path: str, slug: str) -> str:
        """The address of this slug's running container, or ""."""
        res = await self._runner.run(["docker", "ps", "--format", _launch.PS_FORMAT],
                                     cwd=str(self.repo_root), timeout=10.0)
        for name in _launch.containers_for(compose_path, res.stdout if res.ok else "", slug):
            got = await self._runner.run(["docker", "port", name], cwd=str(self.repo_root), timeout=10.0)
            m = re.search(r"-> \S*:(\d+)\s*$", got.stdout or "", re.M) if got.ok else None
            if m:
                return f"http://localhost:{m.group(1)}"
        return ""

    async def steering_get(self, name: str) -> str:
        """WRITE (disk) — download one vector. Raises ``steering_store.SteeringFailed``."""
        return await asyncio.to_thread(_steering.get, name, self.repo_root)

    async def steering_remove(self, name: str) -> tuple[str, list[str]]:
        """WRITE (disk) — delete a downloaded vector, never a file of the user's."""
        return await asyncio.to_thread(_steering.remove, name, self.repo_root)

    def hf_token(self) -> str:
        """The effective HF token — the shell's HF_TOKEN (or the saved one c3
        applied at launch), else the saved settings; "" when none. Passed to
        download children only; never logged or shown."""
        return (self.setting("HF_TOKEN") or "").strip()

    def _apply_hf_token(self, env: dict) -> None:
        """Give a download child the effective HF token (setup.sh, pull.sh and
        hf_fetch.py read it from their environment)."""
        tok = self.hf_token()
        if tok:
            env["HF_TOKEN"] = tok

    def director_device(self) -> str:
        """The studio director's placement — ``STUDIO_DIRECTOR_DEVICE`` (``gpu0`` |
        ``gpu1`` | ``cpu``; default ``gpu0``), resolved like every setting.  Read by
        gpu-mode's ``start_studio_director``; the Settings screen stores it via
        :meth:`store_settings`."""
        v = (self.setting("STUDIO_DIRECTOR_DEVICE") or "").strip()
        return v if v in ("gpu0", "gpu1", "cpu") else "gpu0"

    def director_compose_env(self) -> dict[str, str]:
        """Translate the director placement (:meth:`director_device`) into the compose
        env — NGL / CUDA / GPU / THINK_ARGS — EXACTLY as gpu-mode's ``start_studio_director``
        does, so a Containers-pane start of ``studio-director`` honors STUDIO_DIRECTOR_DEVICE
        (and disables thinking on CPU) instead of falling back to the GPU0 compose default.

        Keep in lock-step with ``scripts/gpu-mode.sh`` ``start_studio_director``:
          - cpu  → CPU (-ngl 0, no card), thinking OFF (a <think> trace dominates ~14 tok/s);
          - gpu1 → second card; gpu0/default → first card; both keep thinking ON."""
        dev = self.director_device()
        if dev == "cpu":
            return {"DIRECTOR_NGL": "0", "STUDIO_DIRECTOR_CUDA": "",
                    "STUDIO_DIRECTOR_GPU": "0", "DIRECTOR_THINK_ARGS": "--jinja --reasoning off"}
        if dev == "gpu1":
            return {"DIRECTOR_NGL": "99", "STUDIO_DIRECTOR_CUDA": "1",
                    "STUDIO_DIRECTOR_GPU": "1", "DIRECTOR_THINK_ARGS": ""}
        return {"DIRECTOR_NGL": "99", "STUDIO_DIRECTOR_CUDA": "0",
                "STUDIO_DIRECTOR_GPU": "0", "DIRECTOR_THINK_ARGS": ""}

    def weights_model_dir(self) -> str:
        """The WEIGHTS ROOT — the dir that DIRECTLY holds the model subdirs
        (``<root>/<subdir>``), the SAME convention setup.sh uses (no extra
        ``huggingface`` segment — that double-append was the cockpit↔scripts
        divergence this resolves).

        Precedence (highest first): an explicit ``_model_dir`` (tests / embedding,
        or a pre-#1466 c3-settings.json value the store refused, see
        ``settings_store.fold_in_c3_settings``) > ``MODEL_DIR`` resolved by the
        loader — the shell, club3090.env, secrets.env, the repo .env, exactly
        what switch.sh and setup.sh use, so c3 never reports weights they can't
        find (#1466) > the bundled default."""
        configured = getattr(self, "_model_dir", None)
        if configured:
            return configured
        return (self.setting("MODEL_DIR") or "").strip() or MODEL_DIR

    # MODEL_DIR_2, a second models folder on another disk: scripts/lib/model_dirs.py says
    # where a model is, here as in the scripts.
    def _model_dirs(self, second: Optional[str] = None):
        from scripts.lib import model_dirs
        env = {**os.environ, "MODEL_DIR": self.weights_model_dir()}
        if second is not None:
            env[model_dirs.KEY] = second
        return model_dirs, model_dirs.resolve(self.repo_root, env)

    def second_model_dir(self) -> str:
        """MODEL_DIR_2 as it applies here, or "" (not set, or not usable as set)."""
        try:
            return self._model_dirs()[1].second
        except Exception:
            return ""

    def check_second_model_dir(self, path: str) -> str:
        """Why ``path`` can't be MODEL_DIR_2 ("" = it can)."""
        try:
            model_dirs, dirs = self._model_dirs(path)
            return model_dirs.unavailable(dirs)
        except Exception as e:
            return str(e)

    def second_model_dir_problem(self) -> str:
        """Why the saved MODEL_DIR_2 can't be used now ("" = it can, or none is set)."""
        return self.check_second_model_dir((self.setting("MODEL_DIR_2") or "").strip())

    def weights_path(self, rel: str) -> Path:
        """Where ``rel`` is: in the weights root, or in the second models folder."""
        try:
            second = (self.setting("MODEL_DIR_2") or "").strip()
            if second:
                model_dirs, dirs = self._model_dirs()
                return model_dirs.locate(dirs, rel)
        except Exception:
            pass
        return Path(self.weights_model_dir()) / rel

    def weights_base(self, meta: WeightsMeta, *, model_dir: Optional[str] = None) -> Path:
        """The folder of ``meta``'s subdir, on the disk that has its files: quants that share
        one folder can be split over the two disks."""
        if model_dir:
            return Path(model_dir) / meta.subdir
        inner = str(PurePosixPath(meta.verify_glob or "").parent)       # UD-IQ4_XS/*.gguf
        at = self.weights_path(str(PurePosixPath(meta.subdir) / inner))
        if inner != "." and at.is_dir():
            return at.parents[len(PurePosixPath(inner).parts) - 1]
        base = self.weights_path(meta.subdir)
        other = self.second_model_dir()
        if other and meta.verify_glob and base.is_dir() and not any(base.glob(meta.verify_glob)):
            for root in (self.weights_model_dir(), other):
                if any((Path(root) / meta.subdir).glob(meta.verify_glob)):
                    return Path(root) / meta.subdir
        return base

    # Backup / cruft a user leaves in the model dir when swapping weights (rename
    # the old GGUF to *.bak, etc.).  EXCLUDED from the byte count — otherwise a
    # leftover ~= full-size .bak pins download progress at a false ~99%.  NOTE:
    # hf's in-progress ``*.incomplete`` staging files are deliberately NOT excluded
    # (they ARE the live download — counting them is what makes the % move).
    _BACKUP_SUFFIXES = (".bak", ".old", ".orig", ".disabled", ".save")
    # `hf download --local-dir <subdir>` (what setup.sh runs) stages each file as
    # <subdir>/.cache/huggingface/download/<path>.<etag>.incomplete and moves it into
    # place when done; older layouts leave <path>.incomplete beside the final file.
    _HF_STAGING = Path(".cache") / "huggingface" / "download"

    def _weights_globs(self, meta: WeightsMeta, base: Path) -> list[tuple[Path, str]]:
        g = meta.verify_glob
        stage = base / self._HF_STAGING
        return [(base, g), (base, g + ".incomplete"), (base, g + ".*.incomplete"),
                (stage, g + ".incomplete"), (stage, g + ".*.incomplete")]

    def weights_files_on_disk(
        self, meta: WeightsMeta, *, model_dir: Optional[str] = None, staging_only: bool = False
    ) -> set[Path]:
        """The files that belong to ``meta``: its ``verify_glob`` matches under its subdir
        plus their in-flight ``*.incomplete`` staging, never the whole subdir (#1508).
        Variants can share a parent bucket — subdir=glm-5.3-flash-gguf with
        verify_glob=UD-IQ4_XS/*.gguf, beside the dflash2/ and mmproj/ companions and
        other quants — and an rglob of the bucket counted all of them, companions twice
        once the set was summed. Backup/cruft (``*.bak`` / ``*.old`` / ``foo~`` …) is
        skipped so a leftover old-quant copy can't inflate the count."""
        base = self.weights_base(meta, model_dir=model_dir)
        if not base.is_dir() or not meta.verify_glob:
            return set()
        out: set[Path] = set()
        for root, pattern in self._weights_globs(meta, base):
            if staging_only and not pattern.endswith(".incomplete"):
                continue
            try:
                for f in root.glob(pattern):
                    name = f.name.lower()
                    if name.endswith(self._BACKUP_SUFFIXES) or name.endswith("~"):
                        continue
                    if f.is_file():
                        out.add(f.resolve())
            except (OSError, ValueError):
                continue
        return out

    @staticmethod
    def _bytes_of(files) -> int:
        total = 0
        for f in files:
            try:
                total += f.stat().st_size
            except OSError:
                continue
        return total

    def weights_bytes_on_disk(self, meta: WeightsMeta, *, model_dir: Optional[str] = None) -> int:
        """Bytes of ``meta``'s own files on disk (``weights_files_on_disk``) — the
        download-progress signal.  0 when the dir is absent.  hf's ``*.incomplete``
        staging IS counted so live progress tracks the transfer."""
        return self._bytes_of(self.weights_files_on_disk(meta, model_dir=model_dir))

    def weights_download_progress(
        self, meta: WeightsMeta, *, model_dir: Optional[str] = None
    ) -> Optional[int]:
        """Download progress % from bytes-on-disk vs ``size_gb`` — ``None`` when
        size is unknown.  Capped at 99 (100 is reserved for verify-confirmed
        present, set by re-stat on completion)."""
        if not meta.size_gb or meta.size_gb <= 0:
            return None
        got = self.weights_bytes_on_disk(meta, model_dir=model_dir)
        pct = int(got / (float(meta.size_gb) * 1e9) * 100)
        return max(0, min(99, pct))

    def download_set_metas(
        self, entry: CatalogEntry, index: dict[tuple[str, str], WeightsMeta]
    ) -> list[WeightsMeta]:
        """The FULL weight-meta set a slug's download fetches: the core
        ``weights_variant`` PLUS each companion (resolved via the index).  The
        download-progress signal must aggregate over this whole set — otherwise a
        slug whose core is already on disk (only a companion is missing) reads a
        static ~99% off the core subdir while the companion downloads into its own
        subdir uncounted.  Companions that don't resolve in the index are skipped."""
        metas: list[WeightsMeta] = []
        core = index.get((entry.model, entry.weights_variant))
        if core is not None:
            metas.append(core)
        for ck in (entry.weights_companions or []):
            cvar = ck.split(":", 1)[1] if ":" in ck else ck
            cm = index.get((entry.model, cvar))
            if cm is not None:
                metas.append(cm)
        return metas

    # An artifact counts as already on disk when its files reach this share of its
    # size_gb: slack for size_gb rounding (and the GB/GiB mix-ups the registry has had).
    _COMPLETE_SHARE = 0.97

    def download_complete_at_start(
        self, metas: list[WeightsMeta], *, model_dir: Optional[str] = None
    ) -> frozenset[tuple[str, str]]:
        """The (model, variant) of each artifact in the set that is ALREADY on disk when
        a download starts. ``weights_download_progress_set`` leaves them out of the %,
        so a slug whose 157 GB core is present shows its 1.8 GB of companions moving
        0 → 99 instead of a bar frozen at 98-99 % of 158.8 GB (#1508)."""
        done = set()
        for m in metas:
            if m.size_gb and m.size_gb > 0 and self.weights_bytes_on_disk(m, model_dir=model_dir) \
                    >= self._COMPLETE_SHARE * float(m.size_gb) * 1e9:
                done.add((m.model, m.variant))
        return frozenset(done)

    def weights_download_progress_set(
        self,
        metas: list[WeightsMeta],
        *,
        model_dir: Optional[str] = None,
        complete_at_start: frozenset = frozenset(),
    ) -> Optional[int]:
        """Aggregate download progress across a set (core + companions): bytes of the
        set's DISTINCT files / total ``size_gb``, capped at 99.  ``None`` when no size
        is known.  This is the value the cockpit shows for an in-flight download so
        the % MOVES as each artifact lands (vs the core-only static-99 trap).
        ``complete_at_start`` (from ``download_complete_at_start``) drops artifacts that
        were already on disk, unless a re-fetch of one shows up in staging; when that
        leaves nothing, the whole set counts."""
        active = [m for m in metas
                  if (m.model, m.variant) not in complete_at_start
                  or self.weights_files_on_disk(m, model_dir=model_dir, staging_only=True)]
        if not active:
            active = list(metas)
        total_size = sum(float(m.size_gb) for m in active if m.size_gb)
        if total_size <= 0:
            return None
        files: set[Path] = set()
        for m in active:
            files |= self.weights_files_on_disk(m, model_dir=model_dir)
        got = self._bytes_of(files)
        return max(0, min(99, int(got / (total_size * 1e9) * 100)))

    def weights_fits_disk(
        self, meta: WeightsMeta, *, model_dir: Optional[str] = None
    ) -> tuple[bool, float, float]:
        """Disk pre-check before a download → ``(fits, free_gb, need_gb)``.
        ``need`` carries a 10% headroom over ``size_gb``.  Fits=True (unknown
        free / unknown size) when it can't be determined — never block on a
        read error, just skip the guard."""
        need = float(meta.size_gb or 0) * 1.10
        try:
            free_gb = shutil.disk_usage(model_dir or self.weights_model_dir()).free / 1e9
        except OSError:
            return True, 0.0, need
        if need <= 0:
            return True, free_gb, need
        return (free_gb >= need), free_gb, need

    def download_fits_disk(self, meta: WeightsMeta) -> tuple[bool, float, float]:
        """:meth:`weights_fits_disk` for a catalog download: setup.sh puts a new model in
        MODEL_DIR_2 when only that disk has the room, so either one will do."""
        first = self.weights_fits_disk(meta)
        second = "" if first[0] else self.second_model_dir()
        if second:
            other = self.weights_fits_disk(meta, model_dir=second)
            if other[0] and other[1] > 0:
                return other
        return first

    # enrich_measurements still fans out one switch --explain per slug; a
    # cap-bounded asyncio.gather keeps that to a few seconds without flooding
    # the box. enrich_fits no longer fans out — it uses the single kv-calc
    # --fit-all batch (one process for the whole catalog).
    _ENRICH_CONCURRENCY = 12

    async def fit_all(self, card: Optional[str] = None) -> dict:
        """kv-calc.py --fit-all --card <card> --json — fit verdict for EVERY
        registry slug in ONE process. Returns {slug: verdict_dict}, or {} on
        error (catalog still renders, fit column shows the stub glyph)."""
        cmd = ["python3", "tools/kv-calc.py", "--fit-all", "--json"]
        c = card or self.card
        if c:
            cmd += ["--card", c]
        data, _err = await self._run_json(cmd, timeout=30.0)
        return (data or {}).get("variants", {}) or {}

    async def enrich_fits(self, entries: list[CatalogEntry]) -> None:
        """Fit column for the whole catalog via ONE kv-calc --fit-all call
        (the batch replaces the former per-slug fan-out)."""
        variants = await self.fit_all(self.card)
        for e in entries:
            vd = variants.get(e.slug)
            if vd is not None:
                e.fit = FitVerdict.from_dict(vd, card=self.card)
            elif (e.row.kvcalc_key or "").upper() == "SKIP":
                # ik/llama composes (kvcalc_key SKIP) — no vLLM kv-calc fit.
                e.fit = FitVerdict(verdict="skip", card=self.card)

    async def enrich_measurements(self, entries: list[CatalogEntry]) -> None:
        """Catalog measured columns from the SHIPPED BASELINE joined into the
        registry-emit --json contract (catalog-baselines slice 1).

        Replaces BOTH prior sources: the per-slug ``--explain`` fan-out (the
        ~4s/slug TPS leg, #439 option-3) and the coarse BENCHMARKS.md scrape —
        BENCHMARKS.md is the public human/cross-rig ledger, never a machine
        source.  The baseline dict rides the variant row we already loaded, so
        this is a pure in-memory map (no I/O, no subprocess).  ``stale`` is the
        emit-computed pin-staleness verdict (badged).  Slice 2b: the per-rig
        corpus overlay joins here too — ``local_measurement`` carries THIS
        RIG's newest gate numbers for the "yours vs the bar" preview line."""
        local = self.local_measurements()
        for e in entries:
            e.local_measurement = local.get(e.slug)
            b = getattr(e.row, "baseline", None)
            if not b:
                continue
            # Slice 3 (revised): a submission-only entry (no on-rig primary — e.g.
            # 8-card slugs our 4-card rig can't bench) surfaces its BEST cross-rig
            # submission so the catalog isn't blank, tagged submission_rig so
            # tps_label renders it ⑂-labelled (a submission is NOT this rig's own
            # bar; the ⑂ marker + the detail panel keep it honest).
            if b.get("narr_tps") is None and b.get("code_tps") is None:
                subs = b.get("submissions") or {}
                if subs:
                    rc, s = sorted(subs.items())[0]
                    e.measurement = Measurement(
                        narr_tps=s.get("narr_tps"),
                        code_tps=s.get("code_tps"),
                        quality_8pk=s.get("quality_8pk"),
                        date=str(s.get("date") or ""),
                        source="submission",
                        stale=s.get("stale"),
                        submission_rig=rc,
                    )
                continue
            e.measurement = Measurement(
                narr_tps=b.get("narr_tps"),
                code_tps=b.get("code_tps"),
                quality_8pk=b.get("quality_8pk"),
                date=str(b.get("date") or ""),
                source="baseline",
                stale=b.get("stale"),
            )

    def local_measurements(self) -> dict[str, LocalMeasured]:
        """The per-rig corpus overlay (slice 2b): THIS RIG's newest #249 record
        per variant slug from results/measurement-records/*.jsonl (written by
        rebench-full's completion block).  Pure filesystem read; {} when the
        corpus is empty/absent.

        Newest = the record's _recorded_at stamp when present, else the file's
        mtime + line order (records append; later lines are later runs)."""
        base = self.repo_root / "results" / "measurement-records"
        if not base.is_dir():
            return {}
        import datetime as _dt

        # Per-field NEWEST merge (slice 2c). bench.sh emits a TPS-only record and
        # quality-test.sh a quality-only record, so a slug's newest TPS and newest
        # 8pk can live in DIFFERENT records. Show the latest of EACH: running bench
        # 3× → the 3rd run's TPS wins (older ones stay in the append-only corpus);
        # a later quality-test run adds its 8pk without clobbering the TPS.
        tps_best: dict[str, tuple[float, dict]] = {}
        q_best: dict[str, tuple[float, dict]] = {}
        for f in sorted(base.glob("*.jsonl")):
            try:
                mtime = f.stat().st_mtime
                lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for i, ln in enumerate(lines):
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                slug = r.get("_tag")
                if not slug:
                    continue
                stamp = r.get("_recorded_at") or ""
                try:
                    ts = _dt.datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()
                except ValueError:
                    ts = mtime + i * 1e-6
                ext = r.get("measured_extensions") or {}
                by_ctx = ext.get("decode_tps_by_ctx") or {}
                decode = next(iter(by_ctx.values()), None)
                date = stamp[:10] if stamp else _dt.date.fromtimestamp(mtime).isoformat()
                # Only a REAL user-facing bench (bench.sh / rebench-full →
                # result_class "bench-measured") may drive the perf columns. The
                # compose-optimizer writes `boot-fit-measured` boot-fit probes
                # (degenerate ttft ~1ms, synthetic ~475 TPS) into the SAME dir;
                # those are internal fit checks, not the rig's bench, and must
                # never surface here (they were showing as the slug's TPS).
                rc = (r.get("result_class") or "").strip().lower()
                has_tps = (
                    decode is not None
                    or ext.get("narr_tps") is not None
                    or ext.get("code_tps") is not None
                )
                if rc == "bench-measured" and has_tps:
                    if slug not in tps_best or ts > tps_best[slug][0]:
                        tps_best[slug] = (ts, {
                            "decode_tps": decode, "narr_tps": ext.get("narr_tps"),
                            "code_tps": ext.get("code_tps"),
                            "engine_pin": r.get("engine_pin"), "date": date,
                        })
                if ext.get("quality_8pk") or ext.get("quality_8pk_think_on"):
                    if slug not in q_best or ts > q_best[slug][0]:
                        q_best[slug] = (ts, {
                            "quality_8pk": ext.get("quality_8pk"),
                            "quality_8pk_think_on": ext.get("quality_8pk_think_on"),
                            "engine_pin": r.get("engine_pin"), "date": date,
                        })
        out: dict[str, LocalMeasured] = {}
        for slug in set(tps_best) | set(q_best):
            t = tps_best.get(slug, (0.0, {}))[1]
            q = q_best.get(slug, (0.0, {}))[1]
            out[slug] = LocalMeasured(
                decode_tps=t.get("decode_tps"),
                narr_tps=t.get("narr_tps"),
                code_tps=t.get("code_tps"),
                quality_8pk=q.get("quality_8pk"),
                quality_8pk_think_on=q.get("quality_8pk_think_on"),
                engine_pin=t.get("engine_pin") or q.get("engine_pin"),
                date=max(t.get("date", ""), q.get("date", "")),
            )
        return out

    def _read_benchmarks_md(self) -> str:
        path = self.repo_root / "BENCHMARKS.md"
        try:
            return path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def lan_ip(self) -> str:
        """The rig's LAN IP for user-facing endpoint URLs (F3) — the SAME
        derivation as the launchers (layer rule, #512 precedence): ``LANIP`` from
        the shell or the club-3090 settings (the one loader, #1466) → the shared
        `c3_lan_ip` helper (subshell-contained; comfyui-paths.sh sets studio
        paths at source time) → localhost.
        Cached for the session (the LAN IP doesn't move under a running TUI)."""
        cached = getattr(self, "_lan_ip_cache", "")
        if cached:
            return cached
        import subprocess
        ip = (self.setting("LANIP") or "").strip()
        if not ip:
            helper = self.repo_root / "services" / "comfyui" / "comfyui-paths.sh"
            if helper.is_file():
                try:
                    ip = subprocess.run(
                        ["bash", "-c", f". '{helper}' >/dev/null 2>&1; c3_lan_ip"],
                        capture_output=True, text=True, timeout=5,
                    ).stdout.strip()
                except Exception:
                    ip = ""
        self._lan_ip_cache = ip or "localhost"
        return self._lan_ip_cache

    # ── READ: explain (Tier-3 detail) ────────────────────────────────────────────

    async def explain(self, slug: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        """switch.sh --explain <slug> --json — full per-slug story."""
        data, err = await self._run_json(
            ["bash", "scripts/switch.sh", "--explain", slug, "--json"], timeout=45.0
        )
        if data is None:
            return None, err
        return data, None

    # ── READ/WRITE: a slug's weights folders (#1814) ───────────────────────────────
    #
    # scripts/weights.sh owns every rule (which folders a compose mounts, who else
    # uses them, what a removal may delete and when it must refuse); c3 only shows
    # its JSON and routes the removal through the confirm gate.  The model dir is
    # passed explicitly so the script looks where the Catalog's weights column does.

    async def _weights_json(self, args: list[str], timeout: float) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        data, err = await self._run_json(
            ["bash", "scripts/weights.sh", *args, "--json", "--model-dir", self.weights_model_dir()],
            timeout=timeout,
        )
        if data is None:
            return None, err
        if not isinstance(data, dict):
            return None, "unexpected output from weights.sh"
        if data.get("error") and "slug" not in data:
            return None, str(data["error"])
        return data, None

    async def weights_folders(self, slug: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        """``weights.sh show <slug> --json`` — each folder: path, resolved path,
        state, size, and the other slugs with weights there."""
        return await self._weights_json(["show", slug], timeout=180.0)

    async def weights_remove_plan(
        self, slug: str, *, allow_shared: bool = False
    ) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        """``weights.sh remove <slug> --dry-run --json`` — exactly what a removal
        would delete, what it frees, and every refusal.  Deletes nothing."""
        args = ["remove", slug, "--dry-run"] + (["--allow-shared"] if allow_shared else [])
        return await self._weights_json(args, timeout=180.0)

    def weights_remove(
        self, slug: str, *, digest: str, allow_shared: bool = False, summary: str = ""
    ) -> ActionPlan:
        """The removal itself (WRITE — confirm-gated, never spawned in tests).

        ``--digest`` pins it to the dry run the user just read: weights.sh
        recomputes every check and refuses if the plan changed.  No GPU claim, so
        no reconcile gate, but always a confirm."""
        if not digest:
            raise ValueError("weights_remove needs the dry run's digest")
        cmd = ["bash", "scripts/weights.sh", "remove", slug, "--yes", "--digest", digest,
               "--model-dir", self.weights_model_dir()]
        if allow_shared:
            cmd.append("--allow-shared")
        return ActionPlan(
            kind="weights_remove",
            cmd=cmd,
            description=summary or f"remove {slug} weights",
            requires_reconcile=False,
            requires_confirm=True,
        )

    # ── READ: fit ──────────────────────────────────────────────────────────────────

    async def fit(self, slug: str, card: Optional[str] = None) -> FitVerdict:
        """kv-calc.py --fit <slug> --card <card> --json."""
        card = card or self.card
        data, err = await self._run_json(
            ["python3", "tools/kv-calc.py", "--fit", slug, "--card", card, "--json"],
            timeout=40.0,
        )
        if data is None:
            return FitVerdict(verdict="unknown", card=card, error=err or "")
        return FitVerdict.from_dict(data, card=card)

    # ── READ: BYO check ──────────────────────────────────────────────────────────────

    def _bring_hf_home(self) -> Path:
        """The HF_HOME the lane's pull.sh runs under: env HF_HOME when set,
        else the models-disk cache (same convention as run_weights_download —
        multi-GB staging stays off the root disk).  run_bring_download PINS
        the child to this value, so probe and download can't diverge."""
        return Path(
            os.environ.get("HF_HOME")
            or (Path(self.weights_model_dir()) / ".cache" / "huggingface")
        )

    def bring_pull_dir(self, repo: str) -> Path:
        """The CONTRACT-2 pull dir a brought repo's weights land in
        (``<hf_home>/club3090/pulls/<sanitized>``).  Mirrors
        scripts/lib/profiles/downloader.py pull_dir/sanitize_slug — a path
        COMPUTATION only, no I/O."""
        s = re.sub(r"[^a-z0-9._-]+", "-", repo.strip().lower())
        s = re.sub(r"-{2,}", "-", s).strip("-._") or "model"
        return self._bring_hf_home() / "club3090" / "pulls" / s

    def bring_weights_present(self, repo: str) -> bool:
        """§2b-6/7 — weights-on-disk probe for a brought repo: the pull dir
        holds at least one weight blob and no ``.incomplete`` staging tree
        remains (downloader deletes it on success, leaves none on failure)."""
        d = self.bring_pull_dir(repo)
        if not d.is_dir() or (d / ".incomplete").exists():
            return False
        try:
            return any(d.glob("*.safetensors")) or any(d.glob("*.gguf"))
        except OSError:
            return False

    def bring_download_in_progress(
        self, repo: str, expected_gb: Optional[float] = None
    ) -> Optional[dict]:
        """Disk-truth in-progress probe for a brought download (club-3090 #617).

        Returns ``{"in_progress": True, "pid": int, "pct": <0-100|None>}`` when a
        LIVE download lock is held for this repo — downloader.py writes
        ``<pull_dir>/.download.lock/pid`` = holder PID + UTC start on acquire and
        removes it on release. Unlike the in-memory ``_active_bring_download``
        tracker, this survives a c3 restart AND sees a download started outside
        this session (e.g. a bare ``pull.sh --apply-swap``), so the fit-check can
        REFLECT a running download instead of re-offering [D] and stacking a
        duplicate. Returns None when no lock, a STALE lock (dead holder), or an
        unreadable one. A cheap stat — safe to call on every fit-check render.
        ``pct`` from ``.incomplete`` bytes / ``expected_gb`` when the size is
        known, else None."""
        d = self.bring_pull_dir(repo)
        try:
            raw = (d / ".download.lock" / "pid").read_text(
                encoding="utf-8"
            ).splitlines()
            pid = int(raw[0].strip())
        except (OSError, ValueError, IndexError):
            return None
        if pid <= 0:
            return None
        try:
            os.kill(pid, 0)                 # signal 0 = liveness probe
        except ProcessLookupError:
            return None                     # stale (dead holder) — not running
        except PermissionError:
            pass                            # alive, just not ours
        except OSError:
            return None
        pct = None
        if expected_gb and expected_gb > 0:
            try:
                got = sum(
                    f.stat().st_size
                    for f in (d / ".incomplete").rglob("*")
                    if f.is_file()
                )
                pct = max(0, min(100, int(got / (expected_gb * 1e9) * 100)))
            except OSError:
                pct = None
        return {"in_progress": True, "pid": pid, "pct": pct}

    def last_swap_compose(self) -> str:
        """The serve-locally compose emitted by the most recent Route-C
        apply-swap download ("" if none). Captured from pull.sh's
        ``[apply-swap] compose: <path>`` line; ② Serve serves it directly."""
        return getattr(self, "_last_swap_compose", "")

    async def run_bring_download(
        self,
        repo: str,
        profile_like: str,
        *,
        apply_swap: bool = False,
        emit_only: bool = False,
        gguf_includes: Optional[list[str]] = None,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> Any:
        """§2b-6 — the lane's weights download: the REAL ``pull.sh`` run
        (Path B: SHA-verified fetch into the pull dir + serve-locally compose
        emission).  A DISK write, NO GPU claim — the pane's [D] press is the
        confirm, same discipline as the catalog Download.  Shares the single
        download runner (one download at a time).  HF_HOME is pinned to the
        SAME value the presence probe reads.  WIRED-BUT-MOCK-ONLY in tests
        (conftest blocks the real spawn)."""
        env = dict(os.environ)
        env.setdefault("HF_HOME", str(self._bring_hf_home()))
        self._apply_hf_token(env)
        self._last_swap_compose = ""
        log = DownloadLog(f"bring-{repo.rsplit('/', 1)[-1]}", ["(bring)", repo])

        def _capture(line: str) -> None:
            # Route-C apply-swap prints "[apply-swap] compose: <path>" — capture
            # it so ② Serve can serve the emitted sibling-clone compose.
            marker = "[apply-swap] compose:"
            if marker in line:
                self._last_swap_compose = line.split(marker, 1)[1].strip()
            if on_line is not None:
                on_line(line)

        emit = self._tee(_capture, log)
        if log.path:
            emit(f"[log] {log.path}")
        blockers, notes = self.download_preflight()
        for n in notes:
            emit(n)
        if blockers:
            for b in blockers:
                emit(b)
            st = self._preflight_failed_state("download", blockers)
            log.complete(st)
            return st
        self._download_runner.set_callbacks(on_line=emit, on_complete=log.complete)
        if gguf_includes:
            # GGUF bring (route-G): pull.sh is the SAFETENSORS evaluate/download
            # path — it ABORTS `unsupported-format (no config.json)` on a GGUF repo.
            # So fetch the picked quant's files DIRECTLY into the pull dir.
            # One `--include` per pattern.  (2026-07-09 dogfood.)
            #
            # #804: this used to build a bare `hf download` argv, which inherits
            # huggingface_hub's hard-coded 50 GB MAX_HTTP_DOWNLOAD_SIZE ceiling on
            # the classic path — a client-side POLICY refusal, not flakiness, so
            # retrying is futile. Large monolithic GGUFs are exactly the files that
            # hit it (laguna-s-2.1-Q4_K_M.gguf, 96 GB, single file), and this funnel
            # is exactly the path they take. Routed through the #855 module CLI so a
            # GGUF pull gets the resilience ladder: classic LFS -> opt-in Xet ->
            # per-attempt re-resolved raw curl, each rung announcing why the
            # previous failed, and every rung sha256-gated against x-linked-etag.
            # --verify-in-place adopts an already-correct file on a re-run instead
            # of re-pulling it (a 96 GB file is not something to re-fetch to learn
            # it was already fine).
            pull = self.bring_pull_dir(repo)
            env.setdefault("HF_HUB_DISABLE_XET", "1")
            env.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "30")
            if not env.get("HF_TOKEN"):
                try:
                    tok = (Path.home() / ".cache" / "huggingface" / "token").read_text(
                        encoding="utf-8").strip()
                    if tok:
                        env["HF_TOKEN"] = tok
                except OSError:
                    pass
            cmd = ["python3", "scripts/lib/profiles/hf_fetch.py", repo,
                   "--local-dir", str(pull), "--verify-in-place"]
            for pat in gguf_includes:
                cmd += ["--include", pat]
        else:
            cmd = ["bash", "scripts/pull.sh", repo, "--profile-like", profile_like]
            if apply_swap:
                # The BYO weight-swap ACTION: download the brought weights AND emit a
                # serve-locally clone of the sibling compose (--model at the weights).
                cmd.append("--apply-swap")
            if emit_only:
                # Weights already on disk — skip the download, JUST emit the serve
                # compose (do_download=False).  ② Serve uses this so a present-weights
                # serve needs no [D] step.  Only meaningful alongside --apply-swap.
                cmd.append("--emit-only")
        log.line(f"# cmd: {' '.join(map(str, cmd))}")
        return await self._download_runner.start_raw(
            cmd,
            env=env,
            run_type="download",
            parser=None,
        )

    async def bring_inspect(self, repo: str) -> ArtifactInventory:
        """Bring-funnel stage-1 INSPECT (design §2b-1): the deriver's artifact
        inventory for an HF repo — what formats/quants it carries, BEFORE any
        engine/template is shown.  READ-only (HF API metadata; never downloads
        a weight).  A GGUF-only repo comes back as a first-class bring with
        its variants enumerated; the staged Bring UI reveals nothing
        template-side until this succeeds."""
        data, err = await self._run_json(
            [
                "python3",
                "scripts/lib/profiles/deriver.py",
                "--inventory",
                repo,
                "--json",
            ],
            timeout=60.0,
        )
        if data is None:
            return ArtifactInventory(repo=repo, error=err or "no output")
        return ArtifactInventory.from_dict(data)

    async def hf_search(self, query: str, limit: int = 20) -> tuple[list[dict], Optional[str]]:
        """HF repo DISCOVERY for the ① Bring search front-end ([f] / the
        "Search HF" button).  Same seam as ``bring_inspect``: the app never
        does network I/O — the stdlib urllib CLI
        ``scripts/lib/profiles/hf_search.py`` hits the hub's search API as a
        subprocess and prints the JSON row contract.  Returns (rows, error);
        an EMPTY list with no error is a valid "no results", NOT a failure."""
        data, err = await self._run_json(
            [
                "python3",
                "scripts/lib/profiles/hf_search.py",
                query,
                "--limit",
                str(limit),
                "--json",
            ],
            timeout=20.0,
        )
        if data is None:
            return [], err or "no output"
        if not isinstance(data, list):
            return [], f"unexpected payload: expected a JSON array (got {type(data).__name__})"
        return [r for r in data if isinstance(r, dict)], None

    async def byo_check(self, repo: str, profile_like: str) -> ByoResult:
        """pull.sh <repo> --profile-like <key> --dry-run --json.

        ``--dry-run`` forces Path B (evaluate only, never download/emit), so this
        is safe to call live.  The structured ``swap_path`` block drives the
        Route-C reuse suggestion in the BYO pane.
        """
        data, err = await self._run_json(
            [
                "bash",
                "scripts/pull.sh",
                repo,
                "--profile-like",
                profile_like,
                "--dry-run",
                "--json",
            ],
            timeout=90.0,
        )
        if data is None:
            return ByoResult(repo=repo, profile_like=profile_like, error=err or "no output")
        res = ByoResult.from_dict(repo, profile_like, data)
        if not res.error and not res.facts:
            # C4-rev / ModelSpec M2–M3: enrich with the deriver's TYPED,
            # provenance-labeled ModelSpec so ⑤ Promote can auto-fill the arch
            # dims.  Best-effort: any failure keeps facts None and the
            # scaffold's <...> placeholders stay placeholders.  Read-only
            # derive — no download, no write.
            res.facts = await self._deriver_spec(repo)
        # The evaluate leg is safetensors-only BY DESIGN (the deriver's fit math
        # reads config.json), so a GGUF-only repo aborts `unsupported-format`
        # here even though route-G handles it first-class.  Intercept exactly
        # that verdict, confirm the format from the inventory (error path only —
        # the success path pays no extra API call), and redirect to the quant
        # picker instead of surfacing a dead-end the user reads as "downloads
        # are broken" (2026-07-27 community triage: a DavidAU *-GGUF repo +
        # `--profile-like llamacpp/…` looked like a c3 download failure).
        if res.fit_verdict == "unsupported-format":
            inv = await self.bring_inspect(repo)
            n = len(getattr(inv, "gguf_variants", None) or [])
            if not getattr(inv, "error", "") and n and not inv.has_safetensors:
                if self.profile_like_is_gguf_engine(profile_like):
                    note = (
                        f"GGUF-only repo — {n} quant(s) discovered. Pick one to "
                        f"fit-check against {profile_like} (size-fit; the full "
                        "gate math is safetensors-only)."
                    )
                else:
                    note = (
                        f"GGUF-only repo — {n} quant(s) discovered, but "
                        f"{profile_like} is a safetensors engine. Pick a quant "
                        "and a GGUF-engine sibling (llamacpp / ik-llama / "
                        "beellama)."
                    )
                return ByoResult(
                    repo=repo, profile_like=profile_like, arch="gguf",
                    eligible=False, fit_verdict="gguf-pick-quant", note=note,
                )
        return res

    # C4-rev / ModelSpec M2: read-only deriver probe — emits the TYPED
    # ModelSpec (provenance-labeled dims: config.json facts vs the 131072
    # fallback vs GGUF-header estimates) as one JSON object on stdout via the
    # deriver's own `--spec-json` flag.  Replaces the old hand-rolled rename
    # table (`_DERIVER_FACTS_SRC`) AND its second config.json fetch — the
    # vision heuristic now lives in the deriver proper.  A failure yields None
    # (placeholders).
    async def _deriver_spec(self, repo: str) -> Optional["ModelSpec"]:
        """The repo's typed ModelSpec, or None on ANY failure."""
        try:
            data, _err = await self._run_json(
                [
                    "python3", "-m", "scripts.lib.profiles.deriver",
                    "--spec-json", repo,
                ],
                timeout=60.0,
            )
            if isinstance(data, dict):
                from scripts.lib.profiles.model_spec import ModelSpec

                return ModelSpec.from_dict(data)
        except Exception:
            pass
        return None

    # GGUF-engine slug prefixes (the registry's engine path segment) — the
    # engines whose sibling composes route-G can clone.  vllm (safetensors)
    # is deliberately absent.
    _GGUF_ENGINE_PREFIXES = frozenset({"llamacpp", "ik-llama", "beellama"})

    def profile_like_is_gguf_engine(self, profile_like: str) -> bool:
        """True iff the slug's engine segment is a GGUF engine (route-G clonable)."""
        return (profile_like or "").split("/", 1)[0] in self._GGUF_ENGINE_PREFIXES

    # Topology → card count (same tokens as funnel_slug_options / compose paths).
    _GGUF_TOPO_CARDS = {
        "single": 1, "dual": 2, "multi3": 3, "multi4": 4, "multi8": 8,
    }
    # Sibling drafter / MTP / DFlash flags to strip for a foreign brought model
    # (their values point at Qwen/Anbeeld draft paths that won't match the bring).
    _GGUF_STRIP_SPEC_FLAGS = frozenset({
        "--spec-type",
        "--spec-draft-model",
        "--spec-draft-n-max",
        "--spec-draft-ngl",
        "--spec-dflash-cross-ctx",
        "--spec-dflash-n-max",
    })

    def topology_cards_for_profile(self, profile_like: str) -> int:
        """Card count for a registry slug from its compose path topology segment."""
        path = ""
        try:
            from scripts.lib.profiles.compose_registry import get_registry
            entry = get_registry().get(profile_like) or {}
            path = str(entry.get("compose_path") or "")
        except Exception:
            path = ""
        for part in path.replace("\\", "/").split("/"):
            if part in self._GGUF_TOPO_CARDS:
                return self._GGUF_TOPO_CARDS[part]
        # Fallback: token in the profile-like string itself.
        for tok, n in self._GGUF_TOPO_CARDS.items():
            if tok in (profile_like or "").replace("\\", "/").split("/"):
                return n
        return 1

    def byo_check_gguf(
        self,
        repo: str,
        profile_like: str,
        *,
        quant: str,
        size_gb: float,
        card_vram_gb: Optional[float] = None,
        companion_gb: float = 0.0,
        per_card_gb: float = 24.0,
        spec: Optional["ModelSpec"] = None,
    ) -> ByoResult:
        """Phase 4 route-G: GGUF fit without the vLLM/safetensors deriver.

        Weights = selected ``.gguf`` size (+ optional companion_gb for mmproj /
        mtp draft).  Budget = ``card_vram_gb`` if given, else
        ``per_card_gb × topology_cards(profile_like)`` so dual/multi siblings
        are judged against combined VRAM (not always one 24 GB card).

        ``spec`` (P3 / ModelSpec M3): the typed GGUF header ModelSpec from
        :meth:`gguf_header_facts` — threaded onto ``ByoResult.facts`` so the
        ⑤ Promote scaffold auto-fills arch dims instead of staying
        pure-template. None keeps every placeholder as-is."""
        if not quant:
            return ByoResult(
                repo=repo, profile_like=profile_like,
                error="pick a GGUF quant first",
            )
        cards = self.topology_cards_for_profile(profile_like)
        budget = float(card_vram_gb) if card_vram_gb is not None else (
            float(per_card_gb) * max(1, cards)
        )
        topo = next(
            (t for t, n in self._GGUF_TOPO_CARDS.items() if n == cards),
            f"{cards}×card",
        )
        # Conservative: weights + companions + 2 GiB KV/runtime headroom.
        need = float(size_gb or 0) + float(companion_gb or 0) + 2.0
        size_bit = f"{size_gb:.1f} GiB" if size_gb > 0 else "size unknown"
        comp_bit = f" + {companion_gb:.1f} GiB companions" if companion_gb > 0 else ""
        budget_bit = f"{budget:.0f} GiB ({topo})"
        if size_gb <= 0:
            verdict = "fits-constrained"
            note = f"GGUF {quant} · {size_bit}{comp_bit} — assume constrained on {budget_bit}"
        elif need <= budget * 0.85:
            verdict = "fits-clean"
            note = (
                f"GGUF {quant} · {size_bit}{comp_bit} + ~2 GiB headroom ≤ {budget_bit}"
            )
        elif need <= budget:
            verdict = "fits-constrained"
            note = f"GGUF {quant} · {size_bit}{comp_bit} tight on {budget_bit}"
        else:
            verdict = "wont-fit"
            note = (
                f"GGUF {quant} · {size_bit}{comp_bit} + overhead exceeds {budget_bit}"
            )
        eligible = verdict != "wont-fit"
        return ByoResult(
            repo=repo,
            profile_like=profile_like,
            arch="gguf",
            eligible=eligible,
            fit_verdict=verdict,
            note=note,
            # Route G = GGUF serve-locally via a GGUF-engine sibling compose.
            route="G" if eligible else None,
            sibling_slug=profile_like if eligible else None,
            quant_match=quant,
            drop_spec_config=False,
            # P3 / ModelSpec M3: GGUF header dims (provenance-labeled) for
            # the ⑤ Promote scaffold; None keeps every placeholder as-is.
            facts=spec,
            error="",
        )

    async def gguf_header_facts(
        self,
        repo: str,
        files: list[str],
        *,
        size_gb: Optional[float] = None,
    ) -> Optional["ModelSpec"]:
        """P3 / ModelSpec M3: the GGUF header KV facts for a brought repo as a
        TYPED, provenance-labeled ModelSpec (``gguf-header:<arch>.<kv>``
        sources) — the route-G fix so ⑤ Promote stops dead-ending
        pure-template on GGUF-only repos.

        Resolution order: an on-disk ``.gguf`` in the CONTRACT-2 pull dir
        (post-[D]: exact repo-relative match first, else any non-mmproj
        ``*.gguf``), else a bounded HTTP range probe of the repo's first
        listed file via the deriver (pre-[D]; header-only, never a full
        download). Any failure → ``None`` — the scaffold keeps its ``<...>``
        placeholders instead of fabricating."""
        import asyncio
        import os

        from scripts.lib.profiles.model_spec import ModelSpec

        def _spec(facts: Optional[dict]) -> Optional["ModelSpec"]:
            return ModelSpec.from_gguf_facts(facts) if facts else None

        try:
            # Inside the try: an unresolvable `scripts` package must degrade
            # to None (placeholders stay), never raise out of the fit-check.
            from scripts.lib.profiles import deriver as _deriver

            d = self.bring_pull_dir(repo)
            # 1) exact repo-relative match (the picked quant's own files)
            for rel in files:
                p = d / str(rel)
                if p.is_file():
                    s = _spec(await asyncio.to_thread(
                        _deriver.gguf_facts_from_file,
                        str(p), model_id=repo, weight_gb=size_gb,
                    ))
                    if s:
                        return s
            # 2) any non-mmproj GGUF already on disk (multi-part: shard 1)
            if d.is_dir():
                local = sorted(
                    p for p in d.rglob("*.gguf")
                    if not p.name.lower().startswith("mmproj")
                )
                if local:
                    s = _spec(await asyncio.to_thread(
                        _deriver.gguf_facts_from_file,
                        str(local[0]), model_id=repo, weight_gb=size_gb,
                    ))
                    if s:
                        return s
            # 3) remote: bounded range probe of the first listed repo file
            if files:
                s = _spec(await asyncio.to_thread(
                    _deriver.gguf_facts_from_repo,
                    repo, str(files[0]), _deriver.default_probe_fetcher(),
                    self.hf_token() or None,
                    model_id=repo, weight_gb=size_gb,
                ))
                if s:
                    return s
        except Exception:
            pass
        return None

    @staticmethod
    def _normalize_compose_command(raw) -> list:
        """Ship GGUF siblings use ``command: >-`` (folded scalar → str).  List-
        form is only for tests.  Never ``list(str)`` (one arg per character)."""
        import shlex

        if raw is None:
            return []
        if isinstance(raw, str):
            return shlex.split(raw)
        if isinstance(raw, (list, tuple)):
            return [str(x) for x in raw]
        return shlex.split(str(raw))

    @staticmethod
    def _gguf_nextn_predict_layers(path: str) -> int:
        """The GGUF ``<arch>.nextn_predict_layers`` value = the model's EMBEDDED MTP
        (self-speculation) layer count; 0 when absent.  Minimal stdlib GGUF-metadata
        parser — the ``gguf`` package isn't in the c3 venv.  Early-returns on the key
        (it sits with the arch hyper-params, before the big tokenizer arrays)."""
        import struct
        _S = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        try:
            with open(path, "rb") as f:
                if f.read(4) != b"GGUF":
                    return 0
                (ver,) = struct.unpack("<I", f.read(4))
                if ver < 2:
                    return 0
                f.read(8)                                    # tensor_count
                (kvc,) = struct.unpack("<Q", f.read(8))      # metadata_kv_count

                def _skip(vt: int) -> None:
                    if vt in _S:
                        f.seek(_S[vt], 1)
                    elif vt == 8:                            # string
                        (n,) = struct.unpack("<Q", f.read(8)); f.seek(n, 1)
                    elif vt == 9:                            # array
                        (et,) = struct.unpack("<I", f.read(4))
                        (cnt,) = struct.unpack("<Q", f.read(8))
                        if et in _S:
                            f.seek(_S[et] * cnt, 1)
                        elif et == 8:
                            for _ in range(cnt):
                                (m,) = struct.unpack("<Q", f.read(8)); f.seek(m, 1)
                        else:
                            raise ValueError(f"nested array type {et}")
                    else:
                        raise ValueError(f"value type {vt}")

                for _ in range(kvc):
                    (kl,) = struct.unpack("<Q", f.read(8))
                    key = f.read(kl)
                    (vt,) = struct.unpack("<I", f.read(4))
                    if key.endswith(b".nextn_predict_layers"):
                        if vt in (0, 2, 4, 10):              # uint 8/16/32/64
                            return int.from_bytes(f.read(_S[vt]), "little")
                        if vt in (1, 3, 5, 11):              # int 8/16/32/64
                            return int.from_bytes(f.read(_S[vt]), "little", signed=True)
                        return 1                             # present, odd type
                    _skip(vt)
        except Exception:
            return 0
        return 0

    def gguf_has_embedded_mtp(self, path: str) -> bool:
        """True iff the GGUF carries an EMBEDDED MTP head (``nextn_predict_layers``
        ≥ 1) — activated by ``--spec-type draft-mtp`` with NO separate draft model,
        distinct from an EXTERNAL ``mtp-*.gguf`` drafter (which uses
        ``--spec-draft-model`` too)."""
        return self._gguf_nextn_predict_layers(path) >= 1

    def _rewrite_gguf_command(
        self,
        cmd: list,
        *,
        model_mount: str,
        mmproj_mount: str = "",
        mtp_draft_mount: str = "",
        embedded_mtp: bool = False,
    ) -> list:
        """Rewrite sibling argv for a brought GGUF:

        * ``--model`` / ``-m`` → brought weights mount
        * ``--mmproj`` rewritten (not only append-if-missing) when projector set
        * strip sibling ``--spec-*`` drafter flags (wrong vocab / missing paths)
        * if brought ``mtp-*.gguf`` present, wire as ``--spec-draft-model`` +
          ``--spec-type draft-mtp``
        """
        out: list = []
        i = 0
        n = len(cmd)
        while i < n:
            tok = str(cmd[i])
            # Strip ALL sibling --spec-* drafter / MTP / DFlash flags (+ value).
            if tok.startswith("--spec-"):
                if "=" in tok:
                    i += 1
                    continue
                i += 1
                if i < n and not str(cmd[i]).startswith("-"):
                    i += 1
                continue
            # --model= / -m= form
            if tok.startswith("--model=") or tok.startswith("-m="):
                out.append(f"--model={model_mount}")
                i += 1
                continue
            if tok in ("--model", "-m") and i + 1 < n:
                # Keep -m if sibling used it; otherwise --model.
                out += [tok, model_mount]
                i += 2
                continue
            # --mmproj: rewrite value when we have a brought projector; drop sibling
            # projector when we don't (foreign vision projector would be wrong).
            if tok.startswith("--mmproj="):
                if mmproj_mount:
                    out.append(f"--mmproj={mmproj_mount}")
                i += 1
                continue
            if tok == "--mmproj":
                if mmproj_mount:
                    out += ["--mmproj", mmproj_mount]
                # skip sibling value either way
                i += 1
                if i < n and not str(cmd[i]).startswith("-"):
                    i += 1
                continue
            out.append(cmd[i])
            i += 1
        # Ensure --model present.
        has_model = any(
            str(x) in ("--model", "-m") or str(x).startswith("--model=")
            or str(x).startswith("-m=")
            for x in out
        )
        if not has_model:
            out += ["--model", model_mount]
        # mmproj: if sibling had none and we have a projector, append.
        if mmproj_mount and not any(
            str(x) == "--mmproj" or str(x).startswith("--mmproj=") for x in out
        ):
            out += ["--mmproj", mmproj_mount]
        # Spec-decode, after stripping the sibling's own drafter flags:
        #   • EXTERNAL drafter (a brought mtp-*.gguf, e.g. migtissera Tess) →
        #     --spec-draft-model + --spec-type draft-mtp
        #   • else EMBEDDED MTP head (nextn baked into the main gguf, e.g. bartowski
        #     / unsloth builds) → --spec-type draft-mtp WITH NO draft model
        # External wins if somehow both are present (the preferred path on this rig).
        if mtp_draft_mount:
            out += [
                "--spec-draft-model", mtp_draft_mount,
                "--spec-type", "draft-mtp",
            ]
        elif embedded_mtp:
            out += ["--spec-type", "draft-mtp"]   # activate the embedded nextn head
        return out

    def emit_gguf_compose(
        self,
        profile_like: str,
        weights_host_file: str,
        *,
        served_name: str = "",
        mmproj_host_file: str = "",
        mtp_draft_host_file: str = "",
        embedded_mtp: bool = False,
    ) -> dict:
        """Clone a GGUF-engine sibling compose with --model → the downloaded .gguf.

        Handles ``command: >-`` (str) via shlex; strips sibling drafter flags;
        rewrites ``--mmproj`` when a projector is provided.  Returns
        ``{compose_path, compose_yaml, error}``.
        """
        import yaml
        from pathlib import Path as _P

        try:
            from scripts.lib.profiles.compose_registry import get_registry
        except Exception as exc:
            return {"compose_path": "", "compose_yaml": "", "error": f"registry: {exc}"}
        entry = get_registry().get(profile_like)
        if entry is None:
            return {
                "compose_path": "", "compose_yaml": "",
                "error": f"unknown profile-like {profile_like!r}",
            }
        compose_rel = entry.get("compose_path") or ""
        compose_file = self.repo_root / compose_rel
        if not compose_file.is_file():
            return {
                "compose_path": "", "compose_yaml": "",
                "error": f"sibling compose missing: {compose_rel}",
            }
        try:
            doc = yaml.safe_load(compose_file.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"compose_path": "", "compose_yaml": "", "error": f"yaml: {exc}"}
        services = (doc or {}).get("services") or {}
        if not services:
            return {"compose_path": "", "compose_yaml": "", "error": "no services"}
        _svc_name, svc = next(iter(services.items()))
        cmd = self._normalize_compose_command(svc.get("command"))
        # Brought GGUFs live UNDER MODEL_DIR (the pull dir), and the sibling
        # already mounts MODEL_DIR → /models (its `-m /models/<rel>`).  So address
        # each file at /models/<realpath-relative-to-MODEL_DIR> and mount MODEL_DIR
        # ONCE — never per-file INTO /models: that races the sibling's own /models
        # mount and dies at boot with "read-only file system" (OCI can't create the
        # /models/brought-* mountpoints inside an already-mounted /models — the
        # 2026-07-09 live-boot ExitCode 128).  ``realpath`` also follows the pull-dir
        # symlink into the curated store.
        model_dir = os.path.realpath(self.weights_model_dir())
        second_dir = self.second_model_dir()
        extra_vols: list[str] = []

        def _container_path(host_file: str, tag: str) -> str:
            rp = os.path.realpath(host_file)
            rel = os.path.relpath(rp, model_dir)
            if not rel.startswith(".."):
                return "/models/" + rel            # covered by the MODEL_DIR mount
            rel = os.path.relpath(rp, os.path.realpath(second_dir)) if second_dir else ".."
            if not rel.startswith("..") and os.path.realpath(self.weights_path(rel)) == rp:
                return "/models/" + rel            # the serve mounts it there from the second disk
            cp = f"/brought/{tag}-{_P(rp).name}"    # outside MODEL_DIR → its own mount
            extra_vols.append(f"{rp}:{cp}:ro")
            return cp

        mount = _container_path(weights_host_file, "model")
        mmproj_mount = (
            _container_path(mmproj_host_file, "mmproj") if mmproj_host_file else ""
        )
        mtp_mount = (
            _container_path(mtp_draft_host_file, "mtp") if mtp_draft_host_file else ""
        )
        svc["command"] = self._rewrite_gguf_command(
            cmd,
            model_mount=mount,
            mmproj_mount=mmproj_mount,
            mtp_draft_mount=mtp_mount,
            embedded_mtp=embedded_mtp,
        )

        def _abs_vol(v: str) -> str:
            """Relocatable volume.  The /models mount source may be
            ``${MODEL_DIR:-../relative}`` — whose ``:-`` defeats a naive ``split(':')``
            — so key off the ``:/models`` TARGET and replace everything before it with
            the absolute MODEL_DIR (drops the relative fallback so the compose works
            from any dir).  Other simple relative bind srcs → absolute vs the sibling
            dir; ``${..}`` / absolute / named-volume srcs pass through."""
            i = v.find(":/models")
            if i != -1 and v[i + 8:i + 9] in ("", ":"):   # ':/models' or ':/models:mode'
                return f"{model_dir}{v[i:]}"
            if "${" not in v:
                parts = v.split(":")
                if len(parts) >= 2 and parts[0].startswith(("./", "../")):
                    abs_src = os.path.abspath(
                        os.path.join(compose_file.parent, parts[0])
                    )
                    return f"{abs_src}:{':'.join(parts[1:])}"
            return v

        vols = [_abs_vol(v) for v in (svc.get("volumes") or [])] + extra_vols
        # The /models/<rel> command paths depend on MODEL_DIR being mounted at
        # /models.  Real llama.cpp/ik siblings ship that mount; guarantee it in case
        # one doesn't (never leave the model path dangling).
        if not any(":/models:" in v or v.endswith(":/models") for v in vols):
            vols.insert(0, f"{model_dir}:/models:ro")
        svc["volumes"] = vols
        san = (served_name or _P(weights_host_file).stem)[:40]
        san = "".join(c if c.isalnum() or c in "-_" else "-" for c in san)
        svc["container_name"] = f"llama-brought-{san or 'gguf'}"
        # Write to a RUNTIME dir on the model disk — NOT the project tree (a
        # throwaway BYO serve shouldn't drop files beside catalog composes;
        # 2026-07-09 dogfood).  The compose is now self-contained (absolute /models
        # mount + /models/<rel> command paths), so its location is free.
        run_dir = _P(model_dir) / ".cache" / "huggingface" / "club3090" / "composes"
        try:
            run_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            run_dir = compose_file.parent          # fallback: beside the sibling
        out_path = run_dir / f"_brought-gguf-{san or 'x'}.yml"
        header = (
            "# GENERATED GGUF serve-locally compose (route-G) — clone of\n"
            f"#   {compose_rel}\n"
            f"# with --model → {weights_host_file}\n"
        )
        if mmproj_host_file:
            header += f"#      --mmproj → {mmproj_host_file}\n"
        if mtp_draft_host_file:
            header += f"#      --spec-draft-model → {mtp_draft_host_file}\n"
        yaml_text = header + yaml.safe_dump(
            doc, default_flow_style=False, sort_keys=False
        )
        try:
            out_path.write_text(yaml_text, encoding="utf-8")
        except OSError as exc:
            return {"compose_path": "", "compose_yaml": "", "error": str(exc)}
        return {
            "compose_path": str(out_path),
            "compose_yaml": yaml_text,
            "error": "",
        }

    # ── READ: containers ────────────────────────────────────────────────────────────

    async def containers(
        self, variants: Optional[list[VariantRow]] = None
    ) -> list[ContainerInfo]:
        """The stack containers that hold GPUs, read-only via docker ps.

        Three classes are surfaced (each is a potential GPU user the reconcile
        gate must see):
          - **engine** containers (``vllm-`` / ``llama-cpp-`` / ``ik-llama-`` /
            ``sglang-`` / ``beellama-``) — slug-matched against the registry;
          - **estate** containers (``club3090-<name>`` — booted by the estate
            planner);
          - **service** containers — rig services that hold a GPU (ComfyUI /
            Step-Audio).

        Engine containers get their slug matched against the registry when
        ``variants`` is supplied."""
        infos: list[ContainerInfo] = []
        for name, host_port, internal_port, engine, kind in await self._docker_ps_stack_containers():
            slug = ""
            confidence = ""
            if kind == "engine" and variants:
                tmp = ServingTarget(container=name, host_port=host_port)
                tmp = match_target_to_registry(tmp, variants)
                slug = tmp.slug
                confidence = tmp.match_confidence
            infos.append(
                ContainerInfo(
                    name=name,
                    kind=kind,
                    host_port=host_port,
                    internal_port=internal_port,
                    engine=engine,
                    slug=slug,
                    match_confidence=confidence,
                )
            )
        return infos

    def _known_service_dirs(self) -> list[str]:
        """Enumerate the KNOWN supporting services from the repo's
        ``services/<name>/docker-compose.yml`` tree (READ — a filesystem scan).

        These are the rig's full supporting estate (ComfyUI / LiteLLM / OpenWebUI
        / Qdrant / SearXNG / Studio …); a service is "known" if its
        directory carries a ``docker-compose.yml``.  Returns the sorted service
        names; empty when the tree is absent (e.g. the test fake root)."""
        base = self.repo_root / "services"
        names: list[str] = []
        try:
            for child in sorted(base.iterdir()):
                if not child.is_dir():
                    continue
                if (child / "docker-compose.yml").is_file() or (
                    child / "docker-compose.yaml"
                ).is_file():
                    names.append(child.name)
        except (OSError, FileNotFoundError):
            return []
        # Nested studio sidecars (services/studio/<sub>/) aren't top-level dirs, so add
        # them by CONTAINER name — otherwise a STOPPED director/gallery/orchestrator/…
        # wouldn't enumerate as a startable row (only running ones show via docker-ps).
        for cn, sub in STUDIO_SIDECARS.items():
            d = base / "studio" / sub
            if (d / "docker-compose.yml").is_file() or (d / "docker-compose.yaml").is_file():
                names.append(cn)
        return sorted(names)

    async def _running_container_ports(self) -> list[tuple[str, int]]:
        """READ — every running container as ``(name, first-published-host-port)``
        via ``docker ps``, INDEPENDENT of ``_classify_container_kind`` (so the
        non-GPU supporting services ``_docker_ps_stack_containers`` filters out are
        included).  The de-dup + port source for :meth:`_merge_known_services`.
        Goes through the injected runner so tests stay mockable; failures degrade
        to an empty list (callers bias toward running / no-port).

        The port is the FIRST published host port (``:(\\d+)->`` in the docker-ps
        ``Ports`` field — a GENERAL match, not the engine-only ``PORT_MAP_BROAD_RE``
        whose internal-port allow-list would miss a web service like litellm:4000)."""
        res = await self._runner.run(
            ["docker", "ps", "--format", "{{.Names}}|{{.Ports}}"],
            cwd=str(self.repo_root),
            timeout=10.0,
        )
        if not res.ok:
            return []
        out: list[tuple[str, int]] = []
        for line in res.stdout.splitlines():
            if "|" not in line:
                # Tolerate a name-only canned response (tests / `{{.Names}}`).
                name = line.strip()
                if name:
                    out.append((name, 0))
                continue
            name, ports_str = line.split("|", 1)
            name = name.strip()
            if not name:
                continue
            m = _HOST_PORT_RE.search(ports_str)
            out.append((name, int(m.group(1)) if m else 0))
        return out

    async def _merge_known_services(
        self, running: list[ContainerInfo]
    ) -> list[ContainerInfo]:
        """Union the running stack containers with the KNOWN ``services/`` estate.

        The set = {running stack containers} ∪ {known ``services/`` entries}.
        Each known service dir resolves to one of three outcomes:

        - **already a stack row** (a GPU service surfaced by
          ``_docker_ps_stack_containers`` — ComfyUI / Step-Audio): omitted here,
          it's already represented (running) in ``running``;
        - **running, but NOT a stack row** (a non-GPU supporting service —
          ``litellm`` / ``qdrant`` / ``searxng`` / ``open-webui``):
          appended as a **running** ``status="running"`` ContainerInfo so it
          shows live with working actions (logs / top / restart / stop / rm);
        - **not running at all**: appended as a greyed, read-only
          ``status="stopped"`` ContainerInfo.

        The running/stopped decision keys off the FULL ``docker ps`` set
        (``_running_container_ports``), NOT ``_docker_ps_stack_containers`` —
        the latter drops every non-GPU supporting service via
        ``_classify_container_kind``, so a RUNNING ``litellm`` would otherwise be
        falsely rendered "stopped" and its actions wrongly suppressed.  Matching
        NORMALIZES both sides (lowercase, strip ``-``/``_``) so a service dir
        ``open-webui`` matches a running container named ``openwebui``.  Bias is
        toward running: the running-set read failing degrades to an EMPTY set, so
        on a transient read miss only genuinely-known services fall through to
        "stopped" — a possibly-live service is never action-suppressed on a stale
        read of the un-classified set (the classified stack rows still count)."""
        out = list(running)
        # (actual container name, host port) for every running container, so a
        # matched supporting service carries BOTH the port it serves on AND its
        # real container name.
        running_pairs = await self._running_container_ports()
        # Names already present as stack rows (GPU services + engines/estate) —
        # those service dirs are de-duped (omitted) since they're already a row.
        stack_norm = {_normalize_service_name(c.name) for c in running}
        stack_norm.discard("")
        for svc in self._known_service_dirs():
            if any(_service_dir_matches_running(svc, sn) for sn in stack_norm):
                continue  # already a (running) stack row — don't duplicate
            # Find the matching RUNNING container — capture its ACTUAL name + port.
            # The container name MAY differ from the service dir (services/openwebui/
            # → container_name "open-webui"), so the row MUST carry the real name or
            # stop / restart / logs would target a non-existent container.
            match_name: Optional[str] = None
            match_port = 0
            for orig, port in running_pairs:
                norm = _normalize_service_name(orig)
                if norm and _service_dir_matches_running(svc, norm):
                    match_name, match_port = orig, port
                    break
            is_running = match_name is not None
            # Engine label (mirrors the running path so a service reads the same
            # stopped or running): non-GPU supporting services (litellm / qdrant /
            # searxng / open-webui) → "web"; GPU rig services → comfyui carries its
            # own name, the rest (step-audio / studio-*) → "studio".
            if _classify_container_kind(svc) is None:
                engine = "web"
            elif _normalize_service_name(svc) == "comfyui":
                engine = "comfyui"
            else:
                engine = "studio"
            out.append(
                ContainerInfo(
                    # real container name when up (for stop/restart/logs); the dir
                    # name when down (service_start uses it for the compose path).
                    name=match_name if is_running else svc,
                    kind="service",
                    status="running" if is_running else "stopped",
                    engine=engine,
                    host_port=match_port,
                )
            )
        return out

    async def _stopped_studio_containers(
        self, existing: list[ContainerInfo]
    ) -> list[ContainerInfo]:
        """Stopped-but-EXISTING GPU rig services + AI-studio stacks (comfyui /
        step-audio / studio-* ) from ``docker container ls -a``.

        These are scene-managed containers (the image-studio / video-studio
        bundles) that EXIST on disk even when their scene is down — but the running
        ``docker ps`` view doesn't show them and they aren't top-level
        ``services/<name>/`` dirs, so they'd otherwise be invisible in the
        Containers tab.  Surfacing them lets the user see + operate them.

        Only the ``service`` / ``stack`` kinds are surfaced — a stopped ENGINE
        container (an old vLLM/llama.cpp run) is deliberately excluded so the table
        isn't buried in stale engine cruft (engines are managed via serve).  Anything
        already in ``existing`` (running, or a known service dir) is de-duped.

        Uses ``docker container ls -a`` (NOT ``docker ps -a``) so the read can't be
        confused with the running-only ``docker ps`` probe.  A failed read degrades
        to an empty list."""
        res = await self._runner.run(
            ["docker", "container", "ls", "-a", "--format", "{{.Names}}"],
            cwd=str(self.repo_root),
            timeout=10.0,
        )
        if not res.ok:
            return []
        have = {_normalize_service_name(c.name) for c in existing}
        have.discard("")
        out: list[ContainerInfo] = []
        for line in res.stdout.splitlines():
            name = line.split("|", 1)[0].strip()  # tolerate name|... test shapes
            if not name:
                continue
            kind = _classify_container_kind(name)
            if kind not in ("service", "stack"):
                continue  # only GPU services + studio stacks (skip engines/estate)
            norm = _normalize_service_name(name)
            if norm in have:
                continue  # already surfaced (running, or a known dir)
            have.add(norm)
            engine = "comfyui" if norm == "comfyui" else "studio"
            out.append(
                ContainerInfo(name=name, kind=kind, status="stopped", engine=engine)
            )
        return out

    async def _docker_ps_stack_containers(
        self,
    ) -> list[tuple[str, int, int, str, str]]:
        """Read-only docker ps for every stack container that can hold a GPU.

        Returns ``(name, host_port, internal_port, engine, kind)`` where
        ``kind ∈ {engine, estate, service}``.  Engine prefixes come from the
        core ``ENGINE_PREFIXES``; estate containers carry the ``club3090-``
        prefix; a small set of GPU-holding rig services is matched by name so
        the gate sees ComfyUI / Step-Audio too (they don't share a prefix)."""
        from club3090_tui_core.detect import (
            ENGINE_PREFIXES,
            PORT_MAP_BROAD_RE,
            _classify_engine,
            _classify_engine_from_container,
        )

        res = await self._runner.run(
            ["docker", "ps", "--format", "{{.Names}}|{{.Ports}}"],
            cwd=str(self.repo_root),
            timeout=10.0,
        )
        # Fix 2 (docker ps fail-closed): a timed-out or failed docker ps must
        # NOT yield an empty container list (which looks like "no conflicts").
        # Raise so reconcile_before_write can catch it and set safe=False.
        if not res.ok:
            raise RuntimeError(
                f"docker ps read failed (rc={res.returncode}, "
                f"timed_out={res.timed_out}): {res.stderr.strip()[:120]}"
            )
        out: list[tuple[str, int, int, str, str]] = []
        seen: set[tuple[str, int]] = set()
        for line in res.stdout.splitlines():
            if "|" not in line:
                continue
            name, ports_str = line.split("|", 1)
            kind = _classify_container_kind(name)
            if kind is None:
                continue
            engine = ""
            if kind == "engine":
                engine = _classify_engine_from_container(name)
            elif kind in ("service", "stack"):
                # GPU rig services + AI-studio stacks aren't LLM engines; label them
                # so the column isn't a bare "—" (parallels "web" for the supporting
                # services).  ComfyUI carries its own name; the rest read "studio".
                engine = "comfyui" if _normalize_service_name(name) == "comfyui" else "studio"
            matched_port = False
            for match in PORT_MAP_BROAD_RE.finditer(ports_str):
                host_port = int(match.group(1))
                internal_port = int(match.group(2))
                key = (name, host_port)
                if key in seen:
                    continue
                seen.add(key)
                eng = engine
                if kind == "engine" and eng in ("", "unknown"):
                    eng = _classify_engine(str(internal_port))
                out.append((name, host_port, internal_port, eng, kind))
                matched_port = True
            if not matched_port:
                # PORT_MAP_BROAD_RE only knows the ENGINE internal ports
                # (8000/8080/30000), so a service on another port (comfyui :8188,
                # studio-* :819x) matches nothing above.  Fall back to the GENERAL
                # host-port matcher so it still surfaces with its real port; a
                # genuinely port-less GPU container (estate) keeps host_port 0 but
                # is still recorded (it's a conflict the gate must see).
                m = _HOST_PORT_RE.search(ports_str)
                host_port = int(m.group(1)) if m else 0
                key = (name, host_port)
                if key not in seen:
                    seen.add(key)
                    out.append((name, host_port, 0, engine, kind))
        return out

    # ── READ: container logs ──────────────────────────────────────────────────────

    async def vram_breakdown(self, container: str) -> dict[str, Any]:
        """Per-GPU VRAM component split for the serving container (#1118, READ).

        Same seam as bootlog_solve: ``docker logs <container>`` through the
        injected read runner, then ``scripts/lib/vram_breakdown.py <log>
        --json`` (the parser bench.sh uses; the packaged TUI never imports
        repo internals).

        Reads the FULL log, both streams, and is cached by the caller (600 s
        stride): the component lines live at the HEAD of the log (boot-time
        load_tensors / sched_reserve), and a tail window on a long-running
        container drops them entirely -- measured 578k lines with the boot in
        the first ~70 on glm53-flash-dual.  Boot lines are on STDERR, and
        ``container_logs`` only surfaces stderr when stdout is empty, so this
        method reads the runner directly and merges both streams."""
        if not container:
            return {"ok": False, "container": container, "devices": [],
                    "warnings": [], "error": "no serving container resolved"}
        res = await self._runner.run(
            ["docker", "logs", container],
            cwd=str(self.repo_root), timeout=60.0,
        )
        if res.timed_out:
            return {"ok": False, "container": container, "devices": [],
                    "warnings": [],
                    "error": f"timed out reading logs for {container}"}
        # docker logs splits app output across stdout/stderr; llama.cpp
        # announces the buffers on stderr while later traffic lands on
        # stdout -- both are needed, so merge unconditionally.
        text = f"{res.stdout or ''}\n{res.stderr or ''}"
        lines = text.splitlines()
        import tempfile

        fd, path = tempfile.mkstemp(prefix="c3-vram-", suffix=".log")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", errors="replace") as fh:
                fh.write("\n".join(lines))
            data, err = await self._run_json(
                ["python3", "scripts/lib/vram_breakdown.py", path, "--json"],
                timeout=30.0,
            )
        finally:
            try:
                os.unlink(path)
            except OSError:  # pragma: no cover - defensive
                pass
        if err:
            return {"ok": False, "container": container, "devices": [],
                    "warnings": [], "error": err}
        return {"ok": True, "container": container,
                "devices": data.get("devices", []),
                "warnings": data.get("warnings", []), "error": None}

    async def container_logs(
        self, name: str, *, tail: int = 200
    ) -> dict[str, Any]:
        """`docker logs --tail <N> <name>` — a READ (safe to run live).

        Returns ``{"lines": [...], "error": <str|None>}``.  Goes through the
        injected read runner so tests stay subprocess-free.  This is NOT a write
        — it does not touch container state."""
        res = await self._runner.run(
            ["docker", "logs", "--tail", str(tail), name],
            cwd=str(self.repo_root),
            timeout=15.0,
        )
        if res.timed_out:
            return {"lines": [], "error": f"timed out reading logs for {name}"}
        # docker logs writes app stdout to stdout and app stderr to stderr; show
        # both, stdout first.  A non-zero rc with no output is an error.
        text = res.stdout or ""
        if res.stderr and not text:
            # No stdout — surface stderr (it may BE the log, or an error).
            if res.returncode != 0 and "No such container" in res.stderr:
                return {"lines": [], "error": res.stderr.strip()[:200]}
            text = res.stderr
        lines = text.splitlines()
        if not lines and res.returncode != 0:
            return {"lines": [], "error": (res.stderr.strip()[:200] or f"rc={res.returncode}")}
        return {"lines": lines, "error": None}

    # ── READ: boot-log KV back-solve (ADDING_MODELS.md Step 5, automated) ─────────

    async def bootlog_solve(
        self, *, slug: Optional[str] = None, container: Optional[str] = None, tail: int = 4000
    ) -> dict[str, Any]:
        """Back-solve the serving container's boot log against kv-calc (READ).

        Two legs, both through the injected read runner (tests stay
        subprocess-free):
          1. ``docker logs --tail <N> <container>`` via ``container_logs`` —
             the live boot log;
          2. ``scripts/lib/profiles/bootlog_solve.py --slug <slug> --json`` —
             parse + classify vs the kv-calc prediction (the same --json
             subprocess contract as ``kv-calc --fit``; the packaged TUI never
             imports repo internals).

        Returns ``{"ok": bool, "container", "slug", "message", "report"}``.
        Honest failures — no container, no slug, docker unavailable, solver
        garbage — return ``ok=False`` with the reason; the report itself
        carries ``verdict="insufficient-log"`` when the LOG lacks fields.
        NEVER guesses."""
        if not container:
            return {
                "ok": False, "container": None, "slug": slug,
                "message": "no serving container resolved — boot-log back-solve needs a live container",
                "report": None,
            }
        if not slug:
            return {
                "ok": False, "container": container, "slug": None,
                "message": "no catalog slug matched — the back-solve prices curated slugs only",
                "report": None,
            }
        res = await self.container_logs(container, tail=tail)
        if res.get("error"):
            return {
                "ok": False, "container": container, "slug": slug,
                "message": f"docker logs unavailable: {res['error']}",
                "report": None,
            }
        lines = res.get("lines") or []
        import tempfile

        fd, path = tempfile.mkstemp(prefix="c3-bootlog-", suffix=".log")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", errors="replace") as fh:
                fh.write("\n".join(lines))
            report, err = await self._run_json(
                [
                    "python3", "scripts/lib/profiles/bootlog_solve.py",
                    "--slug", slug, "--log-file", path, "--json",
                ],
                timeout=30.0,
            )
        finally:
            try:
                os.unlink(path)
            except OSError:  # pragma: no cover - defensive
                pass
        if report is None:
            return {
                "ok": False, "container": container, "slug": slug,
                "message": f"boot-log back-solve failed: {err}",
                "report": None,
            }
        if isinstance(report, dict):
            report.setdefault("slug", slug)
            report["container"] = container
        return {"ok": True, "container": container, "slug": slug, "message": "", "report": report}

    async def gpu_info(self) -> "list[GpuInfo]":
        """Docker-FREE per-card GPU read (nvidia-smi only) — for the cockpit's fast GPU
        rail refresh, decoupled from the heavy docker+host estate batch (estate_state /
        estate_telemetry). Returns [] on any read failure (the rail keeps its last bars)."""
        try:
            return await self._get_gpu_info()
        except Exception:
            return []

    # ── READ: estate state ────────────────────────────────────────────────────────

    async def estate_state(
        self, variants: Optional[list[VariantRow]] = None
    ) -> EstateState:
        """Live estate snapshot: detect (GPUs + running engine + matched slug) +
        health.sh Doctor read + gpu-mode scene catalog + estate-planner report."""
        state = EstateState()

        # detect: running engine + GPUs.
        # Hand the registry rows DOWN into detection (#1219) — a local slug's
        # container matches neither the engine-name prefix nor the curated
        # internal-port set, so without them it is never classified as an engine
        # and the estate reports "not reachable" over a plainly loaded model.
        # match_target_to_registry below still enriches; this makes detection
        # itself registry-aware instead of only the labelling after it.
        try:
            target = await self._detect_endpoint(variants=variants)
        except Exception as exc:  # pragma: no cover - defensive
            state.error = f"detect failed: {exc}"
            target = ServingTarget()
        if variants:
            target = match_target_to_registry(target, variants)
            state.matched_slug = target.slug
        state.target = target

        # A7: PROBE the live engine for its ACTUAL running config (ctx + image),
        # so the serving panel shows what's REALLY running, not the catalog slug's
        # claim.  READ-only (httpx GET /v1/models + docker inspect); best-effort —
        # a failed probe leaves an empty ServedProbe and the panel falls back to
        # the catalog claim (clearly labelled).  Only probe when something is
        # actually serving (a url or container was detected).
        if getattr(target, "url", "") or getattr(target, "container", ""):
            try:
                state.served = await self._probe_served(target)
            except Exception as exc:  # pragma: no cover - defensive
                state.served = ServedProbe(error=str(exc)[:120])
        state.gpus = list(getattr(target, "gpus", []) or [])
        if not state.gpus:
            # detect may not populate GPUs if no engine running; query directly.
            try:
                state.gpus = await self._get_gpu_info()
            except Exception as exc:
                state.gpus = []
                # NH4: a pure nvidia-smi failure would otherwise leave the rail
                # silently GPU-less with no cue.  Record a cue (don't clobber a
                # docker/detect error that's already more specific).
                if not state.error:
                    state.error = (
                        "nvidia-smi unreachable — GPU read failed "
                        f"({str(exc).strip()[:120]})"
                    )

        # containers — running stack containers, plus the KNOWN supporting
        # services (services/<name>/docker-compose.yml) that are NOT currently
        # running, rendered as stopped so the user sees the full estate.
        #
        # A2/N2: this is the READ path.  ``containers()`` →
        # ``_docker_ps_stack_containers`` RAISES on a failed/timed-out docker ps
        # (fail-closed — load-bearing for the reconcile WRITE gate, which catches
        # it itself).  Here on the READ side a raise would crash the load_estate
        # worker and leave the panes blank (or worse, show a calm "no model
        # serving" false-idle).  CATCH it, record state.error, and return a
        # PARTIAL snapshot (GPUs/doctor/scenes still rendered) so the UI can show
        # an honest "docker unreachable" strip instead of crashing or lying.  The
        # WRITE gate keeps its own raise → writes still fail loudly.
        try:
            running = await self.containers(variants=variants)
            merged = await self._merge_known_services(running)
            state.containers = merged + await self._stopped_studio_containers(merged)
        except Exception as exc:
            state.error = (
                "docker unreachable — daemon running? in the docker group? "
                f"({str(exc).strip()[:120]})"
            )
            state.containers = []

        # scenes (gpu-mode --list-modes --json)
        state.scenes = await self.scenes()

        # doctor (health.sh — text), aimed at the detected engine when there is one
        state.doctor = await self.doctor_read(url=target.url or None,
                                              container=target.container or None)

        # Derived "booting" (EstateState.api_booting): an engine container is up but
        # the API isn't reachable yet → a model is mid-boot. Copy onto doctor.booting
        # so the dr-only Doctor/rail renderers can show "booting" vs "not reachable".
        state.doctor.booting = state.api_booting

        # estate planner (report-state --json)
        report, _ = await self._run_json(
            ["python3", "scripts/lib/profiles/estate_cli.py", "report-state", "--json"],
            timeout=40.0,
        )
        state.estate_report = report or {}

        # #1939: which models answer on their port, and which pods have exited, so
        # the models list can say serving / booting / down / crashed for each.
        try:
            state.model_ready, state.exited_pods = await self._model_liveness(state)
        except Exception:  # pragma: no cover - defensive
            pass

        return state

    async def _model_liveness(self, state: EstateState) -> tuple[dict[str, str], list[str]]:
        """#1939: ``({container: served model id}, [crashed pod containers])``.

        Every running model's port is asked ``/v1/models`` (curl, 2 s, through the
        injected runner, all at once); one that answers is serving, with the id it
        reports. Pods are the estate's instances; the others are running engine
        containers. Best-effort: a failed read just leaves a model 'booting'."""
        ports: dict[str, int] = {}
        est = (state.estate_report or {}).get("active_estate") or {}
        for inst in (est.get("instances") or []) if est.get("present") else []:
            name = str(inst.get("name") or "").strip()
            if name and inst.get("running") is True and inst.get("port"):
                ports[f"club3090-{name}"] = int(inst["port"])
        for c in state.containers:
            if c.kind == "engine" and c.is_running and c.host_port:
                ports.setdefault(c.name, c.host_port)

        async def _ask(container: str, port: int) -> tuple[str, str]:
            try:
                res = await self._runner.run(
                    ["curl", "-s", "-m", "2", f"http://127.0.0.1:{port}/v1/models"],
                    cwd=str(self.repo_root), timeout=5.0,
                )
            except Exception:
                return container, ""
            if not res.ok or not res.stdout.strip():
                return container, ""
            try:
                data = json.loads(res.stdout)
                ids = [str(m.get("id") or "") for m in (data.get("data") or []) if isinstance(m, dict)]
            except (ValueError, AttributeError):
                return container, ""
            return container, (ids[0] if ids and ids[0] else "")

        ready: dict[str, str] = {}
        if ports:
            for container, mid in await asyncio.gather(*(_ask(c, p) for c, p in ports.items())):
                if mid:
                    ready[container] = mid
        # A pod container that exited on its own (not 0, not a stop's SIGTERM 143
        # or SIGKILL 137) crashed; one stopped cleanly is just down.
        crashed: list[str] = []
        try:
            res = await self._runner.run(
                ["docker", "ps", "-a", "--filter", "status=exited", "--filter",
                 "name=club3090-", "--format", "{{.Names}}|{{.State}}|{{.Status}}"],
                cwd=str(self.repo_root), timeout=10.0,
            )
            if res.ok:
                for line in res.stdout.splitlines():
                    parts = line.split("|")
                    if len(parts) != 3 or parts[1] != "exited" or not parts[0].startswith("club3090-"):
                        continue
                    m = re.search(r"Exited \((-?\d+)\)", parts[2])
                    if m and int(m.group(1)) not in (0, 137, 143):
                        crashed.append(parts[0])
        except Exception:  # pragma: no cover - defensive
            pass
        return ready, crashed

    # ── UX Batch 5: estate telemetry (disk / RAM / GPU-VRAM attribution) ──────────

    async def estate_telemetry(self) -> EstateTelemetry:
        """READ the Batch-5 host telemetry in ONE batched pass (piggybacks the
        Operate 4 s tick — no new timer, no per-keystroke storm).

        Three read groups, each best-effort + caught (a single failure records a
        cue string and degrades that group, never crashes the pane, never shows a
        silent false-zero — the B2 "A2" honesty rule):

          1. **Disk (#12)** — ``df -B1 <repo> /mnt/models`` (ONE call, both
             mounts).  Same-device de-dup happens in ``parse_df_output``.
          2. **RAM (N5)**  — ``cat /proc/meminfo`` → MemTotal / MemAvailable.
          3. **GPU attribution** — ``nvidia-smi --query-compute-apps`` for the
             per-card VRAM holders, then a per-pid ``cat /proc/<pid>/cgroup`` +
             ``docker ps --no-trunc`` id→name map to attribute each holder to its
             container.  Graceful degradation: if the cgroup/ps map fails the
             holder still shows (pid + VRAM, no name).

        All I/O goes through the injected runner so tests feed canned df /
        meminfo / nvidia-smi / cgroup stdout — no stdlib disk/file read that a
        test can't intercept."""
        tel = EstateTelemetry()
        errors: list[str] = []

        # ── (1) disk (#12) ────────────────────────────────────────────────────
        try:
            repo_path = str(self.repo_root)
            models_path = self.weights_model_dir()   # the configured weights root
            label_for_path = {repo_path: "repo", models_path: "models"}
            # ``-P`` forces POSIX one-line-per-filesystem output (no device-name
            # wrap → the parser keys off field POSITION, never breaks).  We parse
            # stdout whenever it is non-empty REGARDLESS of returncode: df exits
            # rc=1 when one of the paths (e.g. /mnt/models, a separate drive) is
            # missing/unmounted, but STILL prints the valid rows for the paths it
            # COULD stat to stdout (the error goes to stderr).  Gating on rc would
            # discard a perfectly-good repo bar.
            res = await self._runner.run(
                ["df", "-P", "-B1", repo_path, models_path],
                cwd=str(self.repo_root),
                timeout=10.0,
            )
            if res.stdout.strip():
                tel.disks = parse_df_output(res.stdout, label_for_path)
            if not tel.disks:
                errors.append("disk read failed (df)")
        except Exception as exc:  # pragma: no cover - defensive
            errors.append(f"disk read failed ({str(exc).strip()[:60]})")

        # ── (2) RAM (N5) ──────────────────────────────────────────────────────
        try:
            res = await self._runner.run(
                ["cat", "/proc/meminfo"],
                cwd=str(self.repo_root),
                timeout=10.0,
            )
            if res.ok and res.stdout.strip():
                tel.ram = parse_meminfo(res.stdout)
            else:
                tel.ram = RamUsage(error="meminfo read failed")
            if tel.ram.error:
                errors.append(tel.ram.error)
        except Exception as exc:  # pragma: no cover - defensive
            tel.ram = RamUsage(error=f"meminfo read failed ({str(exc).strip()[:60]})")
            errors.append(tel.ram.error)

        # ── (3) GPU-VRAM → container attribution ──────────────────────────────
        try:
            tel.gpu_apps, tel.attribution_degraded = await self._gpu_attribution()
        except Exception as exc:  # pragma: no cover - defensive
            tel.gpu_apps = {}
            tel.attribution_degraded = True
            errors.append(f"gpu attribution failed ({str(exc).strip()[:60]})")

        tel.error = " · ".join(errors)
        return tel

    async def _gpu_attribution(self) -> tuple[dict[Optional[int], list[GpuCompApp]], bool]:
        """The telemetry view of :meth:`_gpu_attribution_read`: the card map and
        whether some holder could not be named."""
        by_index, degraded, _read_ok = await self._gpu_attribution_read()
        return by_index, degraded

    async def _container_card_map(self) -> tuple[dict[str, set[int]], bool]:
        """#1939: container name -> the cards its processes hold, read FRESH (the
        reconcile gate never trusts the 4 s telemetry snapshot).

        ``ok`` is False when the map can't be trusted: the compute-apps read
        failed, or a holder couldn't be pinned to a card (the uuid -> index read
        failed). A container absent from a good map holds no compute app YET (it
        may be booting), which is not the same as "on no card"; the gate treats
        it as unknown unless the estate file places it. A holder that isn't in
        any container (a host process) is listed under "", so a card it shares
        with a replaced model is never counted as freed."""
        try:
            by_index, _degraded, read_ok = await self._gpu_attribution_read()
        except Exception:  # pragma: no cover - defensive
            return {}, False
        if not read_ok or None in by_index:
            return {}, False
        held: dict[str, set[int]] = {}
        for idx, apps in by_index.items():
            for app in apps:
                if idx is not None:
                    held.setdefault(app.container or "", set()).add(idx)
        return held, True

    async def _gpu_attribution_read(
        self,
    ) -> tuple[dict[Optional[int], list[GpuCompApp]], bool, bool]:
        """Map the live CUDA compute-apps → owning containers (best-effort).

        Returns ``(by_index, degraded, read_ok)``. ``read_ok`` is False when
        nvidia-smi's compute-apps read failed or printed nothing it could parse;
        a clean read with no compute apps is ``({}, False, True)``.

        Reads ``nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory`` (the
        gpu_uuid leg lets us bucket a holder onto its physical card; absent that
        the holder lands under the ``None`` bucket — still attributed by VRAM,
        just not pinned to a specific card, rather than mis-pinned to GPU0),
        then resolves each pid → container via ``/proc/<pid>/cgroup`` (docker id)
        ⨯ a ``docker ps --no-trunc`` id→name map.

        GRACEFUL DEGRADATION: a failed nvidia-smi → empty map (no crash); a pid
        whose cgroup is unreadable / non-docker / not in the ps map → the holder
        keeps an empty container name (the card shows pid + VRAM, no fabricated
        owner)."""
        # The compute-apps query — gpu_uuid lets us bucket by physical card.
        res = await self._runner.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            cwd=str(self.repo_root),
            timeout=10.0,
        )
        if not res.ok:
            return {}, False, False
        if not res.stdout.strip():
            return {}, False, True      # a good read: nothing holds a card
        # Build (gpu_uuid, app) pairs.  parse_compute_apps wants pid,used cols, so
        # we strip the uuid prefix per line but keep it for bucketing.
        uuid_for_app: dict[int, str] = {}
        app_lines: list[str] = []
        for line in res.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3 and parts[1].isdigit():
                uuid_for_app[int(parts[1])] = parts[0]
                app_lines.append(f"{parts[1]}, {parts[2]}")
            elif len(parts) == 2 and parts[0].isdigit():
                # No uuid column (older nvidia-smi) — pid,used only.
                app_lines.append(line)
        apps = parse_compute_apps("\n".join(app_lines))
        if not apps:
            return {}, False, False

        # Map gpu_uuid → index via a separate query (cheap; one extra read).
        uuid_to_index = await self._gpu_uuid_index_map()

        # Resolve each pid → cgroup body, and read the docker ps id→name map ONCE.
        cgroup_by_pid: dict[int, str] = {}
        for app in apps:
            try:
                cg = await self._runner.run(
                    ["cat", f"/proc/{app.pid}/cgroup"],
                    cwd=str(self.repo_root),
                    timeout=5.0,
                )
                cgroup_by_pid[app.pid] = cg.stdout if cg.ok else ""
            except Exception:  # pragma: no cover - defensive
                cgroup_by_pid[app.pid] = ""
        id_to_name = await self._docker_ps_id_names()

        apps, degraded = attribute_gpu_apps(apps, cgroup_by_pid, id_to_name)

        # Bucket the attributed apps onto their physical card.  When the uuid→index
        # map failed (secondary nvidia-smi read skewed/empty) we DON'T default to
        # index 0 — that would mis-pin a GPU1 holder under GPU0's "held by:" line.
        # Instead the holder buckets under ``None`` (a neutral, card-agnostic
        # heading); VRAM totals stay honest, the card attribution just isn't claimed.
        by_index: dict[Optional[int], list[GpuCompApp]] = {}
        for app in apps:
            uuid = uuid_for_app.get(app.pid, "")
            idx = uuid_to_index.get(uuid)  # None when unresolved → not pinned to a card
            app.gpu_index = idx
            by_index.setdefault(idx, []).append(app)
        return by_index, degraded, True

    async def _gpu_uuid_index_map(self) -> dict[str, int]:
        """``nvidia-smi --query-gpu=uuid,index`` → {uuid: index} (best-effort, {}
        on failure → holders bucket under ``None``, still attributed by VRAM but
        not pinned to a specific card)."""
        try:
            res = await self._runner.run(
                ["nvidia-smi", "--query-gpu=uuid,index", "--format=csv,noheader,nounits"],
                cwd=str(self.repo_root),
                timeout=10.0,
            )
        except Exception:  # pragma: no cover - defensive
            return {}
        if not res.ok:
            return {}
        out: dict[str, int] = {}
        for line in res.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[1].isdigit():
                out[parts[0]] = int(parts[1])
        return out

    async def _docker_ps_id_names(self) -> dict[str, str]:
        """``docker ps --no-trunc --format '{{.ID}} {{.Names}}'`` → {id: name}
        for pid→container resolution.  Degrades to {} on failure (holders show
        nameless — graceful, never a crash)."""
        try:
            res = await self._runner.run(
                ["docker", "ps", "--no-trunc", "--format", "{{.ID}} {{.Names}}"],
                cwd=str(self.repo_root),
                timeout=10.0,
            )
        except Exception:  # pragma: no cover - defensive
            return {}
        if not res.ok:
            return {}
        return parse_docker_ps_id_names(res.stdout)

    async def _real_probe_served(self, target: Any) -> ServedProbe:
        """A7: probe the live engine for its ACTUAL running config (READ-only).

        Two legs, both best-effort (a failed leg leaves its field empty so the
        UI falls back to the catalog claim, clearly labelled):
          - ``GET <url>/v1/models`` → ``max_model_len`` + served model id (vLLM
            exposes the running context per model id; llama.cpp omits it, so the
            field stays None and the panel labels ctx "(per catalog slug)").
          - ``docker inspect <container> --format '{{.Image}}'`` → the engine
            image (CLAUDE.md: ``vllm.__version__`` lags the docker tag, so the
            image digest is ground truth).

        NEVER run in tests — the probe seam is injected with a fake (conftest also
        hard-blocks the real subprocess/httpx path)."""
        probe = ServedProbe()
        url = (getattr(target, "url", "") or "").strip()
        container = (getattr(target, "container", "") or "").strip()
        # Leg 1: /v1/models (httpx).
        if url:
            try:
                import httpx  # local import — only the real probe needs it

                async with httpx.AsyncClient(timeout=5.0) as client:
                    # with the engine's API key once it asks (Strata 0.2+; club3090_tui_core.engine_auth)
                    resp = await get_with_engine_key(client, f"{url}/v1/models", container,
                                                     repo_root=self.repo_root)
                    if resp.status_code == 200:
                        data = (resp.json() or {}).get("data", []) or []
                        if data:
                            first = data[0] or {}
                            probe.served_model = str(first.get("id", "") or "")
                            mml = first.get("max_model_len")
                            if mml is not None:
                                try:
                                    probe.max_model_len = int(mml)
                                except (TypeError, ValueError):
                                    pass
            except Exception as exc:
                probe.error = f"models probe: {str(exc)[:80]}"
        # Leg 2: docker inspect image (READ).
        if container:
            res = await self._runner.run(
                ["docker", "inspect", container, "--format", "{{.Config.Image}}"],
                cwd=str(self.repo_root),
                timeout=10.0,
            )
            img = (res.stdout or "").strip()
            if img and res.returncode == 0:
                probe.image = img
        return probe

    async def comfyui_image_present(self) -> bool:
        """READ — is the locally-built ``comfyui-local:latest`` image present?

        The studio scenes (comfyui / image-studio / video-studio) + the comfyui
        service all need it, and it isn't a registry pull — so its ABSENCE is the
        reliable "the user hasn't run ``setup-image-studio.sh`` yet" signal the
        cockpit uses to guide a setup instead of a doomed start.

        ``docker images -q`` returns the id when present, empty when absent, rc=0
        in BOTH cases — so only a CLEAN empty result counts as absent.  A failed
        read (docker unreachable) biases toward PRESENT so a transient hiccup never
        false-blocks (a real docker outage surfaces via the estate poll anyway).
        Routed through the injected runner so tests stay mockable."""
        res = await self._runner.run(
            ["docker", "images", "-q", "comfyui-local:latest"],
            cwd=str(self.repo_root),
            timeout=10.0,
        )
        if not res.ok:
            return True  # read failed — don't false-block
        return bool((res.stdout or "").strip())

    async def studio_ready(self) -> bool:
        """Is the studio bundle set up enough to start? — the comfyui-local image
        is built AND the studio director GGUF is on disk.

        Either missing ⇒ the studio scene / comfyui-start guard points the user at
        setup-image-studio.sh instead of a bundle that boots broken (no image → no
        ComfyUI; no director GGUF → the 🖼️ prompt crafter has no model).  Mirrors
        gpu-mode's preflight_studio_models so the cockpit catches it BEFORE the
        scene-switch confirm (gpu-mode is the backstop on the switch itself)."""
        if not await self.comfyui_image_present():
            return False
        return self.weights_path(STUDIO_DIRECTOR_REL).is_file()

    def comfyui_models_dir(self) -> str:
        """The ComfyUI models tree root (image/video/audio checkpoints).  Env
        COMFYUI_MODELS_DIR overrides the on-rig default."""
        return os.environ.get("COMFYUI_MODELS_DIR") or COMFYUI_MODELS_DIR

    def _studio_model_path(self, m: StudioModel) -> Path:
        if m.root == "weights":
            return self.weights_path(m.rel_path)
        return Path(self.comfyui_models_dir()) / m.rel_path

    def studio_missing_models(self) -> list[StudioModel]:
        """Which ai-studio manifest models are NOT on disk — the first-install gap.
        READ — a pure filesystem scan (the canary file per model), safe to call
        before the scene-switch confirm.  Order preserves the manifest (director →
        image → video → audio) so the modal can group by modality."""
        missing: list[StudioModel] = []
        for m in STUDIO_MODELS:
            try:
                if not self._studio_model_path(m).exists():
                    missing.append(m)
            except OSError:
                missing.append(m)
        return missing

    def studio_models_progress(self) -> Optional[int]:
        """Coarse % of the ai-studio model set on disk, by SIZE (present models'
        size_gb / total).  None when the manifest has no sizes.  Drives the download
        modal's progress bar — polled like the catalog-download set progress, so the
        download can run detached and the modal just reflects what's landed."""
        total = sum(m.size_gb for m in STUDIO_MODELS)
        if total <= 0:
            return None
        # Completion keys off the MISSING LIST (exact presence), not a float compare —
        # nothing missing ⇒ 100; otherwise cap at 99 so it never reads "done" while a
        # model is still absent.
        missing = self.studio_missing_models()
        if not missing:
            return 100
        present = total - sum(m.size_gb for m in missing)
        return max(0, min(99, int(present / total * 100)))

    def studio_download_plan(self) -> ActionPlan:
        """Plan for "download all missing ai-studio models" — runs the orchestrator
        (services/comfyui/download_studio_models.sh): idempotent, skips what's on disk,
        fetches what's missing.  A DISK/network write, NOT a GPU write → no reconcile
        gate; the setup modal's Download button is itself the confirm.  Progress is
        POLLED (studio_models_progress), not streamed, so it runs detached and the modal
        just reflects what's landed."""
        return ActionPlan(
            kind="studio-download",
            cmd=["bash", "services/comfyui/download_studio_models.sh"],
            description="download all missing ai-studio models",
            requires_reconcile=False,
            requires_confirm=False,
        )

    def studio_voice_blocked(self, tel, *, voice_card: Optional[int] = None) -> Optional[str]:
        """GPU1 video⊕voice mutex: is starting premium voice (Step-Audio-EditX, ~14 GB
        on GPU1) blocked by a video render already holding that card?  Returns a reason
        string to refuse, or None to allow.  Reads the polled GPU telemetry's per-card
        VRAM holders.  Telemetry-honest: None telemetry ⇒ ALLOW (never false-block on a
        missing read — the gpu-mode/ComfyUI OOM is the backstop)."""
        if tel is None:
            return None
        try:
            card = int(voice_card if voice_card is not None
                       else os.environ.get("STEP_VOICE_CUDA", "1"))
        except (TypeError, ValueError):
            card = 1
        holders = (getattr(tel, "gpu_apps", None) or {}).get(card, []) or []
        used = sum(int(getattr(h, "used_mib", 0) or 0) for h in holders)
        if (24576 - used) >= STUDIO_VOICE_GPU_NEED_MIB:   # ~24 GB card; ~14 GB needed
            return None
        names = ", ".join(sorted({h.container for h in holders if getattr(h, "container", "")})) or "a render"
        return (f"GPU{card} is busy (~{used // 1024} GB used by {names}) — premium voice needs "
                f"~14 GB there.  Stop the video render (or wait for it), then start voice.")

    async def scenes(self) -> list[Scene]:
        """gpu-mode --list-modes --json → Scene list.

        Hides the COMMAND modes — ``power-cap`` (its own [c] menu), ``prune`` /
        ``prune-all`` (removed from the cockpit): they're not GPU *scenes* you'd
        ⏎-switch to, yet --list-modes lists them (it mirrors the CLI dispatch).
        Everything else is a real scene, incl. ``off`` and ``chat`` (the ops-group
        browser-chat stack) and the models / studio scenes."""
        data, _ = await self._run_json(
            ["bash", "scripts/gpu-mode.sh", "--list-modes", "--json"], timeout=30.0
        )
        if not isinstance(data, list):
            return []
        hidden = {"power-cap", "prune", "prune-all"}
        kept = [s for s in (Scene.from_dict(d) for d in data) if s.name not in hidden]
        # Cluster by group (models → studio → ops) for the Orchestration table —
        # stable within a group (preserves catalog order).  Without this the table
        # renders raw catalog order, which splits the ops scenes apart (chat at the
        # top, off near the bottom) and reads as ungrouped.
        rank = {"models": 0, "studio": 1, "ops": 2}
        kept.sort(key=lambda s: rank.get(s.group, 3))   # list.sort is stable
        return kept

    @staticmethod
    def _targeted(script: str, url: Optional[str], container: Optional[str]) -> list[str]:
        """``bash <script>`` with the target's ``URL`` / ``CONTAINER`` in its env
        (#1939: with several models up, the script's own autodetect must never be
        the one choosing). ``env K=V …`` keeps the Runner protocol env-free; only
        the values given are set, so an unset one still autodetects."""
        pairs = [f"URL={url}"] if url else []
        if container:
            pairs.append(f"CONTAINER={container}")
        return (["env", *pairs] if pairs else []) + ["bash", script]

    async def doctor_read(self, url: Optional[str] = None,
                          container: Optional[str] = None) -> DoctorRead:
        """health.sh (text-only) → parsed DoctorRead, against ``url`` /
        ``container`` when given."""
        cmd = self._targeted("scripts/health.sh", url, container)
        res = await self._runner.run(cmd, cwd=str(self.repo_root), timeout=30.0)
        return parse_health_text(res.stdout or res.stderr)

    # ── THE DUAL-WRITER GATE ─────────────────────────────────────────────────────

    async def reconcile_before_write(
        self,
        action: str,
        *,
        pending_gpus: Optional[list[int]] = None,
        variants: Optional[list[VariantRow]] = None,
        target: str = "",
        replaces_catalog: bool = False,
    ) -> ReconcileResult:
        """Re-run detect to see what is ACTUALLY on the cards NOW, and report the
        set of running containers / GPU users / estate claims a pending write
        would collide with.  This is the safety core (design §3.2): a pending
        serve / scene-switch must call this immediately before executing, so a
        concurrent writer (e.g. estate_cli already booted GPU0) is caught.

        ``pending_gpus`` = the GPUs the action wants.  ``None`` means "not
        known", read as EVERY detected card (#1939: it used to mean cards 0 and
        1, so a model on card 2 was never checked).

        ``target`` = the one container a stop / restart acts on (#1939). The gate
        then checks the cards THAT container holds, and nothing else running is a
        collision: stopping a container frees its cards, restarting one keeps
        them. Everything else lands in ``stays_up``.

        Each container's cards come from a FRESH card -> container map
        (nvidia-smi compute apps -> pid -> cgroup -> name), joined with the
        estate file's declared cards for a pod (a pod still loading has no
        compute app yet; a placement mismatch counts both). When the map can't be
        read nobody's cards are known, and every container on a busy wanted card
        stays a collision — the gate fails closed.

        ``replaces_catalog`` = a serve through switch.sh on named cards (#1939).
        switch.sh stops every container the registry names, on any card, before
        it boots: those land in ``replaces``, never in ``conflicts`` or
        ``stays_up``, and their cards aren't a GPU conflict. With no variants to
        name them, every engine container counts.

        ``safe`` is True only when nothing live overlaps the requested GPUs.
        """
        result = ReconcileResult(safe=True, action=action)

        # Fresh detect — never trust a cached snapshot for the gate.
        # Registry-first (#1219): this gate decides whether the cards are free, so
        # a container detection cannot classify reads as NO container — i.e. a
        # registered local slug serving on GPU0 would look like an empty card.
        try:
            detected_target = await self._detect_endpoint(variants=variants)
        except Exception as exc:  # pragma: no cover - defensive
            result.note = f"detect failed: {exc}"
            # A failed detect is NOT safe — we can't prove the cards are free.
            result.safe = False
            return result

        # GPU read — FAIL CLOSED.  For a SAFETY gate, an error reading the cards
        # must mean "I cannot prove they are free" → UNSAFE, never "nothing in
        # use".  (Previously this swallowed the exception → gpus=[] → safe.)
        gpus = list(getattr(detected_target, "gpus", []) or [])
        if not gpus:
            try:
                gpus = await self._get_gpu_info()
            except Exception as exc:
                result.note = f"GPU read failed: {exc}"
                result.safe = False
                return result
            if not gpus:
                # No detect GPUs AND no nvidia-smi readout → we have no evidence
                # the cards are free.  Fail closed.
                result.note = "GPU read returned no cards — cannot prove free"
                result.safe = False
                return result

        detected = sorted({
            int(getattr(g, "index", -1)) for g in gpus
            if isinstance(getattr(g, "index", None), int) and getattr(g, "index", -1) >= 0
        })

        # 1. Running stack containers (docker ps) — engine containers, estate
        #    `club3090-<name>` containers, and rig services (ComfyUI / Step-Audio)
        #    are all live GPU users.  Fail closed: _docker_ps_stack_containers
        #    raises on a failed/timed-out docker ps.
        try:
            containers = await self.containers(variants=variants)
        except Exception as exc:
            result.note = f"docker ps read failed: {exc}"
            result.safe = False
            return result

        # 2. The estate planner's instances.  Read BEFORE placing containers: a
        #    pod's declared cards place it before its first compute app exists.
        #    FAIL CLOSED: if the estate read errors, we cannot rule out a hidden
        #    estate claim on the wanted cards → UNSAFE.
        report, estate_err = await self._run_json(
            ["python3", "scripts/lib/profiles/estate_cli.py", "report-state", "--json"],
            timeout=40.0,
        )
        if estate_err and report is None:
            result.note = f"estate read failed: {estate_err}"
            result.safe = False
            return result
        active = (report or {}).get("active_estate") or {}
        instances = list(active.get("instances") or []) if active.get("present") else []
        declared: dict[str, set[int]] = {}
        for inst in instances:
            iname = str(inst.get("name") or "").strip()
            if iname:
                declared[f"club3090-{iname}"] = {
                    int(g) for g in (inst.get("gpus") or []) if str(g).strip().isdigit()
                }

        # 3. Which cards each container holds (#1939), from a FRESH map.  Unknown
        #    stays "" → the conservative path below.
        held, map_ok = await self._container_card_map()
        result.card_map_ok = map_ok
        for c in containers:
            cards = (held.get(c.name, set()) | declared.get(c.name, set())) if map_ok else set()
            c.gpus = ",".join(str(i) for i in sorted(cards))

        # 4. The cards the action wants.
        target = (target or "").strip()
        result.target = target
        target_cards: Optional[set[int]] = None
        if target:
            tc = next((c for c in containers if c.name == target), None)
            target_cards = _container_gpu_set(tc) if tc is not None else None
        if pending_gpus is not None:
            wanted = set(pending_gpus)
        elif target_cards:
            wanted = set(target_cards)
        else:
            wanted = set(detected)
        result.pending_gpus = sorted(wanted)

        if target:
            # A stop / restart of ONE container claims nothing new: everything
            # else running is left alone, so none of it is a collision.  The gate
            # still ran its fresh detect, and an in-flight write (below) still
            # blocks it.
            result.stays_up = [c for c in containers if c.name != target]
        else:
            if replaces_catalog:
                managed = {v.container for v in (variants or []) if getattr(v, "container", "")}
                for c in containers:
                    if c.is_running and (c.name in managed if managed else c.kind == "engine"):
                        result.replaces.append(c)
                gone = {c.name for c in result.replaces}
                containers = [c for c in containers if c.name not in gone]
                # A wanted card whose every holder is replaced frees up before the
                # boot, so its memory isn't a conflict. Only with the card map read:
                # without it, any memory on a wanted card stays one (fail closed).
                freed = {
                    card for card in wanted
                    if map_ok and any(card in held.get(n, set()) for n in gone)
                    and all(n in gone for n, cs in held.items() if card in cs)
                }
            else:
                freed = set()
            # Is a WANTED card actually occupied right now (>512 MiB rules out
            # driver/compositor noise)?  An unknown-card container is only a
            # teardown CONFLICT when there is real contention — a running-but-idle
            # service (the studio stack at 0 GiB on free cards) is nothing a serve
            # onto free cards needs to stop.
            wanted_busy = any(
                getattr(g, "index", -1) in wanted - freed and getattr(g, "mem_used_mib", 0) > 512
                for g in gpus
            )
            for c in containers:
                known = _container_gpu_set(c)
                if known is not None:
                    # Known cards are authoritative: a container on other cards
                    # is not in the way.
                    (result.conflicts if known & wanted else result.stays_up).append(c)
                elif wanted_busy:
                    result.conflicts.append(c)   # unknown cards + contention
                else:
                    result.stays_up.append(c)

            # 5. Raw GPU occupancy — a card with meaningful VRAM in use is
            #    occupied even if we can't name the container (e.g. a bare
            #    llama-server).  The fail-closed backstop for anything the
            #    container pass misses.
            for g in gpus:
                idx = getattr(g, "index", -1)
                mem = getattr(g, "mem_used_mib", 0)
                if idx in wanted and idx not in freed and mem > 512:
                    result.gpu_conflicts.append(
                        GpuConflict(gpu_index=idx, mem_used_mib=mem, note="GPU in use")
                    )

            # 6. Active estate claims — the estate planner may have booted
            #    instances that hold cards even if our engine-prefix detect
            #    missed them.
            for inst in instances:
                # F7: estate.yml is a desired-state PLAN — only a LIVE instance
                # is a claim.  running == False means estate_cli probed docker
                # and the instance's container is NOT up (a leftover plan file
                # must not fake a stop-conflict on an empty rig).  True / null /
                # missing (older CLI, or docker unavailable) stay claims — the
                # gate fails CLOSED on unknown liveness.
                if inst.get("running", None) is False:
                    continue
                inst_gpus = set(inst.get("gpus", []) or [])
                if inst_gpus & wanted:
                    result.estate_claims.append(inst)

        # 7. In-process pending-claim check (Fix 1 — TOCTOU).
        #    A concurrent write that has passed the gate and started its subprocess
        #    registers a pending claim UNDER the write lock before releasing it.
        #    Because reconcile_before_write is called UNDER the same lock by
        #    execute_action, a second writer will see the first's claim here and
        #    report a conflict even though docker ps / nvidia-smi may still show
        #    the cards as free (the first process hasn't booted yet).
        #    Expired claims (> TTL) are silently pruned.
        now = time.monotonic()
        expired = [tok for tok, (_, exp) in self._pending_claims.items() if now > exp]
        for tok in expired:
            self._pending_claims.pop(tok, None)
        for tok, (claimed_gpus, _exp) in self._pending_claims.items():
            if claimed_gpus & wanted:
                result.pending_claim_tokens.append(tok)
                result.note = (
                    result.note or f"in-flight write already claimed GPUs {sorted(claimed_gpus)}"
                )

        # Safe only if NOTHING overlaps.
        result.safe = not (
            result.conflicts or result.gpu_conflicts or result.estate_claims
            or result.pending_claim_tokens
        )
        if not result.safe and not result.note:
            result.note = f"would collide with: {result.conflict_summary}"
        if not map_ok and result.conflicts:
            result.note = (result.note + " · " if result.note else "") + (
                "the card map (nvidia-smi compute apps) couldn't be read, so every "
                "container on a busy wanted card counts")
        return result

    # ── WRITE: action builders (wired, execution-gated) ──────────────────────────

    def serve(
        self, slug: str, *, force: bool = False, force_reason: str = "",
        cards: Optional[list[int]] = None,
    ) -> ActionPlan:
        """Build the GATED switch.sh <slug> action.  ``--force`` is only added
        when explicitly requested WITH a reason (surfaced to the user).

        ``cards`` (#1939): the GPU indices a Catalog Start names when other
        models are running. They reach switch.sh as ``CLUB3090_GPU`` (one index
        per card, pinned by UUID; a value in the environment beats a saved one),
        and the gate checks only them, plus the Catalog model switch.sh replaces
        wherever it runs. None = every card, as before."""
        cmd = ["bash", "scripts/switch.sh"]
        if force:
            if not force_reason:
                raise ValueError("force=True requires a force_reason (surfaced to user)")
            cmd.append("--force")
        cmd.append(slug)
        desc = f"switch.sh {'--force ' if force else ''}{slug}"
        named = sorted({int(c) for c in cards}) if cards else []
        if named:
            desc += f" on GPU {','.join(str(c) for c in named)}"
        return ActionPlan(
            kind="serve",
            cmd=cmd,
            description=desc,
            force=force,
            force_reason=force_reason,
            requires_reconcile=True,
            env={"CLUB3090_GPU": ",".join(str(c) for c in named)} if named else None,
            gpus=named or None,
            replaces_catalog=bool(named),
        )

    # ── Producer lane ② Serve — generate a compose, then serve it untested ─────────

    async def generate_compose(
        self, slug: str, *, accept_degraded: bool = False
    ) -> dict[str, Any]:
        """Generate a minimal compose for the CATALOG profile ``slug`` via
        scripts/generate-compose.sh.

        Producer-lane ② Serve step.  Shells ``generate-compose.sh --profile <slug>
        --out <tmpfile> [--accept-degraded]`` (cwd repo_root, via the injected read
        runner — it is a generation step that writes only a TEMP compose: no GPU, no
        network), then reads the generated YAML back.

        ⚠️  HONESTY (R3b-1): ``slug`` is a CATALOG profile slug.  generate-compose.sh
        has no --repo / weight-swap, so the emitted compose is a reproduction of the
        resolved CATALOG profile's compose — NOT a brought (BYO) model's weights.
        The brought-model serve (pull-to-disk + a generate-compose.sh --repo
        extension) is a deferred follow-up.

        Mission (locked decision #2 in generate-compose.sh): reproduce + flag,
        NEVER repair — the emitted compose is returned VERBATIM; the caller shows
        it as an untested config reproduction and does NOT fit-adapt it.

        Returns ``{"compose_path", "compose_yaml", "error"}``.  On a failed /
        drift-guard-flagged generation, ``error`` is set and ``compose_yaml`` is
        empty (the generator's stderr is surfaced).  The temp compose PERSISTS on
        success (``serve_generated`` serves it via ``docker compose -f <path>``);
        it is unlinked on every error path AND when the preview is declined without
        serving (the app unlinks it on dismiss)."""
        import os
        import tempfile

        def _fail(msg: str) -> dict[str, Any]:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            return {"compose_path": "", "compose_yaml": "", "error": msg}

        # A temp file under the repo root so the generator's relative ../ mount
        # paths (if any are emitted) resolve the same as a real compose would.
        fd, tmp_path = tempfile.mkstemp(
            prefix="c3-genc-", suffix=".yml", dir=str(self.repo_root)
        )
        os.close(fd)
        cmd = [
            "bash",
            "scripts/generate-compose.sh",
            "--profile",
            slug,
            "--out",
            tmp_path,
        ]
        if accept_degraded:
            cmd.append("--accept-degraded")
        res = await self._runner.run(cmd, cwd=str(self.repo_root), timeout=60.0)
        if res.timed_out:
            return _fail(f"generate-compose timed out for {slug}")
        if not res.ok:
            err = (res.stderr.strip() or res.stdout.strip())[:300]
            return _fail(err or f"generate-compose failed (rc={res.returncode})")
        try:
            yaml_text = Path(tmp_path).read_text(encoding="utf-8")
        except OSError as exc:
            return _fail(f"generated compose unreadable: {exc}")
        if not yaml_text.strip():
            # Generator returned 0 but emitted nothing to --out: surface its
            # stdout (a convenience-tuple / candidate list, or a soft refuse).
            return _fail(res.stdout.strip()[:300] or "generator emitted no compose")
        return {"compose_path": tmp_path, "compose_yaml": yaml_text, "error": ""}

    def serve_override_defaults(self, profile_like: str, repo: str) -> dict[str, str]:
        """Pre-fill values for the ② Serve override editor, read from the resolved
        ``profile_like`` sibling compose's ``${VAR:-default}`` env knobs (+ the
        brought repo name for SERVED_NAME).  Best-effort: any field we can't parse
        falls back to a sane default.  Pure READ (regex over the compose text) —
        no PyYAML (keeps this importable on the launcher's stdlib-only path)."""
        import re as _re
        out = {
            "SERVED_NAME": repo.rsplit("/", 1)[-1] if repo else "",
            "MAX_MODEL_LEN": "262144",
            "KV_CACHE_DTYPE": "fp8_e5m2",
            "GPU_MEMORY_UTILIZATION": "0.92",
            "SPEC": "on",
            "SPEC_DRAFTER": "",   # e.g. "MTP n=3" — the real drafter (label only)
            "ENGINE": "",         # e.g. "vllm-stable" — for the ② Serve preview
        }
        try:
            import sys as _sys
            if (
                str(self.repo_root) not in _sys.path
                and (self.repo_root / "scripts" / "lib" / "profiles" / "__init__.py").exists()
            ):
                _sys.path.insert(0, str(self.repo_root))   # cwd-independent import
            from scripts.lib.profiles.compose_registry import get_registry
            entry = get_registry().get(profile_like)
            if entry:
                out["ENGINE"] = str(entry.get("engine", "") or "")
                txt = (self.repo_root / entry["compose_path"]).read_text(encoding="utf-8")
                for var in ("MAX_MODEL_LEN", "KV_CACHE_DTYPE", "GPU_MEMORY_UTILIZATION"):
                    m = _re.search(r"\$\{" + var + r":-([^}]+)\}", txt)
                    if m:
                        out[var] = m.group(1).strip().strip('"')
                # Real drafter for the SPEC label ("on" is uninformative): parse the
                # sibling's --speculative-config method + num_speculative_tokens.
                sm = _re.search(r'\\?"method\\?"\s*:\s*\\?"([a-z0-9_]+)\\?"', txt)
                if sm:
                    method = sm.group(1)
                    nm = _re.search(r'\\?"num_speculative_tokens\\?"\s*:\s*(\d+)', txt)
                    if not nm:   # entrypoint-built configs use a $$_spec_n var; the
                        # real default n lives in ${SPEC_N:-<n>}.
                        nm = _re.search(r'\$\{SPEC_N:-(\d+)\}', txt)
                    out["SPEC_METHOD"] = method                    # raw, e.g. "mtp"
                    out["SPEC_N"] = nm.group(1) if nm else ""
                    out["SPEC_DRAFTER"] = (
                        f"{method.upper()} n={nm.group(1)}" if nm else method.upper())
        except Exception:
            pass
        # KV + drafter dropdown options come from the ENGINE's supported set (not a
        # generic vLLM list) — vLLM, llama.cpp, beellama each support a different
        # family.  The "✎ custom…" hatch (KV) reaches anything not listed.
        out["KV_OPTIONS"] = self.engine_kv_formats(out["ENGINE"])
        out["DRAFTER_OPTIONS"] = self.engine_drafters(out["ENGINE"])
        return out

    def _engine_yaml_list(self, engine: str, key: str) -> list:
        """A top-level YAML list block (``key:`` then ``  - item``) from the
        engine profile.  Stdlib line-parse — the c3 path has no PyYAML.  Empty
        list → the caller uses a generic fallback."""
        out: list = []
        if not engine:
            return out
        try:
            p = (self.repo_root / "scripts" / "lib" / "profiles"
                 / "engines" / f"{engine}.yml")
            if not p.is_file():   # a retired engine: engines/_archived/
                p = p.parent / "_archived" / f"{engine}.yml"
            grab = False
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip().startswith(f"{key}:"):
                    grab = True
                    continue
                if grab:
                    st = ln.strip()
                    if st.startswith("- "):
                        item = st[2:].split("#", 1)[0].strip().strip('"')
                        if item:
                            out.append(item)
                    elif st and not st.startswith("#"):
                        break   # dedented → end of the list block
        except Exception:
            pass
        return out

    def engine_kv_formats(self, engine: str) -> list:
        """KV dtypes the ENGINE declares support for (``supported_kv_formats``)."""
        return self._engine_yaml_list(engine, "supported_kv_formats")

    def engine_drafters(self, engine: str) -> list:
        """Spec-dec drafters the ENGINE declares support for
        (``supported_drafters`` — vLLM: mtp/mtp_assistant; beellama: dflash/…)."""
        return self._engine_yaml_list(engine, "supported_drafters")

    def serve_generated(
        self, compose_path: str, overrides: Optional[dict[str, str]] = None
    ) -> ActionPlan:
        """Serve a GENERATED (producer-lane ②) compose, badged untested.

        Serving a generated compose CLAIMS the GPU exactly like any serve, so the
        plan is ``requires_reconcile=True`` + ``requires_confirm=True`` and routes
        through the SAME ConfirmActionScreen → run_reconcile_for_modal →
        dispatch_action gate (the dual-writer lease MUST hold).  We launch it via
        ``docker compose -f <path> up`` — the generated compose is a verbatim
        minimal reproduction, NOT a registry slug switch.sh knows about.

        ``overrides`` (the ② Serve editor's field values — MAX_MODEL_LEN /
        KV_CACHE_DTYPE / SPEC / GPU_MEMORY_UTILIZATION / SERVED_NAME) ride on
        ``plan.env`` and interpolate into the compose's ``${VAR}`` at up-time —
        so a re-tuned serve needs no compose rewrite.  MODEL_DIR is pinned here
        too so the sibling's HF-cache mount resolves off the models disk."""
        env: dict[str, str] = {"MODEL_DIR": self.weights_model_dir()}
        for k, v in (overrides or {}).items():
            if v is not None and str(v) != "":
                env[k] = str(v)
        env.update(self._engine_cache_env(compose_path, env))   # #1466 4a/4b
        return ActionPlan(
            kind="serve",
            cmd=["docker", "compose", "-f", compose_path,
                 *self._second_model_dir_args(compose_path, env), "up", "-d"],
            description=f"serve generated compose {Path(compose_path).name} (untested)",
            requires_reconcile=True,
            requires_confirm=True,
            env=env,
        )

    def _second_model_dir_args(self, compose_path: str, plan_env: dict[str, str]) -> list[str]:
        """``["-f", override]`` for models on the second disk (MODEL_DIR_2), as switch.sh and
        gpu-mode add it; [] when it isn't set or the compose needs none."""
        if not (self.setting("MODEL_DIR_2") or "").strip():
            return []
        try:
            p = Path(compose_path)
            model_dirs, dirs = self._model_dirs()
            path = model_dirs.write_override(p if p.is_absolute() else self.repo_root / p, dirs,
                                             environ={**os.environ, **plan_env})
            return ["-f", str(path)] if path else []
        except Exception:
            return []      # the serve itself reports a model it can't read

    def _engine_cache_env(self, compose_path: str, plan_env: dict[str, str]) -> dict[str, str]:
        """#1466 4a/4b — a generated or brought compose that mounts the shared compile
        cache or the KV disk tier (a clone of a vLLM sibling does) gets the same per-user
        directories ``switch.sh`` would give it: created now, as you, keyed by the image
        it will run (scripts/lib/engine_cache.py). Rendered in the environment the serve
        runs with (os.environ + the plan env); the directories honour the saved settings.
        Never pulls — this runs when the plan is built — so an image that isn't on the
        machine yet keeps the compose's in-repo default for this serve. {} on any problem."""
        try:
            p = Path(compose_path)
            if not p.is_absolute():
                p = self.repo_root / p
            if not p.is_file():
                return {}
            from scripts.lib import engine_cache
            render_env = {**os.environ, **plan_env}
            resolve_env = dict(render_env)
            _settings.loader().load(self.repo_root, resolve_env, warn=False)
            return engine_cache.prepare([p], env=resolve_env, render_env=render_env, pull=False,
                                        repo_root=self.repo_root)
        except Exception:
            return {}

    def pod_create_plan(self, name: str, gpus: str, slug: str, port: Optional[int] = None) -> ActionPlan:
        """C2 (#610 Phase C): write a new pod to the estate file via
        pod.sh create. A pure FILE write (no GPU claimed until `up`), so it
        skips the reconcile gate — but pod.sh create itself runs the D1
        fit-vs-set + validate_estate gates, so a bad set is refused there.
        ``port`` (#1939): estate_cli's own default steps around other pods'
        ports only, so the app passes one no running model holds."""
        cmd = ["bash", "scripts/pod.sh", "create", name, "--gpus", gpus, "--slug", slug]
        if port:
            cmd += ["--port", str(port)]
        return ActionPlan(
            kind="pod_create",
            cmd=cmd,
            description=" ".join(cmd[2:]),
            requires_reconcile=False,
        )

    def pod_add_plan(self, name: str, gpus: list[int], slug: str, port: int) -> ActionPlan:
        """#1939 §4: the Catalog's "Add as pod" — create the pod and boot it as ONE
        command (``pod.sh create … --up``), gated on exactly its cards, so the
        models on other cards are neither collisions nor torn down. A create that
        fails boots nothing; a boot that fails leaves the pod in the estate, down."""
        cards = [int(c) for c in gpus]
        csv = ",".join(str(c) for c in cards)
        cmd = ["bash", "scripts/pod.sh", "create", name, "--gpus", csv, "--slug", slug,
               "--port", str(int(port)), "--up"]
        return ActionPlan(
            kind="pod_add",
            cmd=cmd,
            description=" ".join(cmd[2:]),
            requires_reconcile=True,
            gpus=sorted(set(cards)),
        )

    def slug_tp(self, slug: str) -> int:
        """A slug's tensor-parallel size from the registry: the card count
        `pod.sh create` enforces (estate_cli's fit_slug_on_gpuset)."""
        try:
            from scripts.lib.profiles.compose_registry import get_registry
            return max(1, int((get_registry().get(slug) or {}).get("tp") or 1))
        except Exception:
            return 1

    def pod_up_plan(self, name: str, cards: list[int]) -> ActionPlan:
        """#1939: boot ONE pod (``pod.sh up <name>``, estate_cli boot --only) on
        its declared cards. Gated on exactly those cards, so other models on
        other cards are neither collisions nor torn down by a forced up."""
        return ActionPlan(
            kind="pod_up",
            cmd=["bash", "scripts/pod.sh", "up", name],
            description=f"pod.sh up {name}",
            requires_reconcile=True,
            gpus=sorted({int(c) for c in cards}),
        )

    def pod_down_plan(self, name: str) -> ActionPlan:
        """#1939: stop ONE pod (``pod.sh down <name>``). Its container is the
        plan's target: the gate checks that pod's cards and leaves every other
        model up."""
        return ActionPlan(
            kind="pod_down",
            cmd=["bash", "scripts/pod.sh", "down", name],
            description=f"pod.sh down {name}",
            requires_reconcile=True,
            target=f"club3090-{name}",
        )

    def pod_rm_plan(self, name: str) -> ActionPlan:
        """#1939: remove a pod from the estate file (``pod.sh rm``, which refuses
        a running pod). A file write: no GPU claimed, so no gate."""
        return ActionPlan(
            kind="pod_rm",
            cmd=["bash", "scripts/pod.sh", "rm", name],
            description=f"pod.sh rm {name}",
            requires_reconcile=False,
        )

    def scene_switch(self, mode: str) -> ActionPlan:
        return ActionPlan(
            kind="scene",
            cmd=["bash", "scripts/gpu-mode.sh", mode],
            description=f"gpu-mode {mode}",
            requires_reconcile=True,
        )

    def stop_all(self) -> ActionPlan:
        """Comprehensive 'off' — ``gpu-mode off`` (stops the named scene presets)
        AND ``estate_cli down`` (estate-managed instances), so neither path's blind
        spot survives.  A FORCED 'off' ALSO tears down any other detected running
        container via the reconcile gate (execute_action → _teardown_conflicts),
        covering a cockpit-served catalog slug that is neither a preset nor estate-
        managed.  requires_reconcile=True so the gate detects + (on force) clears
        whatever is actually running."""
        return ActionPlan(
            kind="scene",
            cmd=["bash", "-c",
                 "bash scripts/gpu-mode.sh off; "
                 "python3 scripts/lib/profiles/estate_cli.py down"],
            description="stop all (gpu-mode off + estate down)",
            requires_reconcile=True,
        )

    def estate_down(self) -> ActionPlan:
        """Stop everything.

        The reconcile gate lists running instances as COLLISIONS, so on any busy
        rig "Stop all" opened with Confirm disabled and "press f to Stop anyway"
        — the gate treating the very thing you asked to stop as a reason not to.
        The targeted stop (`k`) already carries force + a reason for exactly this;
        stop-all is the same case, so it says so up front and ⏎ commits."""
        return ActionPlan(
            kind="estate_down",
            cmd=["python3", "scripts/lib/profiles/estate_cli.py", "down"],
            description="estate_cli down",
            requires_reconcile=True,
            force=True,
            force_reason="stopping everything is the point — running instances are the target, not a collision",
        )

    def container_action(self, name: str, op: str) -> ActionPlan:
        """op ∈ {restart, stop}.  Builds a docker write — execution-gated."""
        if op not in ("restart", "stop"):
            raise ValueError(f"container op must be restart|stop, got {op!r}")
        return ActionPlan(
            kind="container",
            cmd=["docker", op, name],
            description=f"docker {op} {name}",
            requires_reconcile=(op == "stop"),
            target=name,
        )

    def _resolve_service_compose(self, name: str) -> Optional[tuple[str, str]]:
        """Map a Containers-row service NAME → ``(compose_rel_path, project)``.

        Two shapes:
          - **top-level** supporting service → ``services/<name>/docker-compose.yml``,
            project == ``name`` (matches gpu-mode running it from that dir).
          - **nested studio sidecar** → the row carries the CONTAINER name, mapped via
            ``STUDIO_SIDECARS`` to ``services/studio/<sub>/docker-compose.yml`` (the
            suffix usually equals ``<sub>``, e.g. ``studio-step-voice`` →
            ``step-voice/``, but NOT the director: ``studio-director`` →
            ``enhancer/``).  Project == ``<sub>`` — the dir basename gpu-mode's
            ``compose_at`` uses, so the cockpit and gpu-mode track the SAME compose
            project (avoids the duplicate-``container_name`` collision the gallery hit).

        Returns ``None`` when no compose dir backs the name (caller then falls
        back to ``docker restart`` of an already-created container)."""
        def _find(dir_rel: str) -> Optional[str]:
            for ext in ("yml", "yaml"):
                rel = f"{dir_rel}/docker-compose.{ext}"
                if (self.repo_root / rel).is_file():
                    return rel
            return None
        top = _find(f"services/{name}")
        if top:
            return top, name
        sub = STUDIO_SIDECARS.get(name)
        if sub is not None:
            nested = _find(f"services/studio/{sub}")
            if nested:
                return nested, sub
        return None

    def service_start(self, name: str) -> ActionPlan:
        """Bring a KNOWN supporting service UP — ``docker compose up -d`` for its
        ``services/<name>/`` dir (the verb for a STOPPED service row in the
        Containers tab; running rows use stop/restart).

        Mirrors gpu-mode's ``compose_at`` so the cockpit and gpu-mode operate on
        the SAME containers:
          - ``-p <name>`` pins the compose PROJECT to the service dir name.
            gpu-mode starts these from inside ``services/<name>/`` (so its project
            == the dir); the cockpit runs with ``cwd=repo_root``, where the project
            would otherwise default to the repo dir — and ``up -d`` would try to
            CREATE a second container with the same ``container_name`` → "name
            already in use", which is exactly why comfyui/qdrant/searxng wouldn't
            start.
          - ``--env-file`` hands compose the resolved club-3090 settings (the
            :data:`SETTINGS_ENV_FILE` placeholder, written when the command runs
            and removed after — #1466), so ``${MODEL_DIR}`` / ``${HF_TOKEN}`` that
            some composes (comfyui) need resolve exactly as for gpu-mode.

        Reconcile-gated for GPU-holding services only (ComfyUI / Step-Audio) so
        they can't silently collide with whatever holds the cards; non-GPU web
        services (litellm / qdrant / searxng / open-webui) skip the gate entirely.
        Tolerates the ``.yml`` / ``.yaml`` spelling."""
        resolved = self._resolve_service_compose(name)
        rel, project = resolved if resolved is not None else (
            f"services/{name}/docker-compose.yml",
            name,
        )
        cmd = ["docker", "compose", "--env-file", SETTINGS_ENV_FILE,
               "-f", rel, *self._second_model_dir_args(rel, {}), "-p", project, "up", "-d"]
        # The director is placement-aware: prefix the compose with the same env gpu-mode
        # derives from STUDIO_DIRECTOR_DEVICE (NGL / CUDA / GPU / THINK_ARGS) so a Containers
        # start honors the c3 Setting (and CPU no-think) instead of the GPU0 compose default.
        # `env K=V …` (process env) wins over --env-file for compose interpolation.
        if name == STUDIO_DIRECTOR_CONTAINER:
            cmd = ["env", *(f"{k}={v}" for k, v in self.director_compose_env().items()), *cmd]
        # The gateway also gets the keys its own routes use, as gpu-mode starts it
        # (ROUTE_KEYS_FILE, written when the command runs — #1466).
        if name == "litellm":
            cmd = ["env", f"{ROUTE_KEYS_VAR}={ROUTE_KEYS_FILE}", *cmd]
        # Reconcile-gated for GPU-holding services only: they can't silently
        # collide with whatever holds the cards; non-GPU web services clear
        # the gate immediately.
        is_gpu_holder = _classify_container_kind(name) is not None
        return ActionPlan(
            kind="service-up",
            cmd=cmd,
            description=f"docker compose up {name}",
            requires_reconcile=is_gpu_holder,
        )

    def service_start_or_restart(self, name: str) -> ActionPlan:
        """Bring a stopped service UP, picking the right mechanism:
          - a compose dir backs the name (top-level ``services/<name>/`` OR a nested
            studio sidecar via ``STUDIO_SIDECARS`` — incl. ``studio-director`` →
            ``services/studio/enhancer/``) → ``compose up`` (``service_start`` —
            CREATES the container if it doesn't exist yet, so it works on a fresh
            install, and for the director injects the placement env);
          - otherwise (no backing compose dir) → ``docker restart`` STARTS the
            stopped-but-created container."""
        if self._resolve_service_compose(name) is not None:
            return self.service_start(name)
        return self.container_action(name, "restart")

    @staticmethod
    def scene_service_states_sync(
        scene: Scene, running_names: list[str]
    ) -> list[SceneServiceState]:
        """Per-service running state for ``scene`` against an ALREADY-FETCHED set
        of running container names — a pure, I/O-free match so the scene-preview
        highlight path can re-render every keystroke without a docker call.

        Matches each ``scene.services`` name with the SAME normalized matcher the
        Containers tab uses (``_service_dir_matches_running`` — tolerant of the
        ``-server`` / ``-dual`` suffix a container name carries off the service
        name).  A service absent from the running set reads ``running=False``."""
        running_norm = {_normalize_service_name(n) for n in running_names}
        running_norm.discard("")
        return [
            SceneServiceState(
                name=svc,
                running=any(
                    _service_dir_matches_running(svc, rn) for rn in running_norm
                ),
            )
            for svc in scene.services
        ]

    async def _teardown_conflicts(self, reconcile: "ReconcileResult") -> list[str]:
        """Stop the running containers a FORCED write collides with (the gate's
        ``conflicts``) so the write clears the way regardless of whether its own
        command knows them.  Best-effort + idempotent: each ``docker stop`` is
        awaited (synchronous → the GPU is freed before the command claims it); a
        failure to stop one doesn't abort the others or the write.  Returns the
        container names it attempted to stop (for logging/tests).  Routed through
        the read runner so tests observe/mock it — NEVER stops a real container in
        the test suite."""
        names: list[str] = []
        for c in (getattr(reconcile, "conflicts", None) or []):
            n = (getattr(c, "name", "") or "").strip()
            if n and n not in names:
                names.append(n)
        for name in names:
            try:
                await self._runner.run(
                    ["docker", "stop", name], cwd=str(self.repo_root), timeout=60.0
                )
            except Exception:
                continue
        return names

    # ── WRITE: execution (gated — NEVER run in tests / this phase) ────────────────

    async def execute_action(
        self,
        plan: ActionPlan,
        *,
        parser: Any = None,
        run_type: Optional[str] = None,
        variants: Optional[list[VariantRow]] = None,
        skip_reconcile: bool = False,
    ) -> tuple[bool, Optional[ReconcileResult], Any]:
        """Execute a WRITE ActionPlan via the core SubprocessRunner.

        ⚠️  WRITE PATH.  The maintainer validates the first real serve / scene
        switch later; in this phase this is wired but execution is mocked in
        tests and NEVER run live.

        Always re-runs the reconcile gate first (unless the plan opts out or
        ``skip_reconcile`` is set — only honored when ``plan.force`` is True with
        a reason).  Returns ``(executed, reconcile_result, run_state)``.

        If the gate is unsafe and force isn't set, returns
        ``(False, reconcile_result, None)`` — refusing to write.

        SERIALIZED (design §3.2): the gate→write window is held under a single
        write lock so two confirmed plans can't both reconcile "safe" before
        either claims VRAM (the dual-writer TOCTOU).  A second write blocks on
        the lock until the first has finished claiming the cards, then runs its
        OWN fresh gate against the now-updated state.
        """
        # skip_reconcile is ONLY honored as an explicit, reasoned force override
        # (the docstring contract).  Enforce the coupling in code so a caller
        # can't silently bypass the safety gate.
        effective_skip = skip_reconcile and plan.force and bool(plan.force_reason)

        async with self._write_lock:
            reconcile: Optional[ReconcileResult] = None
            if plan.requires_reconcile and not effective_skip:
                reconcile = await self.reconcile_before_write(
                    f"{plan.kind}:{plan.description}", variants=variants,
                    pending_gpus=plan.gpus, target=plan.target,
                    replaces_catalog=plan.replaces_catalog,
                )
                if not reconcile.safe:
                    # An in-flight write's pending claim is a HARD block — force
                    # CANNOT override it: a not-yet-booted write has nothing
                    # deterministic to tear down, so the user must cancel the
                    # in-flight write first (an explicit cancel path), not force
                    # over it. force only overrides *materialized* conflicts.
                    if reconcile.pending_claim_tokens:
                        return False, reconcile, None
                    if not plan.force:
                        return False, reconcile, None
                    if not plan.force_reason:
                        raise ValueError("force override requires force_reason")
                    # FORCE override: actually CLEAR the way — stop the materialized
                    # conflicting containers the gate found, so the write doesn't
                    # depend on its OWN command knowing them.  This is what makes a
                    # forced scene switch ('off' → gpu-mode off, which does NOT stop
                    # a cockpit-served catalog slug) reliably free the cards.  docker
                    # stop is synchronous, and we're under the write lock, so the
                    # cards are freed before the command claims them.
                    await self._teardown_conflicts(reconcile)

            # Fix 1 (TOCTOU): register a pending claim for the GPUs this write
            # wants BEFORE calling start_raw and BEFORE releasing the lock.  The
            # reconcile above (while still under the lock) already checked
            # _pending_claims; by adding our claim here, the NEXT writer's
            # reconcile (also serialized by the lock) will see it — even if our
            # subprocess hasn't allocated any VRAM yet.
            claim_token = str(uuid.uuid4())
            if plan.requires_reconcile:
                # The GPU set the plan wants: the gate's (it resolved the plan's
                # cards, or a target's own), else the plan's, else EVERY card
                # (#1939: never just 0 and 1).
                if reconcile is not None and reconcile.pending_gpus:
                    claimed = frozenset(reconcile.pending_gpus)
                elif plan.gpus:
                    claimed = frozenset(plan.gpus)
                else:
                    claimed = _EVERY_CARD
                expiry = time.monotonic() + self._claim_ttl
                self._pending_claims[claim_token] = (claimed, expiry)

            # Stream via the core runner.  No no-op parser → use a passthrough.
            run_parser = parser or _NullParser()
            import os as _os

            try:
                # plan.env (e.g. the ② Serve override editor's field values) is
                # merged OVER os.environ so `docker compose up` interpolates the
                # re-tuned ${MAX_MODEL_LEN}/${KV_CACHE_DTYPE}/${SPEC}/… .
                _run_env = dict(_os.environ)
                if plan.env:
                    _run_env.update(plan.env)
                state = await self._start_raw_logged(
                    self._write_runner,
                    plan.cmd,
                    env=_run_env,
                    run_type=run_type or plan.kind,
                    parser=run_parser,
                )
            except Exception:
                # The spawn ITSELF failed — no card was claimed; release now.
                self._pending_claims.pop(claim_token, None)
                raise

        # NOTE: do NOT clear the claim here. start_raw only SPAWNS the write
        # (switch.sh/gpu-mode is still booting; no container/VRAM yet — start_raw
        # returns immediately, runner.py). Holding the claim until the subprocess
        # COMPLETES bridges the materialization gap: by the time the process
        # exits (switch.sh's wait_ready ⇒ container up + /v1/models answering),
        # docker ps / nvidia-smi see it, so the next reconcile is covered with no
        # gap. The write lock is released here (block exit) so a concurrent
        # writer gets an immediate "in-flight conflict" rather than hanging.
        if claim_token in self._pending_claims:
            if getattr(state, "is_finished", False):
                # start_raw returned an already-finished (spawn-failure) state.
                self._pending_claims.pop(claim_token, None)
            else:
                asyncio.create_task(self._release_claim_when_done(claim_token, state))

        return True, reconcile, state

    async def _release_claim_when_done(self, token: str, state: Any) -> None:
        """Hold the pending-GPU claim until the write subprocess COMPLETES, then
        release it. By completion the materialized container/VRAM is visible to
        the next reconcile (the clean handoff). Awaits the run's PER-RUN ``done``
        event (not the runner's shared ``current_run``), so overlapping runs are
        never misattributed. The TTL is only a leak backstop for a state that
        never signals done (a stub runner / a vanished process)."""
        done = getattr(state, "done", None)
        try:
            if done is not None:
                await asyncio.wait_for(done.wait(), timeout=self._claim_ttl)
        except asyncio.TimeoutError:
            pass
        finally:
            self._pending_claims.pop(token, None)

    # ════════════════════════════════════════════════════════════════════════════
    # PHASE 4 — Validate surface (Run · Doctor · Benchmarks · Evidence + ops)
    # ════════════════════════════════════════════════════════════════════════════

    # ── Validate / Run: launch a validation script (WIRED, execution MOCKED) ──────

    # The validation scripts the Run pane can launch.  Each maps to its core
    # parser (where one exists) so the streamed output becomes structured
    # progress.  ALL of these LAUNCH a heavy process that stresses / hits a live
    # serving model — they are WIRED but execution is MOCKED in tests and NEVER
    # run live this phase (conftest blocks the real spawn).
    #   kind → (script-relative-cmd, parser_test_type|None)
    #
    # Verified live (2026-06-18): the script filenames + arg conventions below
    # are the REAL on-disk ones.  Most scripts read the target endpoint/model
    # from the environment (``MODEL=``/``URL=``); two do NOT and take CLI args
    # instead — those are handled specially in ``validation_plan``:
    #   - ``stream-toolcall-probe`` is a ``.py`` (not ``.sh``) and takes
    #     ``--url``/``--model`` flags, not env (see its ``Usage:`` header).
    #   - ``quality-baseline.sh`` exists as its own wrapper (#252) and REQUIRES
    #     ``--slug``; endpoint/model are inherited from env via quality-test.sh.
    _VALIDATION_KINDS: dict[str, tuple[list[str], Optional[str]]] = {
        "verify-full": (["bash", "scripts/verify-full.sh"], "verify-full"),
        "verify-stress": (["bash", "scripts/verify-stress.sh"], "verify-stress"),
        "bench": (["bash", "scripts/bench.sh"], "bench"),
        "quality-test": (["bash", "scripts/quality-test.sh", "--quick"], "quality"),
        # Continuous mode (5 sessions x 5 turns ramping to ~22-25K tokens) is the
        # Cliff 2b detector; soak-test.sh's default fresh mode doesn't reach it.
        "soak-test": (["bash", "scripts/soak-test.sh", "--continuous"], "soak"),
        "rebench-full": (["bash", "scripts/rebench-full.sh"], "rebench-full"),
        # Extra tools (no dedicated core parser → stream raw via NullParser):
        "quality-baseline": (["bash", "scripts/quality-baseline.sh"], None),
        "bench-agentic": (["bash", "scripts/bench-agentic.sh"], None),
        "stream-toolcall-probe": (["python3", "scripts/stream-toolcall-probe.py"], None),
    }

    def validation_plan(
        self,
        kind: str,
        *,
        model: Optional[str] = None,
        url: Optional[str] = None,
        slug: Optional[str] = None,
    ) -> ActionPlan:
        """Build the ActionPlan for a validation-script launch (WIRED, gated).

        Validation scripts hit / stress a live serving model but do NOT
        claim/free a GPU, so ``requires_reconcile=False`` — yet they are heavy
        and must still go through a confirm modal (``requires_confirm=True``).

        Most scripts read ``MODEL`` / ``URL`` of the current target from the
        environment; the actual env is injected by ``run_validation`` at
        execution time, NOT baked into the cmd here, so the plan stays
        inspectable/loggable without leaking the target.  Two are exceptions
        (verified live):
          - ``stream-toolcall-probe.py`` takes ``--url`` / ``--model`` CLI
            args (not env), so they are appended to the cmd when supplied;
          - ``quality-baseline.sh`` REQUIRES ``--slug`` (the registry slug),
            which is appended when supplied."""
        if kind not in self._VALIDATION_KINDS:
            raise ValueError(
                f"unknown validation kind {kind!r}; "
                f"expected one of {sorted(self._VALIDATION_KINDS)}"
            )
        cmd, _parser = self._VALIDATION_KINDS[kind]
        cmd = list(cmd)
        # stream-toolcall-probe.py reads --url/--model from the CLI, not env.
        if kind == "stream-toolcall-probe":
            if url:
                cmd += ["--url", url]
            if model:
                cmd += ["--model", model]
        # quality-baseline.sh requires --slug (endpoint/model still env-inherited).
        elif kind == "quality-baseline" and slug:
            cmd += ["--slug", slug]
        target_bits: list[str] = []
        if slug and kind == "quality-baseline":
            target_bits.append(f"slug={slug}")
        if model:
            target_bits.append(f"MODEL={model}")
        if url:
            target_bits.append(f"URL={url}")
        target = (" → " + " ".join(target_bits)) if target_bits else ""
        return ActionPlan(
            kind="validation",
            cmd=cmd,
            description=f"{kind}{target}".strip(),
            requires_reconcile=False,   # hits the model; does not claim a GPU
            requires_confirm=True,      # heavy — confirm before launching
        )

    def _validation_parser(self, kind: str) -> Any:
        """The core parser for a validation kind, or a NullParser when none
        exists (extra tools).  Imported lazily so the data layer stays
        Textual/parser-import-free until a launch is actually requested."""
        _cmd, test_type = self._VALIDATION_KINDS.get(kind, ([], None))
        if not test_type:
            return _NullParser()
        from club3090_tui_core.parsers import TestType, get_parser

        return get_parser(TestType(test_type))

    async def run_validation(
        self,
        kind: str,
        *,
        model: Optional[str] = None,
        url: Optional[str] = None,
        slug: Optional[str] = None,
        on_event: Optional[Callable[[Any], None]] = None,
        on_line: Optional[Callable[[str], None]] = None,
        container: Optional[str] = None,
    ) -> Any:
        """Launch a validation script via the core SubprocessRunner, streamed.

        ⚠️  WIRED-BUT-MOCK-ONLY.  These scripts stress / hit a serving model and
        are heavy; tests mock the write runner (conftest blocks the real spawn).
        NEVER run live this phase.

        Parses the streamed output into structured progress/result via the core
        parser for the kind (``verify-full`` / ``bench`` / ``verify-stress`` /
        ``quality`` / ``soak`` / ``rebench-full``); extra tools stream raw.
        ``MODEL`` / ``URL`` of the current target are injected into the child
        env so the scripts hit the right endpoint.

        Returns the core ``CoreRunState`` (the streaming handle).  Confirmation
        is the CALLER's job (the Run pane wires a confirm modal before calling
        this — these launches always ``requires_confirm``)."""
        import os as _os

        plan = self.validation_plan(kind, model=model, url=url, slug=slug)
        env = dict(_os.environ)
        if model:
            env["MODEL"] = model
        if url:
            env["URL"] = url
        if container:
            # #1939: name the container too, so a script whose autodetect would
            # otherwise pick among several running models never chooses.
            env["CONTAINER"] = container
        parser = self._validation_parser(kind)
        # No reconcile gate (validation does not claim a GPU); straight to the
        # streamer.  In tests this is the FakeWriteRunner; live it is blocked.
        return await self._start_raw_logged(
            self._write_runner,
            plan.cmd,
            env=env,
            run_type=plan.kind,
            parser=parser,
            on_event=on_event,
            on_line=on_line,
        )

    # ── Producer / ③ Gate: the FULL validation battery (report.sh --full) ─────────

    def full_validation_report_plan(
        self, *, model: Optional[str] = None, url: Optional[str] = None
    ) -> ActionPlan:
        """Build the ActionPlan for ``report.sh --full`` — the ~43-min
        verify+stress+soak+bench+agentic PRODUCER battery (Q1 maintainer call).

        Distinct from the consumer share-back ``rig_report`` (bare ``report.sh``,
        a ~2 s redacted snapshot, R2b).  ``--full`` runs the heavy battery against
        the ALREADY-SERVING model, so it does NOT claim a GPU
        (``requires_reconcile=False``) but is HEAVY + long-running and MUST be
        confirm-gated (``requires_confirm=True``).  ``MODEL`` / ``URL`` are
        injected into the child env at execution time (NOT baked into the cmd) so
        the plan stays inspectable without leaking the target."""
        target_bits: list[str] = []
        if model:
            target_bits.append(f"MODEL={model}")
        if url:
            target_bits.append(f"URL={url}")
        target = (" → " + " ".join(target_bits)) if target_bits else ""
        return ActionPlan(
            kind="full_report",
            cmd=["bash", "scripts/report.sh", "--full"],
            description=f"report.sh --full (~43-min full validation battery){target}".strip(),
            requires_reconcile=False,   # hits the serving model; does not claim a GPU
            requires_confirm=True,      # heavy + long-running — confirm before launching
        )

    async def run_full_validation_report(
        self,
        *,
        model: Optional[str] = None,
        url: Optional[str] = None,
        on_event: Optional[Callable[[Any], None]] = None,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> Any:
        """Launch ``report.sh --full`` as a BACKGROUND streaming worker.

        ⚠️  WIRED-BUT-MOCK-ONLY.  The ~43-min battery stresses the serving model;
        the write runner is NEVER executed live this phase — conftest blocks the
        real spawn and tests inject a FakeWriteRunner.  Streams raw output (no
        dedicated core parser — it is a multi-stage shell battery) so the UI shows
        live progress over the long run; it does NOT block the event loop.  Uses
        the SERVING model (injects ``MODEL`` / ``URL`` into the child env) and does
        NOT claim a GPU.  Confirmation is the CALLER's job."""
        import os as _os

        plan = self.full_validation_report_plan(model=model, url=url)
        env = dict(_os.environ)
        if model:
            env["MODEL"] = model
        if url:
            env["URL"] = url
        # No reconcile gate (uses the serving model; claims no GPU); straight to
        # the streamer.  In tests this is the FakeWriteRunner; live it is blocked.
        return await self._start_raw_logged(
            self._write_runner,
            plan.cmd,
            env=env,
            run_type=plan.kind,
            parser=_NullParser(),
            on_event=on_event,
            on_line=on_line,
        )

    # ── Validate / Doctor: health + estate-diagnose + profile-triage (READS) ──────

    async def doctor(
        self, *, url: Optional[str] = None, slug: Optional[str] = None
    ) -> DoctorReport:
        """Full Doctor read (ALL legs are READ-only, safe to call live):

          - ``health.sh`` (text) → ``DoctorRead`` (reuses the existing parser);
          - ``diagnose-estate.sh --json`` → ``EstateDiagnose``;
          - ``diagnose-profile.sh <slug>`` (text-only — no --json) →
            ``ProfileTriage`` (only when a target ``slug`` is supplied).

        Each leg is best-effort: a failed leg carries its own error and does not
        fail the others."""
        report = DoctorReport()
        report.health = await self.doctor_read(url=url)
        report.estate = await self.estate_diagnose()
        if slug:
            report.profile = await self.profile_triage(slug)
        return report

    async def estate_diagnose(self) -> EstateDiagnose:
        """diagnose-estate.sh --json → EstateDiagnose (READ)."""
        data, err = await self._run_json(
            ["bash", "scripts/diagnose-estate.sh", "--json"], timeout=40.0
        )
        if data is None:
            return EstateDiagnose(error=err or "no output")
        return EstateDiagnose.from_dict(data)

    async def profile_triage(self, slug: str) -> ProfileTriage:
        """diagnose-profile.sh <slug> (text-only — NO --json) → ProfileTriage.

        Verified live: this script has no JSON mode, so we parse the 6-step text
        triage.  A non-zero exit still parses (the triage prints steps before a
        RED verdict)."""
        res = await self._runner.run(
            ["bash", "scripts/diagnose-profile.sh", slug],
            cwd=str(self.repo_root),
            timeout=60.0,
        )
        if res.timed_out:
            return ProfileTriage(slug=slug, error=f"timed out triaging {slug}")
        text = res.stdout or res.stderr
        tri = parse_profile_triage(text, slug)
        if not tri.steps and not tri.summary:
            tri.error = (res.stderr.strip()[:200] or f"no triage output (rc={res.returncode})")
        return tri

    async def verify_smoke(self, url: Optional[str] = None,
                           container: Optional[str] = None) -> VerifySmoke:
        """Run ``scripts/verify.sh`` (the ~15s "is the model serving correctly?"
        smoke: server reachable → Genesis patch → basic completion → tool-call)
        and parse its ✓/✗ checks.  READ-only — it sends a couple of test queries
        to the LIVE model but claims/frees no GPU.

        verify.sh auto-detects the running container/port/served-model via
        preflight (it is designed to run post-setup with no args), so no env
        injection is needed — when nothing is serving, check 1 fails and the
        result reports unreachable, which is the correct 'not serving' signal."""
        res = await self._runner.run(
            self._targeted("scripts/verify.sh", url, container),
            cwd=str(self.repo_root), timeout=90.0,
        )
        if res.timed_out:
            vs = VerifySmoke(raw=res.stdout or "")
            vs.error = "verify.sh timed out (model unreachable or very slow)"
            return vs
        return parse_verify_smoke(res.stdout or res.stderr, rc=res.returncode)

    async def verify_full(self, url: Optional[str] = None,
                          container: Optional[str] = None) -> VerifyFull:
        """Run ``scripts/verify-full.sh`` (the ~1-2 min functional battery:
        9 steps incl. streaming / thinking / cascade / MTP-acceptance) and parse
        its ``[N/9]`` steps + final summary.  READ-only (queries the live model;
        no GPU claim).  Heavier than verify_smoke but still a read — step
        ``[4/9]`` tool-calling is expected to fail on the default compose."""
        res = await self._runner.run(
            self._targeted("scripts/verify-full.sh", url, container),
            cwd=str(self.repo_root), timeout=240.0,
        )
        if res.timed_out:
            vf = VerifyFull(raw=res.stdout or "")
            vf.error = "verify-full.sh timed out (>4 min — model unreachable or stalled)"
            return vf
        return parse_verify_full(res.stdout or res.stderr, rc=res.returncode)

    # ── Validate / Benchmarks: explorer (corpus → BENCHMARKS.md fallback) (READ) ──

    async def benchmarks_explorer(
        self, *, prefer_corpus: bool = True
    ) -> tuple[list[BenchRow], Optional[str]]:
        """Filterable benchmarks rows for the explorer (READ).

        Preference order (verified live shapes):
          1. the structured #249 measurement-record corpus
             (``results/measurement-records/*.jsonl``) — authoritative
             TPS / ctx per (model, engine, topology), but NO 8-pack;
          2. a coarse BENCHMARKS.md scrape — carries the 8-pack and covers
             configs that were never run through the #249 producer.

        The corpus is per-rig + gitignored and may be EMPTY (it is on a fresh
        rig — verified: no ``results/measurement-records/`` dir), so the markdown
        fallback is the common path.  When corpus rows exist they take
        precedence for their (model, engine, topology) key, and the markdown
        fallback fills the 8-pack the corpus lacks + adds any configs the corpus
        doesn't cover.  Returns ``(rows, error)``; ``error`` is set only when
        BOTH sources are unavailable."""
        corpus_rows: list[BenchRow] = []
        if prefer_corpus:
            corpus_rows = self._read_measurement_corpus()

        md_rows = bench_rows_from_benchmarks_md(self._read_benchmarks_md())

        if not corpus_rows and not md_rows:
            return [], "no benchmark data (empty #249 corpus and no BENCHMARKS.md rows)"

        # Index markdown rows by (model, engine, topology) so corpus rows can
        # borrow the 8-pack the bench-only corpus record lacks.
        md_by_key: dict[tuple[str, str, str], BenchRow] = {}
        for r in md_rows:
            md_by_key.setdefault((r.model, r.engine, r.topology), r)

        out: list[BenchRow] = []
        seen_keys: set[tuple[str, str, str]] = set()
        for cr in corpus_rows:
            key = (cr.model, cr.engine, cr.topology)
            seen_keys.add(key)
            md = md_by_key.get(key)
            if md and not cr.quality_8pk and md.quality_8pk:
                cr.quality_8pk = md.quality_8pk   # borrow the 8-pack
            out.append(cr)
        # Append markdown rows the corpus didn't cover.
        for r in md_rows:
            if (r.model, r.engine, r.topology) in seen_keys:
                continue
            out.append(r)
        return out, None

    def _read_measurement_corpus(self) -> list[BenchRow]:
        """Read every JSONL record from the #249 corpus dir into BenchRows.

        Pure file read (no subprocess): the corpus lives at
        ``results/measurement-records/<tag>__<fp>.jsonl``.  Each line is one
        record; malformed lines are skipped (never crash the explorer).  Newer
        lines win for a (model, engine, topology) key (the file is appended)."""
        corpus_dir = self.repo_root / "results" / "measurement-records"
        if not corpus_dir.is_dir():
            return []
        by_key: dict[tuple[str, str, str], BenchRow] = {}
        for path in sorted(corpus_dir.glob("*.jsonl")):
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                row = bench_row_from_corpus_record(rec)
                if row is not None:
                    by_key[(row.model, row.engine, row.topology)] = row
        return list(by_key.values())

    # ── Validate / Evidence: rebench run tags + paste-ready report (READ) ─────────

    async def evidence_list(self) -> list[EvidenceTag]:
        """Enumerate ``results/rebench/<tag>/`` run directories (READ).

        Pure filesystem walk: each subdirectory of ``results/rebench/`` is a run
        tag.  We surface what artifacts it carries (REPORT.md / _internal.json /
        soak) + a coarse date + a one-line TL;DR scraped from REPORT.md if
        present.  Sorted newest-first by directory mtime."""
        base = self.repo_root / "results" / "rebench"
        if not base.is_dir():
            return []
        tags: list[EvidenceTag] = []
        for d in sorted(
            (p for p in base.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        ):
            report = d / "REPORT.md"
            internal = d / "_internal.json"
            has_report = report.is_file()
            et = EvidenceTag(
                tag=d.name,
                path=str(d),
                has_report=has_report,
                has_internal=internal.is_file(),
                has_soak=(d / "soak.log").is_file() or (d / "soak-artifacts").is_dir(),
            )
            if has_report:
                et.date, et.tldr = self._scrape_report_meta(report)
            else:
                # F10 — no REPORT.md (rebench-full writes it LAST) → the run is
                # in flight or died mid-run.  Read the live state off the dir.
                self._evidence_live_read(d, et)
            if not et.date:
                # mtime fallback (YYYY-MM-DD).
                import datetime as _dt

                et.date = _dt.datetime.fromtimestamp(d.stat().st_mtime).strftime("%Y-%m-%d")
            tags.append(et)
        return tags

    # F10 — a run with no writes for this long is treated as aborted/orphaned,
    # not live.  Generous: gate steps stream tee output continuously, but a
    # single long generation (quality-full at depth) can go quiet for minutes.
    EVIDENCE_LIVE_AGE_SECS = 600

    def _evidence_live_read(self, d: Path, et: EvidenceTag) -> None:
        """F10 — fill an EvidenceTag's live-run fields from a report-less tag dir.

        Pure filesystem READ (observer, never executor) so it works identically
        for CLI-launched (nohup) runs: rebench-full's ``run_step`` tees each
        step to ``<step>.log`` and records completed steps in ``timings.json``,
        so the ACTIVE step is the newest step log with no timings entry.  A dir
        that has gone quiet (> EVIDENCE_LIVE_AGE_SECS) is ``stale`` instead."""
        try:
            # Newest write across the dir's top-level artifacts = run liveness.
            newest = d.stat().st_mtime
            for f in d.iterdir():
                try:
                    m = f.stat().st_mtime
                except OSError:
                    continue
                newest = max(newest, m)
            et.age_secs = max(0, int(time.time() - newest))
            # Completed steps ([(name, secs)…] in gate order) from timings.json;
            # tolerate a mid-rewrite read (record_timing rewrites the file).
            timings: dict = {}
            try:
                timings = json.loads((d / "timings.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                timings = {}
            et.steps_done = [
                (s, int(timings[s])) for s in GATE_STEPS if s in timings
            ] + [(k, int(v)) for k, v in timings.items() if k not in GATE_STEPS]
            # Active step = the newest <step>.log NOT yet in timings.json.
            cand: list[tuple[float, str]] = []
            for s in GATE_STEPS:
                if s in timings:
                    continue
                log = d / f"{s}.log"
                try:
                    cand.append((log.stat().st_mtime, s))
                except OSError:
                    continue
            if cand:
                et.live_step = max(cand)[1]
            et.live = et.age_secs < self.EVIDENCE_LIVE_AGE_SECS
            et.stale = not et.live
            if et.live and et.live_step:
                et.live_tail = self._evidence_log_tail(d / f"{et.live_step}.log")
        except OSError:
            # Unreadable dir — leave the tag as a plain incomplete entry.
            et.stale = True

    @staticmethod
    def _evidence_log_tail(log_path: Path, lines: int = 6) -> str:
        """Last non-empty lines of a step log, ANSI/CR-cleaned for display.

        Step logs carry benchlocal/verify ANSI colors and ``\\r`` progress
        overdraw; keep only what a terminal would show."""
        try:
            with open(log_path, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                fh.seek(max(0, size - 4096))
                raw = fh.read().decode("utf-8", errors="replace")
        except OSError:
            return ""
        raw = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", raw)
        out: list[str] = []
        # Split on \n ONLY (splitlines() would split on \r and resurrect the
        # progress frames a terminal overdraws).
        for line in raw.split("\n"):
            # \r overdraw: a terminal shows only the text after the last CR.
            line = line.rsplit("\r", 1)[-1].strip()
            if line:
                out.append(line)
        return "\n".join(out[-lines:])

    def _scrape_report_meta(self, report_path: Path) -> tuple[str, str]:
        """Pull (date, tldr) from a REPORT.md without importing the generator.

        REAL shape (verified live): a ``## TL;DR`` section of ``- `` bullets and
        a ``## Meta`` section with ``- **Date:** YYYY-MM-DD``."""
        try:
            text = report_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return "", ""
        date = ""
        m = re.search(r"\*\*Date:\*\*\s*`?(\d{4}-\d{2}-\d{2})`?", text)
        if m:
            date = m.group(1)
        # First TL;DR bullet → coarse one-liner (strip markdown emphasis).
        tldr = ""
        in_tldr = False
        for line in text.splitlines():
            if line.strip().lower().startswith("## tl;dr"):
                in_tldr = True
                continue
            if in_tldr:
                s = line.strip()
                if s.startswith("- "):
                    tldr = re.sub(r"[*`]", "", s[2:]).strip()
                    break
                if s.startswith("#"):
                    break
        return date, tldr

    async def evidence_report(
        self, tag: str, *, compare_to: Optional[str] = None
    ) -> EvidenceReport:
        """Generate a paste-ready report for a run tag (READ — reads results).

        Uses ``scripts/rebench-report.py <tag_dir>`` (the canonical generator —
        report generation reads results, allowed live this phase).  It writes
        ``REPORT.md`` into the tag dir and we read it back; if generation fails
        but a REPORT.md already exists, we fall back to the existing file."""
        base = self.repo_root / "results" / "rebench" / tag
        if not base.is_dir():
            return EvidenceReport(tag=tag, error=f"no run dir results/rebench/{tag}")
        cmd = ["python3", "scripts/rebench-report.py", str(base), "--no-discuss"]
        if compare_to:
            cmp_dir = self.repo_root / "results" / "rebench" / compare_to
            cmd += ["--compare-to", str(cmp_dir)]
        res = await self._runner.run(cmd, cwd=str(self.repo_root), timeout=120.0)
        report_md = base / "REPORT.md"
        if report_md.is_file():
            try:
                body = report_md.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                return EvidenceReport(tag=tag, report_path=str(report_md), error=str(exc))
            return EvidenceReport(tag=tag, report_path=str(report_md), body=body)
        # Generation produced no REPORT.md and none pre-existed.
        return EvidenceReport(
            tag=tag,
            error=(res.stderr.strip()[:200] or f"report generation failed (rc={res.returncode})"),
        )

    # ── Validate / ④ Measure: producer-measured vs the curated catalog bar (READ) ─

    async def measure_vs_bar(
        self,
        tag: str,
        *,
        variants: Optional[list[VariantRow]] = None,
        class_hint: str = "",
    ) -> MeasureVsBar:
        """Compare a rebench tag's MEASURED numbers against the curated catalog's
        published bar for the SAME class — "did this config earn catalog-grade?"
        (design §3.3 ④).  READ-only: pure filesystem reads (the tag dir) + the
        existing benchmarks explorer; NO GPU / network / write.

        Steps:
          1. parse the producer's MEASURED numbers from ``results/rebench/<tag>/``
             — ``_internal.json`` (authoritative) with a ``REPORT.md`` TL;DR
             scrape fallback (reuses the same artifacts evidence_report reads);
          2. resolve the tag's MODEL **and engine-FAMILY** (from REPORT.md Meta —
             Container/vLLM-image — then the served slug → registry-variant
             engine, best-effort) and fetch the CURATED bar via
             ``benchmarks_explorer()`` (prefer the #249 corpus rows, BENCHMARKS.md
             fallback), matched by ``_bench_row_matches`` on (model, engine-family)
             so a vLLM-dual run is NOT graded against a single-card llama.cpp row.
             When the engine can't be resolved (or no bar exists for it) the bar is
             picked DETERMINISTICALLY and the matched row's engine/topology is
             surfaced in the struct + caveats so the user sees which bar was used;
          3. return a structured comparison with a SIMPLE, honest ``verdict`` and
             ``protocol_caveats`` LISTING what the cockpit cannot verify (matched
             power? same harness? same prompts?).  It FLAGS the protocol — it
             NEVER fabricates a "catalog-grade" it can't substantiate, and
             discloses the bar's source (corpus vs BENCHMARKS.md)."""
        base = self.repo_root / "results" / "rebench" / tag
        if not base.is_dir():
            return MeasureVsBar(tag=tag, error=f"no run dir results/rebench/{tag}")

        # (1) MEASURED numbers — _internal.json first, REPORT.md fallback.
        measured = MeasuredNumbers()
        report_md_text = ""
        report_md = base / "REPORT.md"
        if report_md.is_file():
            try:
                report_md_text = report_md.read_text(encoding="utf-8", errors="replace")
            except OSError:
                report_md_text = ""
        internal = base / "_internal.json"
        if internal.is_file():
            try:
                blob = json.loads(internal.read_text(encoding="utf-8", errors="replace"))
            except (OSError, json.JSONDecodeError):
                blob = None
            measured = measured_from_internal_json(blob)
        # If the sidecar gave nothing usable, fall back to REPORT.md numbers.
        if not measured.has_any and report_md_text:
            measured = measured_from_report_md(report_md_text)
        # The model AND engine-family are only carried in REPORT.md Meta (the
        # _internal.json sidecar has neither) — resolve them from there even when
        # the numbers came from the sidecar.
        if report_md_text:
            from_report = measured_from_report_md(report_md_text)
            if not measured.model:
                measured.model = from_report.model
            if not measured.engine:
                measured.engine = from_report.engine

        # (2) Resolve the curated bar for this model — ENGINE-AWARE so a vLLM-dual
        # run is not graded against a single-card llama.cpp row just because they
        # share a model.  Resolve the RUN's engine-family from the rebench
        # artifacts (REPORT.md Meta Container/vLLM-image first; then the served
        # slug → registry-variant engine), and pass THAT as the engine arg to
        # _bench_row_matches.  When the engine genuinely can't be resolved we pick
        # deterministically (corpus-then-doc-order) BUT flag it + surface the
        # matched bar's engine/topology so the user sees which bar was used.
        run_engine = self._resolve_run_engine(measured, variants)
        rows, _err = await self.benchmarks_explorer()
        bar: Optional[BenchRow] = None
        engine_resolved = False
        if measured.model and rows:
            mkey = _canon_model_key(measured.model)
            # Model-matched candidates first (served-name → slug via canon).
            model_rows = [r for r in rows if _bench_row_matches(r, measured.model, "")]
            if not model_rows:
                model_rows = [r for r in rows if _canon_model_key(r.model) == mkey and mkey]
            # Engine discrimination: among the model-matched rows, keep only those
            # of the run's engine-family.  (We compare families directly here, NOT
            # via _bench_row_matches, because that re-checks the served-name model
            # which differs from the slug — model-matching was already done above.)
            # If that empties the set (no published bar for this engine) we fall
            # back to the model-only set and flag that we could not engine-match.
            if run_engine:
                eng_rows = [
                    r for r in model_rows
                    if _canon_engine_family(r.engine) == run_engine
                ]
                if eng_rows:
                    model_rows = eng_rows
                    engine_resolved = True
            # Prefer a corpus row (authoritative TPS) over a BENCHMARKS.md row.
            model_rows.sort(key=lambda r: 0 if r.source == "corpus" else 1)
            bar = model_rows[0] if model_rows else None

        # Friction #9 (T2): a NEW model has no same-model rows BY DEFINITION —
        # the lane's primary case.  Fall back to the CLASS bar when the caller
        # carries ①'s swap_path sibling (a registry slug or a model id).
        # Labeled, never silent: bar_is_class rides the struct + a caveat.
        bar_is_class = False
        class_model = ""
        if bar is None and measured.model and class_hint and rows:
            class_model = class_hint
            for v in variants or []:
                if getattr(v, "slug", "") == class_hint:
                    class_model = getattr(v, "model", "") or class_hint
                    break
            ckey = _canon_model_key(class_model)
            crows = [r for r in rows if _bench_row_matches(r, class_model, "")]
            if not crows and ckey:
                crows = [r for r in rows if _canon_model_key(r.model) == ckey]
            if run_engine:
                eng_rows = [
                    r for r in crows
                    if _canon_engine_family(r.engine) == run_engine
                ]
                if eng_rows:
                    crows = eng_rows
                    engine_resolved = True
            crows.sort(key=lambda r: 0 if r.source == "corpus" else 1)
            if crows:
                bar = crows[0]
                bar_is_class = True

        vsbar = MeasureVsBar(
            tag=tag,
            measured=measured,
            bar=bar,
            bar_source=(bar.source if bar else ""),
            run_engine=run_engine,
            engine_resolved=engine_resolved,
            bar_is_class=bar_is_class,
            class_model=class_model if bar_is_class else "",
        )
        if bar is not None:
            # Fix 2 (corpus metric mismatch): a corpus bar's narr_tps is WALL TPS
            # (bench_row_from_corpus_record maps wall_tps→narr_tps) while the
            # measured narr_tps is narrative DECODE — subtracting them shows a
            # fabricated green delta.  The corpus carries a single canonical-short
            # bench (no narrative/code split), so SUPPRESS the narrative-TPS delta
            # for a corpus bar and flag it in protocol_caveats; the code/decode
            # delta is left (both decode).  A BENCHMARKS.md bar carries the proper
            # narrative/code decode pair → keep its narrative delta.
            corpus_bar = vsbar.bar_source == "corpus"
            if (not corpus_bar) and measured.narr_tps is not None and bar.narr_tps is not None:
                vsbar.narr_tps_delta = measured.narr_tps - bar.narr_tps
            if measured.code_tps is not None and bar.code_tps is not None:
                vsbar.code_tps_delta = measured.code_tps - bar.code_tps

        # (3) honest verdict + protocol caveats (FLAG, never fabricate).
        vsbar.verdict = _measure_verdict(vsbar)
        vsbar.protocol_caveats = self._measure_protocol_caveats(vsbar)
        return vsbar

    @staticmethod
    def _resolve_run_engine(
        measured: MeasuredNumbers, variants: Optional[list[VariantRow]]
    ) -> str:
        """Resolve the RUN's engine-FAMILY so the curated bar is engine-matched.

        Two signals, best-first:
          1. REPORT.md Meta carried it (``measured.engine`` — the Container prefix
             / vLLM-image tell, parsed in ``measured_from_report_md``);
          2. else map the run's served slug/name to a registry variant and take
             that variant's engine-family.  The served-name (``qwen3.6-27b-…``)
             rarely equals a slug, so match by canon-model AND require a UNIQUE
             engine across that model's variants — if a model has variants on
             multiple engines (e.g. vllm + ik-llama), the served-name alone can't
             disambiguate, so return "" (the caller picks deterministically and
             flags that it could not engine-match).
        Returns a coarse family token via ``_canon_engine_family``, or ""."""
        if measured.engine:
            return _canon_engine_family(measured.engine)
        if not variants or not measured.model:
            return ""
        mkey = _canon_model_key(measured.model)
        fams: set[str] = set()
        for v in variants:
            vmodel = getattr(v, "model", "") or ""
            if mkey and _canon_model_key(vmodel) == mkey:
                fam = _canon_engine_family(getattr(v, "engine", "") or "")
                if fam:
                    fams.add(fam)
        # Only confident when the model's variants are all one engine-family.
        return next(iter(fams)) if len(fams) == 1 else ""

    @staticmethod
    def _measure_protocol_caveats(vsbar: MeasureVsBar) -> list[str]:
        """List what the cockpit CANNOT verify about the comparison — so the
        verdict is read as a flag, not a certification.  Honesty over a fabricated
        "catalog-grade"."""
        caveats: list[str] = []
        if vsbar.bar is None:
            if not vsbar.measured.model:
                caveats.append(
                    "Could not resolve this run's MODEL from REPORT.md — no curated bar matched."
                )
            else:
                caveats.append(
                    f"No curated catalog bar found for model '{vsbar.measured.model}' "
                    "— and no sibling class to fall back to. A ① Bring fit-check "
                    "computes the sibling (swap_path) that enables the class-bar "
                    "comparison for a NEW model."
                )
            return caveats
        # Friction #9: the CLASS bar is a labeled fallback, never a silent swap.
        if vsbar.bar_is_class:
            caveats.append(
                f"CLASS bar: no published bar exists for '{vsbar.measured.model}' — "
                f"compared against its sibling class '{vsbar.class_model}' "
                "(①'s swap_path). Read deltas as class-relative, not same-model."
            )
        # We have a bar — surface WHICH bar was used (engine + topology) so the
        # comparison is legible, then flag every protocol dimension we can't
        # confirm.
        src = "the #249 measurement corpus" if vsbar.bar_source == "corpus" else "BENCHMARKS.md"
        bar_eng = _canon_engine_family(vsbar.bar.engine) or vsbar.bar.engine or "?"
        bar_topo = vsbar.bar.topology or "?"
        caveats.append(
            f"Bar source: {src} — matched row: engine '{bar_eng}', topology "
            f"'{bar_topo}', published by another run, not this one."
        )
        # Whether the run's engine actually drove the bar selection.
        if not vsbar.engine_resolved:
            if vsbar.run_engine:
                caveats.append(
                    f"No curated bar matched this run's engine '{vsbar.run_engine}' — "
                    f"compared against an engine '{bar_eng}' bar instead (deterministic "
                    "fallback; NOT an engine-matched grade)."
                )
            else:
                caveats.append(
                    "Could NOT resolve this run's ENGINE from REPORT.md — the bar was "
                    f"picked deterministically (engine '{bar_eng}', topology '{bar_topo}'); "
                    "it may be a different engine/topology than this run."
                )
        # Corpus bar carries a single canonical-short bench (wall-vs-decode, no
        # narrative/code split) — the narrative-TPS delta is suppressed (Fix 2).
        if vsbar.bar_source == "corpus":
            caveats.append(
                "Bar is a #249 corpus row: a single canonical-short bench (its "
                "narr_tps is WALL, not decode, and it carries no narrative/code "
                "split) — the narrative-TPS delta is SUPPRESSED to avoid a "
                "wall-vs-decode comparison; only the decode delta is shown."
            )
        caveats.append(
            "Cannot verify MATCHED POWER CAP — the bar may have been measured at a "
            "different W/card (this rig systemd-caps to 230W; bench scripts record "
            "but do not enforce power)."
        )
        caveats.append(
            "Cannot verify SAME HARNESS / engine pin — a TPS gap can be an image / "
            "flag delta, not a config regression."
        )
        caveats.append(
            "Cannot verify SAME PROMPTS / sampling — the 8-pack + bench prompts must "
            "match for an apples-to-apples grade."
        )
        if vsbar.measured.source == "REPORT.md":
            caveats.append(
                "Measured numbers scraped from REPORT.md (no _internal.json) — less precise."
            )
        caveats.append(
            "This is a FLAG, not a catalog-grade certification — run the full gate "
            "(③) + measure (rebench) at matched power before promoting."
        )
        return caveats

    # ── Validate / Evidence: submit-bench (OUTWARD-FACING WRITE — gated) ───────────

    async def submit_bench_preview(self, tag: str) -> dict[str, Any]:
        """Generate the BENCHMARKS.md row for a tag WITHOUT submitting (READ-ish).

        ``submit-bench.sh --tag <tag>`` (no ``--auto-submit``) only writes a
        local ``BENCHMARKS-row.md`` into the tag dir and prints the row — it does
        NOT touch the network or open a PR (verified live: the network/PR path is
        gated behind ``--auto-submit``).  This lets the UI show the row before
        the user confirms the outward submit.  Returns ``{"row","error"}``."""
        res = await self._runner.run(
            ["bash", "scripts/submit-bench.sh", "--tag", tag],
            cwd=str(self.repo_root),
            timeout=60.0,
        )
        if res.timed_out:
            return {"row": "", "error": f"timed out generating row for {tag}"}
        # The row is also written to results/rebench/<tag>/BENCHMARKS-row.md.
        row_file = self.repo_root / "results" / "rebench" / tag / "BENCHMARKS-row.md"
        row = ""
        if row_file.is_file():
            try:
                row = row_file.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                row = ""
        if not row:
            row = (res.stdout or "").strip()
        if not row:
            return {"row": "", "error": (res.stderr.strip()[:200] or "no row generated")}
        return {"row": row, "error": None}

    def submit_bench(self, tag: str, *, as_pr: bool = False) -> ActionPlan:
        """Build the OUTWARD-FACING submit-bench ActionPlan (NEVER auto-fired).

        ``submit-bench.sh --tag <tag> --auto-submit [--as-pr]`` opens the network
        path (``gh pr create`` / the localmaxxing POST).  This is an outward
        write that LEAVES THE RIG, so the plan is built but NEVER executed
        automatically: ``requires_confirm=True`` + ``network=True`` so the UI
        shows a network-warning confirm, and tests mock the network.  It does not
        claim a GPU → ``requires_reconcile=False``."""
        cmd = ["bash", "scripts/submit-bench.sh", "--tag", tag, "--auto-submit"]
        if as_pr:
            cmd.append("--as-pr")
        return ActionPlan(
            kind="submit_bench",
            cmd=cmd,
            description=f"submit-bench --tag {tag} --auto-submit{' --as-pr' if as_pr else ''}",
            requires_reconcile=False,
            requires_confirm=True,
            network=True,
        )

    # ── Share-back (R2b): rig report + problem report (READ — paste-ready) ────────

    async def rig_report(self) -> dict[str, Any]:
        """Generate a paste-ready rig/bench report (READ — no network/GPU write).

        Bare ``scripts/report.sh`` assembles a redacted, paste-ready snapshot
        (hardware + stack + boot-log highlights, ~2 s) that a consumer can drop
        into a GitHub ``numbers-from-your-rig`` issue — the lightweight "one
        keystroke while running" affordance.  We DO NOT pass ``--full``: that is
        the ~43-min verify+stress+soak+bench+agentic battery, a producer-lane
        Gate action (R3), NOT a lightweight share-back — it would contend with
        the user's running model for the GPU.  Nor ``--submit`` / ``--auto`` —
        generation is a local read; the user copies the text and posts it.
        Returns ``{"report", "error"}``."""
        res = await self._runner.run(
            ["bash", "scripts/report.sh"],
            cwd=str(self.repo_root),
            timeout=60.0,
        )
        if res.timed_out:
            return {"report": "", "error": "timed out generating rig report"}
        body = (res.stdout or "").strip()
        if not body:
            return {
                "report": "",
                "error": (res.stderr.strip()[:300] or f"report.sh failed (rc={res.returncode})"),
            }
        return {"report": body, "error": None}

    async def problem_report(
        self,
        slug: str,
        *,
        boot_log: str = "",
        url: Optional[str] = None,
        variants: Optional[list[VariantRow]] = None,
    ) -> dict[str, Any]:
        """Assemble a paste-ready problem/issue report from readily-available
        failure context (READ — gathers LOCAL context only, no auto-network).

        Pulls together: (a) the recent boot-log lines passed in (from the
        serve-live LivePane) and, when a container is resolvable, a ``docker
        logs`` tail of the failed container; (b) the slug's compose path
        (best-effort from the registry/variants); (c) a rig snapshot (GPU cards
        + driver from ``estate_state``/detect).  The user copies the text and
        opens the issue themselves — nothing leaves the rig."""
        sections: list[str] = []
        sections.append("## Problem report")
        sections.append(f"- **Slug:** `{slug or '—'}`")

        # (b) compose path (best-effort, registry/variants).
        variant = None
        if variants:
            variant = next((v for v in variants if getattr(v, "slug", "") == slug), None)
        compose_path = getattr(variant, "compose_path", "") if variant is not None else ""
        sections.append(f"- **Compose:** `{compose_path or '—'}`")
        if variant is not None:
            eng = getattr(variant, "engine", "") or getattr(variant, "switch_engine", "")
            sections.append(f"- **Engine:** `{eng or '—'}`")

        # (c) rig snapshot — GPU cards + driver.
        try:
            state = await self.estate_state(variants=variants)
        except Exception:  # pragma: no cover - defensive
            state = EstateState()
        gpus = list(getattr(state, "gpus", []) or [])
        sections.append("")
        sections.append("### Rig snapshot")
        driver = self._driver_version_from_gpus(gpus)
        sections.append(f"- **GPUs:** {len(gpus)} card(s)")
        if driver:
            sections.append(f"- **Driver:** {driver}")
        for g in gpus:
            idx = getattr(g, "index", "?")
            tot = getattr(g, "mem_total_mib", None)
            tot_s = f"{tot} MiB" if tot else "unknown"
            sections.append(f"  - GPU {idx}: {tot_s} total")

        # (a) boot log — passed-in lines first, then docker logs of the failed
        # container if one is resolvable (READ, never a write).
        log_lines: list[str] = []
        if boot_log.strip():
            log_lines.extend(boot_log.strip().splitlines())
        container = getattr(variant, "container", "") if variant is not None else ""
        if container:
            try:
                res = await self.container_logs(container, tail=50)
            except Exception:  # pragma: no cover - defensive
                res = {"lines": [], "error": "log read failed"}
            if res.get("error"):
                log_lines.append(f"[docker logs unavailable: {res['error']}]")
            else:
                log_lines.extend(res.get("lines", [])[-50:])
        sections.append("")
        sections.append("### Boot / failure log")
        if log_lines:
            sections.append("```")
            sections.extend(log_lines[-80:])
            sections.append("```")
        else:
            sections.append("(no boot-log context captured)")

        return {"report": "\n".join(sections), "error": None}

    def _driver_version_from_gpus(self, gpus: list[Any]) -> str:
        """Best-effort NVIDIA driver version from a GpuInfo list.

        GpuInfo carries no driver field today, so we read whatever attribute the
        core detect may have attached (``driver`` / ``driver_version``) and
        degrade to '' silently — the report stays useful without it."""
        for g in gpus:
            for attr in ("driver_version", "driver"):
                v = getattr(g, attr, None)
                if v:
                    return str(v)
        return ""

    # ── Power cap: read (safe) + write/sweep (WIRED, mock-only, confirm) ──────────

    async def power_cap_get(self) -> PowerCapState:
        """gpu-mode power-cap status → PowerCapState (READ — safe to call live).

        Verified live: prints a banner + a per-GPU ``index, limit W, default W,
        min W, max W`` table."""
        res = await self._runner.run(
            ["bash", "scripts/gpu-mode.sh", "power-cap", "status"],
            cwd=str(self.repo_root),
            timeout=20.0,
        )
        if res.timed_out:
            st = PowerCapState(error="timed out reading power-cap status")
            return st
        return parse_power_cap_status(res.stdout or res.stderr)

    def power_cap_set(self, state) -> ActionPlan:
        """Build the power-cap WRITE ActionPlan (WIRED, mock-only — rig mutation).

        ``gpu-mode power-cap`` takes ``on`` (re-apply the default 230W cap) /
        ``off`` (uncap to hardware default) / a positive integer **wattage**
        (a custom cap applied to both cards, validated by gpu-mode against each
        card's [min,max] — the cockpit power-cap menu's "custom" option).
        Mutating a GPU power limit is a rig change, so this is built but NEVER
        run live this phase; it goes through a confirm modal.  It does not claim
        a GPU → ``requires_reconcile=False``."""
        if isinstance(state, bool):  # guard: bool is an int subclass
            raise ValueError(f"power-cap state must be 'on'/'off'/<watts>, got {state!r}")
        if isinstance(state, int) or (isinstance(state, str) and state.isdigit()):
            watts = int(state)
            if watts <= 0:
                raise ValueError(f"power-cap wattage must be a positive integer, got {watts!r}")
            arg, desc = str(watts), f"gpu-mode power-cap {watts}W (custom)"
        elif state in ("on", "off"):
            arg = state
            desc = f"gpu-mode power-cap {state} ({'default 230W' if state == 'on' else 'uncap'})"
        else:
            raise ValueError(
                f"power-cap state must be 'on' (default 230W) / 'off' (uncap) / <watts>, got {state!r}"
            )
        return ActionPlan(
            kind="power_cap",
            cmd=["bash", "scripts/gpu-mode.sh", "power-cap", arg],
            description=desc,
            requires_reconcile=False,
            requires_confirm=True,
        )

    def power_cap_sweep(self, *, step_size: Optional[int] = None,
                        caps: Optional[list[int]] = None) -> ActionPlan:
        """Build the power-cap-sweep ActionPlan (WIRED, mock-only — rig mutation).

        ``power-cap-sweep.sh`` runs a power-limit A/B sweep (needs sudo on the
        real rig) — it mutates the GPU power cap repeatedly AND runs benches at
        each cap.  Heavy + mutating, so built-but-NEVER-run-live; confirm-gated.
        ``--caps`` / ``--step-size`` are passed through when supplied."""
        cmd = ["sudo", "bash", "scripts/power-cap-sweep.sh"]
        if caps:
            cmd += ["--caps", ",".join(str(c) for c in caps)]
        if step_size:
            cmd += ["--step-size", str(step_size)]
        return ActionPlan(
            kind="power_cap_sweep",
            cmd=cmd,
            description=f"power-cap-sweep{(' caps=' + ','.join(map(str, caps))) if caps else ''}".strip(),
            requires_reconcile=False,
            requires_confirm=True,
        )

    # (image prune / prune-all removed from the cockpit — it was Orchestration-only
    # and the maintainer dropped it from the tab; ``gpu-mode prune[-all]`` stays
    # available on the CLI for manual cleanup.)

    # ── Container: top (READ) + rm (WIRED, mock-only, reconcile-gated) ────────────

    async def container_top(self, name: str) -> ContainerTop:
        """docker top <name> → ContainerTop (READ — never mutates the container)."""
        res = await self._runner.run(
            ["docker", "top", name],
            cwd=str(self.repo_root),
            timeout=15.0,
        )
        if res.timed_out:
            return ContainerTop(name=name, error=f"timed out reading top for {name}")
        text = res.stdout or ""
        if res.returncode != 0 and not text.strip():
            return ContainerTop(name=name, error=(res.stderr.strip()[:200] or f"rc={res.returncode}"))
        return parse_docker_top(name, text)

    def container_rm(self, name: str, *, force: bool = False, force_reason: str = "") -> ActionPlan:
        """Build the ``docker rm`` ActionPlan (WIRED, mock-only — RECONCILE-GATED).

        Removing a container frees a GPU it held, so this MUST route through the
        reconcile gate (``requires_reconcile=True``) exactly like a stop — the
        gate sees that the rm collides with the running container and surfaces
        it.  ``docker rm`` cannot remove a running container without ``-f``;
        the ``force`` flag adds ``-f`` AND becomes the reconcile force override
        (so the rm of a live container is an explicit, reasoned action)."""
        cmd = ["docker", "rm"]
        if force:
            if not force_reason:
                raise ValueError("force=True requires a force_reason (surfaced to user)")
            cmd.append("-f")
        cmd.append(name)
        return ActionPlan(
            kind="container_rm",
            cmd=cmd,
            description=f"docker rm {'-f ' if force else ''}{name}",
            requires_reconcile=True,     # frees a GPU → gate it
            requires_confirm=True,
            force=force,
            force_reason=force_reason,
            # #1939: it acts on this one container, so its gate checks that
            # container's cards and a forced rm tears down nothing else.
            target=name,
        )

    # ════════════════════════════════════════════════════════════════════════════
    # PHASE 5 — the three v2 hooks (Evaluate · Promote-to-catalog · Optimize)
    # ════════════════════════════════════════════════════════════════════════════

    # ── Hook 1: Evaluate — hand the SHARED ServingTarget to c3t (design §4) ────────

    def evaluate_handoff(self, target: Optional[ServingTarget]) -> EvaluateHandoff:
        """Build the c3t Evaluate hand-off for a running target (Estate → ▸ Evaluate).

        Hands the SHARED ``club3090_tui_core.detect.ServingTarget`` (the SAME
        dataclass c3t speaks — design §4/§6.6) to the post-boot evaluator at
        ``tools/test-console``.  The launch is HEAVY (c3t runs tests against the
        live serving model), so the plan is ``requires_confirm=True`` and is
        execution-MOCKED this phase — ``launch_evaluate`` streams it via the write
        runner which conftest blocks / tests fake.  It does NOT claim or free a
        GPU (c3t only HITS the endpoint) → ``requires_reconcile=False``.

        ``target`` is carried by IDENTITY on the returned handoff so the receiver
        evaluates exactly what's running.  The launch invokes ``scripts/c3t``
        (the isolated-env launcher) with the target's endpoint/model/container
        passed through env so c3t scopes to the current target rather than
        re-detecting; the env is injected at LAUNCH time (``launch_evaluate``),
        not baked into the inspectable cmd here."""
        if target is None or not getattr(target, "url", ""):
            # Nothing serving — there is no running model for c3t to evaluate.
            return EvaluateHandoff(
                target=target,
                plan=ActionPlan(
                    kind="evaluate",
                    cmd=["bash", "scripts/c3t"],
                    description="c3t (no running target)",
                    requires_reconcile=False,
                    requires_confirm=True,
                ),
                available=False,
                reason="no running serving target detected — start a model first",
            )
        model = getattr(target, "model", "") or ""
        url = getattr(target, "url", "") or ""
        plan = ActionPlan(
            kind="evaluate",
            cmd=["bash", "scripts/c3t"],
            description=f"c3t evaluate → {model or url}",
            requires_reconcile=False,    # c3t hits the endpoint; claims no GPU
            requires_confirm=True,       # heavy — runs tests against the model
        )
        return EvaluateHandoff(target=target, plan=plan, available=True)

    async def launch_evaluate(
        self,
        target: Optional[ServingTarget],
        *,
        on_event: Optional[Callable[[Any], None]] = None,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> Any:
        """Launch c3t scoped to the SHARED ServingTarget, streamed.

        ⚠️  THIS RUNS FOR REAL.  c3t is spawned through ``self._write_runner`` —
        the production runner in a real session — and evaluates the live serving
        model (heavy).  The previous "WIRED-BUT-MOCK-ONLY / never executed live"
        note described only the TEST environment: conftest blocks the spawn and
        tests inject a FakeWriteRunner, neither of which applies in production.
        Callers must keep this behind the confirm gate.

        Scopes c3t to ``target`` by passing the endpoint/model/container through
        the child env (``C3T_REPO_ROOT`` + ``C3T_TARGET_*``) so the test-console
        preselects the SAME running model rather than re-detecting.  Confirmation
        is the CALLER's job (the Estate pane wires a confirm modal before calling
        this — the handoff plan always ``requires_confirm``)."""
        import os as _os

        handoff = self.evaluate_handoff(target)
        env = dict(_os.environ)
        env["C3T_REPO_ROOT"] = str(self.repo_root)
        if target is not None:
            # Scope c3t to the SAME target (shared ServingTarget fields).
            if getattr(target, "url", ""):
                env["C3T_TARGET_URL"] = target.url
            if getattr(target, "model", ""):
                env["C3T_TARGET_MODEL"] = target.model
            if getattr(target, "container", ""):
                env["C3T_TARGET_CONTAINER"] = target.container
            if getattr(target, "slug", ""):
                env["C3T_TARGET_SLUG"] = target.slug
        return await self._start_raw_logged(
            self._write_runner,
            handoff.plan.cmd,
            env=env,
            run_type=handoff.plan.kind,
            parser=_NullParser(),
            on_event=on_event,
            on_line=on_line,
        )

    # ── Hook 2: Promote to catalog — SCAFFOLD + GATE (design §3.5b) ────────────────

    def promote_scaffold(
        self,
        *,
        byo: Optional[ByoResult],
        measurement: Optional[Measurement] = None,
        model_id: str = "",
        sibling_compose_path: str = "",
        compose_text: str = "",
        layer: str = "local",
    ) -> PromoteScaffold:
        """COMPUTE + PREVIEW the catalog-promotion scaffold (design §3.5b).

        C4-rev: targets the gitignored LOCAL layer by default; ``layer="core"``
        is the maintainer-gated secondary action.  The spec carries the deriver
        facts threaded through ``ByoResult.facts`` (auto-filled arch dims);
        ``display_name`` / ``family`` stay REQUIRED inline edits in
        ``PromoteScaffoldScreen``.

        Compute + preview ONLY — this method does NOT touch the filesystem.
        The gated write is the attached ``write_plan`` (built by
        ``promote_write_plan``), which NEVER auto-fires."""
        scaffold = compute_promote_scaffold(
            byo=byo,
            measurement=measurement,
            model_id=model_id,
            sibling_compose_path=sibling_compose_path,
            compose_text=compose_text,
            layer=layer,
        )
        if scaffold.computed:
            scaffold.write_plan = self.promote_write_plan(scaffold, layer=layer)
        return scaffold

    def promote_write_plan(
        self,
        scaffold: PromoteScaffold,
        *,
        layer: str = "local",
        spec: Optional[dict] = None,
    ) -> ActionPlan:
        """Build the GATED write+validate ActionPlan for a scaffold (C4-rev).

        ⚠️  REPO MUTATION — NEVER auto-fired.  ``requires_confirm=True`` routes
        it through ConfirmActionScreen; it does NOT claim a GPU →
        ``requires_reconcile=False``.

        cmd (per plan): promote.py (the executor) && diagnose-profile.sh <slug>
        && preflight-add-model.sh <slug> — the P2 preflight gate runs right
        after the write.  The machine-readable spec rides in the child env as
        ``C3_PROMOTE_SPEC`` (merged over os.environ by execute_action), so the
        plan stays inspectable without a giant argv.

        layer: "local" (default — the gitignored community layer) or "core"
        (maintainer-only curated catalog).  Core does NOT inject
        C3_ALLOW_CORE_PROMOTE — that flag must exist in the USER'S environment;
        both the screen and promote.py assert it."""
        base_spec = spec if spec is not None else dict(scaffold.spec or {})
        if layer == "core":
            base_spec = rebase_spec_to_core(base_spec)
        slug = (base_spec.get("registry_entry") or {}).get("slug", "") or scaffold.registry_slug
        promote_cmd = (
            "python3 scripts/lib/profiles/promote.py "
            f"--spec-env C3_PROMOTE_SPEC --layer {layer}"
        )
        post_cmd = (
            f"bash scripts/diagnose-profile.sh {slug} "
            f"&& bash scripts/preflight-add-model.sh {slug}"
        )
        return ActionPlan(
            kind="promote_catalog",
            cmd=["bash", "-c", f"{promote_cmd} && {post_cmd}"],
            env={"C3_PROMOTE_SPEC": json.dumps(base_spec, ensure_ascii=False)},
            description=(
                f"promote {scaffold.model_id} → {layer.upper()} layer "
                f"(write {scaffold.profile_path} + registry {slug}, "
                "then diagnose + preflight)"
            ),
            requires_reconcile=False,    # no GPU contention — a repo write
            requires_confirm=True,       # repo mutation — confirm, never auto
        )

    def local_amend_plan(
        self,
        kind: str,
        slug: str,
        *,
        to: str = "",
        sets: Optional[list] = None,
    ) -> ActionPlan:
        """GATED plan for managing an entry in the LOCAL layer (#1153).

        The layer was write-only from the UI: ⑤ Promote could create an entry and
        nothing could list, edit or remove one, so changing anything meant
        hand-editing registry.local.json — the exact friction the layer exists to
        remove.

        The executor is scripts/catalog.sh, so the UI and the CLI share one
        implementation and one set of refusals: a CURATED slug is unreachable
        from every one of these (resolved in registry.local.json first, refused
        before anything is read), `origin` is not editable, and renaming onto a
        curated slug is refused because it would be shadowed instantly.

        ⚠️ REPO MUTATION — never auto-fired. requires_confirm=True routes it
        through ConfirmActionScreen; no GPU is claimed → requires_reconcile=False.
        """
        import shlex

        q = shlex.quote
        if kind == "remove":
            cmd = f"bash scripts/catalog.sh unregister --slug {q(slug)} -y"
            desc = (
                f"unregister {slug} from the LOCAL layer — removes its model "
                f"profile, compose tree and registry entry (core is untouched)"
            )
        elif kind == "rename":
            if not to:
                raise ValueError("rename needs a target slug")
            cmd = f"bash scripts/catalog.sh rename --slug {q(slug)} --to {q(to)}"
            desc = (
                f"rename {slug} → {to} in the LOCAL layer "
                f"(moves the compose tree when the engine changes)"
            )
        elif kind == "update":
            pairs = list(sets or [])
            if not pairs:
                raise ValueError("update needs at least one KEY=VALUE")
            args = " ".join(f"--set {q(kv)}" for kv in pairs)
            cmd = f"bash scripts/catalog.sh update --slug {q(slug)} {args}"
            desc = f"update {slug} in the LOCAL layer: {', '.join(pairs)}"
        else:
            raise ValueError(f"unknown amend kind: {kind!r}")

        return ActionPlan(
            kind=f"local_{kind}",
            cmd=["bash", "-c", cmd],
            description=desc,
            requires_reconcile=False,   # a repo write, not a GPU claim
            requires_confirm=True,      # repo mutation — confirm, never auto
        )

    def export_pr_plan(self, spec: dict, *, out_dir: Optional[str] = None) -> ActionPlan:
        """Build the GATED ActionPlan for ``export_pr.py``: the ready-to-commit
        CORE PR bundle for what the local layer holds under ``model_id`` — a new
        model's ``models/<id>.yml``, or for slugs attached to a curated model
        (extends.d) a weights snippet instead; the core-layout compose tree; the
        registry ENTRY FILE ``registry-entry.yaml`` with its merge command; and a
        filled ``PR_BODY.md``. Written ONLY under ``out_dir`` (default /tmp).
        An engine export (``{"engine_id": …}``) is CLI-only for now
        (docs/BRING_YOUR_OWN.md §5). The spec rides in the child env as
        ``C3_EXPORT_SPEC`` (merged over os.environ by execute_action); the plan
        claims no GPU and NEVER auto-fires."""
        mid = (spec or {}).get("model_id", "?")
        cmd = [
            "python3", "scripts/lib/profiles/export_pr.py",
            "--spec-env", "C3_EXPORT_SPEC",
        ]
        if out_dir:
            cmd += ["--out", out_dir]
        return ActionPlan(
            kind="export_pr",
            cmd=cmd,
            env={"C3_EXPORT_SPEC": json.dumps(spec or {}, ensure_ascii=False)},
            description=(
                f"export PR bundle for {mid} (models/<id>.yml + compose tree "
                "+ registry-entry.yaml), written ONLY under "
                f"{out_dir or '/tmp'}"
            ),
            requires_reconcile=False,    # no GPU contention — writes under --out
            requires_confirm=True,       # runs a script — confirm, never auto
        )

    async def run_export_pr(
        self,
        plan: ActionPlan,
        *,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> Any:
        """Run the confirmed export through the WRITE-runner seam, streamed.
        In tests this is the FakeWriteRunner; live it is blocked by conftest."""
        import os as _os

        env = dict(_os.environ)
        env.update(plan.env or {})
        return await self._start_raw_logged(
            self._write_runner,
            plan.cmd,
            env=env,
            run_type=plan.kind,
            parser=None,
            on_line=on_line,
        )


    # ── Hook 3: Optimize for my card — the kv-calc brain (design §5.2 seam 1, P4) ───
    # kv-calc interface used (all via the read Runner seam, cwd repo root):
    #   python3 tools/kv-calc.py --fit <slug> --card <card> --json
    #       → {verdict, vram_est_gb, band_gb, max_ctx} at the slug's OWN config.
    #   python3 tools/kv-calc.py --model <m> --compose <c> --kv-format <f>
    #       --solve-max-ctx [--max-ctx <target>] --json [--vram <gb>]
    #       → prediction at target ctx + solved_max_ctx (the fit ceiling).
    # The (model, compose) pair is the slug's registry ``kvcalc_key``
    # ("<model>:<compose>", e.g. "qwen3.6-27b:dual"); legality of a KV dtype =
    # engine ``supported_kv_formats`` ∩ hardware-profile ``supported_kv_formats``.

    # kv-calc raw predict() verdict → the cockpit fit vocabulary (mirrors
    # kv-calc's own _RAW_VERDICT_MAP).
    _KV_VERDICT_MAP = {"PASS": "fits-clean", "TIGHT": "fits-constrained", "FAIL": "wont-fit"}

    def hardware_profile(self, card: str) -> dict:
        """Stdlib parse of ``scripts/lib/profiles/hardware/<card>.yml`` → the
        card facts the optimizer needs: ``supported_kv_formats`` (the
        hardware-legal KV set) + ``vram_gb``.  Empty when unreadable — callers
        then fall back to engine-declared formats and omit ``--vram``."""
        out: dict = {"supported_kv_formats": [], "vram_gb": None}
        if not card:
            return out
        p = self.repo_root / "scripts" / "lib" / "profiles" / "hardware" / f"{card}.yml"
        try:
            grab = False
            for ln in p.read_text(encoding="utf-8").splitlines():
                st = ln.strip()
                if st.startswith("vram_gb:"):
                    try:
                        out["vram_gb"] = float(st.split(":", 1)[1].strip())
                    except ValueError:
                        pass
                    continue
                if st.startswith("supported_kv_formats:"):
                    grab = True
                    continue
                if grab:
                    if st.startswith("- "):
                        out["supported_kv_formats"].append(
                            st[2:].split("#", 1)[0].strip())
                    elif st and not st.startswith("#"):
                        break   # dedented → end of the list block
        except OSError:
            pass
        return out

    def _slug_kv_default(self, compose_path: str) -> str:
        """The slug's own KV dtype: its compose's ``${KV_CACHE_DTYPE:-default}``
        knob (same read serve_override_defaults does).  "" when unresolvable."""
        if not compose_path:
            return ""
        try:
            txt = (self.repo_root / compose_path).read_text(encoding="utf-8")
        except OSError:
            return ""
        m = re.search(r"\$\{KV_CACHE_DTYPE:-([^}]+)\}", txt)
        return m.group(1).strip().strip('"') if m else ""

    async def optimize_for_card(
        self,
        *,
        slug: str = "",
        entry: Optional[CatalogEntry] = None,
        card: Optional[str] = None,
    ) -> OptimizerReport:
        """The ▸ Optimize-for-my-card brain — kv-calc via the Runner seam.

        One ``--fit <slug>`` verdict (recommended max-model-len + projected VRAM
        at the slug's own KV dtype), then one ``--solve-max-ctx`` pricing per
        hardware-legal KV dtype option.  NEVER fabricates: a failed / unparsable
        kv-calc call → ``available=False`` with the error; a SKIP-engine slug
        (kvcalc_key=SKIP — ik/llama composes) → an explicit unsupported
        message; one broken option keeps its row with the error in ``note``."""
        c = card or self.card
        rep = OptimizerReport(slug=slug, card=c, engine=(entry.engine if entry else ""))
        if not slug:
            rep.message = "no catalog slug selected — open Optimize from Run · Catalog"
            return rep
        if entry is not None and (entry.row.kvcalc_key or "").upper() == "SKIP":
            rep.message = (
                f"kv-calc does not price {slug} (kvcalc_key=SKIP — this engine/"
                f"compose has no vLLM KV model) — no recommendation available"
            )
            return rep

        # 1) Base verdict at the slug's own config (--fit resolves model +
        #    topology + KV format from the registry itself).
        cmd = ["python3", "tools/kv-calc.py", "--fit", slug, "--json", "--card", c]
        try:
            fit, err = await self._run_json(cmd, timeout=30.0)
        except Exception as exc:
            fit, err = None, str(exc)
        if fit is None:
            rep.message = f"kv-calc failed for {slug}: {err}"
            return rep
        if fit.get("error") or str(fit.get("verdict", "")) == "unknown":
            rep.message = (
                f"kv-calc could not price {slug}: "
                f"{fit.get('error') or 'unknown verdict'}"
            )
            return rep
        rep.available = True
        rep.recommended_max_ctx = int(fit["max_ctx"]) if fit.get("max_ctx") is not None else None
        try:
            rep.fit_vram_est_gb = float(fit.get("vram_est_gb"))
        except (TypeError, ValueError):
            rep.fit_vram_est_gb = None
        try:
            rep.band_gb = float(fit.get("band_gb"))
        except (TypeError, ValueError):
            rep.band_gb = None
        rep.recommended_kv_format = self._slug_kv_default(
            getattr(getattr(entry, "row", None), "compose_path", "") if entry else ""
        )

        # 2) Per-dtype options — only when the registry kvcalc_key decomposes to
        #    (model, compose) so kv-calc can re-price each legal format.
        key = (getattr(getattr(entry, "row", None), "kvcalc_key", "") or "") if entry else ""
        model, sep, compose = key.partition(":")
        if not (sep and model and compose):
            return rep   # fit-only report; no fabricated per-dtype rows
        hw = self.hardware_profile(c)
        engine_formats = self.engine_kv_formats(rep.engine)
        legal = [
            f for f in engine_formats
            if not hw["supported_kv_formats"] or f in hw["supported_kv_formats"]
        ]
        if not legal:
            return rep
        target_ctx = (
            getattr(entry, "configured_ctx", None) if entry else None
        ) or rep.recommended_max_ctx
        rep.options = list(await asyncio.gather(*(
            self._price_kv_option(model, compose, fmt, target_ctx, hw["vram_gb"])
            for fmt in legal
        )))
        return rep

    async def _price_kv_option(
        self,
        model: str,
        compose: str,
        kv_format: str,
        target_ctx: Optional[int],
        vram_gb: Optional[float],
    ) -> KvOption:
        """Price ONE KV dtype for a (model, compose) topology via kv-calc
        --solve-max-ctx.  A failure returns an honest note-row, never numbers."""
        cmd = [
            "python3", "tools/kv-calc.py",
            "--model", model, "--compose", compose,
            "--kv-format", kv_format, "--solve-max-ctx", "--json",
        ]
        if vram_gb:
            cmd += ["--vram", f"{vram_gb:g}"]
        if target_ctx:
            cmd += ["--max-ctx", str(int(target_ctx))]
        try:
            data, err = await self._run_json(cmd, timeout=30.0)
        except Exception as exc:
            data, err = None, str(exc)
        if data is None:
            return KvOption(kv_format=kv_format, note=f"kv-calc failed: {err}")
        if data.get("error"):
            return KvOption(kv_format=kv_format, note=str(data["error"]))
        headroom: Optional[float] = None
        total: Optional[float] = None
        try:
            total = float(data.get("total_gb"))
            budget = float(data.get("budget_gb"))
            headroom = budget - total
        except (TypeError, ValueError):
            pass
        notes = "; ".join(str(n) for n in (data.get("notes") or []) if str(n).strip())
        solved = data.get("solved_max_ctx")
        return KvOption(
            kv_format=kv_format,
            solved_max_ctx=int(solved) if solved is not None else None,
            vram_est_gb=total,
            headroom_gb=headroom,
            verdict=self._KV_VERDICT_MAP.get(str(data.get("verdict", "")).upper(), ""),
            note=notes,
        )

    def optimize_apply_plan(
        self,
        slug: str,
        *,
        max_model_len: Optional[int] = None,
        kv_dtype: Optional[str] = None,
    ) -> ActionPlan:
        """Stage the tuned serve for ``slug`` — the Optimize APPLY action.

        The SAME gated ``switch.sh <slug>`` serve plan the Catalog uses, with
        the kv-calc overrides riding ``plan.env`` (merged over os.environ by
        execute_action, exactly like the ② Serve override editor's values —
        they interpolate into the compose's ``${MAX_MODEL_LEN}`` /
        ``${KV_CACHE_DTYPE}``).  No new write path; recommendations stay
        ADVISORY: requires_confirm=True routes through ConfirmActionScreen."""
        env: dict[str, str] = {}
        if max_model_len:
            env["MAX_MODEL_LEN"] = str(int(max_model_len))
        if kv_dtype:
            env["KV_CACHE_DTYPE"] = str(kv_dtype)
        tuned = ", ".join(f"{k}={v}" for k, v in sorted(env.items())) or "no changes"
        return ActionPlan(
            kind="serve",
            cmd=["bash", "scripts/switch.sh", slug],
            description=f"switch.sh {slug} · kv-calc tuned ({tuned}) — advisory rec",
            requires_reconcile=True,
            requires_confirm=True,
            env=env,
        )


# ── helpers ──────────────────────────────────────────────────────────────────────


class _NullParser:
    """Passthrough parser for the write runner — emits no structured events."""

    def parse_line(self, line: str):  # noqa: D401 - protocol shim
        return None


# First published HOST port in a docker-ps ``Ports`` field.  GENERAL match (any
# internal port), unlike the engine-only ``PORT_MAP_BROAD_RE`` — used to label a
# service with the port it serves.  Handles a single mapping (``0.0.0.0:4000->4000
# /tcp`` → 4000) AND a published RANGE (``0.0.0.0:6333-6334->6333-6334/tcp`` → 6333,
# the first host port — qdrant publishes a range).
_HOST_PORT_RE = re.compile(r":(\d+)(?:-\d+)?->")

# Rig services that hold a GPU but share no naming prefix with the engines /
# estate containers — matched by name so the reconcile gate sees them.
_GPU_SERVICE_NAMES = ("comfyui", "step-audio", "step-audio-editx")

# UX Batch 5 (studio-* / #2-ext): the rig's AI-studio stack containers occupy
# GPU0 but match no engine/estate prefix and no _GPU_SERVICE_NAMES entry, so they
# were INVISIBLE in the Operate service list (GPU0's holder unattributed — the
# "what about all the OTHER services" gap from Batch 1).  These name-fragments
# classify a RUNNING studio/comfy/ai-studio container as kind ``"stack"`` so each
# shows as its own row (NOT collapsed into one greyed ``services/studio`` entry)
# and the reconcile gate sees it as the GPU holder it is.  Scope stays HONEST:
# this only matches containers docker ps reports RUNNING — it is NOT a
# ``docker ps -a`` of every dead container.
_STACK_CONTAINER_FRAGMENTS = ("studio", "comfy")


def _normalize_service_name(name: str) -> str:
    """Normalize a service-dir / container name for cross-matching: lowercase
    and strip ``-`` / ``_`` separators.  So ``open-webui`` (the services/ dir)
    and ``openwebui`` (the running container_name) collapse to the same key."""
    return name.lower().replace("-", "").replace("_", "")


def _service_dir_matches_running(svc_dir: str, running_norm: str) -> bool:
    """True when a ``services/<svc_dir>`` entry is represented by a running
    container whose ALREADY-NORMALIZED name is ``running_norm``.

    Containers commonly carry a suffix/prefix off the service name
    (``comfyui-server`` covers ``comfyui``), so this is a normalized substring
    match in either direction — but only on non-empty keys (an empty service
    slug must not match everything)."""
    svc_norm = _normalize_service_name(svc_dir)
    if not svc_norm or not running_norm:
        return False
    return svc_norm in running_norm or running_norm in svc_norm


def _classify_container_kind(name: str) -> Optional[str]:
    """Classify a docker-ps container name into a GPU-holder kind.

    Returns ``"engine"`` for the core engine prefixes, ``"estate"`` for the
    estate planner's ``club3090-`` containers, ``"service"`` for the named
    GPU-holding rig services (ComfyUI / Step-Audio), ``"stack"`` for a RUNNING
    studio/AI-studio stack container (Batch 5: the studio-* GPU0 occupants that
    matched no prefix and were previously invisible), else ``None`` (not a GPU
    holder we surface — open-webui / redis / qdrant …).

    Order matters: the named ``service`` check precedes the ``stack`` fragment
    check so ``comfyui`` keeps its ``service`` kind (it's a first-class GPU
    service), and only the genuinely-unclassified studio-* fall through to
    ``stack``."""
    from club3090_tui_core.detect import ENGINE_PREFIXES

    if ENGINE_PREFIXES.match(name):
        return "engine"
    if name.startswith("club3090-"):
        return "estate"
    lname = name.lower()
    if any(svc in lname for svc in _GPU_SERVICE_NAMES):
        return "service"
    if any(frag in lname for frag in _STACK_CONTAINER_FRAGMENTS):
        return "stack"
    return None


# A pending claim whose cards aren't known: it overlaps any card set (#1939).
_EVERY_CARD = frozenset(range(64))


def _container_gpu_set(c: ContainerInfo) -> Optional[set[int]]:
    """The set of GPU indices a container provably holds, or None if unknown.

    docker ps does not expose the device list; reconcile_before_write fills
    ``ContainerInfo.gpus`` (e.g. ``"0,1"`` / ``"1"``) from the card map (#1939).
    None means "unknown" → the gate stays conservative and treats it as a
    conflict when a wanted card is busy."""
    raw = (getattr(c, "gpus", "") or "").strip()
    if not raw:
        return None
    out: set[int] = set()
    for tok in raw.replace(";", ",").split(","):
        tok = tok.strip()
        if tok.isdigit():
            out.add(int(tok))
    return out or None


def _variant_row_from_dict(d: dict[str, Any]) -> VariantRow:
    """Build a VariantRow from the registry-emit --json 'variants' dict.

    The --json variants block carries an extra ``source`` field not on the
    tab-row dataclass; it's attached as an attribute for the catalog 'source'
    column without altering the shared-core schema.
    """
    row = VariantRow(
        slug=str(d.get("slug", "")),
        switch_engine=str(d.get("switch_engine", "")),
        launch_engine=str(d.get("launch_engine", "")),
        compose_dir=str(d.get("compose_dir", "")),
        file=str(d.get("file", "")),
        port=int(d["port"]) if str(d.get("port", "")).isdigit() else 0,
        model=str(d.get("model", "")),
        engine=str(d.get("engine", "")),
        kvcalc_key=str(d.get("kvcalc_key", "")),
        container=str(d.get("container", "")),
        compose_path=str(d.get("compose_path", "")),
        status=str(d.get("status", "")),
        ctx_label=str(d.get("ctx_label", "")),
        # A7/MUST-FIX 2: the EXACT numeric configured ctx (registry max_ctx int).
        # None when the contract didn't carry it (older --json / tab fallback) so
        # the badge degrades to the colloquial-label fallback rather than fabricating.
        configured_ctx=(
            int(d["configured_ctx"])
            if isinstance(d.get("configured_ctx"), (int, float))
            or (isinstance(d.get("configured_ctx"), str) and str(d.get("configured_ctx")).isdigit())
            else None
        ),
        status_note=str(d.get("status_note", "")),
    )
    # 'source' provenance (curated/community/local) — attach without schema change.
    src = d.get("source")
    if src:
        try:
            object.__setattr__(row, "source", str(src))
        except Exception:
            pass
    # Per-slug download artifacts + facets, attached without touching the shared
    # tui-core schema (same pattern as 'source'): weights_companions = the extra
    # weight-variant keys (DFlash draft / mmproj projector) the slug needs beyond
    # its core weights_variant; drafter / vision = display + companion derivation.
    try:
        comp = d.get("weights_companions") or []
        object.__setattr__(row, "weights_companions", [str(c) for c in comp])
        object.__setattr__(row, "drafter", str(d.get("drafter") or ""))
        # Drafter-less speculation (the ngram-* runtime spec-types keep
        # `drafter` null BY DESIGN) — without this the Spec Dec column shows
        # "—" while speculation is running.
        object.__setattr__(row, "spec_method", str(d.get("spec_method") or ""))
        object.__setattr__(row, "vision", bool(d.get("vision")))
        # KV-cache format from the registry (catalog KV column) — attached same
        # as the facets above; "" when the contract didn't carry it.
        object.__setattr__(row, "kv_format", str(d.get("kv_format") or ""))
        # Activation compute format (catalog act column, #723) — same pattern;
        # "" when the contract didn't carry it (older emit) → the column shows "—".
        object.__setattr__(row, "act_format", str(d.get("act_format") or ""))
        # Weight-offload backend (catalog offload column) — same pattern;
        # "" when the contract didn't carry it (resident/older emit) → shows "—".
        object.__setattr__(row, "offload", str(d.get("offload") or ""))
        # KV-cache offload tier the compose exposes ("opt-in" / "") — a different
        # axis from `offload`; the offload column shows it only when the slug's
        # weights are resident.
        object.__setattr__(row, "kv_offload", str(d.get("kv_offload") or ""))
        # DYNAMIC expert-cache axis, orthogonal to `offload` (which is the
        # residency-capability axis). The offload COLUMN renders static/dynamic
        # from this; without it every CPU-offload slug reads "static".
        object.__setattr__(row, "moe_cache", bool(d.get("moe_cache")))
        # Minimum host RAM for offload slugs (hard gate). Kept as int|None rather than
        # str so the column can render "—" for resident slugs without a magic string.
        object.__setattr__(row, "host_ram_gb", d.get("host_ram_gb"))
        object.__setattr__(row, "chat_template", str(d.get("chat_template") or "native"))
        # W4A8-int8-activation capability (c3 serve-confirm checkbox, #609).
        object.__setattr__(row, "act8_capable", bool(d.get("act8_capable")))
        # Per-mode model-card sampler rows (#1014 L3 serve-confirm thinking
        # toggle) — {"instruct": {…}, "thinking": {…}} when the emit carries
        # them; None when absent (older emit / single-row models) → no toggle.
        object.__setattr__(
            row, "sampler_profiles", d.get("sampler_profiles") or None
        )
        # Weights quant_label + FORMAT from the model profile (emit join) —
        # the catalog Weights column's fallbacks for weights_variant tokens that
        # carry no recognisable quant segment: quant_label is the explicit
        # per-artifact quant (GGUF header ground truth, baked into the model
        # YAML for custom-named packs); format is the coarse last resort.
        object.__setattr__(
            row, "weights_quant_label", str(d.get("weights_quant_label") or "")
        )
        object.__setattr__(row, "weights_format", str(d.get("weights_format") or ""))
        # Catalog-baselines slice 1: the shipped baseline row joined at
        # registry-emit (narr/code TPS · 8pk · ctx_validated · provenance ·
        # computed 'stale') — None when the slug has no accepted row.
        object.__setattr__(row, "baseline", d.get("baseline") or None)
    except Exception:
        pass
    return row


def _extract_first_json(text: str) -> Any:
    """Recover the first balanced JSON value (object or array) from dirty stdout.

    Some contracts may interleave a banner line; this finds the first '{' or '['
    and decodes from there using raw_decode."""
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                obj, _ = json.JSONDecoder().raw_decode(text[i:])
                return obj
            except json.JSONDecodeError:
                continue
    return None
