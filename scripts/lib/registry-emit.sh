#!/usr/bin/env bash
# Shared compose-registry shell emitter for switch.sh and launch.sh.
#
# Source this file, declare the destination arrays in the caller, then call
# derive_switch_variant_tables or derive_launch_variant_tables with ROOT_DIR.

# Force Python's UTF-8 mode (PEP 540) for every python3 this script runs.
# Repo sources are full of unicode (— × → ⚠), and without this a rig on a real
# non-UTF-8 locale (de_DE.iso88591 and friends) decodes reads, stdout AND argv
# with the locale codec, which crashes the launcher/emit paths (#779). Python
# already auto-enables UTF-8 mode for the C/POSIX locale, so this covers the
# case it does NOT: a genuine non-UTF-8, non-C locale. Exported, so child
# processes and nested scripts inherit it. Guarded by test-locale-utf8.sh.
export PYTHONUTF8="${PYTHONUTF8:-1}"

registry_variant_rows() {
  local root="$1"
  python3 - "$root" <<'PY_EMIT'
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

# PyYAML is OPTIONAL on this path (the switch.sh/launch.sh table derivation):
# community rigs run minimal VMs without python3-yaml (#584 — ryan's Proxmox
# box), and the ONLY thing this block used yaml for is pulling container_name
# out of each compose — which the regex fallback below handles for our own
# compose files. The `--json` contract path (c3 cockpit / baselines join)
# still requires PyYAML. CLUB3090_EMIT_NO_YAML=1 forces the fallback so the
# no-yaml guard test can exercise it on rigs where yaml IS installed.
try:
    import yaml
except Exception:
    yaml = None
if os.environ.get("CLUB3090_EMIT_NO_YAML") == "1":
    yaml = None
_YAML_LOADER = (getattr(yaml, "CSafeLoader", None) or yaml.SafeLoader) if yaml else None

# Non-UTF-8 locales (LC_ALL=C VMs, #599/#584) also break the WRITE side: a
# piped stdout defaults to the locale codec → UnicodeEncodeError printing the
# unicode in status notes. Reads were fixed in #599; pin the output too.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

root = Path(sys.argv[1])
sys.path.insert(0, str(root))

from scripts.lib.profiles.compose_registry import DEFAULTS, get_registry  # noqa: E402

# C4-rev: the MERGED catalog view (core + the gitignored scripts/lib/profiles-local/
# layer). With no local layer this IS COMPOSE_REGISTRY — byte-identical output.
REG = get_registry()


def die(key: str, message: str) -> None:
    print(f"__ERR__\t{key}\t{message}")


def launch_engine(key: str) -> str:
    prefix = key.split("/", 1)[0]
    return "llamacpp" if prefix in {"llamacpp", "ik-llama"} else prefix


def switch_engine(key: str) -> str:
    prefix = key.split("/", 1)[0]
    return "llamacpp" if prefix == "llamacpp" else prefix


# First non-comment `container_name:` line — the regex fallback for rigs
# without PyYAML. Our compose files are single-service (or first-service-wins,
# matching the yaml path's dict-order iteration), so this is equivalent for
# every checked-in compose; test-registry-emit-no-yaml asserts that parity.
_CONTAINER_RX = re.compile(r"""^\s*container_name:\s*(['"]?)(.+?)\1\s*$""", re.M)


def _unwrap_env_default(raw: str) -> str:
    match = re.fullmatch(r"\$\{[^}:]+:-(.+)\}", raw)
    return match.group(1) if match else raw


def container_name(compose_path: str) -> str:
    path = root / compose_path
    if yaml is None:
        try:
            text = path.read_text(encoding="utf-8")
        except Exception as exc:
            raise RuntimeError(f"could not read compose yaml: {exc}") from exc
        m = _CONTAINER_RX.search(text)
        return _unwrap_env_default(m.group(2).strip()) if m else ""
    try:
        # libyaml's CSafeLoader when PyYAML was built with it (same safe
        # schema, same objects): this parses EVERY registered compose, and the
        # pure-Python SafeLoader made it ~1.5 s of the ~2.2 s --json emit (#1382).
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_YAML_LOADER) or {}
    except Exception as exc:
        raise RuntimeError(f"could not parse compose yaml: {exc}") from exc
    services = data.get("services") or {}
    for service in services.values():
        raw = service.get("container_name")
        if not raw:
            continue
        return _unwrap_env_default(str(raw))
    return ""


_CTX_ENV = re.compile(r"\$\{(?:MAX_MODEL_LEN|CTX_SIZE|CTX|MAX_CTX|N_CTX|MODEL_LEN)\s*:-\s*(\d+)\s*\}")
_CTX_FLAG = re.compile(r"(?:--max-model-len|--ctx-size|--n-ctx|(?<!\w)-c)\s*\n?\s*\"?(\d{3,})")


def compose_default_ctx(compose_path: str):
    """The ctx the compose serves by DEFAULT (its ${VAR:-N} fallback or flag literal)."""
    try:
        txt = (root / compose_path).read_text(encoding="utf-8")
    except Exception:
        return None
    m = _CTX_ENV.search(txt) or _CTX_FLAG.search(txt)
    return int(m.group(1)) if m else None


def ctx_label(entry) -> str:
    """Compact ctx label rounded to K. Single 'NK' when the registry max_ctx matches
    the compose's default ctx; 'NK/MK' (validated registry / compose default) when
    they drift — so the list surfaces registry<->compose context mismatches."""
    reg = entry.get("max_ctx")
    if not reg:
        return ""
    reg = int(reg)
    comp = compose_default_ctx(entry["compose_path"])
    label = f"{round(reg / 1000)}K"
    if comp is not None and comp != reg:
        label += f"/{round(comp / 1000)}K"
    return label


for key, entry in REG.items():
    cp = entry["compose_path"]
    if "/compose/" not in cp:
        die(key, f"compose_path lacks /compose/: {cp}")
        continue
    dirpart, filepart = cp.split("/compose/", 1)
    compose_dir = f"{dirpart}/compose"
    try:
        cname = container_name(cp)
    except Exception as exc:
        die(key, str(exc))
        continue
    print(
        "\t".join(
            [
                "VARIANT",
                key,
                switch_engine(key),
                launch_engine(key),
                compose_dir,
                filepart,
                str(entry["default_port"]),
                str(entry["model"]),
                str(entry["engine"]),
                str(entry.get("kvcalc_key") or "SKIP"),
                cname,
                cp,
                str(entry.get("status") or "production"),
                # ctx label: 'NK' when registry max_ctx == compose default; 'NK/MK'
                # (validated / compose) on drift. BEFORE status_note so the free-text
                # note stays the LAST catch-all field.
                ctx_label(entry),
                # status_note is free text (may contain anything but a tab) — keep
                # it as the LAST field so each reader's catch-all final var can
                # absorb it without further splitting on its internal spaces.
                (str(entry.get("status_note") or "").replace("\t", " ")),
            ]
        )
    )

for (model, engine, topology), target in DEFAULTS.items():
    print("\t".join(["DEFAULT", model, engine, topology, target]))
PY_EMIT
}

# Local-layer provenance, as a SIDE CHANNEL (#1202 P5).
#
# Deliberately not a new column on the VARIANT tab row. That row is index-coupled
# across five readers (this file twice, parse_variant_rows' documented positions,
# and the parity test) and pins `status_note` LAST as the free-text catch-all, so
# widening it to carry one boolean risks a silent mis-parse in a reader nobody
# remembered. The JSON contract already carries `source`; this gives the shell the
# same fact without touching the tab schema.
#
# Prints, for the given root:
#   LOCAL\t<slug>       a registered local row
#   SHADOWED\t<slug>    a local row whose slug a CURATED entry now occupies:
#                       loaded and kept, but core wins the lookup, so it must be
#                       shown as shadowed rather than silently vanish.
registry_local_slugs() {
  local root="${1:-$PWD}"
  python3 - "$root" <<'PY_LOCAL' 2>/dev/null || true
import sys
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
try:
    from scripts.lib.profiles.compose_registry import (
        COMPOSE_REGISTRY, load_local_registry,
    )
    local = load_local_registry(root)
except Exception:
    raise SystemExit(0)          # no local layer, or a broken one: say nothing
for slug, entry in sorted(local.items()):
    if entry.get("shadowed_by_core") or slug in COMPOSE_REGISTRY:
        print(f"SHADOWED\t{slug}")
    else:
        print(f"LOCAL\t{slug}")
PY_LOCAL
}

derive_switch_variant_tables() {
  local root="$1" emit key switch_engine _launch_engine cdir cfile port _model _profile_engine _kvcalc container _compose_path status max_ctx status_note
  # Self-declare so every caller (switch.sh + test-switch-registry-parity) gets
  # proper assoc arrays without each having to declare them. VARIANT_CONTAINER
  # (slug -> container name) drives switch.sh's registry-derived orphan teardown.
  declare -gA VARIANT_CTX VARIANT_CONTAINER
  local _emit_err; _emit_err="$(mktemp)"
  if ! emit="$(registry_variant_rows "$root" 2>"$_emit_err")"; then
    echo "[switch] ERROR: could not derive variant tables from compose_registry.py" >&2
    [[ -s "$_emit_err" ]] && sed 's/^/[switch]   /' "$_emit_err" >&2
    rm -f "$_emit_err"
    exit 2
  fi
  rm -f "$_emit_err"
  while IFS=$'\t' read -r kind key switch_engine _launch_engine cdir cfile port _model _profile_engine _kvcalc container _compose_path status max_ctx status_note; do
    [[ -n "${kind:-}" ]] || continue
    case "$kind" in
      VARIANT)
        if [[ "$key" == "__ERR__" ]]; then
          echo "[switch] ERROR: registry entry not launchable: ${switch_engine} (${cdir})" >&2
          exit 2
        fi
        VARIANTS["$key"]="${switch_engine}|${cdir}|${cfile}"
        VARIANT_DEFAULT_PORT["$key"]="$port"
        VARIANT_STATUS["$key"]="${status:-production}"
        VARIANT_STATUS_NOTE["$key"]="${status_note:-}"
        VARIANT_CTX["$key"]="${max_ctx:-}"
        VARIANT_CONTAINER["$key"]="${container:-}"
        ;;
    esac
  done <<< "$emit"
  if [[ ${#VARIANTS[@]} -eq 0 ]]; then
    echo "[switch] ERROR: derived an empty variant table from compose_registry.py" >&2
    exit 2
  fi
}

derive_launch_variant_tables() {
  local root="$1" emit key _switch_engine launch_engine cdir cfile port model profile_engine kvcalc container _compose_path status _max_ctx status_note
  local _emit_err; _emit_err="$(mktemp)"
  if ! emit="$(registry_variant_rows "$root" 2>"$_emit_err")"; then
    echo "[launch] ERROR: could not derive variant tables from compose_registry.py" >&2
    [[ -s "$_emit_err" ]] && sed 's/^/[launch]   /' "$_emit_err" >&2
    rm -f "$_emit_err"
    exit 2
  fi
  rm -f "$_emit_err"
  while IFS=$'\t' read -r kind key _switch_engine launch_engine cdir cfile port model profile_engine kvcalc container _compose_path status _max_ctx status_note; do
    [[ -n "${kind:-}" ]] || continue
    case "$kind" in
      VARIANT)
        if [[ "$key" == "__ERR__" ]]; then
          echo "[launch] ERROR: registry entry not launchable: ${launch_engine} (${cdir})" >&2
          exit 2
        fi
        LAUNCH_VARIANT_COMPOSE["$key"]="${cdir}/${cfile}"
        LAUNCH_VARIANT_MODEL["$key"]="$model"
        LAUNCH_VARIANT_ENGINE["$key"]="$launch_engine"
        LAUNCH_VARIANT_PROFILE_ENGINE["$key"]="$profile_engine"
        LAUNCH_VARIANT_KVCALC["$key"]="$kvcalc"
        LAUNCH_DEFAULT_PORT["$key"]="$port"
        LAUNCH_DEFAULT_CONTAINER["$key"]="$container"
        LAUNCH_VARIANT_STATUS["$key"]="${status:-production}"
        LAUNCH_VARIANT_STATUS_NOTE["$key"]="${status_note:-}"
        LAUNCH_VARIANT_ORDER+=("$key")
        ;;
    esac
  done <<< "$emit"
  if [[ ${#LAUNCH_VARIANT_COMPOSE[@]} -eq 0 ]]; then
    echo "[launch] ERROR: derived an empty variant table from compose_registry.py" >&2
    exit 2
  fi
}

registry_default_target() {
  local root="$1" model="$2" engine="$3" topology="$4"
  python3 - "$root" "$model" "$engine" "$topology" <<'PY_DEFAULT'
from __future__ import annotations

import sys
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from scripts.lib.profiles.compose_registry import DEFAULTS  # noqa: E402

model, engine, topology = sys.argv[2:5]
target = DEFAULTS.get((model, engine, topology))
if target:
    print(target)
    raise SystemExit(0)

available = [
    f"{m}/{e}/{t}->{v}"
    for (m, e, t), v in sorted(DEFAULTS.items())
    if m == model and e == engine
]
print(
    "no default for "
    f"model={model} engine={engine} topology={topology}. "
    "Available defaults: " + (", ".join(available) if available else "<none>"),
    file=sys.stderr,
)
raise SystemExit(1)
PY_DEFAULT
}

# --- PR-B: model-default resolver (the single injection point) ---------------
#
# primary_sm_from_gpu_spec GPU_SPEC  →  first GPU's compute-cap ("8.6") on stdout.
# GPU_SPEC is the switch/launch "idx|name|mem|sm;idx|name|mem|sm" form. Empty
# output when the spec is empty/malformed → callers fail-open (no arch gating).
primary_sm_from_gpu_spec() {
  local spec="${1:-}" first
  first="${spec%%;*}"            # first GPU entry
  [[ "$first" == *"|"* ]] || { printf ''; return 0; }
  printf '%s' "${first##*|}"     # last |-field = sm
}

# warn_if_default_arch_gated ROOT SLUG DETECTED_SM  →  loud stderr warning when
# SLUG is validated as a default only on other arches than DETECTED_SM (its
# default_arch_allow). No-op otherwise. Covers explicit selection + user pins of
# an off-arch slug (the curated default already steers away). #693.
warn_if_default_arch_gated() {
  local root="$1" slug="$2" sm="$3"
  [[ -n "$slug" && -n "$sm" ]] || return 0
  python3 - "$root" "$slug" "$sm" <<'PY_ARCH_WARN'
import sys
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from scripts.lib.profiles.compose_registry import (  # noqa: E402
    curated_default_target,
    default_arch_gated,
    get_registry,
    model_of_slug,
    slug_topology,
)

slug, sm = sys.argv[2], sys.argv[3]
if not default_arch_gated(slug, sm):
    raise SystemExit(0)
entry = get_registry().get(slug, {})
allow = ", ".join("sm_" + a for a in entry.get("default_arch_allow", []))
model = model_of_slug(slug)
alt = curated_default_target(model, slug_topology(slug) or "single", sm) if model else None
rec = (
    f"Recommended on your card: {alt} (pin it: scripts/switch.sh --set-default {alt})."
    if alt
    else "No validated single-card default exists for your arch — run a dual "
    "config or pick a slug explicitly."
)
print(
    f"[arch-gate] WARNING: {slug} is validated as a default only on {allow} "
    f"(RTX 3090); your GPU is sm_{sm}. beellama's DFlash path returns gibberish "
    f"on Ada/sm_8.9 and is unvalidated on other arches (club-3090 #693). {rec}",
    file=sys.stderr,
)
PY_ARCH_WARN
}

# model_default_target ROOT MODEL TOPOLOGY [DETECTED_SM]  →  resolved slug on stdout.
#
# Resolution precedence ladder (design §3); `--variant X` (caller-explicit) is
# handled by the callers BEFORE they reach here, so this implements:
#   user pin (.env CLUB3090_DEFAULT_<MODEL>)
#     ↓ else  community seam (community_default_target → None today)
#     ↓ else  curated: ENGINE_PREFERENCE[topology] → first functional DEFAULTS
#     ↓ else  degradation: notice + nearest-lower topology, then a clear message
#
# The pin is read from the *environment* (callers load .env first), so this
# stays a pure function of (env, registry). Diagnostics + warnings go to stderr;
# only the resolved slug goes to stdout. Returns non-zero with a clear message
# when no functional default exists at any topology (never crashes).
model_default_target() {
  local root="$1" model="$2" topology="$3" detected_sm="${4:-}"
  # Compute the .env pin key for this model, then read its value from the
  # environment (the caller has already loaded .env into the env).
  local pin_key pin_value
  pin_key="$(python3 - "$root" "$model" <<'PY_PINKEY'
import sys
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
from scripts.lib.profiles.compose_registry import model_default_pin_key  # noqa: E402
print(model_default_pin_key(sys.argv[2]))
PY_PINKEY
)"
  pin_value="${!pin_key:-}"

  python3 - "$root" "$model" "$topology" "$pin_value" "$pin_key" "$detected_sm" <<'PY_MODEL_DEFAULT'
from __future__ import annotations

import sys
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from scripts.lib.profiles.compose_registry import (  # noqa: E402
    FUNCTIONAL_STATUSES,
    get_registry,
    community_default_target,
    curated_default_target,
    model_of_slug,
    slug_topology,
    _nearest_lower_topology,
    _topology_family,
)

model, topology, pin_value, pin_key, detected_sm = sys.argv[2:7]
_sm = detected_sm or None


def warn(msg: str) -> None:
    print(f"[default] {msg}", file=sys.stderr)


family = _topology_family(topology)

# 1) User pin (.env). Validate: slug exists · its model matches the key · its
#    topology matches the detected one · it is NOT (NA). Any failure → warn +
#    fall through to the curated path (never block a launch — §6).
if pin_value:
    entry = get_registry().get(pin_value)
    if entry is None:
        warn(
            f"pinned default {pin_value!r} ({pin_key}) is not a known slug — "
            "ignoring the pin, using the curated default."
        )
    elif model_of_slug(pin_value) != model:
        warn(
            f"pinned default {pin_value!r} ({pin_key}) belongs to model "
            f"{model_of_slug(pin_value)!r}, not {model!r} — ignoring the pin."
        )
    elif slug_topology(pin_value) != family:
        warn(
            f"pinned default {pin_value!r} ({pin_key}) is a "
            f"{slug_topology(pin_value)} config but this rig is {family} — "
            "ignoring the pin, using the curated default for this topology."
        )
    elif entry.get("status", "production") not in FUNCTIONAL_STATUSES:
        warn(
            f"pinned default {pin_value!r} ({pin_key}) is "
            f"(NA: {entry.get('status')}) — not a reliable config; ignoring "
            "the pin, using the curated default."
        )
    else:
        print(pin_value)
        raise SystemExit(0)

# 2) Community-ranked rung — defined now, returns None today (§13.4). Inserted
#    between the user pin and the curated fallback.
community = community_default_target(model, family)
if community:
    print(community)
    raise SystemExit(0)

# 3) Curated fallback (§4) at the detected topology (arch-gated for the GPU).
slug = curated_default_target(model, topology, _sm)
if slug:
    print(slug)
    raise SystemExit(0)

# 4) Degradation (§6): notice + nearest-lower topology, then a clear message.
fallback_topology = _nearest_lower_topology(topology)
while fallback_topology:
    slug = curated_default_target(model, fallback_topology, _sm)
    if slug:
        warn(
            f"no functional default for {model!r} on the detected "
            f"{topology} topology — falling back to the {fallback_topology} "
            f"default ({slug})."
        )
        print(slug)
        raise SystemExit(0)
    fallback_topology = _nearest_lower_topology(fallback_topology)

warn(
    f"no default for {model!r} on this topology ({topology}) — pick a config "
    "explicitly. Run: scripts/switch.sh --list"
)
raise SystemExit(1)
PY_MODEL_DEFAULT
}

# registry_variant_rows_json ROOT  →  one JSON object on stdout.
#
# Direct-invocation companion to the SOURCED registry_variant_rows tab emitter
# (which stays byte-identical — this is purely additive). Emits the registry
# variants + defaults + the profile catalog (engines / models / hardware /
# drafters) as a single JSON object for structured consumers (e.g. the cockpit
# TUI). The variants/defaults blocks are derived by feeding the EXISTING
# registry_variant_rows tab output through club3090_tui_core.registry's
# parse_variant_rows, so the field names/order stay locked to the shared
# dataclass; profiles are sourced via the EXISTING scripts.lib.profiles loaders
# (compat.load_profiles + compose_registry.DEFAULTS) — never re-derived here.
registry_variant_rows_json() {
  local root="$1"
  # Reuse the byte-identical tab emitter for the variants/defaults rows, then
  # hand both the rows and the root to the python serializer on stdin so the
  # JSON is built from the SAME parser the cockpit/c3t use.
  local rows
  if ! rows="$(registry_variant_rows "$root")"; then
    echo "[registry-emit] ERROR: registry_variant_rows failed" >&2
    return 2
  fi
  # Pass the tab rows via a TEMP FILE (not stdin — the heredoc below owns the
  # python script's stdin; not env — a single env value is capped at
  # MAX_ARG_STRLEN ~128 KB on Linux and the emit sits just under it at 63
  # entries, 2026-07-11).
  local _tab_file _py_rc
  _tab_file="$(mktemp)"
  printf '%s' "$rows" > "$_tab_file"
  REGISTRY_TAB_FILE="$_tab_file" python3 - "$root" <<'PY_JSON'
from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import sys
from pathlib import Path

# PyYAML is REQUIRED on the --json contract path (profiles + baselines join —
# load_profiles() below imports it too, so check FIRST and fail with the fix,
# not a bare ModuleNotFoundError traceback). The switch.sh/launch.sh table
# path runs stdlib-only (regex container_name fallback, #584) — only
# c3-cockpit consumers need PyYAML.
try:
    import yaml  # noqa: E402,F401
except Exception:
    print(
        "registry-emit --json requires PyYAML (profiles/baselines join).\n"
        "Fix: sudo apt install python3-yaml   (or: pip install pyyaml)",
        file=sys.stderr,
    )
    raise SystemExit(3)

# Pin output to UTF-8 regardless of locale (see the table-path note, #599/#584).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

root = Path(sys.argv[1])
sys.path.insert(0, str(root))

# Reuse the shared registry-row parser from club3090_tui_core WITHOUT importing
# the package __init__ (it pulls httpx, not guaranteed in this interpreter).
# Load the submodule file directly; register it in sys.modules first so its
# @dataclass decorator resolves its own module namespace.
_reg_path = root / "tools" / "tui-core" / "club3090_tui_core" / "registry.py"
_spec = importlib.util.spec_from_file_location("_c3_tui_registry", _reg_path)
_tui_registry = importlib.util.module_from_spec(_spec)
sys.modules["_c3_tui_registry"] = _tui_registry
_spec.loader.exec_module(_tui_registry)

from scripts.lib.profiles.compat import load_profiles  # noqa: E402
from scripts.lib.profiles.compose_registry import DEFAULTS, get_registry  # noqa: E402
# C4-rev: merged view (core + local layer); pristine checkout ⇒ identical output.
REG = get_registry()
from scripts.lib.profiles.launch_compat import ProfileError, resolve_variant_pin  # noqa: E402
from scripts.lib.profiles.launch_knobs import CatalogueError, SlugKnobs  # noqa: E402

# Launch knobs (#1465 phase 3a): which catalogued launch settings each slug's compose
# actually READS, scanned from the compose text (stdlib, launch_knobs.py). The compose
# is the source of truth; scripts/tests/test-launch-knobs.sh proves every claim through
# `docker compose config`. A malformed catalogue must not blank the whole c3 catalog,
# so it degrades to knobs=None (unknown — distinct from [] = reads none) with the
# reason on stderr; the guard test fails on it hard.
try:
    _KNOBS = SlugKnobs(root)
except CatalogueError as _exc:
    print(f"[registry-emit] WARN: launch-knob catalogue unusable, emitting knobs=null: {_exc}",
          file=sys.stderr)
    _KNOBS = None

_tab_path = os.environ.get("REGISTRY_TAB_FILE", "")
tab = Path(_tab_path).read_text(encoding="utf-8") if _tab_path and Path(_tab_path).exists() else ""

# --- profiles: sourced via the EXISTING loaders (never re-derived).  Loaded
#     HERE (not after the variants block) because the baselines join below
#     resolves per-slug current pins through the engine profiles. ---
profiles = load_profiles()

# --- baselines join (catalog-baselines slice 1): the shipped bar rows from
#     scripts/lib/profiles/baselines.yml, joined per-slug with a computed
#     staleness verdict.  THIS is the single point where measured display
#     numbers enter the contract — consumers never read baselines.yml (or
#     BENCHMARKS.md) directly. ---
import re as _re  # noqa: E402

_yaml = yaml  # required-import guard at the top of this block (#584)

_bl_path = root / "scripts" / "lib" / "profiles" / "baselines.yml"
_baselines = {}
if _bl_path.exists():
    _baselines = (_yaml.safe_load(_bl_path.read_text(encoding="utf-8")) or {}).get("baselines") or {}

# First `image:` default in the compose (handles both a bare literal and the
# ${ENGINE_IMAGE:-literal} env-fallback form) — the pin truth for engines with
# no docker-image install.spec (ik / llama.cpp pin per-compose or roll by policy).
_IMG_RE = _re.compile(r"^\s*image:\s*[\"']?(?:\$\{[A-Z_0-9]+:-)?([^\s}\"']+)\}?", _re.M)
# The variable an `image: ${VAR:-default}` line reads, or None for a literal image.
_IMG_VAR_RE = _re.compile(r"^\s*image:\s*[\"']?\$\{([A-Z_0-9]+):-", _re.M)


def _compose_image_default(compose_path: str):
    try:
        txt = (root / compose_path).read_text(encoding="utf-8")
    except OSError:
        return None
    m = _IMG_RE.search(txt)
    return m.group(1) if m else None


def _compose_image_var(compose_path: str):
    try:
        txt = (root / compose_path).read_text(encoding="utf-8")
    except OSError:
        return None
    m = _IMG_VAR_RE.search(txt)
    return m.group(1) if m else None

# First `--served-model-name` argument in the compose — PLAIN-TEXT parse (no
# yaml needed; same regex shape setup.sh's old grep used). The
# `${VAR:-default}` env-fallback form unwraps to its default so consumers get
# the name a stock `docker compose up` actually serves. None when the compose
# sets no override (llama.cpp-family slugs serve under their default model id).
_SERVED_RX = _re.compile(r"--served-model-name\s+(?:-\s+)?(\S+)")


def _compose_served_name(compose_path: str):
    try:
        txt = (root / compose_path).read_text(encoding="utf-8")
    except OSError:
        return None
    m = _SERVED_RX.search(txt)
    if not m:
        return None
    raw = m.group(1)
    unwrapped = _re.fullmatch(r"\$\{[A-Z_0-9]+:-(.+)\}", raw)
    return unwrapped.group(1) if unwrapped else raw


# The compose's REASONING_EFFORT default (#1951 phase 2): the serving choice the
# engine applies when a request names no effort — the third of the three #1951
# layers (MODEL ladder, ENGINE handling, COMPOSE default). Three forms a compose
# can set it in: the env-default (`:-`), the YAML mapping (`REASONING_EFFORT:
# low`), and the equals list form (`= low`). The lookbehind/lookahead keep a
# LONGER variable (QE_REASONING_EFFORT, LLAMA_ARG_REASONING_EFFORT_ALLOW) from
# being mistaken for the knob; the bare form (no value — the strata-maya
# composes hand the knob to the launcher) is not a default, because the
# launcher's default is what the pair fact records. A reference WITH a
# fallback (`REASONING_EFFORT: ${REASONING_EFFORT:-low}`) names the compose's
# own unset-case default — the fallback is read. Same shape the guard pins
# (test-effort-profiles.sh check 3); comment lines and inline comments ignored.
# None when the compose sets no default — unknown, which the render must render
# as nothing.
_EFFORT_DEFAULT_RX = _re.compile(
    r'(?i)(?<![A-Za-z_])REASONING_EFFORT(?:["\']?:-["\']?|["\']?[:=][ \t]*["\']?\$\{[A-Za-z_]+:-|["\']?:[ \t]*["\']?|=)["\']?([a-z]+)')


def _compose_effort_default(compose_path: str):
    try:
        txt = (root / compose_path).read_text(encoding="utf-8")
    except OSError:
        return None
    for line in txt.splitlines():
        if line.lstrip().startswith("#"):
            continue
        m = _EFFORT_DEFAULT_RX.search(line.split("#", 1)[0])
        if m:
            return m.group(1)
    return None
_THINKING_BUDGET_RX = _re.compile(
    r'CLUB3090_DEFAULT_THINKING_TOKEN_BUDGET:\s*(?:"?\$\{THINKING_TOKEN_BUDGET:-(\d+)\}"?|(\d+)\s*)')


def _compose_thinking_budget(compose_path: str):
    """The compose's declared server-side DEFAULT thinking budget — the
    bucko-default-thinking-budget patch's knob, `CLUB3090_DEFAULT_THINKING_TOKEN_BUDGET:
    "${THINKING_TOKEN_BUDGET:-16384}"`: the budget a request without an explicit
    thinking_token_budget gets. The /v1/messages probe's retry cannot cover a
    budget bigger than its own 512, so the render hands this to the probe: a
    thinking-only envelope on a route whose knob exceeds the retry is a budget
    artifact and proof of native serving, never a translated route (#2055
    review it5-3). None when the compose declares no knob."""
    try:
        txt = (root / compose_path).read_text(encoding="utf-8")
    except OSError:
        return None
    for line in txt.splitlines():
        if line.lstrip().startswith("#"):
            continue
        m = _THINKING_BUDGET_RX.search(line.split("#", 1)[0])
        if m:
            return int(m.group(1) or m.group(2))
    return None


def _effort_facts(model_id: str, engine_id: str, compose_path: str):
    """The #1951 effort facts one gateway render needs for a slug: the MODEL's
    ladder (or its honest `status:`), the ENGINE's handling of the wire `none`,
    the PAIR's fold/default facts, and the COMPOSE's default. A missing fact is
    None = UNKNOWN — the render emits nothing for it, never an invented ladder
    and never `supports_reasoning: false` on a thinking model (principle 3)."""
    m = profiles.models.get(model_id)
    me = (getattr(m, "effort", None) or {}) if m else {}
    e = profiles.engines.get(engine_id)
    ee = (getattr(e, "effort", None) or {}) if e else {}
    budget = _compose_thinking_budget(compose_path)
    if not me and not ee:
        # Neither side declares an effort block, but the compose can still carry live
        # facts: the thinking budget the budgets map reads (#2055 review it7-4), and the
        # REASONING_EFFORT default the #1951 defaults fold reads (#1951 phase 3 — a
        # family's default is the LOWEST of its routes' effective defaults, so dropping a
        # known compose default here would silently round that family UP instead of
        # down). Known facts only; no ladder is invented for an unprofiled pair.
        cd = _compose_effort_default(compose_path)
        known = {k: v for k, v in (("default_thinking_budget", budget),
                                   ("compose_default", cd)) if v is not None}
        return known or None
    # What an unset request gets, and how an out-of-ladder name folds, are
    # (model, engine) PAIR facts (#1951 review r5): the engine's `by_model` entry
    # for THIS model, never the engine block. A model the engine does not list
    # has none — it must not inherit a sibling launcher's default or fold table.
    pair = (ee.get("by_model") or {}).get(model_id) or {}
    return {
        "levels": list(me["levels"]) if me.get("levels") else None,
        "status": me.get("status"),
        # A pair's own claim wins. The engine-level fact is inherited ONLY
        # when it is False — "this server ignores `none`" is engine-wide
        # behaviour check 5d endorses for unlisted pairs — but never True:
        # honoring `none` is a per-template contract, and inheriting it for
        # an unprobed pair is the r6/r8 failure check 5d exists to refuse
        # (#2055 review it10-3).
        "supports_none": (pair["supports_none"] if "supports_none" in pair
                          else (False if ee.get("supports_none") is False
                                else None)),
        # off_switch stays OUT of the payload: neither _port_effort nor model_info reads
        # it, and the omp generator that builds the overrides from THIS emit
        # (effort_families.compute_families) reads no off_switch either — so carrying it
        # here only invites silent drift with no consumer (#2055 review it6-7a, it9-5).
        # The rationale is unchanged by #1951 phase 3; only its wording was, because the
        # hand-written FAMILIES copy it pointed at is now generated from these facts.
        "default_when_unset": pair.get("default_when_unset"),
        "maps": dict(pair["maps"]) if pair.get("maps") else None,
        "refuses": list(pair["refuses"]) if pair.get("refuses") else None,
        "compose_default": _compose_effort_default(compose_path),
        "default_thinking_budget": _compose_thinking_budget(compose_path),
    }


def _current_pin(slug: str, compose_path: str):
    """The pin a launcher-started serve actually runs TODAY: the engine
    profile's docker-image spec when the compose's `image:` reads the variable
    the launchers inject it as, else the compose's image default."""
    try:
        exports = resolve_variant_pin(profiles, slug)
        # Only the variable the compose reads counts. The deprecated ik-llama/*
        # slugs are registered to llama-cpp-local, whose pin is injected as
        # LLAMACPP_IMAGE, but their composes read IK_LLAMA_IMAGE; a literal
        # image ignores the injection altogether. Nightly pins export a bare
        # SHA (VLLM_NIGHTLY_SHA) and their image lines don't open with ${VAR:-,
        # so they fall through to the compose default as before.
        var = _compose_image_var(compose_path)
        if var and var in exports:
            return exports[var]
    except ProfileError:
        pass
    return _compose_image_default(compose_path)


def _baseline_for(slug: str, compose_path: str):
    row = _baselines.get(slug)
    if not row:
        return None
    out = dict(row)
    cur = _current_pin(slug, compose_path)
    measured = row.get("engine_pin")
    # stale: true/false when both pins are known; null = undeterminable
    # (unpinned engine or unreadable compose) — badge only on TRUE.
    out["stale"] = (cur != measured) if (cur and measured) else None
    out["current_pin"] = cur
    # slice 3: cross-rig submissions ride the join with the SAME per-row
    # staleness verdict (an image pin is rig-independent, so the comparison
    # holds for foreign rigs).  A submission-only entry (no primary row) has
    # out["stale"] = None and carries only this map.
    subs = row.get("submissions")
    if isinstance(subs, dict):
        out["submissions"] = {
            rc: {
                **s,
                "stale": (cur != s.get("engine_pin"))
                if (cur and s.get("engine_pin")) else None,
            }
            for rc, s in subs.items()
        }
    return out

# --- weights-format join: models/<id>.yml weights[<variant>].format ----------
# The honest quant FORMAT (autoround / awq / compressed-tensors / fp8 / bf16 /
# gguf) behind a weights_variant token — the catalog Weights column falls back
# to it when the token itself carries no recognisable quant segment (fine-tune
# artifact slugs like mudler-apex-compact).  Built once from ALL model YAMLs,
# keyed (model_id, variant); encoding= is load-bearing (#599).
_WFMT = None
def _weights_meta(model: str, variant: str):
    """(quant_label, format) for a weights entry — quant_label is the optional
    explicit display quant for custom-named artifacts (mixed-quant packs like
    PRISM-PRO-DQ whose token carries no quant segment; value read from the GGUF
    header's general.file_type and baked into the model YAML)."""
    global _WFMT
    if _WFMT is None:
        _WFMT = {}
        # ⚠️ BOTH LAYERS. Globbing only the core `models/` dir left every
        # LOCAL-layer slug resolving to (None, None), so c3 rendered its weights
        # / provider columns blank no matter what the local model profile said —
        # measured 2026-09-18: 1 of 138 emit rows had weights_format=None and it
        # was the only local entry. get_registry() merges the two layers, so the
        # emit that feeds the cockpit must read both too or the local layer is
        # half-visible: status and kv_format arrive, weights facts do not.
        # Core is globbed LAST so a core id always wins on a key collision.
        _model_dirs = [root / "scripts/lib/profiles-local/models.d",
                       root / "scripts/lib/profiles/models"]
        for _p in [q for _d in _model_dirs if _d.is_dir()
                   for q in sorted(_d.glob("*.yml"))]:
            # NOTE: _yaml (this block's alias), NOT yaml — a bare `yaml` here is
            # a NameError that a blanket except would silently eat to an empty
            # map (the exact swallowed-failure class #599 warned about).
            _data = _yaml.safe_load(_p.read_text(encoding="utf-8")) or {}
            _mid = _data.get("id") or _p.stem
            for _wk, _wv in (_data.get("weights") or {}).items():
                _WFMT[(_mid, _wk)] = (
                    (_wv or {}).get("quant_label"),
                    (_wv or {}).get("format"),
                )
        # LOCAL extensions of core models (extends.d/<core-id>.yml): the variants a
        # local slug attaches to a curated model with. Without this the slug's
        # weights column renders blank, the same half-visible failure as above.
        # Validated additive-only; a bad file is skipped here (compat.load_profiles
        # raises on it), and setdefault keeps any core key authoritative.
        try:
            from scripts.lib.profiles import local_extensions as _lext
            _core_ids = {q.stem for q in (root / "scripts/lib/profiles/models").glob("*.yml")}
            for _p in _lext.extension_paths(root):
                try:
                    _data = _yaml.safe_load(_p.read_text(encoding="utf-8")) or {}
                    _ext = _lext.validate(_data, _p, core_model_ids=_core_ids)
                except Exception:
                    continue
                for _wk, _wv in _ext["weights"].items():
                    _WFMT.setdefault((_ext["extends"], _wk), (
                        (_wv or {}).get("quant_label"),
                        (_wv or {}).get("format"),
                    ))
        except ImportError:
            pass
    return _WFMT.get((model, variant)) or (None, None)

# --- variants: exactly the fields parse_variant_rows produces from the tab form,
#     trimmed to the contract's variant schema (+ 'source' default "curated"). ---
variants = []
for vr in _tui_registry.parse_variant_rows(tab):
    d = dataclasses.asdict(vr)
    variants.append(
        {
            "slug": d["slug"],
            "switch_engine": d["switch_engine"],
            "launch_engine": d["launch_engine"],
            "compose_dir": d["compose_dir"],
            "file": d["file"],
            "port": d["port"],  # int (parse_variant_rows coerces)
            "model": d["model"],
            "engine": d["engine"],
            "kvcalc_key": d["kvcalc_key"],
            "container": d["container"],
            # The name this slug's OpenAI API serves under (--served-model-name):
            # a registry override (_entry served_name=) wins when set; otherwise
            # parsed plain-text from the compose; None when neither applies.
            "served_name": (
                (REG.get(d["slug"], {}) or {}).get("served_name")
                or _compose_served_name(d["compose_path"])
            ),
            "compose_path": d["compose_path"],
            "status": d["status"],
            "ctx_label": d["ctx_label"],
            # The EXACT numeric configured ctx (the registry max_ctx int behind
            # ctx_label — e.g. 262144 for "262K").  Sourced straight from
            # COMPOSE_REGISTRY so the cockpit's divergence badge compares the
            # probed running ctx against the slug's CONFIGURED ctx as an exact int,
            # never round-tripping through the colloquial ÷1000 label.
            "configured_ctx": (REG.get(d["slug"], {}) or {}).get("max_ctx"),
            # KV-cache format from the registry (for the catalog KV column) —
            # int8_per_token_head / fp8_e4m3 / fp8_e5m2 / turboquant_3bit_nc / bf16 / q*.
            "kv_format": (REG.get(d["slug"], {}) or {}).get("kv_format"),
            # Activation compute format (for the catalog act column, #723) —
            # "16bit" default (fp16/bf16 per compose --dtype) / "int8" / "fp8".
            "act_format": (REG.get(d["slug"], {}) or {}).get("act_format"),
            "chat_template": (REG.get(d["slug"], {}) or {}).get("chat_template"),
            # W4A8-int8-activation capability (c3 serve-confirm checkbox, #609) —
            # True when the compose is wired + weights are positive-sym int4.
            "act8_capable": bool((REG.get(d["slug"], {}) or {}).get("act8_capable")),
            # Per-mode model-card sampler rows (#1014 L2→L3) — the
            # {"instruct": {…}, "thinking": {…}} dicts when the card publishes
            # them (qwen3.8-27b today); null otherwise, so the c3 serve-confirm
            # can gate its tri-state thinking toggle on REAL registry data.
            "sampler_profiles": (REG.get(d["slug"], {}) or {}).get("sampler_profiles"),
            # #1951 phase 2: the effort facts the gateway render reads — the
            # model's ladder (or honest status), the engine's handling of a
            # rung, and the compose's default. None = no effort metadata at all.
            "effort": _effort_facts(d["model"], d["engine"], d["compose_path"]),
            # Weight-offload backend (catalog "offload" column) — None = resident
            # (default) / "uva" / "residency" / "tensor-override" / "prefetch".
            "offload": (REG.get(d["slug"], {}) or {}).get("offload"),
            # Minimum HOST RAM (GB) for weight-offload slugs — a HARD GATE, surfaced so
            # c3 can show it BEFORE selection rather than at launch refusal.
            "host_ram_gb": (REG.get(d["slug"], {}) or {}).get("host_ram_gb"),
            # KV-cache offload tier the compose exposes — None (not wired) / "opt-in"
            # (KV_OFFLOAD_GB knob, off by default). A different axis from `offload`
            # (weight placement); c3 shows it as "kv opt" in the same column.
            "kv_offload": (REG.get(d["slug"], {}) or {}).get("kv_offload"),
            # Weights quant_label + FORMAT from the model profile (catalog
            # Weights column fallbacks) — see _weights_meta() above.
            "weights_quant_label": _weights_meta(
                (REG.get(d["slug"], {}) or {}).get("model") or "",
                (REG.get(d["slug"], {}) or {}).get("weights_variant") or "",
            )[0],
            "weights_format": _weights_meta(
                (REG.get(d["slug"], {}) or {}).get("model") or "",
                (REG.get(d["slug"], {}) or {}).get("weights_variant") or "",
            )[1],
            # Per-slug download artifacts BEYOND the core weights_variant — the
            # extra weight-variant keys (a DFlash draft / an mmproj vision
            # projector) the slug's compose mounts from a separate subdir.  The
            # cockpit Download action fetches these ALONGSIDE the core so the slug
            # actually serves; without them it reads "present" then fails to boot
            # for the missing companion.  Bare keys, scoped to the row's model.
            "weights_companions": list(
                (REG.get(d["slug"], {}) or {}).get("weights_companions") or []
            ),
            # Drafter / vision facets (display + companion derivation): drafter is
            # the registry's per-slug spec-dec drafter id; vision is the
            # vision-coding workload, or the entry's own `vision` field for a slug
            # that serves images under another workload.
            "drafter": (REG.get(d["slug"], {}) or {}).get("drafter"),
            # spec_method: speculation that needs NO drafter GGUF (the ngram-*
            # runtime spec-types). Those slugs keep `drafter: null` by design, so
            # a drafter-derived label alone would print "none" while speculation
            # is actually running.
            "spec_method": (REG.get(d["slug"], {}) or {}).get("spec_method"),
            # moe_cache: the DYNAMIC axis — whether the GPU expert cache moves
            # experts at runtime. Orthogonal to `offload` (which records whether
            # the compose is residency-capable). Without this the catalog cannot
            # tell a cached slug from an uncached one: deepseek-flash-dual-q8 and
            # -q8-moecache rendered IDENTICALLY.
            "moe_cache": bool((REG.get(d["slug"], {}) or {}).get("moe_cache")),
            "vision": (
                (REG.get(d["slug"], {}) or {}).get("workload") == "vision-coding"
                or bool((REG.get(d["slug"], {}) or {}).get("vision"))
            ),
            "status_note": d["status_note"],
            # Provenance, from the entry's `origin` field (#1202) rather than a
            # constant. `source` already existed on VariantRow (default "·") and
            # was hardcoded "curated" — so local rows were indistinguishable in
            # every listing, which mattered little while they lived under a
            # `local/` namespace and matters a lot now that they carry the same
            # `<engine>/<name>` shape as curated ones.
            # Mapped, not passed through: the contract's value is "curated", and
            # consumers compare against it.
            "source": (
                "local"
                if (REG.get(d["slug"], {}) or {}).get("origin") == "local"
                else "curated"
            ),
            # The shipped baseline row ("the bar") + computed staleness — the
            # ONLY measured-display source for consumers (replaces the c3-side
            # BENCHMARKS.md scrape).  None when the slug has no accepted row.
            "baseline": _baseline_for(d["slug"], d["compose_path"]),
            # Catalogued launch settings (scripts/lib/profiles/launch-knobs.json)
            # this slug's compose reads — sorted names, [] for none, None when
            # unknown. Value domains live in the catalogue, not here (#1465).
            "knobs": _KNOBS.for_compose(d["compose_path"]) if _KNOBS else None,
        }
    )

# --- defaults: from the registry DEFAULTS map (model, engine, topology -> slug). ---
defaults = [
    {
        "model": model,
        "engine": engine,
        "topology": topology,
        "slug": slug,
        "source": "curated",
    }
    for (model, engine, topology), slug in DEFAULTS.items()
]

# (profiles loaded above, before the variants block — the baselines join needs it.)


def _engine(e):
    return {
        "image": (e.install or {}).get("spec"),
        "min_sm": e.min_sm,
        "supported_kv_formats": list(e.supported_kv_formats),
        "supported_weight_formats": list(e.supported_weight_formats),
        "supported_drafters": list(e.supported_drafters),
        "supported_model_families": list(e.supported_model_families),
        # engines/_archived/: retired, kept so deprecated slugs still resolve
        "archived": e.archived,
    }


def _model(m):
    # model-level hf_repo: surface the default weight variant's hf_repo (the
    # canonical artifact); per-variant repos live under weights.<v>.hf_repo.
    default_meta = m.weights.get(m.default_weight_variant) or {}
    return {
        "family": m.family,
        # description now lives on ModelProfile (strict loader); emit None when
        # a profile omits it so the key stays stable across models.
        "description": (m.description or None),
        "display_name": m.display_name,
        "active_params_b": m.active_params_b,
        "vision_capable": m.vision_capable,
        "valid_tp": list(m.valid_tp),
        "max_ctx": m.max_ctx_supported,
        "hf_repo": default_meta.get("hf_repo"),
        "weights": m.weights,
    }


def _hardware(h):
    return {
        "vram_gb": h.vram_gb,
        "sm": h.sm,
        "supported_kv_formats": list(h.supported_kv_formats),
    }


def _drafter(dr):
    return {
        # the drafter profile's spec_method is its "type"; there is no separate
        # accept-rate field in the schema today (emit null so the key is stable).
        "type": dr.spec_method,
        "accept": None,
    }


payload = {
    "variants": variants,
    "defaults": defaults,
    "profiles": {
        "engines": {eid: _engine(e) for eid, e in profiles.engines.items()},
        "models": {mid: _model(m) for mid, m in profiles.models.items()},
        "hardware": {hid: _hardware(h) for hid, h in profiles.hardware.items()},
        "drafters": {did: _drafter(dr) for did, dr in profiles.drafters.items()},
    },
}

# default=str: baseline rows carry YAML-parsed datetime.date values.
json.dump(payload, sys.stdout, sort_keys=True, default=str)
sys.stdout.write("\n")
PY_JSON
  _py_rc=$?
  rm -f "$_tab_file"
  return "$_py_rc"
}

# x_default_dispatch ROOT TOKEN TOPOLOGY MODEL [DETECTED_SM]  →  slug on stdout.
#
# Parses an `X/default` token (design §13.1): if X is an engine name →
# engine-recommendation (registry_default_target on the given MODEL); else if X
# is a model-id → model_default_target (X overrides MODEL); else error. Both
# sets come from the registry and are disjoint. The caller passes the model to
# use for the engine-recommendation branch (its PRIMARY_MODEL / chosen model).
x_default_dispatch() {
  local root="$1" token="$2" topology="$3" model="$4" detected_sm="${5:-}" x
  x="${token%/default}"
  local kind
  kind="$(python3 - "$root" "$x" <<'PY_DISPATCH'
import sys
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
from scripts.lib.profiles.compose_registry import engine_set, model_set  # noqa: E402
x = sys.argv[2]
if x in engine_set():
    print("engine")
elif x in model_set():
    print("model")
else:
    print("unknown")
PY_DISPATCH
)"
  case "$kind" in
    engine)
      registry_default_target "$root" "$model" "$x" "$topology"
      ;;
    model)
      model_default_target "$root" "$x" "$topology" "$detected_sm"
      ;;
    *)
      echo "[default] ERROR: '${token}': '${x}' is neither a known engine nor a known model." >&2
      echo "[default]        Engines: $(python3 -c "import sys; sys.path.insert(0,'$root'); from scripts.lib.profiles.compose_registry import engine_set; print(' '.join(sorted(engine_set())))")" >&2
      echo "[default]        Models:  $(python3 -c "import sys; sys.path.insert(0,'$root'); from scripts.lib.profiles.compose_registry import model_set; print(' '.join(sorted(model_set())))")" >&2
      return 1
      ;;
  esac
}

# --- Direct-invocation entrypoint (additive) ---------------------------------
#
# This file is normally SOURCED for its functions (registry_variant_rows etc.).
# When run DIRECTLY (`bash scripts/lib/registry-emit.sh --json [ROOT]`) it emits
# the structured JSON catalog via registry_variant_rows_json. Sourcing the file
# never reaches this guard, so the sourced contract is unchanged.
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  set -euo pipefail
  case "${1:-}" in
    --json)
      # ROOT defaults to the repo root (two levels up from scripts/lib/).
      root="${2:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
      registry_variant_rows_json "$root"
      ;;
    *)
      echo "usage: bash ${BASH_SOURCE[0]} --json [ROOT]" >&2
      exit 2
      ;;
  esac
fi
