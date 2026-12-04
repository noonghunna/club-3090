#!/usr/bin/env python3
"""check-patches-on-image.py — run every active code patch of an engine against an image.

    python3 scripts/check-patches-on-image.py <engine-id> [<image-ref>] [--with-gpu]
    python3 scripts/check-patches-on-image.py --list-engines

Before a pin bump, run the patches the engine's live slugs mount against the NEW image, so a
moved anchor shows up here instead of in a broken boot of a slug nobody booted. A pin bump boots
one slug; this covers the patches of all the others.

What runs. Every patches.yml entry with no `deprecated_on`, whose delivery_mechanism is
install_script, site_package_overlay or python_sidecar, and whose load_bearing_when names at least
one non-deprecated slug on <engine-id>. Each gets a throwaway container:
`docker run --rm --network none --pull never`, no weights, no GPU, removed afterwards.

  install_script        mounts the script's folder at delivery_spec.mounted_at and runs
                        delivery_spec.invoke verbatim (`python3 …/apply.py` too, not `bash <script>`).
                        Pass = exit code 0.
  python_sidecar        runs drift_guard.probe (python) with the compose's environment, e.g. its
                        PYTHONPATH. No probe = FAIL: `import vllm` alone loads no model module.
  site_package_overlay  mounts each overlay_files[] src at its dest, imports that module and fails
                        unless it was imported FROM the dest (a moved python path would otherwise
                        import the stock file while docker creates a stale dest).

From the slug's compose (the first non-deprecated slug of the patch on <engine-id>, named in each
row) it takes: the bind mounts under /etc/club3090/ (helpers such as effort_budget.py; never
weights or caches), the `environment:` entries resolved with the compose's own defaults (a bare
name stays unset; nothing is read from your shell or settings), and the entrypoint lines before the
invoke that `eval` a /etc/club3090 helper (the effort-budget shell-env line, whose exports the
installers read), with the plain one-line assignments those lines read (SGLang's `_reff=`).
A row says `⚠` when the invoke is not found in the slug's script or the helper eval comes after
it; a helper eval that reads a variable with no plain assignment fails the row.

delivery_spec.needs_gpu: true (fa2-fp8kv-sm86) reports `SKIPPED (needs GPU)` and is never counted
as a pass. --with-gpu runs it with `--gpus all`, the compose environment, and each named volume the
service mounts, filled first by the companion service that exports it (the fa2-kernels init image).

The image must already be local: nothing is pulled. Exit 0 = no FAIL (skips are listed), 1 = a
patch failed, 2 = usage / catalog / docker error (an unknown engine id included), 3 = the image is
not local. A container or volume that cleanup could not remove is named on stderr.

Not covered: installers that a compose runs one after another are run one at a time here, so an
anchor that one patch moves for the next is not seen.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

CODE_MECHANISMS = ("install_script", "site_package_overlay", "python_sidecar")
HELPER_PREFIX = "/etc/club3090/"
DEFAULT_TIMEOUT = 900
SKIP_GPU = "SKIPPED (needs GPU)"


class CheckError(Exception):
    """Catalog / usage problem: exit 2."""


# ── compose interpolation: the compose's own defaults, never the caller's environment ─────────
def _brace_end(s: str, start: int) -> int:
    """Index of the `}` closing the `${` whose `{` is at s[start]."""
    depth = 0
    i = start
    while i < len(s):
        if s.startswith("$$", i):
            i += 2
            continue
        if s.startswith("${", i):
            depth += 1
            i += 2
            continue
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise CheckError(f"unbalanced ${{…}} in compose value: {s!r}")


def interpolate(s: str) -> str:
    """Resolve compose interpolation as if no variable were set: `${X:-d}`/`${X-d}` -> d (nested
    ones too), `${X}`/`$X`/`${X:+alt}` -> "", and `$$` -> a literal `$`."""
    out = []
    i = 0
    while i < len(s):
        if s.startswith("$$", i):
            out.append("$")
            i += 2
        elif s.startswith("${", i):
            end = _brace_end(s, i + 1)
            body = s[i + 2:end]
            m = re.match(r"[A-Za-z_][A-Za-z0-9_]*", body)
            rest = body[m.end():] if m else body
            if rest.startswith(":-") or rest.startswith("-"):
                out.append(interpolate(rest[2:] if rest.startswith(":-") else rest[1:]))
            elif rest.startswith(":?") or rest.startswith("?"):
                raise CheckError(f"compose value requires a variable: {s!r}")
            # ${X}, ${X:+alt}, ${X+alt} with X unset -> ""
            i = end + 1
        elif s[i] == "$" and re.match(r"[A-Za-z_]", s[i + 1:i + 2]):
            m = re.match(r"[A-Za-z_][A-Za-z0-9_]*", s[i + 1:])
            i += 1 + m.end()
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


# ── catalog ────────────────────────────────────────────────────────────────────────────────
def load_catalog(root: Path):
    try:
        import yaml  # not a launcher path: patches.yml is YAML, as patch_attribution.py reads it
    except ImportError:
        raise CheckError("PyYAML is not installed (patches.yml is YAML). Fix: python3 -m pip install pyyaml")

    sys.path.insert(0, str(REPO_ROOT / "scripts/lib/profiles"))
    from compose_registry import load_registry_data  # noqa: E402

    patches = (yaml.safe_load((root / "scripts/lib/profiles/patches.yml").read_text(encoding="utf-8"))
               or {}).get("patches") or []
    entries = load_registry_data(root / "scripts/lib/profiles/registry.yaml")["entries"]
    return patches, entries


def engine_path(root: Path, engine: str) -> Path:
    """engines/<id>.yml, or engines/_archived/<id>.yml for a retired engine."""
    path = root / "scripts/lib/profiles/engines" / f"{engine}.yml"
    archived = root / "scripts/lib/profiles/engines/_archived" / f"{engine}.yml"
    return archived if not path.is_file() and archived.is_file() else path


def engine_spec(root: Path, engine: str) -> str:
    import yaml

    path = engine_path(root, engine)
    if not path.is_file():
        raise CheckError(f"no engine profile {path.relative_to(root)}")
    spec = ((yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("install") or {}).get("spec")
    if not spec:
        raise CheckError(f"{path.relative_to(root)} has no install.spec: pass the image ref")
    return str(spec)


def _composes(patch: dict) -> list[str]:
    return [c for lb in (patch.get("load_bearing_when") or []) for c in (lb.get("composes") or [])]


def active_patches(patches: list, entries: dict, engine: str) -> list[tuple[dict, str]]:
    """(patch, representative slug) for every active code patch with a live slug on ``engine``."""
    out = []
    for p in patches:
        if p.get("deprecated_on") or p.get("delivery_mechanism") not in CODE_MECHANISMS:
            continue
        live = []
        for slug in _composes(p):
            e = entries.get(slug)
            if e is None:
                raise CheckError(f"{p['id']}: load_bearing_when names {slug}, which is not in registry.yaml")
            if e.get("engine") == engine and e.get("status") != "deprecated":
                live.append(slug)
        if live:
            out.append((p, live[0]))
    return out


def engines_with_patches(patches: list, entries: dict) -> list[str]:
    engines = {e.get("engine") for e in entries.values() if e.get("engine")}
    return sorted(eng for eng in engines if active_patches(patches, entries, eng))


# ── the compose service a patch is mounted by ────────────────────────────────────────────────
@dataclass
class Service:
    path: Path
    doc: dict
    name: str
    svc: dict


def load_service(root: Path, compose_rel: str, mounted_at: str | None) -> Service:
    sys.path.insert(0, str(REPO_ROOT))
    from scripts.lib.profiles import patch_attribution as pa  # noqa: E402

    path = root / compose_rel
    if not path.is_file():
        raise CheckError(f"compose {compose_rel} is missing")
    doc = pa._compose_yaml_load(path.read_text(encoding="utf-8")) or {}
    services = pa._offline_extends_merge(path)["services"]
    pick = None
    for name, svc in services.items():
        targets = [t for _, t in pa._service_mounts(svc)]
        if mounted_at and any(interpolate(t) == mounted_at for t in targets):
            pick = (name, svc)
            break
    if pick is None:   # a sidecar wired by env only, or no mount: the service with an entrypoint/command
        pick = next(((n, s) for n, s in services.items() if s.get("entrypoint") or s.get("command")),
                    next(iter(services.items())))
    return Service(path, doc, pick[0], pick[1])


def service_mounts(svc: Service) -> list[tuple[str, str, str]]:
    """(source, target, mode) for every volume of the service, interpolated."""
    out = []
    for vol in svc.svc.get("volumes") or []:
        if isinstance(vol, dict):
            src, tgt = str(vol.get("source") or ""), str(vol.get("target") or "")
            mode = "ro" if vol.get("read_only") else "rw"
        else:
            parts = _split_volume(str(vol))
            if len(parts) < 2:
                continue
            src, tgt = parts[0], parts[1]
            mode = parts[2] if len(parts) > 2 else "rw"
        out.append((interpolate(src), interpolate(tgt), mode))
    return out


def _split_volume(entry: str) -> list[str]:
    parts, cur, depth = [], "", 0
    for idx, ch in enumerate(entry):
        if ch == "$" and entry[idx + 1:idx + 2] == "{":
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
        elif ch == ":" and not depth:
            parts.append(cur)
            cur = ""
            continue
        cur += ch
    parts.append(cur)
    return parts


def _is_named_volume(src: str) -> bool:
    return bool(src) and not src.startswith((".", "/", "~"))


def service_env(svc: Service) -> list[tuple[str, str]]:
    env = svc.svc.get("environment") or []
    items: list[tuple[str, str]] = []
    if isinstance(env, dict):
        for k, v in env.items():
            if v is not None:
                items.append((str(k), interpolate(str(v))))
    else:
        for e in env:
            e = str(e)
            if "=" in e:
                k, v = e.split("=", 1)
                items.append((k, interpolate(v)))
            # a bare NAME passes the caller's value through: unset here, as on a clean rig
    return items


def service_env_names(svc: Service) -> set[str]:
    """Every name the compose's environment: declares, bare ones included."""
    env = svc.svc.get("environment") or []
    if isinstance(env, dict):
        return {str(k) for k in env}
    return {str(e).split("=", 1)[0] for e in env}


def entrypoint_script(svc: Service) -> str:
    """The `bash -c` script: the item after -c in entrypoint, else the first command item
    (entrypoint: ["/bin/bash", "-c"] with the script under command:, as the SGLang composes do)."""
    ep, cmd = svc.svc.get("entrypoint"), svc.svc.get("command")
    if isinstance(ep, str):
        return ep
    ep = [str(t) for t in (ep or [])]
    if "-c" in ep:
        i = ep.index("-c")
        if i + 1 < len(ep):
            return ep[i + 1]
        if isinstance(cmd, list) and cmd:
            return str(cmd[0])
        if isinstance(cmd, str):
            return cmd
    return "\n".join(ep)


_SHELL_REF = re.compile(r"\$\$\{?([A-Za-z_][A-Za-z0-9_]*)")
_SHELL_REF_DEFAULTED = re.compile(r"\$\$\{([A-Za-z_][A-Za-z0-9_]*):?[-=]")
_ASSIGN = re.compile(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$")


def _logical_lines(script: str) -> list[str]:
    """The script's lines with backslash continuations joined."""
    out, cur = [], ""
    for ln in script.splitlines():
        if ln.rstrip().endswith("\\"):
            cur += ln.rstrip()[:-1] + " "
            continue
        out.append(cur + ln)
        cur = ""
    if cur:
        out.append(cur)
    return out


def _is_comment(ln: str) -> bool:
    return ln.lstrip().startswith("#")


def _plain_assignment(ln: str) -> bool:
    """`NAME=value` and nothing else: one shell word, no command substitution, no second command."""
    m = _ASSIGN.match(ln)
    if not m:
        return False
    value = m.group(2).strip()
    if "$(" in value or "`" in value:
        return False
    try:
        lex = shlex.shlex(value, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        return len(list(lex)) <= 1
    except ValueError:
        return False


def prelude_lines(script: str, invoke: str | None, env_names: set[str], slug: str
                  ) -> tuple[list[str], list[str]]:
    """(lines to run before the invoke, warnings). The lines: every `eval` of a /etc/club3090 helper
    before the invoke, plus the earlier plain one-line assignments of the shell variables they read.
    Raises CheckError when such a variable has no plain assignment (it would run empty here)."""
    lines = _logical_lines(script)
    code = [i for i, ln in enumerate(lines) if ln.strip() and not _is_comment(ln)]
    helper = [i for i in code if HELPER_PREFIX in lines[i] and re.search(r"\beval\b", lines[i])]
    stop = next((i for i in code if invoke and invoke in lines[i]), None)
    warnings = []
    if stop is None:
        warnings.append(f"invoke not found in {slug}'s script: ran it after every /etc/club3090 helper eval there")
        stop = len(lines)
    keep = {i for i in helper if i < stop}
    if helper and not keep:
        warnings.append(f"{slug} evals its /etc/club3090 helper after this invoke: not run here, as in the compose")
    todo = sorted(keep)
    while todo:
        i = todo.pop()
        own = _ASSIGN.match(lines[i])
        skip = set(_SHELL_REF_DEFAULTED.findall(lines[i])) | env_names | ({own.group(1)} if own else set())
        for var in sorted(set(_SHELL_REF.findall(lines[i])) - skip):
            rx = re.compile(rf"\s*(?:export\s+)?{re.escape(var)}=")
            j = next((k for k in range(i - 1, -1, -1) if not _is_comment(lines[k]) and rx.match(lines[k])), None)
            if j is None:
                raise CheckError(f"{slug}: the helper eval reads ${var}, which has no assignment before it")
            if not _plain_assignment(lines[j]):
                raise CheckError(f"{slug}: the helper eval reads ${var}, whose assignment is not a plain "
                                 f"NAME=value (not run here): {lines[j].strip()!r}")
            if j not in keep:
                keep.add(j)
                todo.append(j)
    return [interpolate(lines[i].strip()) for i in sorted(keep)], warnings


# ── per-patch plan ───────────────────────────────────────────────────────────────────────────
@dataclass
class Plan:
    patch_id: str
    mechanism: str
    slug: str
    needs_gpu: bool = False
    mounts: list = field(default_factory=list)       # (host path, target, mode)
    volumes: list = field(default_factory=list)      # (named volume, target, mode, companion)
    env: list = field(default_factory=list)          # (key, value)
    user: str | None = None
    script: str = ""
    error: str | None = None
    warnings: list = field(default_factory=list)


def _module_of(dest: str) -> str:
    m = re.search(r"/(?:site|dist)-packages/(.+)\.py$", dest)
    if not m:
        raise CheckError(f"site_package_overlay: {dest} is not a .py under site-/dist-packages, "
                         "so there is no module to import")
    mod = m.group(1).replace("/", ".")
    return mod[: -len(".__init__")] if mod.endswith(".__init__") else mod


# Imports each overlaid module and fails unless it came from the overlay's dest: when the image's
# python moves, docker creates the stale dest path and the import would succeed on the stock file.
OVERLAY_PROBE = """\
import importlib, json, os
pairs = json.loads(os.environ["C3_PATCHCHECK_OVERLAY"])
for mod, dest in pairs:
    got = getattr(importlib.import_module(mod), "__file__", None) or "(no __file__)"
    if os.path.realpath(got) != os.path.realpath(dest):
        raise SystemExit(f"{mod} was imported from {got}, not from the overlay mounted at {dest}")
print("imported from the overlay: " + ", ".join(m for m, _ in pairs))
"""


def build_plan(root: Path, patch: dict, slug: str, entries: dict) -> Plan:
    spec = patch.get("delivery_spec") or {}
    mech = patch["delivery_mechanism"]
    plan = Plan(patch["id"], mech, slug, needs_gpu=bool(spec.get("needs_gpu")))
    try:
        svc = load_service(root, entries[slug]["compose_path"], spec.get("mounted_at"))
        compose_dir = svc.path.parent
        own: list[tuple[Path, str, str]] = []
        if mech == "install_script":
            if not spec.get("script") or not spec.get("mounted_at") or not spec.get("invoke"):
                raise CheckError("install_script needs delivery_spec.script, mounted_at and invoke")
            own.append((root / Path(spec["script"]).parent, spec["mounted_at"], "ro"))
        elif mech == "python_sidecar":
            if not spec.get("sidecar") or not spec.get("mounted_at"):
                raise CheckError("python_sidecar needs delivery_spec.sidecar and mounted_at")
            own.append((root / Path(spec["sidecar"]).parent, spec["mounted_at"], "ro"))
        else:
            for f in spec.get("overlay_files") or []:
                own.append((root / f["src"], f["dest"], "ro"))
            if not own:
                raise CheckError("site_package_overlay needs delivery_spec.overlay_files")
        own_targets = {t for _, t, _ in own}
        for src, tgt, mode in service_mounts(svc):
            if tgt in own_targets:
                continue
            if _is_named_volume(src):
                if plan.needs_gpu:
                    plan.volumes.append((src, tgt, "ro" if "ro" in mode.split(",") else "rw",
                                         _companion(svc, src)))
                continue
            if not tgt.startswith(HELPER_PREFIX):
                continue   # weights, caches, a template over the weights dir: never mounted here
            host = (compose_dir / src).resolve() if not src.startswith("/") else Path(src)
            own.append((host, tgt, "ro"))
        for host, tgt, mode in own:
            if not Path(host).exists():
                raise CheckError(f"mount source missing on disk: {host} (-> {tgt})")
            plan.mounts.append((str(host), tgt, mode))
        plan.env = service_env(svc)
        user = svc.svc.get("user")
        plan.user = interpolate(str(user)) if user else None
        script = entrypoint_script(svc)
        if mech == "install_script":
            pre, plan.warnings = prelude_lines(script, spec["invoke"], service_env_names(svc), slug)
            body = pre + [spec["invoke"]]
        elif mech == "python_sidecar":
            probe = (patch.get("drift_guard") or {}).get("probe")
            if not probe:
                raise CheckError("python_sidecar has no drift_guard.probe: `import vllm` alone loads "
                                 "no model module, so there is nothing to check")
            plan.env.append(("C3_PATCHCHECK_PROBE", probe))
            body = ['python3 -c "$C3_PATCHCHECK_PROBE"']
        else:
            pairs = [(_module_of(d), d) for _, d, _ in own if not d.startswith(HELPER_PREFIX)]
            plan.env += [("C3_PATCHCHECK_PROBE", OVERLAY_PROBE), ("C3_PATCHCHECK_OVERLAY", json.dumps(pairs))]
            body = ['python3 -c "$C3_PATCHCHECK_PROBE"']
        plan.script = "\n".join(["export PYTHONUTF8=\"${PYTHONUTF8:-1}\"", *body])
    except CheckError as exc:
        plan.error = str(exc)
    except Exception as exc:   # a compose that doesn't parse fails its row, not the whole table
        plan.error = f"{type(exc).__name__}: {_last_line(str(exc))}"
    return plan


def _companion(svc: Service, volume: str) -> dict | None:
    """The other service in the compose that mounts ``volume`` (it fills it: the kernels init)."""
    for name, other in (svc.doc.get("services") or {}).items():
        if name == svc.name:
            continue
        for v in other.get("volumes") or []:
            parts = _split_volume(str(v)) if not isinstance(v, dict) else [v.get("source"), v.get("target")]
            if len(parts) >= 2 and interpolate(str(parts[0])) == volume:
                return {"name": name, "image": interpolate(str(other.get("image") or "")),
                        "target": interpolate(str(parts[1])),
                        "entrypoint": other.get("entrypoint"), "command": other.get("command")}
    return None


# ── docker ───────────────────────────────────────────────────────────────────────────────────
def _docker(args: list[str], timeout: int | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout)


def image_local(ref: str) -> bool:
    """True when the image is local, False when docker says it isn't; any other docker error
    (a daemon that is down, a permission problem) raises with docker's own message."""
    try:
        res = _docker(["image", "inspect", ref], timeout=120)
    except FileNotFoundError:
        raise CheckError("docker is not installed or not on PATH")
    if res.returncode == 0:
        return True
    err = (res.stderr or res.stdout).strip()
    if "no such image" in err.lower() or "no such object" in err.lower():
        return False
    raise CheckError(f"docker image inspect {ref} failed: {_last_line(err)}")


def _last_line(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else "(no output)"


def run_plan(plan: Plan, image: str, with_gpu: bool, n: int, timeout: int) -> tuple[str, str]:
    """(verdict, detail) for one patch."""
    if plan.error:
        return "FAIL", plan.error
    if plan.needs_gpu and not with_gpu:
        return SKIP_GPU, "delivery_spec.needs_gpu: true; run with --with-gpu on a rig with free GPUs"
    tag = f"c3-patchcheck-{os.getpid()}-{n}"
    made_volumes: list[str] = []
    try:
        run = ["run", "--rm", "--network", "none", "--pull", "never", "--name", tag,
               "--label", f"c3-patchcheck.patch={plan.patch_id}", "--entrypoint", "bash"]
        if plan.user:
            run += ["--user", plan.user]
        gpu = plan.needs_gpu and with_gpu
        for src, tgt, mode in plan.mounts:
            run += ["-v", f"{src}:{tgt}:{mode}"]
        for k, (vol, tgt, mode, comp) in enumerate(plan.volumes):
            if comp is None or not comp["image"]:
                return "FAIL", f"named volume {vol} has no companion service to fill it"
            tmp = f"{tag}-v{k}"
            res = _docker(["volume", "create", "--label", f"c3-patchcheck.patch={plan.patch_id}", tmp],
                          timeout=60)
            if res.returncode != 0:
                return "FAIL", f"docker volume create {tmp}: {_last_line(res.stderr + res.stdout)}"
            made_volumes.append(tmp)
            fill = ["run", "--rm", "--network", "none", "--pull", "never", "--name", f"{tmp}-fill",
                    "--label", f"c3-patchcheck.patch={plan.patch_id}", "-v", f"{tmp}:{comp['target']}"]
            if comp.get("entrypoint"):
                ep = comp["entrypoint"]
                ep = ep if isinstance(ep, list) else [ep]
                fill += ["--entrypoint", str(ep[0])]
                extra = [str(x) for x in ep[1:]]
            else:
                extra = []
            fill.append(comp["image"])
            cmd = comp.get("command")
            fill += extra + ([str(c) for c in cmd] if isinstance(cmd, list) else ([str(cmd)] if cmd else []))
            res = _fill_or_fail(fill, f"{tmp}-fill", timeout)
            if res is not None:
                return "FAIL", f"companion {comp['name']} ({comp['image']}): {res}"
            run += ["-v", f"{tmp}:{tgt}:{mode}"]
        env = dict(plan.env)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if gpu:
            run += ["--gpus", "all"]
        else:   # never a GPU, even where nvidia is the default docker runtime
            env.pop("CUDA_VISIBLE_DEVICES", None)
            env["NVIDIA_VISIBLE_DEVICES"] = "void"
        for k, v in env.items():
            run += ["-e", f"{k}={v}"]
        run += [image, "-c", plan.script]
        try:
            res = _docker(run, timeout=timeout)
        except subprocess.TimeoutExpired:
            return "FAIL", f"timed out after {timeout}s"
        last = _last_line(res.stdout + "\n" + res.stderr if res.returncode else res.stdout or res.stderr)
        return ("PASS" if res.returncode == 0 else "FAIL"), (last if res.returncode == 0
                                                              else f"exit {res.returncode}: {last}")
    finally:
        _cleanup([tag, *(f"{v}-fill" for v in made_volumes)], made_volumes)


def _cleanup(containers: list[str], volumes: list[str]) -> None:
    """Remove what this patch created; name on stderr whatever is left behind."""
    left = []
    for name in containers:
        try:
            res = _docker(["rm", "-f", name], timeout=60)
        except (subprocess.TimeoutExpired, OSError) as exc:
            left.append(f"container {name} ({type(exc).__name__})")
            continue
        if res.returncode != 0 and "no such container" not in (res.stderr or "").lower():
            left.append(f"container {name} ({_last_line(res.stderr or res.stdout)})")
    for vol in volumes:
        try:
            res = _docker(["volume", "rm", "-f", vol], timeout=60)
        except (subprocess.TimeoutExpired, OSError) as exc:
            left.append(f"volume {vol} ({type(exc).__name__})")
            continue
        if res.returncode != 0:
            left.append(f"volume {vol} ({_last_line(res.stderr or res.stdout)})")
    for what in left:
        print(f"check-patches-on-image: ⚠ cleanup left {what}; remove it by hand "
              f"(docker ps -a / docker volume ls --filter label=c3-patchcheck.patch)", file=sys.stderr)


def _fill_or_fail(fill: list[str], name: str, timeout: int) -> str | None:
    try:
        res = _docker(fill, timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"timed out after {timeout}s"
    return None if res.returncode == 0 else f"exit {res.returncode}: {_last_line(res.stderr + res.stdout)}"


# ── main ─────────────────────────────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine", nargs="?", help="engine id (scripts/lib/profiles/engines/<id>.yml)")
    ap.add_argument("image", nargs="?", help="image ref (default: the engine profile's install.spec)")
    ap.add_argument("--with-gpu", action="store_true",
                    help="also run needs_gpu patches, with --gpus all and their companion volumes")
    ap.add_argument("--list-engines", action="store_true",
                    help="print the engines with at least one active code patch, and their pinned image")
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="seconds per container")
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    root = args.root.resolve()
    # SIGTERM unwinds like Ctrl-C, so the finally blocks remove the containers and temp volumes
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    try:
        patches, entries = load_catalog(root)
        if args.list_engines:
            for eng in engines_with_patches(patches, entries):
                print(f"{eng}\t{engine_spec(root, eng)}")
            return 0
        if not args.engine:
            ap.error("engine is required (or --list-engines)")
        if not engine_path(root, args.engine).is_file() \
                and not any(e.get("engine") == args.engine for e in entries.values()):
            raise CheckError(f"unknown engine {args.engine!r}: no scripts/lib/profiles/engines/"
                             f"{args.engine}.yml and no registry slug uses it (--list-engines lists them)")
        image = args.image or engine_spec(root, args.engine)
        todo = active_patches(patches, entries, args.engine)
        if not todo:
            print(f"{args.engine}: no active code patches on a live slug: nothing to check")
            return 0
        if not image_local(image):
            print(f"{args.engine}: image {image} is not local; nothing is pulled here. "
                  f"Pull it, then run this again.", file=sys.stderr)
            return 3
    except CheckError as exc:
        print(f"check-patches-on-image: {exc}", file=sys.stderr)
        return 2

    print(f"{args.engine}: {len(todo)} active code patch(es) on {image}"
          f"{' (with GPU)' if args.with_gpu else ' (GPU-free)'}")
    rows = []
    for n, (patch, slug) in enumerate(todo):
        plan = build_plan(root, patch, slug, entries)
        verdict, detail = run_plan(plan, image, args.with_gpu, n, args.timeout)
        if plan.warnings and not plan.error:
            detail += "  ⚠ " + "; ".join(plan.warnings)
        rows.append((patch["id"], slug, verdict, detail, bool(plan.warnings)))
        print(f"  {verdict:<20} {patch['id']}{'  ⚠' if plan.warnings else ''}", flush=True)

    w_id = max(len("PATCH"), *(len(r[0]) for r in rows))
    w_slug = max(len("SLUG (env + mounts)"), *(len(r[1]) for r in rows))
    w_v = max(len("VERDICT"), *(len(r[2]) for r in rows))
    print()
    print(f"{'PATCH':<{w_id}}  {'SLUG (env + mounts)':<{w_slug}}  {'VERDICT':<{w_v}}  LAST LINE")
    for pid, slug, verdict, detail, _ in rows:
        print(f"{pid:<{w_id}}  {slug:<{w_slug}}  {verdict:<{w_v}}  {detail}")
    n_pass = sum(r[2] == "PASS" for r in rows)
    n_skip = sum(r[2] == SKIP_GPU for r in rows)
    n_fail = sum(r[2] == "FAIL" for r in rows)
    n_warn = sum(r[4] for r in rows)
    print(f"\n{args.engine}: {n_pass} passed, {n_skip} skipped (needs GPU), {n_fail} failed"
          + (f"; {n_warn} with a ⚠ (read the row)" if n_warn else ""))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
