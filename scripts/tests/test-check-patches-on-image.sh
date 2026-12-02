#!/usr/bin/env bash
# c3-test-tier: unit
# Gate: scripts/check-patches-on-image.py against a fixture catalog, with a mocked `docker` on PATH
# (no image, no GPU, no daemon). What the mock records is what a real run would send to docker.
#
#   resolution   active code patches with a live slug on the engine; deprecated_on, a deprecated
#                slug, another engine's slug and delivery_mechanism none are left out; the row
#                names the first LIVE slug
#   containers   every run: --rm --network none --pull never --entrypoint bash, a --name that is
#                then `docker rm -f`-ed, NVIDIA_VISIBLE_DEVICES=void and no --gpus
#   mounts       the patch folder + /etc/club3090 helpers only (no weights, caches, or a template
#                mounted over the weights dir)
#   environment  compose defaults (nested too); a bare name stays unset; nothing from the caller's
#                shell leaks (HF_TOKEN, FOO, …)
#   script       the effort shell-env prelude, then delivery_spec.invoke verbatim (incl. python3 apply.py)
#   needs_gpu    `SKIPPED (needs GPU)`, never PASS, no container; --with-gpu: --gpus all, the
#                companion fills a temp volume mounted read-only, the compose env, volume removed
#   sidecar      drift_guard.probe runs with the compose PYTHONPATH; probe failure = FAIL; no probe = FAIL
#   overlay      overlay_files src -> dest mounts; the generated probe, run here with python, passes
#                only when the module is imported FROM the dest (a stale dest fails, naming both)
#   prelude      comment lines skipped when locating the invoke, `\` continuations joined; an
#                assignment that also runs a command or a variable with no assignment -> FAIL;
#                invoke not in the script / helper eval after it -> PASS with a ⚠ in the row
#   exits        installer failure -> 1 with its last line; 0 code patches -> 0, no docker call;
#                image not local -> 3, no `docker run`; a docker daemon error -> 2 with docker's
#                message; an unknown engine id -> 2, no docker call
#   cleanup      volumes created with the patch label; a container or volume that can't be
#                removed is named on stderr; SIGTERM mid-run still removes the temp volume
set -euo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
export PYTHONDONTWRITEBYTECODE=1

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

python3 - "$ROOT_DIR" "$TMP" <<'PY'
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

repo, tmp = Path(sys.argv[1]), Path(sys.argv[2])
SCRIPT = repo / "scripts/check-patches-on-image.py"
fx = tmp / "root"
mock = tmp / "mock"
errors: list[str] = []


def check(cond: bool, msg: str) -> None:
    if not cond:
        errors.append(msg)


def write(rel: str, text: str, root: Path = fx) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")
    return p


# ── fixture catalog ──────────────────────────────────────────────────────────────────────────
write("scripts/lib/profiles/engines/e1.yml", "install:\n  spec: img/e1:1\n")
write("scripts/lib/profiles/engines/e0.yml", "install:\n  spec: img/e0:1\n")
write("scripts/lib/profiles/engines/e3.yml", "install:\n  spec: img/e3:1\n")
write("scripts/lib/profiles/engines/e2.yml", "install:\n  spec: img/e2:1\n")
write("scripts/lib/profiles/engines/e4.yml", "install:\n  spec: img/e4:1\n")
write("scripts/lib/helper.py", "# helper\n")
for d in ("p-bash", "p-apply", "p-gpu", "p-sidecar", "p-deprecated", "p-other", "p-deadslug", "p-noprobe"):
    write(f"models/m/e1/patches/{d}/install.sh", "#!/usr/bin/env bash\n")
write("models/m/e1/patches/p-overlay/bar.py", "# overlay\n")
write("models/m/e1/patches/template.jinja", "{{ x }}\n")

COMMON_VOLS = """\
      - ${MODEL_DIR:-../../../../models-cache}:/root/.cache/huggingface:ro
      - ${CLUB3090_ENGINE_CACHE_DIR:-../../cache}/torch_compile:/root/.cache/vllm/torch_compile_cache
      - ../../../../scripts/lib/helper.py:/etc/club3090/helper.py:ro
      - ../patches/template.jinja:/root/.cache/huggingface/m/chat_template.jinja:ro
"""
write("models/m/e1/compose/a.yml", """
services:
  svc:
    image: ${VLLM_IMAGE:-img/e1:1}
    user: "0:${DOCKER_GID:-1000}"
    volumes:
""" + COMMON_VOLS + """\
      - ../patches/p-bash:/etc/club3090/p-bash:ro
      - ../patches/p-apply:/etc/club3090/p-apply:ro
      - ../patches/p-sidecar:/etc/club3090/p-sidecar:ro
      - ../patches/p-overlay/bar.py:/usr/local/lib/python3.12/dist-packages/vllm/foo/bar.py:ro
    environment:
      - FOO=${FOO:-foo-default}
      - NESTED=${A_UNSET:-${B_UNSET:-deep}}
      - HUGGING_FACE_HUB_TOKEN=${HF_TOKEN:-}
      - BARE_PASSTHROUGH
      - NVIDIA_VISIBLE_DEVICES=${ESTATE_GPUS:-${NVIDIA_VISIBLE_DEVICES:-all}}
      - CUDA_VISIBLE_DEVICES
      - PYTHONPATH=/etc/club3090/p-sidecar:${PYTHONPATH:-}
    entrypoint:
      - bash
      - -c
      - |
        set -euo pipefail
        _reff="${REASONING_EFFORT:-low}"
        _eb="$$(python3 /etc/club3090/helper.py shell-env --default-effort "$$_reff")" || exit 1; eval "$$_eb"
        bash /etc/club3090/p-bash/install.sh
        python3 /etc/club3090/p-apply/apply.py
        exec serve "$$@"
      - --
""")
write("models/m/e1/compose/gpu.yml", """
services:
  svc:
    image: img/e1:1
    depends_on:
      kernels:
        condition: service_completed_successfully
    volumes:
      - kern:/opt/kern:ro
      - ../patches/p-gpu:/etc/club3090/p-gpu:ro
    environment:
      - ARTIFACT=${ARTIFACT:-abc123}
      - NVIDIA_VISIBLE_DEVICES=${ESTATE_GPUS:-${NVIDIA_VISIBLE_DEVICES:-all}}
    entrypoint: ["bash", "-c", "bash /etc/club3090/p-gpu/install.sh && exec serve", "--"]
  kernels:
    image: ${KERN_IMAGE:-kimg@sha256:feed}
    restart: "no"
    volumes:
      - kern:/export
volumes:
  kern:
""")
# engine e4: prelude shapes, one compose each (the script is the entrypoint's `bash -c` item)
E4_SCRIPTS = {
    # a comment naming the invoke BEFORE the helper eval, and a `\` continuation inside the eval
    "p-cont": """\
        # bash /etc/club3090/p-cont/install.sh runs below, after the budget map
        _reff="${REASONING_EFFORT:-low}"
        _eb="$$(python3 /etc/club3090/helper.py shell-env \\
          --default-effort "$$_reff")" || exit 1; eval "$$_eb"
        bash /etc/club3090/p-cont/install.sh
    """,
    # the variable the eval reads is assigned on a line that also runs a command
    "p-cmdassign": """\
        _reff=low some_command --flag
        _eb="$$(python3 /etc/club3090/helper.py shell-env --default-effort "$$_reff")" || exit 1; eval "$$_eb"
        bash /etc/club3090/p-cmdassign/install.sh
    """,
    # the variable the eval reads is never assigned
    "p-unset": """\
        _eb="$$(python3 /etc/club3090/helper.py shell-env --default-effort "$$_nowhere")" || exit 1; eval "$$_eb"
        bash /etc/club3090/p-unset/install.sh
    """,
    # the invoke is not written as delivery_spec.invoke (the SGLang W4A8 shape)
    "p-noinvoke": """\
        _eb="$$(python3 /etc/club3090/helper.py shell-env --default-effort low)" || exit 1; eval "$$_eb"
        _p=/etc/club3090/p-noinvoke
        bash "$$_p/install.sh"
    """,
    # the helper eval comes after the invoke
    "p-after": """\
        bash /etc/club3090/p-after/install.sh
        _eb="$$(python3 /etc/club3090/helper.py shell-env --default-effort low)" || exit 1; eval "$$_eb"
    """,
}
for pid, body in E4_SCRIPTS.items():
    write(f"models/m/e1/patches/{pid}/install.sh", "#!/usr/bin/env bash\n")
    write(f"models/m/e1/compose/{pid}.yml", (
        "services:\n  svc:\n    image: img/e4:1\n    volumes:\n"
        "      - ../../../../scripts/lib/helper.py:/etc/club3090/helper.py:ro\n"
        f"      - ../patches/{pid}:/etc/club3090/{pid}:ro\n"
        "    entrypoint:\n      - bash\n      - -c\n      - |\n"
        + textwrap.indent(textwrap.dedent(body), "        ") + "      - --\n"))
write("models/m/e1/patches/p-overlay-bad/bar.py", "# overlay\n")
write("models/m/e1/compose/overlay-bad.yml", """
services:
  svc:
    image: img/e4:1
    volumes:
      - ../patches/p-overlay-bad/bar.py:/opt/app/bar.py:ro
    entrypoint: ["bash", "-c", "exec serve", "--"]
""")
write("models/m/e1/compose/plain.yml", """
services:
  svc:
    image: img/e1:1
    volumes:
      - ../patches/p-noprobe:/etc/club3090/p-noprobe:ro
    entrypoint: ["bash", "-c", "exec serve", "--"]
""")

PATCHES = """
patches:
  - id: p-bash
    load_bearing_when:
      - composes: [e1/a]
    delivery_mechanism: install_script
    delivery_spec: {script: models/m/e1/patches/p-bash/install.sh, mounted_at: /etc/club3090/p-bash, invoke: bash /etc/club3090/p-bash/install.sh}
  - id: p-apply
    load_bearing_when:
      - composes: [e1/dead, e1/a]
    delivery_mechanism: install_script
    delivery_spec: {script: models/m/e1/patches/p-apply/install.sh, mounted_at: /etc/club3090/p-apply, invoke: python3 /etc/club3090/p-apply/apply.py}
  - id: p-gpu
    load_bearing_when:
      - composes: [e1/gpu]
    delivery_mechanism: install_script
    delivery_spec: {script: models/m/e1/patches/p-gpu/install.sh, mounted_at: /etc/club3090/p-gpu, invoke: bash /etc/club3090/p-gpu/install.sh, needs_gpu: true}
  - id: p-sidecar
    load_bearing_when:
      - composes: [e1/a]
    delivery_mechanism: python_sidecar
    delivery_spec: {sidecar: models/m/e1/patches/p-sidecar/install.sh, mounted_at: /etc/club3090/p-sidecar}
    drift_guard:
      probe: |
        import target_mod
        print("[probe] ok")
  - id: p-overlay
    load_bearing_when:
      - composes: [e1/a]
    delivery_mechanism: site_package_overlay
    delivery_spec:
      overlay_files:
        - {src: models/m/e1/patches/p-overlay/bar.py, dest: /usr/local/lib/python3.12/dist-packages/vllm/foo/bar.py}
  - id: p-deprecated
    deprecated_on: "2026-01-01"
    load_bearing_when:
      - composes: [e1/a]
    delivery_mechanism: install_script
    delivery_spec: {script: models/m/e1/patches/p-deprecated/install.sh, mounted_at: /etc/club3090/p-deprecated, invoke: bash /etc/club3090/p-deprecated/install.sh}
  - id: p-other
    load_bearing_when:
      - composes: [e2/x]
    delivery_mechanism: install_script
    delivery_spec: {script: models/m/e1/patches/p-other/install.sh, mounted_at: /etc/club3090/p-other, invoke: bash /etc/club3090/p-other/install.sh}
  - id: p-deadslug
    load_bearing_when:
      - composes: [e1/dead]
    delivery_mechanism: install_script
    delivery_spec: {script: models/m/e1/patches/p-deadslug/install.sh, mounted_at: /etc/club3090/p-deadslug, invoke: bash /etc/club3090/p-deadslug/install.sh}
  - id: p-none
    load_bearing_when:
      - composes: [e1/a]
    delivery_mechanism: none
  - id: p-noprobe
    load_bearing_when:
      - composes: [e3/plain]
    delivery_mechanism: python_sidecar
    delivery_spec: {sidecar: models/m/e1/patches/p-noprobe/install.sh, mounted_at: /etc/club3090/p-noprobe}
"""
PATCHES += "".join(f"""
  - id: {pid}
    load_bearing_when:
      - composes: [e4/{pid}]
    delivery_mechanism: install_script
    delivery_spec: {{script: models/m/e1/patches/{pid}/install.sh, mounted_at: /etc/club3090/{pid}, invoke: bash /etc/club3090/{pid}/install.sh}}
""" for pid in E4_SCRIPTS) + """
  - id: p-overlay-bad
    load_bearing_when:
      - composes: [e4/overlay-bad]
    delivery_mechanism: site_package_overlay
    delivery_spec:
      overlay_files:
        - {src: models/m/e1/patches/p-overlay-bad/bar.py, dest: /opt/app/bar.py}
"""
write("scripts/lib/profiles/patches.yml", PATCHES)


def entry(slug, engine, status, compose):
    return (f"  {slug}:\n    engine: {engine}\n    status: {status}\n"
            f"    compose_path: models/m/e1/compose/{compose}\n")


write("scripts/lib/profiles/registry.yaml",
      "schema: 1\n\nentries:\n"
      + entry("e1/a", "e1", "experimental", "a.yml")
      + entry("e1/gpu", "e1", "caveats", "gpu.yml")
      + entry("e1/dead", "e1", "deprecated", "a.yml")
      + entry("e2/x", "e2", "production", "a.yml")
      + entry("e3/plain", "e3", "experimental", "plain.yml")
      + "".join(entry(f"e4/{pid}", "e4", "experimental", f"{pid}.yml") for pid in E4_SCRIPTS)
      + entry("e4/overlay-bad", "e4", "experimental", "overlay-bad.yml")
      + "\ndefaults: {}\n\nengine_preference: {}\n\nrecommended_default_models: []\n")

# ── the mocked docker ────────────────────────────────────────────────────────────────────────
write("bin/docker", r"""
#!/usr/bin/env bash
# Records each call (NUL-separated argv, one file per call); answers from $MOCK/out + $MOCK/rc.
n=$(find "$MOCK/calls" -type f | wc -l)
printf '%s\0' "$@" > "$MOCK/calls/$(printf '%04d' "$n")"
case "$1" in
  image)
    [[ -e "$MOCK/missing-image" ]] && { echo "Error: No such image: ${@: -1}" >&2; exit 1; }
    [[ -e "$MOCK/daemon-down" ]] && { echo "Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?" >&2; exit 1; }
    exit 0 ;;
  rm) [[ -e "$MOCK/rm-fails" ]] && { echo "Error response from daemon: permission denied" >&2; exit 1; }; exit 0 ;;
  volume) [[ "$2" == rm && -e "$MOCK/volrm-fails" ]] && { echo "Error: volume is in use" >&2; exit 1; }; exit 0 ;;
  run)
    id=""; name=""; prev=""
    for a in "$@"; do
      case "$prev" in --label) id="${a#c3-patchcheck.patch=}" ;; --name) name="$a" ;; esac
      prev="$a"
    done
    [[ "$name" == *-fill ]] && exit 0
    [[ -e "$MOCK/sleep/$id" ]] && exec sleep 30
    [[ -f "$MOCK/out/$id" ]] && cat "$MOCK/out/$id"
    [[ -f "$MOCK/err/$id" ]] && cat "$MOCK/err/$id" >&2
    [[ -f "$MOCK/rc/$id" ]] && exit "$(cat "$MOCK/rc/$id")"
    exit 0 ;;
  *) exit 0 ;;
esac
""", root=mock)
(mock / "bin/docker").chmod(0o755)


def reset(outs=None, errs=None, rcs=None, missing=False, flags=()):
    for d in ("calls", "out", "err", "rc", "sleep"):
        p = mock / d
        if p.exists():
            for f in p.iterdir():
                f.unlink()
        p.mkdir(parents=True, exist_ok=True)
    for k, v in (outs or {}).items():
        (mock / "out" / k).write_text(v, encoding="utf-8")
    for k, v in (errs or {}).items():
        (mock / "err" / k).write_text(v, encoding="utf-8")
    for k, v in (rcs or {}).items():
        (mock / "rc" / k).write_text(str(v), encoding="utf-8")
    for flag in ("missing-image", "daemon-down", "rm-fails", "volrm-fails"):
        (mock / flag).unlink(missing_ok=True)
    for flag in (*flags, *(["missing-image"] if missing else [])):
        (mock / flag).write_text("", encoding="utf-8")


def run(*args):
    env = dict(os.environ, PATH=f"{mock / 'bin'}:{os.environ['PATH']}", MOCK=str(mock),
               # the caller's shell: none of it may reach a container
               HF_TOKEN="leak-me-token", FOO="host-foo", BARE_PASSTHROUGH="host-bare",
               A_UNSET="host-a", REASONING_EFFORT="host-effort", ESTATE_GPUS="host-gpus")
    r = subprocess.run([sys.executable, str(SCRIPT), "--root", str(fx), *args],
                       capture_output=True, text=True, encoding="utf-8", env=env)
    calls = [f.read_bytes().decode("utf-8").split("\0")[:-1] for f in sorted((mock / "calls").iterdir())]
    return r, calls


def runs_for(calls, pid):
    return [c for c in calls if c[0] == "run" and f"c3-patchcheck.patch={pid}" in c
            and not any(a.endswith("-fill") for a in c)]


def opt_values(c, flag):
    return [c[i + 1] for i, a in enumerate(c[:-1]) if a == flag]


def script_of(c):
    return c[c.index("-c") + 1]


def row(out, pid):
    return next((ln for ln in out.splitlines() if ln.startswith(pid + " ")), "")


# ── 1. default GPU-free run ──────────────────────────────────────────────────────────────────
reset(outs={"p-bash": "noise\n[p-bash] applied\n", "p-apply": "[p-apply] already applied\n",
            "p-sidecar": "[probe] ok\n", "p-overlay": "imported: vllm.foo.bar\n"})
r, calls = run("e1")
out = r.stdout
check(r.returncode == 0, f"default run: exit {r.returncode}, want 0\n{out}\n{r.stderr}")
if not any(c[0] == "run" for c in calls):   # nothing below can be checked: say why, don't IndexError
    print(f"test-check-patches-on-image: FAILED: the default run started no container "
          f"(exit {r.returncode})\n{out}\n{r.stderr}", file=sys.stderr)
    sys.exit(1)
for pid in ("p-bash", "p-apply", "p-sidecar", "p-overlay"):
    check(len(runs_for(calls, pid)) == 1, f"{pid}: want exactly one container, got {len(runs_for(calls, pid))}")
    check(" PASS " in row(out, pid), f"{pid}: row should be PASS: {row(out, pid)!r}")
for pid in ("p-deprecated", "p-other", "p-deadslug", "p-none", "p-noprobe"):
    check(not runs_for(calls, pid) and not row(out, pid), f"{pid} must not be checked on e1")
check("e1/a " in row(out, "p-apply"), f"p-apply should name its first LIVE slug e1/a: {row(out, 'p-apply')!r}")
check("[p-bash] applied" in row(out, "p-bash"), "p-bash: the installer's last line should be in its row")
check("SKIPPED (needs GPU)" in row(out, "p-gpu"), f"p-gpu row: {row(out, 'p-gpu')!r}")
check(" PASS " not in row(out, "p-gpu"), "needs_gpu must never read PASS")
check(not runs_for(calls, "p-gpu"), "needs_gpu without --with-gpu must not start a container")
check("e1: 4 passed, 1 skipped (needs GPU), 0 failed" in out, f"summary line wrong:\n{out}")
check(not any(c[0] == "volume" for c in calls), "GPU-free run must not create volumes")

for c in (x for x in calls if x[0] == "run"):
    pid = next(a.split("=", 1)[1] for a in c if a.startswith("c3-patchcheck.patch="))
    for flag in ("--rm", "--pull", "--network", "--entrypoint"):
        check(flag in c, f"{pid}: {flag} missing from docker run")
    check(opt_values(c, "--pull") == ["never"], f"{pid}: --pull must be never")
    check(opt_values(c, "--network") == ["none"], f"{pid}: --network must be none")
    check("--gpus" not in c, f"{pid}: --gpus in a GPU-free run")
    envs = opt_values(c, "-e")
    check("NVIDIA_VISIBLE_DEVICES=void" in envs, f"{pid}: NVIDIA_VISIBLE_DEVICES=void missing: {envs}")
    check(not any(e.startswith("CUDA_VISIBLE_DEVICES") for e in envs), f"{pid}: CUDA_VISIBLE_DEVICES passed")
    check(not any(e.startswith("BARE_PASSTHROUGH") for e in envs), f"{pid}: a bare compose name was passed")
    check("FOO=foo-default" in envs and "NESTED=deep" in envs and "HUGGING_FACE_HUB_TOKEN=" in envs,
          f"{pid}: compose defaults not applied: {envs}")
    joined = "\n".join(c)
    for leak in ("leak-me-token", "host-foo", "host-bare", "host-a", "host-effort", "host-gpus"):
        check(leak not in joined, f"{pid}: caller's shell value {leak!r} reached the container")
    for v in opt_values(c, "-v"):
        tgt = v.split(":")[1]
        check(tgt.startswith("/etc/club3090/") or "dist-packages" in tgt,
              f"{pid}: mount outside /etc/club3090 or the overlay dest: {v}")
        check("huggingface" not in v and "torch_compile" not in v and "models-cache" not in v,
              f"{pid}: weights or cache mounted: {v}")
    check(opt_values(c, "--user") == ["0:1000"], f"{pid}: --user should be the compose's 0:1000")
    name = opt_values(c, "--name")[0]
    check(["rm", "-f", name] in calls, f"{pid}: container {name} not removed afterwards")

c = runs_for(calls, "p-bash")[0]
check(f"{fx}/models/m/e1/patches/p-bash:/etc/club3090/p-bash:ro" in opt_values(c, "-v"), "p-bash: own mount")
check(f"{fx}/scripts/lib/helper.py:/etc/club3090/helper.py:ro" in opt_values(c, "-v"), "p-bash: helper mount")
s = script_of(c).splitlines()
check(s[-1] == "bash /etc/club3090/p-bash/install.sh", f"p-bash: invoke not verbatim last: {s}")
check('_reff="low"' in s, f"p-bash: the prelude's shell variable assignment missing: {s}")
check('_eb="$(python3 /etc/club3090/helper.py shell-env --default-effort "$_reff")" || exit 1; eval "$_eb"' in s,
      f"p-bash: shell-env prelude missing or not de-$$-ed: {s}")
s = script_of(runs_for(calls, "p-apply")[0]).splitlines()
check(s[-1] == "python3 /etc/club3090/p-apply/apply.py", f"p-apply: python3 invoke not verbatim: {s}")
check(not any("p-bash/install.sh" in ln for ln in s), "p-apply: prelude must stop at its own invoke")
c = runs_for(calls, "p-sidecar")[0]
envs = opt_values(c, "-e")
check("PYTHONPATH=/etc/club3090/p-sidecar:" in envs, f"sidecar: compose PYTHONPATH missing: {envs}")
check(any(e.startswith("C3_PATCHCHECK_PROBE=import target_mod") for e in envs), "sidecar: probe not passed")
check(script_of(c).splitlines()[-1] == 'python3 -c "$C3_PATCHCHECK_PROBE"', "sidecar: probe not run")
c = runs_for(calls, "p-overlay")[0]
check(f"{fx}/models/m/e1/patches/p-overlay/bar.py:/usr/local/lib/python3.12/dist-packages/vllm/foo/bar.py:ro"
      in opt_values(c, "-v"), "overlay: src -> dest mount missing")
envs = dict(e.split("=", 1) for e in opt_values(c, "-e"))
check(json.loads(envs.get("C3_PATCHCHECK_OVERLAY", "[]"))
      == [["vllm.foo.bar", "/usr/local/lib/python3.12/dist-packages/vllm/foo/bar.py"]],
      f"overlay: module/dest pairs not passed: {envs.get('C3_PATCHCHECK_OVERLAY')!r}")
check(script_of(c).splitlines()[-1] == 'python3 -c "$C3_PATCHCHECK_PROBE"', "overlay: probe not run")
OVERLAY_PROBE = envs.get("C3_PATCHCHECK_PROBE", "")
check("import vllm" not in OVERLAY_PROBE, "overlay: a bare `import vllm` smoke is not the check")

# the generated overlay probe itself, run here: it passes only when the module comes FROM the dest
site = tmp / "py/site-packages"
for rel in ("c3fakepkg/__init__.py", "c3fakepkg/foo/__init__.py", "c3fakepkg/foo/bar.py"):
    write(rel, "", root=site)
stale = tmp / "py/stale/site-packages/c3fakepkg/foo/bar.py"    # docker creates a stale dest like this
write("bar.py", "", root=stale.parent)


def probe_run(dest):
    env = dict(os.environ, PYTHONPATH=str(site), PYTHONDONTWRITEBYTECODE="1",
               C3_PATCHCHECK_OVERLAY=json.dumps([["c3fakepkg.foo.bar", str(dest)]]))
    return subprocess.run([sys.executable, "-c", OVERLAY_PROBE], capture_output=True, text=True,
                          encoding="utf-8", env=env)


pr = probe_run(site / "c3fakepkg/foo/bar.py")
check(pr.returncode == 0 and "imported from the overlay: c3fakepkg.foo.bar" in pr.stdout,
      f"overlay probe should pass when the module is the dest: {pr.returncode} {pr.stdout!r} {pr.stderr!r}")
pr = probe_run(stale)
check(pr.returncode != 0 and str(stale) in pr.stderr and str(site / "c3fakepkg/foo/bar.py") in pr.stderr,
      f"overlay probe must FAIL naming both paths when the import misses the dest: {pr.returncode} {pr.stderr!r}")

# ── 2. an installer that fails ───────────────────────────────────────────────────────────────
reset(outs={"p-bash": "[p-bash] applied\n"},
      errs={"p-apply": "Traceback (most recent call last):\nAnchorError: anchor moved in serving.py\n"},
      rcs={"p-apply": 1, "p-sidecar": 1})
r, calls = run("e1")
check(r.returncode == 1, f"failing installer: exit {r.returncode}, want 1")
check("FAIL" in row(r.stdout, "p-apply") and "exit 1: AnchorError: anchor moved in serving.py" in row(r.stdout, "p-apply"),
      f"failing installer row: {row(r.stdout, 'p-apply')!r}")
check("FAIL" in row(r.stdout, "p-sidecar"), f"sidecar probe failure must FAIL: {row(r.stdout, 'p-sidecar')!r}")
check(" PASS " in row(r.stdout, "p-bash"), "one failure must not change the others' verdicts")
check("2 failed" in r.stdout, f"summary should count 2 failed:\n{r.stdout}")

# ── 3. --with-gpu ────────────────────────────────────────────────────────────────────────────
reset(outs={"p-gpu": "[fa2] installed\n"})
r, calls = run("e1", "--with-gpu")
check(r.returncode == 0, f"--with-gpu: exit {r.returncode}\n{r.stdout}\n{r.stderr}")
check(" PASS " in row(r.stdout, "p-gpu"), f"--with-gpu: p-gpu row: {row(r.stdout, 'p-gpu')!r}")
vc = [c for c in calls if c[:2] == ["volume", "create"]]
check(len(vc) == 1, f"--with-gpu: want one temp volume, got {vc}")
if vc:
    vol = vc[0][-1]
    check(opt_values(vc[0], "--label") == ["c3-patchcheck.patch=p-gpu"], f"--with-gpu: volume without its label: {vc[0]}")
    fills = [c for c in calls if c[0] == "run" and any(a.endswith("-fill") for a in c)]
    check(len(fills) == 1 and f"{vol}:/export" in opt_values(fills[0], "-v") and "kimg@sha256:feed" in fills[0]
          and opt_values(fills[0], "--pull") == ["never"] and opt_values(fills[0], "--network") == ["none"],
          f"--with-gpu: companion fill run wrong: {fills}")
    g = runs_for(calls, "p-gpu")
    check(len(g) == 1, "--with-gpu: p-gpu should run once")
    if g:
        check(opt_values(g[0], "--gpus") == ["all"], "--with-gpu: --gpus all missing")
        check(f"{vol}:/opt/kern:ro" in opt_values(g[0], "-v"), f"--with-gpu: kernels volume not mounted ro: {opt_values(g[0], '-v')}")
        envs = opt_values(g[0], "-e")
        check("ARTIFACT=abc123" in envs, f"--with-gpu: compose env missing: {envs}")
        check("NVIDIA_VISIBLE_DEVICES=void" not in envs, "--with-gpu: GPUs voided")
    check(["volume", "rm", "-f", vol] in calls, "--with-gpu: temp volume not removed")
    if g:
        check(calls.index(["volume", "rm", "-f", vol]) > calls.index(g[0]),
              "--with-gpu: volume removed before the p-gpu run")
for pid in ("p-bash", "p-apply"):
    check("--gpus" not in runs_for(calls, pid)[0], f"--with-gpu must give GPUs only to needs_gpu patches ({pid})")

# ── 4. edges ─────────────────────────────────────────────────────────────────────────────────
reset()
r, calls = run("e0")
check(r.returncode == 0 and "nothing to check" in r.stdout and not calls,
      f"0 code patches: exit {r.returncode}, calls {calls}, out {r.stdout!r}")
reset(missing=True)
r, calls = run("e1")
check(r.returncode == 3 and "not local" in r.stderr and not any(c[0] == "run" for c in calls),
      f"image not local: exit {r.returncode}, stderr {r.stderr!r}, calls {calls}")
check(not any(c[0] == "pull" for c in calls), "the image must never be pulled")
reset()
r, calls = run("e1", "img/other:2")
check(all("img/other:2" in c for c in calls if c[0] == "run") and any(c[0] == "run" for c in calls),
      "an explicit image ref must be the one run")
reset()
r, calls = run("e3")
check(r.returncode == 1 and "no drift_guard.probe" in row(r.stdout, "p-noprobe") and not runs_for(calls, "p-noprobe"),
      f"sidecar without a probe must FAIL without a container: {r.stdout!r}")
reset()
r, calls = run("--list-engines")
check(r.stdout.split() == ["e1", "img/e1:1", "e2", "img/e2:1", "e3", "img/e3:1", "e4", "img/e4:1"],
      f"--list-engines: {r.stdout!r}")
for bad in ("nope", "e"):   # a typo, or a prefix of a real id (`vllm` for `vllm-stable`)
    reset()
    r, calls = run(bad, "img/x:1")
    check(r.returncode == 2 and "unknown engine" in r.stderr and not calls,
          f"unknown engine {bad!r} with an explicit image: exit {r.returncode}, stderr {r.stderr!r}, calls {calls}")
reset(flags=("daemon-down",))
r, calls = run("e1")
check(r.returncode == 2 and "Cannot connect to the Docker daemon" in r.stderr and "not local" not in r.stderr
      and not any(c[0] == "run" for c in calls),
      f"a docker daemon error must not read as 'not local': exit {r.returncode}, stderr {r.stderr!r}")
reset(missing=True)
r, calls = run("e1")
check("No such image" in r.stderr or "not local" in r.stderr, f"not local: {r.stderr!r}")

# ── 5. prelude shapes (engine e4) ────────────────────────────────────────────────────────────
reset()
r, calls = run("e4")
out = r.stdout
check(r.returncode == 1, f"e4: exit {r.returncode}, want 1 (p-cmdassign, p-unset, p-overlay-bad fail)\n{out}")
s = script_of(runs_for(calls, "p-cont")[0]).splitlines() if runs_for(calls, "p-cont") else []
check(s[-1:] == ["bash /etc/club3090/p-cont/install.sh"], f"p-cont: invoke not last: {s}")
check(any('shell-env' in ln and '--default-effort "$_reff"' in ln and 'eval "$_eb"' in ln for ln in s),
      f"p-cont: the continued eval line was not joined into the prelude: {s}")
check('_reff="low"' in s, f"p-cont: the assignment the eval reads is missing: {s}")
check(" PASS " in row(out, "p-cont") and "⚠" not in row(out, "p-cont"),
      f"p-cont: a comment naming the invoke must not stop the prelude: {row(out, 'p-cont')!r}")
for pid, why in (("p-cmdassign", "not a plain"), ("p-unset", "no assignment")):
    check("FAIL" in row(out, pid) and why in row(out, pid) and not runs_for(calls, pid),
          f"{pid}: must FAIL ({why}) without a container: {row(out, pid)!r}")
check("some_command" not in "\n".join("\n".join(c) for c in calls), "an assignment carrying a command was run")
check(" PASS " in row(out, "p-noinvoke") and "⚠ invoke not found in e4/p-noinvoke" in row(out, "p-noinvoke"),
      f"p-noinvoke: the miss must be in the row: {row(out, 'p-noinvoke')!r}")
s = script_of(runs_for(calls, "p-noinvoke")[0]).splitlines() if runs_for(calls, "p-noinvoke") else []
check(any("eval" in ln for ln in s) and s[-1:] == ["bash /etc/club3090/p-noinvoke/install.sh"],
      f"p-noinvoke: helper eval + invoke expected: {s}")
check(" PASS " in row(out, "p-after") and "after this invoke" in row(out, "p-after"),
      f"p-after: the eval-after-invoke must be in the row: {row(out, 'p-after')!r}")
s = script_of(runs_for(calls, "p-after")[0]).splitlines() if runs_for(calls, "p-after") else []
check(not any("eval" in ln for ln in s), f"p-after: an eval after the invoke must not run first: {s}")
check("FAIL" in row(out, "p-overlay-bad") and "not a .py under site-/dist-packages" in row(out, "p-overlay-bad")
      and not runs_for(calls, "p-overlay-bad"), f"p-overlay-bad: {row(out, 'p-overlay-bad')!r}")
check("; 2 with a ⚠" in out, f"e4 summary should count 2 warnings:\n{out}")
check("⚠" in next((ln for ln in out.splitlines() if ln.strip().endswith("p-noinvoke  ⚠")), ""),
      "the progress line should flag the ⚠ too")

# ── 6. cleanup ───────────────────────────────────────────────────────────────────────────────
reset(flags=("rm-fails",))
r, calls = run("e3", "img/e3:1")   # p-noprobe fails before a container: nothing to clean, no warning
check("cleanup left" not in r.stderr, f"no container, no cleanup warning: {r.stderr!r}")
reset(flags=("rm-fails", "volrm-fails"))
r, calls = run("e1", "--with-gpu")
check("cleanup left container c3-patchcheck-" in r.stderr and "cleanup left volume c3-patchcheck-" in r.stderr,
      f"a container/volume cleanup could not remove must be named on stderr: {r.stderr!r}")
reset()
(mock / "sleep" / "p-gpu").write_text("", encoding="utf-8")
env = dict(os.environ, PATH=f"{mock / 'bin'}:{os.environ['PATH']}", MOCK=str(mock))
proc = subprocess.Popen([sys.executable, str(SCRIPT), "--root", str(fx), "e1", "--with-gpu"],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
deadline = time.time() + 20
while time.time() < deadline:
    seen = [f.read_bytes().decode("utf-8").split("\0")[:-1] for f in sorted((mock / "calls").iterdir())]
    if runs_for(seen, "p-gpu"):
        break
    time.sleep(0.1)
time.sleep(0.3)
proc.send_signal(signal.SIGTERM)
try:
    proc.communicate(timeout=20)
except subprocess.TimeoutExpired:
    proc.kill()
    proc.communicate()
calls = [f.read_bytes().decode("utf-8").split("\0")[:-1] for f in sorted((mock / "calls").iterdir())]
vols = [c[-1] for c in calls if c[:2] == ["volume", "create"]]
check(proc.returncode == 128 + signal.SIGTERM, f"SIGTERM: exit {proc.returncode}, want {128 + signal.SIGTERM}")
check(len(vols) == 1 and ["volume", "rm", "-f", vols[0]] in calls,
      f"SIGTERM mid-run must still remove the temp volume: {vols} / {[c for c in calls if c[0] == 'volume']}")

if errors:
    print("test-check-patches-on-image: FAILED", file=sys.stderr)
    for e in errors:
        print(f"  ✗ {e}", file=sys.stderr)
    sys.exit(1)
print("PASS test-check-patches-on-image")
PY
