#!/usr/bin/env python3
"""Run catalog_rules.py --network on the curated slugs and engines a change touches.

What a change touches, against its merge base with --base:
  * scripts/lib/profiles/registry.yaml   every live entry that is new or differs
  * models/**/compose/**.yml              every live slug whose compose_path it is
  * scripts/lib/profiles/models/<m>.yml   every live slug on that model (the weights map,
                                          where a typo'd hf_repo lives, is in this file)
  * scripts/lib/profiles/engines/<e>.yml  that engine (--engine); engines/_archived/ is
                                          skipped (retired, no live slug: its image may be gone)
Live = not `status: deprecated`. Deleted files select nothing.

For each target it runs `catalog_rules.py --slug <s> --network --json` (or --engine) and
fails if and only if the command exits non-zero, prints nothing or no JSON list, or any
`required` finding has `state == "fail"`. A required finding left UNCHECKED (HF 403 / 429 /
5xx, a registry timeout, no docker) is a warning: without --strict, catalog_rules.py exits 0
on its own findings, so this script is the gate. No PyYAML -> catalog_rules prints nothing
on stdout, and that is a failure here, not a pass.

  catalog_network_check.py --base <ref> [--head <ref>]    the CI job
  catalog_network_check.py --base <ref> --list            the targets only
  catalog_network_check.py --judge <rc> < output.json     one result (the unit test)

Exit: 0 nothing blocking (or nothing to check) · 1 a target failed · 2 usage / git error.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - the CI job installs it
    yaml = None

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = "scripts/lib/profiles/registry.yaml"
MODEL_GLOB = "scripts/lib/profiles/models/*.yml"
ENGINE_GLOB = "scripts/lib/profiles/engines/*.yml"
# fnmatch's `*` crosses `/`, so ENGINE_GLOB matches this one too: checked first
ARCHIVED_ENGINE_GLOB = "scripts/lib/profiles/engines/_archived/*.yml"
COMPOSE_RE = re.compile(r"^models/.+/compose/.+\.ya?ml$")
CHECKER = "scripts/lib/profiles/catalog_rules.py"
KNOWN_STATES = ("pass", "fail", "unchecked")
KNOWN_LEVELS = ("required", "advisory")
# A pin bump touches every slug on its engine (35 for Maya). Each check is one process with
# an HF call and an anonymous manifest lookup (~6 s), so a few run at once.
WORKERS = int(os.environ.get("CATALOG_CHECK_WORKERS") or 6)


class GitError(Exception):
    pass


def git(root: Path, *args: str) -> str:
    out = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True,
                         encoding="utf-8", check=False)
    if out.returncode != 0:
        raise GitError(f"git {' '.join(args)}: {out.stderr.strip()}")
    return out.stdout


def judge(rc: int, stdout: str) -> tuple[bool, list[str]]:
    """(blocking?, report lines) for one catalog_rules.py --json run."""
    if rc != 0:
        return True, [f"catalog_rules.py exited {rc}"]
    if not stdout.strip():
        return True, ["catalog_rules.py printed nothing (no PyYAML? a crash?): nothing was checked"]
    try:
        findings = json.loads(stdout)
    except ValueError as exc:
        return True, [f"catalog_rules.py did not print JSON: {exc}"]
    if not isinstance(findings, list) or not findings:
        return True, ["catalog_rules.py printed no findings list: nothing was checked"]
    if not all(isinstance(f, dict) and {"rule", "level", "state"} <= set(f) for f in findings):
        return True, ["catalog_rules.py printed findings without rule/level/state"]
    lines, blocking = [], False
    for f in findings:
        if f["state"] not in KNOWN_STATES or f["level"] not in KNOWN_LEVELS:
            blocking = True  # a state this gate doesn't know is never read as a pass
            lines.append(f"FAIL {f['rule']}: unknown level/state {f['level']!r}/{f['state']!r}")
            continue
        if f["level"] != "required":
            continue
        if f["state"] == "fail":
            blocking = True
            lines.append(f"FAIL {f['rule']}: {f.get('message', '')}")
        elif f["state"] == "unchecked":
            lines.append(f"warn {f['rule']} unchecked: {f.get('message', '')}")
    if not blocking:
        lines.insert(0, f"ok ({len(findings)} findings, no required failure)")
    return blocking, lines


def _yaml_at(root: Path, rev: str | None, path: str):
    text = (git(root, "show", f"{rev}:{path}") if rev else (root / path).read_text(encoding="utf-8"))
    return yaml.safe_load(text) or {}


def targets(root: Path, base: str, head: str) -> tuple[list[str], list[str], list[str]]:
    """(slugs, engines, notes) for the change base..head."""
    rows = git(root, "diff", "--name-status", "--no-renames", base, head).splitlines()
    changed = {}
    for row in rows:
        status, _, path = row.partition("\t")
        changed[path] = status
    live_paths = [p for p, s in changed.items() if not s.startswith("D")]
    entries = (_yaml_at(root, head, REGISTRY).get("entries") or {})
    entries = {slug: (e or {}) for slug, e in entries.items()}
    live = {slug: e for slug, e in entries.items() if e.get("status") != "deprecated"}
    slugs: dict[str, str] = {}
    notes: list[str] = []

    if REGISTRY in live_paths:
        try:
            before = _yaml_at(root, base, REGISTRY).get("entries") or {}
        except GitError:
            before = {}
        for slug, e in live.items():
            if before.get(slug) != e:
                slugs.setdefault(slug, "registry entry new or changed")
        for slug, e in entries.items():
            if slug in live:
                continue
            if before.get(slug) != e:
                notes.append(f"{slug}: deprecated, not checked")
    for path in live_paths:
        if COMPOSE_RE.match(path):
            hit = [s for s, e in live.items() if e.get("compose_path") == path]
            for s in hit:
                slugs.setdefault(s, f"compose {path} changed")
            if not hit:
                notes.append(f"{path}: no live slug uses this compose")
        elif fnmatch.fnmatch(path, MODEL_GLOB):
            model = (_yaml_at(root, head, path) or {}).get("id") or Path(path).stem
            hit = [s for s, e in live.items() if e.get("model") == model]
            for s in hit:
                slugs.setdefault(s, f"model profile {model} changed")
            if not hit:
                notes.append(f"{path}: no live slug runs model {model}")
    archived = [p for p in live_paths if fnmatch.fnmatch(p, ARCHIVED_ENGINE_GLOB)]
    notes += [f"{p}: archived engine, not checked" for p in archived]
    engines = sorted({str((_yaml_at(root, head, p) or {}).get("id") or Path(p).stem)
                      for p in live_paths if fnmatch.fnmatch(p, ENGINE_GLOB) and p not in archived})
    return sorted(slugs), engines, notes


def check_one(root: Path, kind: str, ident: str) -> tuple[bool, list[str]]:
    try:
        out = subprocess.run([sys.executable, CHECKER, f"--{kind}", ident, "--network", "--json"],
                             cwd=root, capture_output=True, text=True, encoding="utf-8",
                             timeout=900, check=False)
    except subprocess.TimeoutExpired:
        return True, ["catalog_rules.py did not finish in 900 s"]
    blocking, lines = judge(out.returncode, out.stdout)
    if blocking and out.stderr.strip():
        lines.append("stderr: " + out.stderr.strip()[-800:])
    return blocking, lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--list", action="store_true", help="print the targets and stop")
    ap.add_argument("--judge", type=int, metavar="RC", help="judge one result read from stdin")
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args(argv)
    if args.judge is not None:
        blocking, lines = judge(args.judge, sys.stdin.read())
        print("\n".join(lines))
        return 1 if blocking else 0
    if not args.base:
        ap.error("--base is required (or --judge)")
    if yaml is None:
        print("catalog-network-check: needs PyYAML (pip install pyyaml)", file=sys.stderr)
        return 2
    root = Path(args.root).resolve()
    try:
        head = git(root, "rev-parse", "--verify", f"{args.head}^{{commit}}").strip()
        base = git(root, "merge-base", args.base, head).strip()
        slugs, engines, notes = targets(root, base, head)
    except GitError as exc:
        print(f"catalog-network-check: ERROR: {exc}", file=sys.stderr)
        return 2
    for n in notes:
        print(f"  note: {n}")
    if not slugs and not engines:
        print("catalog-network-check: no catalog changes (no live slug, model profile, compose or "
              "engine profile changed)")
        return 0
    print(f"catalog-network-check: {len(slugs)} slug(s), {len(engines)} engine(s) changed since {base[:10]}")
    if args.list:
        for s in slugs:
            print(f"slug\t{s}")
        for e in engines:
            print(f"engine\t{e}")
        return 0
    failed = []
    todo = [("slug", s) for s in slugs] + [("engine", e) for e in engines]
    with ThreadPoolExecutor(max_workers=max(1, WORKERS)) as pool:
        results = list(pool.map(lambda t: check_one(root, *t), todo))
    for (kind, ident), (blocking, lines) in zip(todo, results):
        print(f"== {kind} {ident}: {'FAIL' if blocking else 'ok'}")
        for line in lines:
            print(f"   {line}")
        if blocking:
            failed.append(f"{kind} {ident}")
    if failed:
        print(f"catalog-network-check: {len(failed)} failed: {', '.join(failed)}")
        return 1
    print("catalog-network-check: every changed target passes its required rules "
          "(unchecked ones are warnings above)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
