"""Lineage vs pin: what a stock or patched engine's `lineage:` must say for the pin it carries.

A stock engine IS upstream's release image and a patched one is that image plus our mounts
(docs/ADDING_ENGINES.md, "CONTRACT — engine lineage"), so `lineage.base_version` is a fact
read off the pin, not a separate claim. A pin bump that moves `install.spec` and leaves
`base_version` behind is drift: vllm-stable sat at 0.32.0 / 5df63a72 on a v0.34.0 pin for two
bumps. Both sides read the rule from here, so they can't disagree:

  test-engine-lineage.sh   holds every curated stock/patched profile to `check()`
  engine-pin-bump.sh       writes `base_version` on a release-tag bump (`set_lineage`) and
                           resolves `source_ref` with `git ls-remote` (`resolve_source_ref`)

What `check()` compares, by the shape of `install.spec`:

  repo:vX.Y.Z (docker tag)      base_version == "X.Y.Z" (no leading v; a `-<flavour>`
  name==X.Y.Z (pip)               suffix such as -cu130 is a build flavour, not the version)
  repo@sha256:... (digest)      the digest says nothing, so the `# pin-current:` line does:
                                base_version == its `build <id>` field (else its leading
                                release version), and a `commit <sha>` field there must be a
                                prefix of source_ref
  anything else (nightly-<sha>, base_version is null or the tag/specifier itself
    gemma4-unified, a pip range)

`source_ref` of a tag-pinned engine is NOT checked here: it is "the exact source the image was
built from", which only the network can confirm, and it need not be the git tag's commit
(vllm/vllm-openai:v0.22.0's org.opencontainers.image.revision is 799c3afa, the parent of the
v0.22.0 tag commit 0b3ba88f).

Standard library only: engine-pin-bump.sh loads this without PyYAML, from a text profile.
"""
from __future__ import annotations

import os
import re
import subprocess
from typing import Optional

# The relations whose base_version IS the pin. derivative / fork / new carry their own build.
RELATIONS = ("stock", "patched")

# v0.34.0 · 0.5.23 · v0.35.0rc1 · 0.5.10.post1 · v0.5.24-cu130 (flavour cu130)
_RELEASE = re.compile(r"v?(?P<ver>\d+\.\d+\.\d+(?:rc\d+|\.post\d+|\.dev\d+)?)"
                      r"(?P<flavour>-[A-Za-z0-9][A-Za-z0-9._]*)?")
_SHA40 = re.compile(r"[0-9a-f]{40}")
_PIN_CURRENT = re.compile(r"^\s*# pin-current: (.+)$", re.M)


def release_version(tag: str) -> Optional[str]:
    """'v0.34.0' -> '0.34.0', 'v0.5.24-cu130' -> '0.5.24'; None for a non-release tag."""
    m = _RELEASE.fullmatch(tag or "")
    return m.group("ver") if m else None


def pin_of(install: dict) -> tuple[str, str]:
    """(kind, token) for an install block: ('digest', 'sha256:…'), ('tag', 'v0.34.0'),
    ('pip', '==0.20.2' / '>=0.21.0rc0,<0.21.0'), or ('none', '') when there is no spec."""
    spec = str((install or {}).get("spec") or "").strip()
    if not spec:
        return "none", ""
    if (install or {}).get("method") == "pip":
        m = re.match(r"[A-Za-z0-9._-]+(?:\[[^\]]*\])?\s*(.*)$", spec)
        return "pip", (m.group(1) if m else spec).strip()
    if "@" in spec:
        return "digest", spec.split("@", 1)[1]
    last = spec.rsplit("/", 1)[-1]
    return ("tag", last.rsplit(":", 1)[1]) if ":" in last else ("tag", "latest")


def pin_current_fields(text: str) -> Optional[list[str]]:
    """The ` · `-separated fields of the profile's `# pin-current:` line, or None."""
    m = _PIN_CURRENT.search(text or "")
    return [f.strip() for f in m.group(1).split(" · ")] if m else None


def check(lineage: dict, install: dict, text: str) -> tuple[str, list[str]]:
    """(how, problems) for one profile. `how` says what was compared, so a run can show it
    checked something; `problems` is empty when lineage agrees with the pin. Only stock and
    patched engines are held to it: the caller filters on RELATIONS."""
    bv = (lineage or {}).get("base_version")
    kind, tok = pin_of(install)
    if kind == "digest":
        fields = pin_current_fields(text)
        if not fields:
            return "digest, no # pin-current: line", [
                "digest-pinned, but there is no `# pin-current:` line saying which build the digest is "
                "(base_version is checked against its `build <id>` field)"]
        build = next((f.split(None, 1)[1] for f in fields if f.startswith("build ") and len(f.split()) > 1), None)
        want = build or release_version(fields[0].split()[0] if fields[0] else "")
        commit = next((f.split()[1] for f in fields if f.startswith("commit ") and len(f.split()) > 1), None)
        how = f"digest, pin-current build {want}" + (f" (commit {commit})" if commit else "")
        problems = []
        if want is None:
            problems.append("digest-pinned, but the `# pin-current:` line has no `build <id>` field and does "
                            "not start with a release version, so nothing says which build it is")
        elif bv != want:
            problems.append(f"lineage.base_version is {bv!r}, but the `# pin-current:` line pins build {want!r} "
                            f"— a pin bump left lineage behind")
        if commit:
            ref = str((lineage or {}).get("source_ref") or "")
            if not ref.startswith(commit):
                problems.append(f"lineage.source_ref is {ref or None!r}, but the `# pin-current:` line pins "
                                f"commit {commit} — a pin bump left lineage behind")
        return how, problems
    ver = release_version(tok.lstrip("=")) if kind == "pip" and tok.startswith("==") else \
        release_version(tok) if kind == "tag" else None
    if ver is not None:
        problems = [] if bv == ver else [
            f"lineage.base_version is {bv!r}, but install.spec pins {tok} (base_version {ver!r}) "
            f"— a pin bump left lineage behind; set base_version, and source_ref to the commit the "
            f"image was built from"]
        return f"{kind} {tok} -> base_version {ver}", problems
    # Not a release: nightly-<sha>, a named tag, a pip range. Nothing to derive, so the
    # version is either unclaimed (null) or the pin itself, never a stale release number.
    problems = [] if bv is None or bv == tok else [
        f"lineage.base_version is {bv!r}, but install.spec's {kind} {tok!r} is not a release, "
        f"so base_version must be null or {tok!r}"]
    return f"{kind} {tok or '-'} (not a release) -> base_version null or the pin itself", problems


# ── text editing (engine-pin-bump.sh: no YAML library, keep comments and layout) ──────────

def _scalar(raw: str) -> Optional[str]:
    v = raw.strip()
    if v[:1] in ("'", '"'):
        q = v[0]
        end = v.find(q, 1)
        return v[1:end] if end > 0 else v[1:]
    v = re.sub(r"\s+#.*$", "", v).strip()
    return None if v in ("", "null", "~", "Null", "NULL") else v


def _lineage_lines(lines: list[str]) -> range:
    """Indices of the lines inside the top-level `lineage:` block (empty range when absent)."""
    start = next((i for i, l in enumerate(lines) if re.match(r"lineage:\s*(#.*)?$", l.rstrip("\n"))), None)
    if start is None:
        return range(0)
    end = start + 1
    while end < len(lines) and (lines[end].startswith((" ", "\t")) or not lines[end].strip()):
        end += 1
    return range(start + 1, end)


def lineage_scalars(text: str) -> dict:
    """The lineage block's top-level scalar keys ({} when the profile has no `lineage:`)."""
    lines = text.splitlines(keepends=True)
    out = {}
    for i in _lineage_lines(lines):
        m = re.match(r"  ([a-z_]+):(.*)$", lines[i].rstrip("\n"))
        if m and m.group(1) != "chain":
            out[m.group(1)] = _scalar(m.group(2))
    return out


def set_lineage(text: str, base_version: str, source_ref: Optional[str] = None) -> tuple[str, int]:
    """Rewrite `base_version` (and `source_ref` when given) inside the lineage block, quoted
    (the loader refuses an unquoted version). Returns (text, lines changed). Raises
    ValueError unless each key appears exactly once in the block."""
    lines = text.splitlines(keepends=True)
    block = _lineage_lines(lines)
    changed = 0
    for key, value in (("base_version", base_version), ("source_ref", source_ref)):
        if value is None:
            continue
        hits = [i for i in block if re.match(rf"  {key}:", lines[i])]
        if len(hits) != 1:
            raise ValueError(f"expected exactly one `{key}:` line under `lineage:`, found {len(hits)}")
        i = hits[0]
        eol = "\n" if lines[i].endswith("\n") else ""
        new = f'  {key}: "{value}"{eol}'
        if new != lines[i]:
            lines[i] = new
            changed += 1
    return "".join(lines), changed


# ── source_ref from the release's git tag ────────────────────────────────────────────────

def git_tag_names(tag: str) -> list[str]:
    """The git tags an image tag can come from: itself without a build flavour, then the
    v / no-v spelling. 'v0.5.24-cu130' -> ['v0.5.24', '0.5.24']."""
    m = _RELEASE.fullmatch(tag or "")
    if not m:
        return [tag]
    bare = tag[: m.start("flavour")] if m.group("flavour") else tag
    other = bare[1:] if bare.startswith("v") else "v" + bare
    return [bare, other]


def resolve_source_ref(source: str, tag: str, timeout: int = 60) -> tuple[Optional[str], str]:
    """(commit, how) for the release `tag` at the git repo `source`, via `git ls-remote`
    (no GitHub API: no auth, no rate limit). An annotated tag's peeled `^{}` commit wins over
    the tag object; a lightweight tag is the commit. (None, why) when it can't be resolved."""
    names = git_tag_names(tag)
    patterns = [p for n in names for p in (f"refs/tags/{n}^{{}}", f"refs/tags/{n}")]
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")   # a typo'd URL must fail, not ask for a password
    try:
        p = subprocess.run(["git", "ls-remote", source, *patterns], capture_output=True, text=True,
                           encoding="utf-8", timeout=timeout, env=env, check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, f"git ls-remote {source} failed: {e}"
    if p.returncode != 0:
        err = (p.stderr.strip().splitlines() or ["no output"])[-1]
        return None, f"git ls-remote {source} exited {p.returncode}: {err}"
    refs = {}
    for line in p.stdout.splitlines():
        sha, _, ref = line.partition("\t")
        if _SHA40.fullmatch(sha.strip()):
            refs[ref.strip()] = sha.strip()
    for n in names:
        for ref in (f"refs/tags/{n}^{{}}", f"refs/tags/{n}"):
            if ref in refs:
                return refs[ref], f"git tag {n} at {source}" + (" (peeled)" if ref.endswith("^{}") else "")
    return None, f"no tag {' or '.join(names)} at {source}"
