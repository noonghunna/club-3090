"""Lineage vs pin: what a stock or patched engine's `lineage:` must say for the pin it carries.

A stock engine IS upstream's release image and a patched one is that image plus our mounts
(docs/ADDING_ENGINES.md, "CONTRACT — engine lineage"), so `lineage.base_version` is a fact
read off the pin, not a separate claim. A pin bump that moves `install.spec` and leaves
lineage behind is drift: vllm-stable's lineage lagged its pin by two releases before this
module existed. Both sides read the rule from here, so they can't disagree:

  test-engine-lineage.sh   holds every curated stock/patched profile to `check()`
  engine-pin-bump.sh       writes lineage on a release-tag bump (`set_lineage`), resolving
                           source_ref with `git ls-remote` (`resolve_source_ref`)

What `check()` compares, by the shape of `install.spec` (made-up versions):

  repo:v9.8.7 (docker tag)     base_version == "9.8.7" (no leading v; a `-<flavour>` suffix
  name==9.8.7 (pip)              such as -cu130 is a build flavour, not the version), and
                                 source_ref is a full 40-hex commit, never null (a pip pin
                                 may name its release's own git tag instead: v9.8.7)
  a digest pin (sha256:...)    the digest names no version, so the `# pin-current:` line
                                 must: base_version == its `build <id>` field, and
                                 source_ref is a full 40-hex commit its `commit <sha>`
                                 field is a prefix of
  anything else (nightly-<sha>,  base_version is null or the tag/specifier itself
    a named tag, a pip range)

source_ref is the commit the image was built from: its org.opencontainers.image.revision
label where it has one. That is not always the release tag's commit (one vLLM release image
was built from the tag commit's parent), so `check()` does not compare a tag pin's source_ref
with the tag, and engine-pin-bump.sh's tag lookup is an approximation it asks a human to
cross-check against the label. When the lookup can't run, the bump writes source_ref: null,
which `check()` refuses, so a skipped hand step stays red.

Standard library only: engine-pin-bump.sh loads this without PyYAML, from a text profile.
"""
from __future__ import annotations

import os
import re
import subprocess
from typing import Optional

# The relations whose base_version IS the pin. derivative / fork / new carry their own build.
RELATIONS = ("stock", "patched")

# v9.8.7 · 9.8.7 · v9.8.7rc1 · 9.8.7.post1 · v9.8.7-cu130 (flavour cu130)
_RELEASE = re.compile(r"v?(?P<ver>\d+\.\d+\.\d+(?:rc\d+|\.post\d+|\.dev\d+)?)"
                      r"(?P<flavour>-[A-Za-z0-9][A-Za-z0-9._]*)?")
_SHA40 = re.compile(r"[0-9a-f]{40}")
_SHORT_SHA = re.compile(r"[0-9a-f]{7,40}")
_PIN_CURRENT = re.compile(r"^\s*# pin-current: (.+)$", re.M)
# The git transports a lineage source may use: public URLs, and a local path (test fixtures).
# Never ext:: (it runs a command) or ssh (it can stop to ask about a host key).
_GIT_PROTOCOLS = "https:http:git:file"


def release_version(tag: str) -> Optional[str]:
    """'v9.8.7' -> '9.8.7', 'v9.8.7-cu130' -> '9.8.7'; None for a non-release tag."""
    m = _RELEASE.fullmatch(tag or "")
    return m.group("ver") if m else None


def pin_of(install: dict) -> tuple[str, str]:
    """(kind, token) for an install block: ('digest', 'sha256:…'), ('tag', 'v9.8.7'),
    ('pip', '==9.8.7' / '>=9.8.0rc0,<9.8.0'), or ('none', '') when there is no spec."""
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


def _field(fields: list[str], key: str) -> Optional[str]:
    """The value of the `<key> <value>` field (backticks dropped), '' when the key has no value."""
    for f in fields:
        words = f.split()
        if words and words[0] == key:
            return words[1].strip("`") if len(words) > 1 else ""
    return None


def _norm_commit(value: str) -> str:
    """`1715275AB…` / 1715275ab... -> 1715275ab: the commit field as a lowercase hex prefix."""
    v = value.strip().strip("`")
    for tail in ("…", "..."):
        if v.endswith(tail):
            v = v[: -len(tail)]
    return v.lower()


def check(lineage: dict, install: dict, text: str) -> tuple[str, list[str]]:
    """(how, problems) for one profile. `how` says which rule was applied and to what, so a run
    can show what it checked; `problems` is empty when lineage agrees with the pin. Only stock
    and patched engines are held to it: the caller filters on RELATIONS."""
    bv = (lineage or {}).get("base_version")
    ref = (lineage or {}).get("source_ref")
    kind, tok = pin_of(install)
    if kind == "digest":
        fields = pin_current_fields(text)
        if not fields:
            return "digest, no # pin-current: line", [
                "digest-pinned, but there is no `# pin-current:` line saying which build the digest is: "
                "add one with `build <id>` and `commit <sha>` fields"]
        build, commit = _field(fields, "build"), _field(fields, "commit")
        problems = []
        if not build:
            problems.append("digest-pinned, but the `# pin-current:` line has no `build <id>` field: add one "
                            "naming the build the digest is (base_version must equal it)")
        elif bv != build:
            problems.append(f"lineage.base_version is {bv!r}, but the `# pin-current:` line pins build {build!r} "
                            f"— a pin bump left lineage behind")
        c = _norm_commit(commit or "")
        if commit is None:
            problems.append("digest-pinned, but the `# pin-current:` line has no `commit <sha>` field: add the "
                            "commit the image was built from (source_ref must start with it)")
        elif not _SHORT_SHA.fullmatch(c):
            problems.append(f"the `# pin-current:` line's commit field {commit!r} is not a hex sha: write it as "
                            f"`commit <7 to 40 hex characters>`")
        elif not str(ref or "").lower().startswith(c):
            problems.append(f"lineage.source_ref is {ref!r}, but the `# pin-current:` line pins commit {c} "
                            f"— a pin bump left lineage behind")
        if ref is not None and not _SHA40.fullmatch(str(ref)):
            problems.append(f"lineage.source_ref {ref!r} is not a full 40-character commit sha (the "
                            f"`# pin-current:` commit field may be a prefix; source_ref may not)")
        how = f"digest, pin-current build {build}" + (f" (commit {c})" if commit is not None else "")
        return how, problems
    ver = release_version(tok[2:]) if kind == "pip" and tok.startswith("==") else \
        release_version(tok) if kind == "tag" else None
    if ver is not None:
        problems = []
        if bv != ver:
            problems.append(f"lineage.base_version is {bv!r}, but install.spec pins {tok} (base_version {ver!r}) "
                            f"— a pin bump left lineage behind; set base_version, and source_ref to the commit "
                            f"the image was built from")
        # a pip release may name its own git tag (pip installs a version, not an image);
        # an image's source_ref is the commit it was built from, always a full sha
        tags = git_tag_names(tok[2:]) if kind == "pip" else []
        if ref is None:
            problems.append("lineage.source_ref is null: a stock or patched engine on a release pin names the "
                            "commit its image was built from (the image's org.opencontainers.image.revision "
                            "label; engine-pin-bump.sh leaves it null when it could not resolve the tag)")
        elif not (_SHA40.fullmatch(str(ref)) or ref in tags):
            problems.append(f"lineage.source_ref {ref!r} is not a full 40-character commit sha"
                            + (f" or this release's tag ({' / '.join(tags)})" if tags else ""))
        return f"{kind} {tok} -> base_version {ver}, source_ref not null", problems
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


# `  key: <value>  # comment`: the value is a quoted string or anything up to the comment
_KEY_LINE = r"(?P<lead>  {key}:)[ \t]*(?P<val>\"(?:[^\"\\]|\\.)*\"|'(?:[^']|'')*'|[^#\n]*?)(?P<comment>[ \t]+#.*)?$"


KEEP = object()   # set_lineage: leave this key as it is


def set_lineage(text: str, base_version, source_ref) -> tuple[str, int]:
    """Rewrite `base_version` and `source_ref` inside the lineage block, keeping any trailing
    comment. Versions and commits are written quoted (the loader refuses an unquoted version);
    None writes a bare `null` (test-engine-lineage then refuses a release pin until someone sets
    it); KEEP leaves that key alone. Returns (text, lines changed). Raises ValueError unless each
    key written appears exactly once in the block."""
    lines = text.splitlines(keepends=True)
    block = _lineage_lines(lines)
    changed = 0
    for key, value in (("base_version", base_version), ("source_ref", source_ref)):
        if value is KEEP:
            continue
        hits = [i for i in block if re.match(rf"  {key}:", lines[i])]
        if len(hits) != 1:
            raise ValueError(f"expected exactly one `{key}:` line under `lineage:`, found {len(hits)}")
        i = hits[0]
        eol = "\n" if lines[i].endswith("\n") else ""
        m = re.match(_KEY_LINE.format(key=key), lines[i].rstrip("\n"))
        comment = (m.group("comment") or "") if m else ""
        rendered = "null" if value is None else f'"{value}"'
        new = f"  {key}: {rendered}{comment}{eol}"
        if new != lines[i]:
            lines[i] = new
            changed += 1
    return "".join(lines), changed


# ── source_ref from the release's git tag ────────────────────────────────────────────────

def git_tag_names(tag: str) -> list[str]:
    """The git tags an image tag can come from: itself without a build flavour, then the
    v / no-v spelling. 'v9.8.7-cu130' -> ['v9.8.7', '9.8.7']."""
    m = _RELEASE.fullmatch(tag or "")
    if not m:
        return [tag]
    bare = tag[: m.start("flavour")] if m.group("flavour") else tag
    other = bare[1:] if bare.startswith("v") else "v" + bare
    return [bare, other]


def refused_source(source: Optional[str]) -> bool:
    """A lineage.source git would read as an option (or no source at all): never passed to git."""
    return not source or source.startswith("-")


def resolve_source_ref(source: str, tag: str, timeout: int = 60) -> tuple[Optional[str], str]:
    """(commit, how) for the release `tag` at the git repo `source`, via `git ls-remote`
    (no GitHub API: no auth, no rate limit). An annotated tag's peeled `^{}` commit wins over
    the tag object; a lightweight tag is the commit. (None, why) when it can't be resolved.

    `source` comes from a profile, so it is data, never an option: one starting with `-` is
    refused outright, and `--` ends git's options anyway (a source of
    `--upload-pack=<command>` would otherwise run the command, even under --check)."""
    if refused_source(source):
        return None, f"refusing lineage.source {source!r}: a git repository location can't start with '-'"
    names = git_tag_names(tag)
    patterns = [p for n in names for p in (f"refs/tags/{n}^{{}}", f"refs/tags/{n}")]
    env = dict(os.environ,
               GIT_TERMINAL_PROMPT="0",               # a typo'd URL must fail, not ask for a password
               GIT_ALLOW_PROTOCOL=_GIT_PROTOCOLS,
               LC_ALL="C")                            # git's own messages in plain ASCII
    try:
        p = subprocess.run(["git", "ls-remote", "--", source, *patterns], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout, env=env, check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, f"git ls-remote {source} failed: {e}"
    if p.returncode != 0:
        err = " | ".join(p.stderr.strip().splitlines()[-5:])[-600:] or "no output"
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
