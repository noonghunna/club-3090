#!/usr/bin/env bash
# c3-test-tier: catalog
# test-glimmer15-gguf-template — the vendored Muse-Glimmer 1.5 chat template is the GGUF's own template plus one block
# that folds the effort names, and the llama.cpp compose serves it.
#
# The GGUF's template ignores thinking off (the request runs at xhigh, the slowest level) and raises on none, minimal
# and max, which clients send (models/muse-glimmer-1.5-30b/llama-cpp/patches/glimmer15-gguf-reasoning-effort-template/
# PROVENANCE.md). Four checks, as in test-qwen38-gguf-template:
#   1. with the block removed, the file hashes to the recorded GGUF template;
#   2. the folds render as low / xhigh, the four levels differ, an unknown name still raises (needs jinja2);
#   3. every compose that mounts the file selects it with --chat-template-file;
#   4. when MODEL_DIR is exported and the GGUF is there, its embedded template still hashes to the recorded one.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

python3 - "$ROOT" <<'PY'
import hashlib, os, pathlib, re, sys

root = pathlib.Path(sys.argv[1])
rel = ("models/muse-glimmer-1.5-30b/llama-cpp/patches/glimmer15-gguf-reasoning-effort-template/"
       "chat_template.jinja")
# sha256 of tokenizer.chat_template in Muse-Glimmer-1.5-30B-Q8_0.gguf (unsloth/Muse-Glimmer-1.5-30B-GGUF, read
# 2026-12-26). Change it only together with a re-vendor.
GGUF_TEMPLATE_SHA256 = "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3"
fails, notes = [], []


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


vendored = (root / rel).read_bytes().decode("utf-8")

# 1. exactly one club-3090 block, and nothing else differs from the GGUF's template
block = re.compile(r"\{#- club-3090 PATCH:.*?-#\}\n\{%- if \(enable_thinking is defined.*?\n\{%- endif -%\}\n", re.S)
found = block.findall(vendored)
if len(found) != 1:
    fails.append(f"expected exactly one club-3090 block, found {len(found)}")
elif sha(block.sub("", vendored)) != GGUF_TEMPLATE_SHA256:
    fails.append("with the block removed, the file no longer hashes to the GGUF's template: something else changed")

# 2. the folds render as their real levels
try:
    import json
    import jinja2
    from jinja2.sandbox import ImmutableSandboxedEnvironment
except ImportError:
    notes.append("render checks skipped (no jinja2)")
else:
    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    # {% generation %} … {% endgeneration %} is a Hugging Face training mark that stock jinja2 doesn't know.
    source = re.sub(r"\{%(-?)\s*generation\s*(-?)%\}", r"{%\1 if true \2%}", vendored)
    tpl = env.from_string(re.sub(r"\{%(-?)\s*endgeneration\s*(-?)%\}", r"{%\1 endif \2%}", source))

    def render(**kw):
        try:
            return tpl.render(messages=[{"role": "user", "content": "q"}], add_generation_prompt=True, bos_token="",
                              eos_token="", current_date="2026-12-26", **kw)
        except jinja2.exceptions.TemplateError:
            return None

    levels = {e: render(reasoning_effort=e) for e in ("low", "medium", "high", "xhigh")}
    if None in levels.values() or len(set(levels.values())) != 4:
        fails.append("low / medium / high / xhigh must each render, and differently")
    for what, kw, want in (
        ("effort none", {"reasoning_effort": "none"}, "low"),
        ("effort minimal", {"reasoning_effort": "minimal"}, "low"),
        ("effort max", {"reasoning_effort": "max"}, "xhigh"),
        ("thinking off", {"enable_thinking": False}, "low"),
        ("thinking off over a server default", {"enable_thinking": False, "reasoning_effort": "xhigh"}, "low"),
        ("thinking on", {"enable_thinking": True, "reasoning_effort": "medium"}, "medium"),
        ("no effort", {}, "xhigh"),
    ):
        if render(**kw) != levels[want]:
            fails.append(f"{what} must render as {want}")
    if render(reasoning_effort="bogus") is not None:
        fails.append("an unknown effort must still be rejected")

# 3. every compose that mounts the file selects it
mount = re.compile(r"glimmer15-gguf-reasoning-effort-template/chat_template\.jinja:([^:\s]+):ro")
composes = []
for f in sorted(root.glob("models/*/*/compose/**/*.yml")):
    s = f.read_text(encoding="utf-8")
    m = mount.search(s)
    if "_archive" in f.parts or not m:
        continue
    composes.append((f, s))
    if not re.search(r"\n\s*--chat-template-file " + re.escape(m.group(1)) + r"\n", s):
        fails.append(f"{f.relative_to(root)}: mounts {m.group(1)} but does not pass it as --chat-template-file")
if not composes:
    fails.append("no compose mounts the template: the glob or the mount pattern is stale")

# 4. the GGUF on disk still carries the template this file was made from
model_dir = os.environ.get("MODEL_DIR", "")
if not model_dir:
    notes.append("GGUF re-check skipped (export MODEL_DIR to run it)")
else:
    sys.path.insert(0, str(root / "scripts/lib/profiles"))
    from deriver import read_gguf_header
    for f, s in composes:
        m = re.search(r"-m /models/\$\{GGUF_FILE:-([^}]+)\}", s)
        if not m:
            fails.append(f"{f.relative_to(root)}: no `-m /models/...` model path to check")
            continue
        gguf = pathlib.Path(model_dir) / m.group(1)
        if not gguf.is_file():
            notes.append(f"GGUF re-check skipped for {gguf.name} (not downloaded)")
            continue
        embedded = ((read_gguf_header(str(gguf)) or {}).get("kv") or {}).get("tokenizer.chat_template")
        if embedded is None:
            fails.append(f"{gguf.name}: no tokenizer.chat_template in the header")
        elif sha(embedded) != GGUF_TEMPLATE_SHA256:
            fails.append(f"{gguf.name}: its embedded template changed (sha256 {sha(embedded)[:12]}…); re-vendor it with "
                         "the block and update GGUF_TEMPLATE_SHA256")
        else:
            notes.append(f"{gguf.name}: embedded template matches")

for n in notes:
    print(f"  note: {n}")
if fails:
    print("test-glimmer15-gguf-template: FAIL")
    for x in fails:
        print(f"  - {x}")
    sys.exit(1)
print(f"test-glimmer15-gguf-template: ok (GGUF template + one block, {len(composes)} compose)")
PY
