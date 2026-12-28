"""Prepare NemoChonk-Nano-95B-A7B (Mistral 5 Nano Preview) for Project Maya's maya-nemochonk engine on the data volume,
for nc-entrypoint.sh.

Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya
(maya-nemochonk and the tools/nemochonk_extract_tokenizer.py this file calls in the image are under the Project Maya
Attribution License 1.0; this launcher is club-3090's, MIT.)

The weights are Maya's own quants (peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF), mounted read-only:

    /gguf      the quant's own folder: Maya-S/ (one file), Maya-M/ or Maya-L/ (two parts; maya-nemochonk finds the
               second beside the first). The model's MTP block is in the GGUF, so no --mtp
    /vision    the BF16 vision projector (vision/mmproj-...-BF16.gguf), passed as --mmproj, as Maya's setup passes it
               unless --no-vision. Maya's CHANGELOG (v1.2.23): "loaded on demand with zero persistent VRAM between"
               pictures

maya-nemochonk needs no pack: it reads the GGUF in place. What Maya's setup writes next to the GGUF (maya.py
nemochonk_tokenizer_step: the Tekken tokenizer and the chat template, from the GGUF) goes to /data instead, since the
model folder is read-only:

    /data/<tag>/maya-nemochonk/tokenizer/  tools/nemochonk_extract_tokenizer.py's output (vocab.json, merges.txt,
                                           token_type.json, tokenizer.json, chat_template.jinja)
    /data/<tag>/maya-nemochonk/sources.json  what it was made from (the GGUF's size and time, the tool's hash)
    /data/<tag>/verified.json              the files' sizes and times when their SHA-256 matched
    /data/<tag>/maya-nemochonk.json        the config serve/server.py starts from
    /data/<tag>/maya-nemochonk.log         the engine's log

The tags are Maya's own setup ids (maya_quants.py QUANTS: nemochonk-maya-s, nemochonk-maya-m, nemochonk-maya-l), so
they never meet another model's folder in the data volume the Maya slugs share. The config records Maya's installer
fields as its setup writes them (maya.py write_config_nemochonk), so Maya names the quant and applies its own rules.

Steps, each skipped when already done: check the files' SHA-256 against WEIGHTS (the sha256s Maya v1.2.35's
tools/nemochonk/download.json pins; minutes, once, again only when a file's size or time changes); extract the
tokenizer (seconds; again when the GGUF or the tool changed); write the config. config() is Python stdlib only, so the
settings guard can render it on the host; the tokenizer step runs the image's tool."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import nc_settings                                    # beside this file: club-3090's launch settings

MAYA = Path("/opt/maya")
EXE = MAYA / "build/maya-nemochonk"
TOOL = MAYA / "tools/nemochonk_extract_tokenizer.py"
TOK_DIR = "maya-nemochonk"                            # maya.py NEMOCHONK_DIR
TOK_FILES = ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json", "chat_template.jinja")
P = "NemoChonk-Nano-95B-A7B-Preview"
# The files, as Maya's own manifest pins them (tools/nemochonk/download.json at v1.2.35: the quants @111ec930, the
# projector @f8440a01; every LFS oid the same at the revision the model profile downloads, 89cb2ae0). "gguf": the
# quant's parts under /gguf, the first passed as --model. "key" / "quant": Maya's setup key and its manifest's table
# name (installer.nemochonk_quant / installer.quant).
WEIGHTS = {
    "nemochonk-maya-s": {
        "gguf": {f"{P}-Maya-S-IQ2_M.gguf": "72fc45471a23d6ff9d7304a3f76f75dcf0daf467035b008d39fb2adc474fdd86"},
        "key": "maya-s", "quant": f"{P}-Maya-S",
    },
    "nemochonk-maya-m": {
        "gguf": {f"{P}-Maya-M-IQ3_S-00001-of-00002.gguf":
                     "c2afe4bb13be7054a80157b44d08cba43b4bdc80a8510599bda156ade72867cf",
                 f"{P}-Maya-M-IQ3_S-00002-of-00002.gguf":
                     "ed452dcadc52b7f4b52e8201aea7e4862c13f3bc04f2c29de4bfe8814045ae9f"},
        "key": "maya-m", "quant": f"{P}-Maya-M",
    },
    "nemochonk-maya-l": {
        "gguf": {f"{P}-Maya-L-MXFP4-00001-of-00002.gguf":
                     "5fe92c8eb2f4e664bfa79fd3c8befbe892fda778731b909708d7621f3c04080d",
                 f"{P}-Maya-L-MXFP4-00002-of-00002.gguf":
                     "6680ddce9491ef6bae06fd090137b524b89076b00cef831866d6c0553e2439d1"},
        "key": "maya-l", "quant": f"{P}-Maya-L",
    },
}
VISION = {f"mmproj-{P}-BF16.gguf": "6086fe4e1ac8693e1dcd1f702e3d61e35cddf2646f240ca47c24044270642f98"}


def say(msg: str) -> None:
    print(f"[maya-recipe] {msg}", flush=True)


def die(msg: str) -> None:
    print(f"[maya-recipe] ERROR: {msg}", file=sys.stderr, flush=True)
    sys.exit(1)


def read_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_json(p: Path, data: dict) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def stamp(files: list[Path]) -> list[dict]:
    return [{"name": f.name, "size": f.stat().st_size, "mtime_ns": f.stat().st_mtime_ns} for f in files]


def files_of(tag: str, src: Path, vision: Path) -> dict:
    """The tag's files (gguf: its parts in order; vision: the projector), all present, else a stop naming what's
    missing."""
    f = {"gguf": [src / n for n in WEIGHTS[tag]["gguf"]], "vision": [vision / n for n in VISION]}
    missing = [str(p) for ps in f.values() for p in ps if not p.is_file()]
    if missing:
        die(f"missing: {', '.join(missing)} (a download still running, or the wrong folder mounted? "
            "bash scripts/setup.sh <slug> downloads them)")
    return f


def sha256(f: Path) -> str:
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for block in iter(lambda: fh.read(16 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(tag: str, f: dict, d: Path) -> None:
    rec = d / "verified.json"
    files = [p for ps in f.values() for p in ps]
    now = stamp(files)
    if read_json(rec).get("files") == now:
        say("files already verified")
        return
    want = {**WEIGHTS[tag]["gguf"], **VISION}
    gb = sum(p.stat().st_size for p in files) / 1e9
    say(f"checking {len(files)} files' SHA-256 (once; a few minutes for {gb:.0f} GB) ...")
    bad = []
    for p in files:
        got = sha256(p)
        if got != want[p.name]:
            bad.append(f"{p.name}: {got}, want {want[p.name]}")
    if bad:
        die("SHA-256 mismatch (a damaged or partial download; download it again): " + "; ".join(bad))
    write_json(rec, {"tag": tag, "files": now})
    say("every file matches its SHA-256")


def tokenizer(model: Path, d: Path, rebuild: bool, python: str = str(MAYA / ".venv/bin/python"),
              tool: Path = TOOL) -> Path:
    """The Tekken tokenizer and the chat template from the GGUF (maya.py nemochonk_tokenizer_step through
    tools/nemochonk_extract_tokenizer.py), on /data: extracted again only when the GGUF or the tool changed."""
    base = d / TOK_DIR
    out = base / "tokenizer"
    try:
        tool_sha = sha256(tool)
    except OSError as e:
        die(f"the image has no {tool} ({e}): it needs Project Maya v1.2.23 or newer, built with maya-nemochonk")
    src = {"gguf": stamp([model]), "tool": tool_sha}
    if not rebuild and all((out / n).is_file() for n in TOK_FILES) and read_json(base / "sources.json") == src:
        say(f"tokenizer up to date: {out}")
        return out
    base.mkdir(parents=True, exist_ok=True)
    # run from Maya's checkout (the tool's folder's parent: /opt/maya), as Maya's setup does
    r = subprocess.run([python, str(tool), str(model), str(out)], cwd=str(tool.parent.parent), capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0 or not all((out / n).is_file() for n in TOK_FILES):
        die(f"the tokenizer could not be extracted from {model.name} (exit {r.returncode}): "
            + (r.stderr or r.stdout or "").strip()[-600:])
    write_json(base / "sources.json", src)
    say(f"tokenizer extracted: {out}")
    return out


def config(tag: str, d: Path, f: dict, tok: Path, a) -> Path:
    gpus = [int(g) for g in a.gpus.split(",") if g.strip() != ""]
    keys, sampling, args, notes = nc_settings.settings(len(gpus), tag)   # checked once already at the start of main()
    w = WEIGHTS[tag]
    drafting = args[args.index("--drafting") + 1]
    # Maya's setup for NVIDIA cards (maya.py nemochonk_platform_args): --serve, the CUDA backend, the first part read in
    # place (the second found beside it), the context, the cache (--kv: auto unless KV says), --gpus 0..N-1 on more
    # than one card, drafting (the model's own MTP block: auto on any number of cards for these three quants, club-3090's
    # choice on one; DRAFTING says otherwise: nc_settings.default_drafting), the projector (--mmproj). Then THREADS / VRAM_RESERVE_GB
    # when set. No --mtp: the MTP block is in the GGUF
    cfg_args = ["--serve", "--backend", "cuda", "--model", str(f["gguf"][0]), "--max-context", str(a.context)]
    cfg_args += args[:2]                                         # --kv
    if len(gpus) > 1:
        cfg_args += ["--gpus", ",".join(str(i) for i in range(len(gpus)))]
    cfg_args += ["--drafting", drafting, "--mmproj", str(f["vision"][0])] + args[4:]
    cfg = {
        "exe": str(EXE),
        "backend": "cuda",
        "gpu": gpus,
        "args": cfg_args,
        "cwd": str(MAYA),
        "tokenizer": str(tok),
        "chat_template": str(tok / "chat_template.jinja"),
        "model_name": nc_settings.DEFAULT_NAME,       # SERVED_NAME replaces it (nc_settings.py)
        "sampling": sampling,                         # the card's 1.0 / 1.0 / min_p 0.005 unless TEMP / ... say
        "lib_dirs": [],
        "port": 8080,
        "host": "0.0.0.0",
        "log": str(d / "maya-nemochonk.log"),
        # (Maya's installer record, as write_config_nemochonk writes it: family / quant / nemochonk_quant name the
        #  files on the dashboard, /health and /metrics and pick the model's defaults; mtp is the setup's bookkeeping.
        #  Not its "drafting": the server never reads it (only Maya's tests do), the engine reads --drafting above)
        "installer": {"family": "nemochonk", "quant": w["quant"], "nemochonk_quant": w["key"], "mtp": "builtin",
                      "written_by": "club-3090 nc_prepare.py"},
    }
    cfg.update(keys)                                  # reasoning_effort (high unless set), model_name, loop_guard
    for n in notes:
        say(n)
    out = d / "maya-nemochonk.json"
    write_json(out, cfg)
    shown = ", ".join([f"{k}={v}" for k, v in keys.items()] + [f"sampling.{k}={v}" for k, v in sampling.items()]
                      + [" ".join(args)])
    say(f"config: {out} (GPUs {gpus}, context {a.context}; {shown})")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=sorted(WEIGHTS))
    ap.add_argument("--src", default="/gguf")
    ap.add_argument("--vision", default="/vision")
    ap.add_argument("--data", default="/data")
    ap.add_argument("--context", type=int, default=262144)
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--verify", default="1")
    ap.add_argument("--repack", default="0")
    a = ap.parse_args()
    try:
        nc_settings.settings(len([g for g in a.gpus.split(",") if g.strip()]), a.tag)   # a bad setting stops here
    except nc_settings.Bad as e:
        die(str(e))
    d = Path(a.data) / a.tag
    d.mkdir(parents=True, exist_ok=True)
    f = files_of(a.tag, Path(a.src), Path(a.vision))
    if a.verify != "0":
        verify(a.tag, f, d)
    else:
        say("VERIFY=0: the files' SHA-256 is not checked")
    tok = tokenizer(f["gguf"][0], d, a.repack == "1")
    config(a.tag, d, f, tok, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
