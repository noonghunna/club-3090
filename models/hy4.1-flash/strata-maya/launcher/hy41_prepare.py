"""Prepare Hy4.1-Flash for Project Maya's maya-hy4 engine on the data volume, for hy41-entrypoint.sh.

The compose mounts a quant's files read-only into /gguf under the names Maya's own setup gives them: the model (shard
00001), and the files every size shares: the n-gram table (on the Hub as a .gguf_file), its BF16 row scales, the vision
tower. Beside them sits the last shard of Tencent's own checkpoint, which holds the DFly2.1 drafter and nothing else.
Maya's repo has no drafter for Hy4.1-Flash and the model has no MTP block, so hy41_drafter.py rewraps Tencent's tensors,
values unchanged, as the GGUF Maya's tools/hy4/pack_gguf.py takes. The pack is an index of the files, no weights copied,
so it lives on /data and the files stay where they are:

    /data/<tag>/pack/                    tools/hy4/pack_gguf.py's output + sources.json
    /data/<tag>/verified.json            the files' sizes and times when their SHA-256 matched
    /data/<tag>/maya-hy4.json            the config serve/server.py starts from
    /data/<tag>/maya-hy4.log             the engine's log
    /data/hy41-drafter/                  the drafter's GGUF (1.7 GB), one for every size, + source.json

Steps, each skipped when already done: check the files' SHA-256 against WEIGHTS (Maya's own manifest's, and Tencent's
for the drafter; minutes, once, again only when a file's size or time changes); convert the drafter (seconds); build the
pack (seconds; again when a file changed after it was built); write the config. Python stdlib only, plus the image's
/opt/maya."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import hy41_drafter                                  # beside this file: Tencent's drafter as a GGUF
import hy41_settings                                 # ... and club-3090's launch settings

MAYA = Path("/opt/maya")
PROFILE = MAYA / "data/expert-profile-hy4.bin"     # (none in v1.2.40; maya.py passes it only when it exists)
# The files every size shares, then each size's model shard, with their SHA-256 as Maya's own manifest pins them
# (tools/hy4/download_41.json at v1.2.40: peasantsmith/Hy4.1-Flash-Maya-GGUF @c57078f2). The names are the ones in /gguf.
SHARED = {
    "ngram": ("Hy4.1-Flash-engram-00002-of-00002.gguf", "c05b98537a3753f2084b158a028435f0df41edf52452a21344790a17868def88"),
    # one BF16 a table row; pack_gguf.py finds it in the model's folder by its name's ending (-engram-scales.bf16)
    "scales": ("Hy4.1-Flash-engram-scales.bf16", "93d1419ee6328e04dcbcc9e1a68028022c5336d3dd9336c6f7f8aac376ba503d"),
    "vision": ("mmproj-Hy4.1-Flash.gguf", "5fc9852580978978cff90a49485b3ad0d8d4daf6c8970114bcedc4e694895d44"),
    # tencent/Hy4.1-flash @e0835510, model-00132-of-00132.safetensors: the 91 model.dfly_layers.* tensors
    "drafter": ("Hy4.1-flash-DFly2.1.safetensors", "0017e72ef2670e5b4ac205c8d5538b6ee4c6bd1ae5e94fc5c83c0fb61197e172"),
}
# The tag is the quant's folder on the data volume, which every Maya model's quants share: "hy41-", so it never meets
# another model's folder (Hy4-Flash's are "hy4-"). Its key in Maya's own setup (tools/maya_quants.py QUANTS: hy4
# 41-maya-l ...) names the files on the dashboard, /health and /metrics (the installer record's hy4_quant / quant).
WEIGHTS = {
    "hy41-maya-xs": ("41-maya-xs", "Hy4.1-Flash-Maya-XS", "Hy4.1-Flash-Maya-XS-IQ2_XXS",
                     "03c58b7052f833b11d61f835ca3dba769a0e8fae3eb62e3338dae6bcfa3e6ca7"),
    "hy41-maya-s": ("41-maya-s", "Hy4.1-Flash-Maya-S", "Hy4.1-Flash-Maya-S-IQ2_S",
                    "2735a8f7fcb677122e5724da64f1b05392de485030a4930e67e165931157fa60"),
    "hy41-maya-m": ("41-maya-m", "Hy4.1-Flash-Maya-M", "Hy4.1-Flash-Maya-M-IQ3_XXS",
                    "74345fbd36f7fc3fdf744f73ec8384d1b63e1390287a8c41e52f37fa2194d1f8"),
    "hy41-maya-l": ("41-maya-l", "Hy4.1-Flash-Maya-L", "Hy4.1-Flash-Maya-L-IQ4_XS",
                    "d5ba87e833d55151d1281e9ad7952263551362dfbeb1c456395b0d91f087cccb"),
}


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


def want(tag: str) -> dict[str, str]:
    """{name in /gguf: SHA-256} of every file the tag reads: its model shard and the files every size shares."""
    _, _, stem, sha = WEIGHTS[tag]
    return {f"{stem}-00001-of-00002.gguf": sha, **{name: s for name, s in SHARED.values()}}


def files_of(tag: str, src: Path) -> dict[str, Path]:
    """The tag's files in /gguf by role, all present, else a stop naming what's missing."""
    f = {"model": src / next(iter(want(tag))), **{role: src / name for role, (name, _) in SHARED.items()}}
    missing = [str(p) for p in f.values() if not p.is_file()]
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


def verify(tag: str, files: list[Path], d: Path) -> None:
    rec = d / "verified.json"
    now = stamp(files)
    if read_json(rec).get("files") == now:
        say("files already verified")
        return
    w = want(tag)
    gb = sum(f.stat().st_size for f in files) / 1e9
    say(f"checking {len(files)} files' SHA-256 (once; minutes for {gb:.0f} GB) ...")
    with ThreadPoolExecutor(max_workers=min(4, len(files))) as pool:   # hashlib frees the GIL: the disk sets the pace
        got = dict(zip(files, pool.map(sha256, files)))
    bad = [f"{f.name}: {h}, want {w[f.name]}" for f, h in got.items() if h != w[f.name]]
    if bad:
        die("SHA-256 mismatch (a damaged or partial download; download it again): " + "; ".join(bad))
    write_json(rec, {"tag": tag, "files": now})
    say("every file matches its SHA-256")


def drafter(shard: Path, d: Path) -> Path:
    """Tencent's DFly2.1 tensors as a GGUF in d, converted once and again when the shard changes."""
    out, rec = d / "Hy4.1-Flash-drafter.dfly2", d / "source.json"
    now = {"files": stamp([shard]), "converter": sha256(Path(hy41_drafter.__file__))}
    if out.is_file() and read_json(rec) == {**now, "size": out.stat().st_size}:
        say(f"drafter up to date: {out}")
        return out
    d.mkdir(parents=True, exist_ok=True)
    say("converting Tencent's DFly2.1 drafter to a GGUF (once; seconds, 1.7 GB) ...")
    try:
        n = hy41_drafter.convert(shard, out)
    except (OSError, ValueError, KeyError) as e:
        die(f"the drafter in {shard.name} did not convert: {e}")
    write_json(rec, {**now, "size": out.stat().st_size})
    say(f"drafter: {out} ({n} tensors)")
    return out


def pack(f: dict[str, Path], dfly: Path, d: Path, name: str, repack: bool) -> Path:
    p = d / name        # Maya's own name for the size: the server looks up its shipped expert placement by this folder's name
    files = [f["model"], f["ngram"], f["scales"], f["vision"], dfly]
    need = ("hy4.txt", "tensors.txt", "engram.bin", "tokenizer/vocab.json", "tokenizer/chat_template.jinja")
    rec = read_json(p / "sources.json").get("files")
    if not repack and all((p / n).exists() for n in need) and rec == stamp(files):
        say(f"pack up to date: {p}")
        return p
    why = "REPACK=1" if repack else ("no pack yet" if not (p / "tensors.txt").is_file() else
                                     "a file changed after the pack was built")
    say(f"building the pack ({why}; seconds: it indexes the files, no weights copied) ...")
    tmp = d / "pack.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    # the two shards by name, the vision tower's file beside them and the drafter's by its path on the data volume, as
    # Maya's setup passes them (maya.py hy4_pack_step); no --mtp: the model has no MTP block
    r = subprocess.run([str(MAYA / ".venv/bin/python"), str(MAYA / "tools/hy4/pack_gguf.py"),
                        "--model", str(f["model"].parent), "--out", str(tmp),
                        "--mmproj", f["vision"].name, "--mtp", "none", "--drafter", str(dfly),
                        "--files", f["model"].name, f["ngram"].name], cwd=str(MAYA))
    if r.returncode != 0:
        die(f"tools/hy4/pack_gguf.py stopped (exit {r.returncode}); the old pack, if any, is unchanged")
    missing = [n for n in need if not (tmp / n).exists()]
    if missing:
        die(f"the pack builder did not write {tmp / missing[0]}")
    geo = (tmp / "hy4.txt").read_text(encoding="utf-8").splitlines()
    for key, what in (("engram_scales", "the n-gram table's row scales"), ("dfly_layers", "the drafter")):
        if not any(ln.split()[:1] == [key] for ln in geo):   # (the packer leaves out what it doesn't find)
            die(f"the pack has no {key} line: tools/hy4/pack_gguf.py did not take {what}")
    write_json(tmp / "sources.json", {"files": stamp(files)})
    if p.exists():
        shutil.rmtree(p)
    os.replace(tmp, p)
    say(f"pack built: {p}")
    return p


def config(tag: str, d: Path, p: Path, a) -> Path:
    gpus = [int(g) for g in a.gpus.split(",") if g.strip() != ""]
    keys, sampling, args, env, notes = hy41_settings.settings()   # checked once already at the start of main()
    more_args, more_env = hy41_settings.drafting_on_cards(len(gpus), args, env)
    tp_args, tp_env = hy41_settings.layout(len(gpus))
    args, env = args + more_args + tp_args, {**env, **more_env, **tp_env}
    quant, full, _, _ = WEIGHTS[tag]
    cfg = {
        "exe": str(MAYA / "build/maya-hy4"),
        # Maya's setup for its sizes' standard layout: the pack, the context and an expert profile where the release
        # ships one (v1.2.40 has none: maya.py passes it only when data/expert-profile-hy4.bin exists); no
        # --gpus (the server shows the engine only the config's "gpu" cards and it takes all it sees), no --reserve-gb
        # (the engine picks it at every start). The layout over several cards, drafting (--dfly2), the prompt rows, the CPU
        # lane, KV rows and pictures come from hy41_settings.py
        "args": ["--pack", str(p), "--max-context", str(a.context)] +
                (["--profile", str(PROFILE)] if PROFILE.is_file() else []),
        "cwd": str(MAYA),
        "tokenizer": str(p / "tokenizer"),
        "model_name": hy41_settings.DEFAULT_NAME,     # SERVED_NAME replaces it (hy41_settings.py)
        "gpu": gpus,
        "sampling": sampling,                         # Tencent's 0.9 / 1.0 unless TEMP / TOP_P / ... say otherwise
        "lib_dirs": [],
        "port": 8080,
        "host": "0.0.0.0",
        "log": str(d / "maya-hy4.log"),
        # (Maya's installer record: family / hy4_quant / quant name the files on the dashboard, /health and /metrics;
        #  its "drafting" is the setup's own bookkeeping, which the server doesn't read - drafting is --dfly2 below)
        "installer": {"family": "hy4", "hy4_quant": quant, "quant": full, "layout": "standard", "dfly2": True,
                      "written_by": "club-3090 hy41_prepare.py"},
    }
    # What the engine measures or learns once and reads at later starts: whether the CPU lane's 4-bit copies pay, the prompt
    # route's rates and which experts a start puts in VRAM. The server's own defaults are inside the image
    # (/opt/maya/data), which a new container doesn't have, so every start would measure again (about 3 minutes)
    state = {"HY4_Q4X_FILE": "hy4-cpu-lane.txt", "HY4_ROUTE_FILE": "hy4-prompt-route.txt", "HY4_HOT_FILE": "hy4-expert-hot.bin"}
    cfg["env"] = {**env, **{k: str(d / n) for k, n in state.items()}}     # (env: HY4_EG_POPULATE, HY4_ATTN_SUB and the tensor-parallel switches)
    cfg.update(keys)                                  # reasoning_effort (high unless set), thinking_budget, model_name
    cfg["args"] += args                               # --dfly2, --main-gpu, --chunk, --tp, --kv, --vision off, --cpu-threads
    for n in notes:
        say(n)
    out = d / "maya-hy4.json"
    write_json(out, cfg)
    shown = ", ".join([f"{k}={v}" for k, v in keys.items()] + [f"sampling.{k}={v}" for k, v in sampling.items()]
                      + [f"env.{k}={v}" for k, v in env.items()] + [" ".join(args)])
    say(f"config: {out} (GPUs {gpus}, context {a.context}; {shown})")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=sorted(WEIGHTS))
    ap.add_argument("--src", default="/gguf")
    ap.add_argument("--data", default="/data")
    ap.add_argument("--context", type=int, default=262144)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--verify", default="1")
    ap.add_argument("--repack", default="0")
    a = ap.parse_args()
    try:
        hy41_settings.settings()                       # a bad setting stops here, before the SHA-256 check and the pack
    except hy41_settings.Bad as e:
        die(str(e))
    d = Path(a.data) / a.tag
    d.mkdir(parents=True, exist_ok=True)
    f = files_of(a.tag, Path(a.src))
    if a.verify != "0":
        verify(a.tag, list(f.values()), d)
    else:
        say("VERIFY=0: the files' SHA-256 is not checked")
    p = pack(f, drafter(f["drafter"], Path(a.data) / "hy41-drafter"), d, WEIGHTS[a.tag][1], a.repack == "1")
    config(a.tag, d, p, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
