"""Prepare Qwen4-35B-A3B for Project Maya's maya-qwen4moe engine on the data volume, for q4-entrypoint.sh.

Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya
(maya-qwen4moe and the tools/qwen4moe_*.py this file calls in the image are under the Project Maya Attribution License
1.0; this launcher is club-3090's, MIT.)

The compose mounts the files read-only into /gguf under the names Maya's own setup gives them (tools/qwen4/download.json
at v1.2.5, unsloth/Qwen4-35B-A3B-GGUF @85a51187): UD-Q4_K_XL's two parts in UD-Q4_K_XL/ (the second is the n-gram
table, which the engine reads beside the first, so no --ple). Text only: v1.2.5's GPU backend reads tokens only (a
picture is read as embedding rows, which only its CPU backend takes: with --mmproj it logs "pictures are off, text
only"), so no picture reader is mounted or passed. maya-qwen4moe needs no pack: it
reads the GGUF in place, and the model's own MTP block in the first part is its drafter (so no --mtp). What Maya's setup
writes next to the GGUF (maya.py qwen4_tokenizer_step: the tokenizer, from the GGUF, with the GGUF's own chat template;
the engine's calibration store) goes to /data instead, since the model folder is read-only:

    /data/<tag>/maya-qwen4moe/tokenizer/  serve/qwen4_tokenizer.py's export (tools/qwen4moe_setup.py tokenizer)
    /data/<tag>/maya-qwen4moe/sources.json  what it was made from (the GGUF's size, the tokenizer module's hash)
    /data/<tag>/maya-qwen4moe/qwen4moe-calibration-ud-q4_k_xl.txt  what the engine measured on this PC (--cal-file:
                                          --drafting auto's answer, where the experts go), kept across containers
    /data/<tag>/verified.json             the files' sizes and times when their SHA-256 matched
    /data/<tag>/maya-qwen4.json           the config serve/server.py starts from
    /data/<tag>/maya-qwen4.log            the engine's log

Steps, each skipped when already done: check the files' SHA-256 against WEIGHTS (Maya's own manifest's; a few minutes for
36 GB, once, again only when a file's size or time changes); export the tokenizer (seconds; again when the GGUF or
the tokenizer module changed); write the config. config() is Python stdlib only, so the settings guard can render it on
the host; the tokenizer step imports the image's tools/qwen4moe_setup.py."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import q4_settings                                    # beside this file: club-3090's launch settings

MAYA = Path("/opt/maya")
EXE = MAYA / "build/maya-qwen4moe"
CAL_DIR = "maya-qwen4moe"                             # tools/qwen4moe_cal.py DIR_NAME
# The files, as Maya's own manifest pins them (tools/qwen4/download.json at v1.2.5: unsloth/Qwen4-35B-A3B-GGUF
# @85a51187, the same revision as the model profile's unsloth-ud-q4kxl). The names are the ones under /gguf. The tag is
# the quant's folder on the data volume, which the other Maya models' quants share: "qwen4-", Maya's own setup id
# (tools/qwen4moe_setup.py setup_id), so it never meets another model's folder. "key" is Maya's key for the quant
# (installer.qwen4moe_quant, and the calibration file's suffix).
WEIGHTS = {
    "qwen4-ud-q4_k_xl": {
        "model": ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                  "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8"),
        "ngram": ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
                  "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
        "key": "ud-q4_k_xl",
        "quant": "UD-Q4_K_XL",                       # tools/qwen4moe_setup.py name_of
        "vision": "off",                             # the GPU backend reads tokens only (v1.2.5)
    },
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


def files_of(tag: str, src: Path) -> dict[str, Path]:
    """The tag's files in /gguf by role, all present, else a stop naming what's missing."""
    w = WEIGHTS[tag]
    f = {role: src / w[role][0] for role in ("model", "ngram")}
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


def verify(tag: str, f: dict[str, Path], d: Path) -> None:
    rec = d / "verified.json"
    files = list(f.values())
    now = stamp(files)
    if read_json(rec).get("files") == now:
        say("files already verified")
        return
    gb = sum(p.stat().st_size for p in files) / 1e9
    say(f"checking {len(files)} files' SHA-256 (once; a few minutes for {gb:.0f} GB) ...")
    bad = []
    for role, p in f.items():
        want = WEIGHTS[tag][role][1]
        got = sha256(p)
        if got != want:
            bad.append(f"{p.name}: {got}, want {want}")
    if bad:
        die("SHA-256 mismatch (a damaged or partial download; download it again): " + "; ".join(bad))
    write_json(rec, {"tag": tag, "files": now})
    say("every file matches its SHA-256")


def tokenizer(model: Path, d: Path, rebuild: bool) -> Path:
    """The tokenizer from the GGUF with its own chat template (maya.py qwen4_tokenizer_step through
    tools/qwen4moe_setup.py tokenizer: written again only when the GGUF or the tokenizer module changed), on /data."""
    sys.path.insert(0, str(MAYA / "tools"))
    try:
        import qwen4moe_setup as q4s                  # the image's (Maya v1.2.0 on)
    except ImportError as e:
        die(f"the image has no tools/qwen4moe_setup.py ({e}): it needs Project Maya v1.2.0 or newer")
    out = d / CAL_DIR
    out.mkdir(parents=True, exist_ok=True)
    try:
        tdir, line = q4s.tokenizer(model, out, None, again=rebuild)
    except (OSError, ValueError, KeyError) as e:
        die(f"the tokenizer could not be read from {model.name}: {e}")
    say(line)
    return Path(tdir)


def config(tag: str, d: Path, f: dict[str, Path], tok: Path, a) -> Path:
    gpus = [int(g) for g in a.gpus.split(",") if g.strip() != ""]
    keys, sampling, args, env, notes = q4_settings.settings()   # checked once already at the start of main()
    w = WEIGHTS[tag]
    cal = d / CAL_DIR / f"qwen4moe-calibration-{w['key']}.txt"   # tools/qwen4moe_cal.py store_path
    # Maya's setup for one NVIDIA card (maya.py write_config_qwen4moe through tools/qwen4moe_setup.py engine_args):
    # --serve, the first part read in place, the context, the cache (--kv, from q4_settings), the CUDA backend, no
    # --gpus (one card), drafting (auto: measured at the engine's first start, kept in the calibration file), the
    # placement's reserve (q4_settings.py), the calibration store. Not --ple / --mtp: the second part is the n-gram table
    # the quant ships, and the first part holds the MTP block. Not --mmproj: the GPU backend reads no pictures (v1.2.5)
    cfg = {
        "exe": str(EXE),
        "backend": "cuda",
        "args": ["--serve", "--model", str(f["model"]), "--max-context", str(a.context)] + args[:2] +
                ["--backend", "cuda"] + args[2:] + ["--cal-file", str(cal)],
        "cwd": str(MAYA),
        "tokenizer": str(tok),
        "chat_template": str(tok / "chat_template.jinja"),
        "model_name": q4_settings.DEFAULT_NAME,       # SERVED_NAME replaces it (q4_settings.py)
        "gpu": gpus,
        "sampling": sampling,                         # Qwen's card values unless TEMP / TOP_P / ... say otherwise
        "lib_dirs": [],
        "port": 8080,
        "host": "0.0.0.0",
        "log": str(d / "maya-qwen4.log"),
        "env": env,
        # (Maya's installer record: family / quant / qwen4moe_quant name the files on the dashboard, /health and
        #  /metrics and pick the model's defaults; cal_file is where --calibrate clears; the rest is the setup's own
        #  bookkeeping, which the server doesn't read. Drafting is --drafting above, not a record here, so a setting
        #  changes only what the engine reads)
        "installer": {"family": "qwen4moe", "quant": w["quant"], "qwen4moe_quant": w["key"], "engram": None,
                      "mtp": "builtin", "vision": w["vision"], "cal_file": str(cal),
                      "written_by": "club-3090 q4_prepare.py"},
    }
    cfg.update(keys)                                  # reasoning_effort (high unless set), model_name, loop_guard
    for n in notes:
        say(n)
    out = d / "maya-qwen4.json"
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
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--verify", default="1")
    ap.add_argument("--repack", default="0")
    a = ap.parse_args()
    try:
        q4_settings.settings()                        # a bad setting stops here, before the SHA-256 check
    except q4_settings.Bad as e:
        die(str(e))
    d = Path(a.data) / a.tag
    d.mkdir(parents=True, exist_ok=True)
    f = files_of(a.tag, Path(a.src))
    if a.verify != "0":
        verify(a.tag, f, d)
    else:
        say("VERIFY=0: the files' SHA-256 is not checked")
    tok = tokenizer(f["model"], d, a.repack == "1")
    config(a.tag, d, f, tok, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
