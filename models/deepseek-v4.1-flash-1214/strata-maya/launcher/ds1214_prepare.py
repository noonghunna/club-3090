"""Prepare DeepSeek-V4.1-Flash-1214 for Project Maya's maya-ds4 engine on the data volume, for ds1214-entrypoint.sh.

The weights are Maya's own 1214 quants (peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF), mounted read-only:

    /gguf      the quant's own folder: Maya-XS/ (all five shards of its split: three of the model, then the two Q6_K
               n-gram (Engram) tables as shards 4-5), Maya-S/ or Maya-M/ (shards 1-4 of a six-shard split: the model)
    /engram    Maya-S and Maya-M only: Maya-XS's two table shards, as two files. Shards 5-6 of Maya-S's and Maya-M's
               splits are the same tables (161.3 GB), and Maya's own setup keeps one copy of them for all three quants
               (maya.py ds4_shared_tables: "between 1214 Maya-XS, Maya-S and Maya-M, whichever is on the disk first"),
               the pack builder reading the other quant's pair with --engram and leaving the quant's own pair out with
               --without. These recipes read Maya-XS's pair, so one download serves the three quants
    /dspark    the 1214 DSpark drafter every quant uses (dspark-xs2: a .bin and its .json, download_1214.json)
    /vision    DeepSeek-V4.1-Flash-1214's vision tower (vision.bin + vision.json, pre-packed in Maya's repo)

Maya's tools/ds4/pack_gguf.py writes its pack (an index of those files, no weights copied) wherever --out says, and the
pack names the files it indexes by their path relative to the model folder (/gguf), so the pack lives on /data and the
files stay where they are:

    /data/<tag>/pack/            pack_gguf.py's output + sources.json; expert-profile.bin (the engine's routing counts,
                                 seeded from the image's data/expert-profile-ds4.bin, then its own)
    /data/<tag>/verified.json    the files' sizes and times when their SHA-256 matched
    /data/<tag>/maya-ds4.json    the config serve/server.py starts from
    /data/<tag>/maya-ds4.log     the engine's log

The tags are Maya's own setup keys (maya_quants.py: 1214-maya-xs, 1214-maya-s, 1214-maya-m), never the 1017 recipe's
maya-xs / maya-s: both recipes keep their quants' folders in the same data volume. The config records the tag as the
installer's ds4_quant, as Maya's setup writes it (maya.py write_config_ds4), so Maya shows the quant by its name and
applies its own per-quant rules to it.

Steps, each skipped when already done: check the files' SHA-256 against WEIGHTS (the sha256s Maya v1.2.35's
tools/ds4/download_1214.json pins; minutes, once, again only when a file's size or time changes); build the pack
(seconds; again when a file changed after it was built); seed the expert profile; write the config. Python stdlib only,
plus the image's /opt/maya."""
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

import ds1214_settings                                # beside this file: club-3090's launch settings

MAYA = Path("/opt/maya")
# Maya-XS's two table shards: the n-gram (Engram) tables every quant here reads (Maya-XS as shards of its own split,
# Maya-S and Maya-M through --engram)
XS_TABLES = {
    "DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00004-of-00005.gguf":
        "eb5522d10145c7fe7a292fd80d192d04695405ad875e17c33d224395d366d20a",
    "DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00005-of-00005.gguf":
        "f8312f9dbc60ce6442840e0dc6c3bb34c8d57b7d171d5fffc0e68a0a8d81f72c",
}
# the 1214 drafter (download_1214.json quants/<every quant>/drafter: the same two files) and vision tower (vision)
DSPARK = {
    "dspark-xs2.bin": "eaed5796673b77b0b59fec15c05fa29e85dbecebbe6c8251cad0cf51043e8b9b",
    "dspark-xs2.json": "56d47ad12d6548a8d3d50a79be96451411f18d5b77064de7b8544bb2da22988f",
}
VISION = {
    "vision.bin": "7933b9cc8c44b3965e3cdf627e7060ab7354c19b053333547241ba92d011b359",
    "vision.json": "fa968b76e39e749f7d4a7095eaaceb2b9f38ac1a1844fa77521a6d76c7bdaedb",
}
# Every file a tag reads, with its SHA-256: the Hugging Face LFS oid, the same at the revision Maya v1.2.35's
# tools/ds4/download_1214.json pins for the quant and at the revision the model profile downloads (a868d1ec; the .json
# files are plain git files, their SHA-256 the manifest's). "gguf" = /gguf (passed to the pack as --shards, in order),
# "engram" = /engram, "without" = the quant's own table shards, left out on purpose (pack_gguf.py --without: they hold
# only the tables /engram gives instead; the pack checks they are shards of the model's split).
WEIGHTS = {
    "1214-maya-xs": {
        "gguf": {   # peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF, Maya-XS/ (@44a69fda in the manifest): routed experts
                    # IQ1_S (and IQ2_XXS), dense weights Q6_K; shards 4-5 the tables
            "DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00001-of-00005.gguf":
                "ed566685e50f25c854979ef00038eb2759f141a7c9803fbd32d1e3b9d8ace932",
            "DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00002-of-00005.gguf":
                "572adff86855eae959c7047c7aa24dbc3db54a03569464b708dbe90c730c7fe7",
            "DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00003-of-00005.gguf":
                "3b06f4d595663b54998d3a819d88d90bf29a39617a21cf616cb2c2f25652f5df",
            **XS_TABLES,
        },
        "engram": {},
        "without": [],
    },
    "1214-maya-s": {
        "gguf": {   # Maya-S/ (@318f8d53): routed experts IQ2_XXS, dense weights Q8_0; shards 1-4 of six
            "DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00001-of-00006.gguf":
                "75cd5c01adbb889bb8c47654c4abadfa6db3cf59137e6f1f3a2220379f033b10",
            "DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00002-of-00006.gguf":
                "d02610e6190d5d9c3c5479d39f7d812904a994dd8e3d0d77e0d932f32f565bb0",
            "DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00003-of-00006.gguf":
                "6c7606e90bc4e247f4b432dbda2c15c9fe79d25720e229774e9e9621795708a3",
            "DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00004-of-00006.gguf":
                "3ba2b18527180c9205ef79946f184ad86cd5c3e9c2321e1e3acea43938a36405",
        },
        "engram": XS_TABLES,
        "without": ["DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00005-of-00006.gguf",
                    "DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00006-of-00006.gguf"],
    },
    "1214-maya-m": {
        "gguf": {   # Maya-M/ (@75dcbe97): routed experts IQ3_XXS / IQ2_XXS, dense weights Q8_0; shards 1-4 of six
            "DeepSeek-V4.1-Flash-1214-Maya-M-IQ3_XXS-00001-of-00006.gguf":
                "b7787adac89be66b6b41f4234ab53c241d0fc6f1fba74a50ff972e22ae365a66",
            "DeepSeek-V4.1-Flash-1214-Maya-M-IQ3_XXS-00002-of-00006.gguf":
                "3aae760d3bdd7c6189537c9f295926e2e071bccfbba22d5d14cd826e266c6fc4",
            "DeepSeek-V4.1-Flash-1214-Maya-M-IQ3_XXS-00003-of-00006.gguf":
                "fde31aecc348d2b5f94686c198a265d8c65652a2b9d03ce93a6926a3548cbcd2",
            "DeepSeek-V4.1-Flash-1214-Maya-M-IQ3_XXS-00004-of-00006.gguf":
                "90e0486655b8154022f6c8c33dfce18d3c3bcdd1824a4f405c7e4e7ceeb6961e",
        },
        "engram": XS_TABLES,
        "without": ["DeepSeek-V4.1-Flash-1214-Maya-M-IQ3_XXS-00005-of-00006.gguf",
                    "DeepSeek-V4.1-Flash-1214-Maya-M-IQ3_XXS-00006-of-00006.gguf"],
    },
}
# What Maya's setup records for the model (maya.py DS4_1214: installer.quant) - its dashboard and Models page name it
MODEL = "DeepSeek-V4.1-Flash-1214"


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


def files_of(tag: str, src: Path, engram: Path, dspark: Path, vision: Path) -> dict:
    """The tag's files, each a list of paths, all present - else a stop naming what's missing."""
    w = WEIGHTS[tag]
    f = {"gguf": [src / n for n in w["gguf"]], "engram": [engram / n for n in w["engram"]],
         "dspark": [dspark / n for n in DSPARK], "vision": [vision / n for n in VISION]}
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


def verify(tag: str, files: list[Path], d: Path) -> None:
    rec = d / "verified.json"
    now = stamp(files)
    if read_json(rec).get("files") == now:
        say("files already verified")
        return
    want = {**WEIGHTS[tag]["gguf"], **WEIGHTS[tag]["engram"], **DSPARK, **VISION}
    gb = sum(f.stat().st_size for f in files) / 1e9
    say(f"checking {len(files)} files' SHA-256 (once; minutes for {gb:.0f} GB) ...")
    with ThreadPoolExecutor(max_workers=min(4, len(files))) as pool:   # hashlib frees the GIL: the disk sets the pace
        got = dict(zip(files, pool.map(sha256, files)))
    bad = [f"{f.name}: {h}, want {want[f.name]}" for f, h in got.items() if h != want[f.name]]
    if bad:
        die("SHA-256 mismatch (a damaged or partial download; download it again): " + "; ".join(bad))
    write_json(rec, {"tag": tag, "files": now})
    say("every file matches its SHA-256")


def pack_argv(tag: str, f: dict, out: Path, python: str = str(MAYA / ".venv/bin/python"),
              tool: Path = MAYA / "tools/ds4/pack_gguf.py") -> list[str]:
    """pack_gguf.py's command line for a tag's files (f: files_of's), writing to out. One function for the boot and
    for test-maya-ds1214-config, which plans it against the shards' header prefixes (--sizes --dry-run).
      --shards   the quant's own shards in /gguf (Maya-XS: all five, its tables among them)
      --engram   Maya-S / Maya-M: the folder of Maya-XS's table pair, which the pack indexes as the model's tables
      --without  Maya-S / Maya-M: their own table shards (5-6), left out - without it the pack stops at "4 of the 6
                 shards are here"
      --drafter  the 1214 drafter's .json; --vision the tower's folder (the pack takes its geometry from vision.json)"""
    w = WEIGHTS[tag]
    argv = [python, str(tool), "--model", str(f["gguf"][0].parent), "--out", str(out),
            "--drafter", str(next(p for p in f["dspark"] if p.suffix == ".json")),
            "--vision", str(f["vision"][0].parent)]
    if w["engram"]:
        argv += ["--engram", str(f["engram"][0].parent), "--without", *w["without"]]
    return argv + ["--shards", *[p.name for p in f["gguf"]]]


def has_vision(p: Path) -> bool:
    """The pack holds the vision tower: its geometry is in ds4.txt (maya.py ds4_pack_has_vision's test)."""
    try:
        return any(line.startswith("vision.num_hidden_layers ")
                   for line in (p / "ds4.txt").read_text(encoding="utf-8", errors="replace").splitlines())
    except OSError:
        return False


def pack(tag: str, f: dict, d: Path, repack: bool) -> Path:
    p = d / "pack"
    files = [x for ps in f.values() for x in ps]
    rec = read_json(p / "sources.json").get("files")
    if not repack and (p / "tensors.txt").is_file() and rec == stamp(files) and has_vision(p):
        say(f"pack up to date: {p}")
        return p
    why = "REPACK=1" if repack else ("no pack yet" if not (p / "tensors.txt").is_file() else
                                     "a file changed after the pack was built" if rec != stamp(files) else
                                     "the pack has no vision tower")
    say(f"building the pack ({why}; seconds: it indexes the files, no weights copied) ...")
    tmp = d / "pack.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    r = subprocess.run(pack_argv(tag, f, tmp), cwd=str(MAYA))
    if r.returncode != 0:
        die(f"tools/ds4/pack_gguf.py stopped (exit {r.returncode}); the old pack, if any, is unchanged")
    if not has_vision(tmp):
        die(f"the pack built in {tmp} has no vision tower although {f['vision'][0].parent} was given; the old pack, "
            "if any, is unchanged")
    write_json(tmp / "sources.json", {"files": stamp(files)})
    if p.exists():
        for keep in ("expert-profile.bin", "slots"):   # the learned routing counts, saved conversations
            if (p / keep).exists():
                shutil.move(str(p / keep), str(tmp / keep))
        shutil.rmtree(p)
    os.replace(tmp, p)
    say(f"pack built: {p}")
    return p


def seed_profile(p: Path) -> None:
    """The engine places experts by the routing counts in <pack>/expert-profile.bin and keeps adding to them; a new
    pack starts from DeepSeek's shipped profile, as Maya's setup does (1214 has 1017's geometry: 40 layers x 384
    routed experts, the shipped profile's)."""
    prof = p / "expert-profile.bin"
    if not prof.exists():
        shutil.copyfile(MAYA / "data/expert-profile-ds4.bin", prof)
        say("expert profile seeded from data/expert-profile-ds4.bin")


def config(tag: str, d: Path, p: Path, a) -> Path:
    gpus = [int(g) for g in a.gpus.split(",") if g.strip() != ""]
    keys, sampling, args, notes = ds1214_settings.settings(tag)   # checked once already at the start of main()
    # --tp 1: a layer split on two or four GPUs (each GPU its own layers, whole experts) - what Maya's setup writes for
    # a GGUF, whose experts split only in whole blocks (maya.py write_config_ds4); on one GPU --threads on, the chunked
    # prompt path Maya's setup turns on there (measured faster on one card). DSpark on: the slugs are the drafter's
    # (Maya's setup writes none until its own calibration finds drafting pays). The vision tower in the pack is read
    # (no --vision off): its weights stay in RAM, about 320 MB of VRAM while a picture is read
    cfg_args = ["--pack", str(p), "--max-context", str(a.context), "--tp", str(a.tp), "--dspark", "on"]
    if len(gpus) <= 1:
        cfg_args += ["--threads", "on"]
    cfg = {
        "exe": str(MAYA / "build/maya-ds4"),
        "args": cfg_args,
        "cwd": str(MAYA),
        "tokenizer": str(p / "tokenizer"),
        "model_name": ds1214_settings.DEFAULT_NAME,  # SERVED_NAME replaces it (ds1214_settings.py)
        "gpu": gpus,
        "sampling": sampling,                         # the quant's own (ds1214_settings.TAG_SAMPLING) unless TEMP ... say
        "lib_dirs": [],
        "port": 8080,
        "host": "0.0.0.0",
        "log": str(d / "maya-ds4.log"),
        "installer": {"family": "deepseek", "quant": MODEL, "ds4_quant": tag,
                      "written_by": "club-3090 ds1214_prepare.py"},
    }
    cfg.update(keys)                                  # reasoning_effort (high unless set), thinking_budget, model_name
    cfg["args"] += args                               # --cpu-threads, --mmap-experts
    for n in notes:
        say(n)
    out = d / "maya-ds4.json"
    write_json(out, cfg)
    shown = ", ".join([f"{k}={v}" for k, v in keys.items()] + [f"sampling.{k}={v}" for k, v in sampling.items()]
                      + [" ".join(args)])
    say(f"config: {out} (GPUs {gpus}, --tp {a.tp}, context {a.context}; {shown})")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=sorted(WEIGHTS))
    ap.add_argument("--src", default="/gguf")
    ap.add_argument("--engram", default="/engram")
    ap.add_argument("--dspark", default="/dspark")
    ap.add_argument("--vision", default="/vision")
    ap.add_argument("--data", default="/data")
    ap.add_argument("--context", type=int, default=65536)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--verify", default="1")
    ap.add_argument("--repack", default="0")
    a = ap.parse_args()
    try:
        ds1214_settings.settings(a.tag)               # a bad setting stops here, before the SHA-256 check and the pack
    except ds1214_settings.Bad as e:
        die(str(e))
    d = Path(a.data) / a.tag
    d.mkdir(parents=True, exist_ok=True)
    f = files_of(a.tag, Path(a.src), Path(a.engram), Path(a.dspark), Path(a.vision))
    if a.verify != "0":
        verify(a.tag, [x for ps in f.values() for x in ps], d)
    else:
        say("VERIFY=0: the files' SHA-256 is not checked")
    p = pack(a.tag, f, d, a.repack == "1")
    seed_profile(p)
    config(a.tag, d, p, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
