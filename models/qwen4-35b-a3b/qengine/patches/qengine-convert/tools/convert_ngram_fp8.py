#!/usr/bin/env python3
# ruff: noqa: E401, F401  -- club-3090: QEngine's own code, vendored unchanged (../README.md); this line is the only addition
"""FP8 (E4M3 + global scale) n-gram table -> QEngine INT8 row layout.

vcerny/ThinkingCap-...-FP8NGram (Flash-Next) stores the PLE table as (Qwen4-35B-A3B FP8 exports: [1250028, 128] shards and a
BF16 scale; the shape and the scale dtype are read from the file)
  model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_<i>.weight  F8_E4M3 [2500012,160]
  model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale     F32 [1]   (global)
QEngine wants ngram_int8.safetensors with per-row symmetric INT8:
  ...ngram_q8.shard_<i>  U8 [2500012,162]   160 x int8 then the row's fp16 scale  (x = q * scale)

Usage: convert_ngram_fp8.py --model DIR --out FILE [--workers N]
  --out is required: write it into the converter's output directory (DST/ngram_int8.safetensors; create DST first),
  then run convert_flash_next.py with QE_NGRAM_EXTERNAL=1 (its index points at DST/ngram_int8.safetensors and it
  checks the file). Not into the source DIR: the converter reads every *.safetensors there.
The source shards are memory-mapped and converted in chunks of 250K rows (numpy only, spawn workers).
"""
import argparse, json, os, struct, sys, time
import multiprocessing as mp
import numpy as np

ROWS, DIM, RB = 2500012, 160, 162
PRE = "model.language_model.layers.1.ple.ple_embedding."
NSHARD = 128
CHUNK = 250000


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def e4m3_lut():
    """uint8 -> float32 of every F8_E4M3 (fn) code: bias 7, subnormals at exponent 0, S.1111.111 = NaN"""
    b = np.arange(256)
    s = np.where(b >> 7, -1.0, 1.0)
    e, m = (b >> 3) & 15, b & 7
    v = np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e - 7.0))
    v = np.where((e == 15) & (m == 7), np.nan, v)
    return (s * v).astype(np.float32)


def shard(job):
    i, src, soff, out, obase, rows, chunk, gscale, dim = job
    rb = dim + 2
    lut = e4m3_lut()
    w = np.memmap(src, dtype=np.uint8, mode="r", offset=soff, shape=(rows, dim))
    o = np.memmap(out, dtype=np.uint8, mode="r+", offset=obase + i * rows * rb, shape=(rows, rb))
    for r0 in range(0, rows, chunk):
        x = lut[np.asarray(w[r0:r0 + chunk])] * gscale
        sf = np.abs(x).max(axis=1) / 127.0
        sf[sf == 0] = 1.0
        q = np.clip(np.rint(x / sf[:, None]), -127, 127).astype(np.int8)
        o[r0:r0 + chunk, :dim] = q.view(np.uint8)
        o[r0:r0 + chunk, dim:] = sf.astype(np.float16).view(np.uint8).reshape(-1, 2)
    o.flush()
    del o
    return i


def main():  # everything with side effects stays here: the spawn workers re-import this module
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="source model dir (FP8 n-gram shards + model.safetensors.index.json)")
    ap.add_argument("--out", required=True, help="output file, normally DST/ngram_int8.safetensors of convert_flash_next.py")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = a.out

    idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
    sk = f"{PRE}ngram_embedding.weight_scale"
    sp = os.path.join(a.model, idx[sk])
    h, base = header(sp)
    t = h[sk]
    assert t["dtype"] in ("F32", "BF16") and int(np.prod(t["shape"])) == 1, (sk, t["dtype"], t["shape"], "expected one F32 / BF16 scale")
    if t["dtype"] == "F32":
        gscale = float(np.fromfile(sp, dtype=np.float32, count=1, offset=base + t["data_offsets"][0])[0])
    else:  # a BF16 global scale (Qwen/Qwen4-35B-A3B-FP8)
        gscale = float((np.fromfile(sp, dtype=np.uint16, count=1, offset=base + t["data_offsets"][0]).astype(np.uint32) << 16).view(np.float32)[0])
    print("global FP8 scale:", gscale, flush=True)

    jobs, srcs = [], {os.path.realpath(sp)}
    s0 = os.path.join(a.model, idx[f"{PRE}ngram_embedding.shard_0.weight"])  # shape from the file (Flash-Next [2500012, 160], Qwen4-35B [1250028, 128])
    ROWS_, DIM_ = header(s0)[0][f"{PRE}ngram_embedding.shard_0.weight"]["shape"]
    RB_ = DIM_ + 2
    hb_cache = {}
    for i in range(NSHARD):
        k = f"{PRE}ngram_embedding.shard_{i}.weight"
        src = os.path.join(a.model, idx[k])
        if src not in hb_cache:
            hb_cache[src] = header(src)
        sh, sbase = hb_cache[src]
        t = sh[k]
        assert t["dtype"] == "F8_E4M3" and t["shape"] == [ROWS_, DIM_], (k, t["dtype"], t["shape"], f"expected F8_E4M3 [{ROWS_}, {DIM_}]")
        srcs.add(os.path.realpath(src))
        jobs.append([i, src, sbase + t["data_offsets"][0], out, None, ROWS_, CHUNK, gscale, DIM_])
    if os.path.realpath(out) in srcs:
        raise SystemExit(f"refusing to overwrite the source {out}")

    # output header (padded to 8 bytes like tools/convert_ngram_int8.py)
    hdr = {"__metadata__": {"format": "pt", "layout": f"per row: {DIM_} x int8 then fp16 scale (x = q * scale)"}}
    off = 0
    for i in range(NSHARD):
        hdr[f"{PRE}ngram_q8.shard_{i}"] = {"dtype": "U8", "shape": [ROWS_, RB_], "data_offsets": [off, off + ROWS_ * RB_]}
        off += ROWS_ * RB_
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(out, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.truncate(8 + len(hb) + off)
    for j in jobs:
        j[4] = 8 + len(hb)

    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as p:  # no fork: a caller that ran torch first deadlocked forked children
        for k, _ in enumerate(p.imap_unordered(shard, [tuple(j) for j in jobs])):
            if (k + 1) % 16 == 0:
                print(f"  {k + 1}/{NSHARD} shards, {time.time() - t0:.0f}s", flush=True)
    print("wrote", out, f"({os.path.getsize(out)/1e9:.1f} GB) in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
