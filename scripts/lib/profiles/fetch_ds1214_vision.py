"""DeepSeek-V4.1-Flash-1214's image encoder weights for QEngine: <set folder>/vision/vision.safetensors (0.97 GB).

    python3 scripts/lib/profiles/fetch_ds1214_vision.py <MODEL_DIR>/deepseek-v4.1-flash-1214-qengine-gguf

QEngine's GGUF set holds the text model only, and no repo holds this file: its 309 tensors sit inside DeepSeek's own
300 GB checkpoint. This reads only their bytes, with range requests, and writes the file QEngine's own
tools/dsv4/get_vision.py writes (bpx03/QEngine, MIT; the tensor choice and the layout are its), byte for byte. Unlike
that script it needs no container, pins DeepSeek's revision and checks the SHA-256 before the file gets its name.

setup.sh runs it after the set (`extra_fetch:` in models/deepseek-v4.1-flash-1214.yml). Exit 0: the file is there;
1: it isn't, and nothing half-written has its name. Standard library only.
"""
import hashlib
import http.client
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
REVISION = "1589ebaad349c28fa53ee02584ff0b48c1728522"
SIZE = 970634280
SHA256 = "bbf2bf3fbd21bb03c9f80939252cd243bc0bd67412c898e61304279258d7705a"
OUT = os.path.join("vision", "vision.safetensors")
TRIES = 6


def say(msg):
    print(f"[images]  {msg}", flush=True)


def get(name, start=None, end=None):
    """The bytes [start, end) of a file in the repo, or all of it. The CDN answers 5xx now and then: try again."""
    base = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    want = None if start is None else end - start
    for left in range(TRIES - 1, -1, -1):
        req = urllib.request.Request(f"{base}/{REPO}/resolve/{REVISION}/{name}", headers={"User-Agent": "club-3090"})
        if want is not None:
            req.add_header("Range", f"bytes={start}-{end - 1}")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read() if want is None else r.read(want + 1)
            if want is not None and len(data) != want:
                raise OSError(f"{len(data)} bytes instead of {want}")
            return data
        except (OSError, http.client.HTTPException) as e:
            gone = isinstance(e, urllib.error.HTTPError) and 400 <= e.code < 500 and e.code not in (408, 429)
            if gone or not left:
                raise OSError(f"{name}: {e}") from e
            time.sleep(float(os.environ.get("FETCH_RETRY_WAIT_S", "2")) * (TRIES - left))


def wanted(key):
    return key.startswith(("vision.", "aligner.", "image_")) or (
        key.startswith(("layers.", "mtp.")) and key.endswith("gate.bias_vl"))


def tensors(shard, keys):
    n = struct.unpack("<Q", get(shard, 0, 8))[0]
    head = json.loads(get(shard, 8, 8 + n))
    out = []
    for k in keys:
        a, b = head[k]["data_offsets"]
        out.append((k, head[k]["dtype"], head[k]["shape"], get(shard, 8 + n + a, 8 + n + b)))
    return out


def build():
    """The file's content, in pieces."""
    shards = {}
    for k, f in json.loads(get("model.safetensors.index.json"))["weight_map"].items():
        if wanted(k):
            shards.setdefault(f, []).append(k)
    with ThreadPoolExecutor(6) as pool:
        got = sorted((t for part in pool.map(lambda f: tensors(f, shards[f]), shards) for t in part), key=lambda t: t[0])
    head, at = {}, 0
    for k, dtype, shape, data in got:
        head[k] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + len(data)]}
        at += len(data)
    h = json.dumps(head).encode()
    h += b" " * (-len(h) % 8)
    return [struct.pack("<Q", len(h)) + h] + [data for *_, data in got]


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main(argv):
    if len(argv) != 2 or argv[1].startswith("-"):
        print(__doc__, file=sys.stderr)
        return 1
    if not os.path.isdir(argv[1]):
        say(f"no such folder: {argv[1]}")
        return 1
    out = os.path.join(argv[1], OUT)
    if os.path.isfile(out):
        if os.path.getsize(out) == SIZE and sha256_of(out) == SHA256:
            say(f"{OUT} is already there (SHA-256 checked).")
        else:   # someone's own: QEngine's script run against another revision, for example
            say(f"{OUT} is there but isn't the file we tested. Left alone; delete it and run this again for ours.")
        return 0
    say(f"DeepSeek's image encoder: {SIZE / 1e9:.2f} GB, cut out of {REPO} ...")
    try:
        parts = build()
        got = hashlib.sha256()
        for p in parts:
            got.update(p)
        if got.hexdigest() != SHA256:
            say(f"what came back isn't the file we tested (SHA-256 {got.hexdigest()}): nothing written.")
            return 1
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out + ".part", "wb") as f:
            for p in parts:
                f.write(p)
        os.replace(out + ".part", out)
    except (OSError, ValueError, KeyError, struct.error) as e:
        if os.path.exists(out + ".part"):
            os.unlink(out + ".part")
        say(f"failed: {e}")
        return 1
    say(f"{OUT}: done (SHA-256 checked).")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
