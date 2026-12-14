"""safetensors I/O on numpy (no torch): a checked reader for untrusted files and two writers.

Reader (`Source`): a checkpoint directory (model.safetensors.index.json, else every *.safetensors in it) or one file.
Headers are parsed strictly before any data is touched: the header length, every data_offsets range inside the file,
the byte size of every tensor equal to its shape x dtype, a known dtype; a name in two files is refused. Tensors are
read with np.memmap (copy on demand), so a 19 GB checkpoint needs no RAM beyond the tensors in use.

Dtypes stay raw where numpy has no type: BF16 -> np.uint16 bits, F8_* -> np.uint8 bits (`dtype(name)` says which).

Writers:
* `save_file(tensors, path, metadata=None)`: the byte layout of safetensors.torch.save_file (0.4 .. 0.8): tensors
  sorted by dtype (the library's enum order, largest first) then name, the JSON header in data order with
  `__metadata__` first, padded with spaces to 8 bytes. tools/convert_flash_next.py writes through it; its output is
  byte-identical to the library's (tests/test_qformats.py checks it against the library when torch is installed).
* `Writer(path, plan, meta)`: streaming, header first from a planned (name, dtype, shape, nbytes) list, then the tensors
  in that order (peak RAM = one tensor), written to <path>.part and renamed at close.
"""
import json
import math
import mmap
import os
import struct

import numpy as np

# safetensors dtype -> (numpy dtype of the raw values, bytes per element)
NP = {"BOOL": np.bool_, "U8": np.uint8, "I8": np.int8, "F8_E5M2": np.uint8, "F8_E4M3": np.uint8, "I16": np.int16,
      "U16": np.uint16, "F16": np.float16, "BF16": np.uint16, "I32": np.int32, "U32": np.uint32, "F32": np.float32,
      "F64": np.float64, "I64": np.int64, "U64": np.uint64}
ESIZE = {k: np.dtype(v).itemsize for k, v in NP.items()}
# the library's Dtype enum order (save order = descending); only the dtypes whose place was checked against the library
_ORDER = ["BOOL", "U8", "I8", "F8_E5M2", "F8_E4M3", "I16", "U16", "F16", "BF16", "I32", "U32", "F32", "F64", "I64", "U64"]
_RANK = {d: i for i, d in enumerate(_ORDER)}
MAX_HEADER = 100 << 20
# files of a converted checkpoint or a drafter that a directory scan of shards leaves out
SIDE = ("model_mtp", "dflash", "ngram_int8")


class FormatError(ValueError):
    """a file that is not the safetensors it claims to be (names the file and the tensor)"""


def read_header(path):
    """{name: {"dtype", "shape", "data_offsets"}}, metadata; checked against the file size"""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        b = f.read(8)
        if len(b) != 8:
            raise FormatError(f"{path}: not a safetensors file (shorter than 8 bytes)")
        n = struct.unpack("<Q", b)[0]
        if n > MAX_HEADER or n > size - 8:
            raise FormatError(f"{path}: header length {n} does not fit the file ({size} bytes)")
        try:
            h = json.loads(f.read(n))
        except ValueError as ex:
            raise FormatError(f"{path}: header is not JSON ({ex})") from None
    if not isinstance(h, dict):
        raise FormatError(f"{path}: header is not a JSON object")
    meta = h.pop("__metadata__", None)
    data = size - 8 - n
    spans = []
    for k, v in h.items():
        if not isinstance(v, dict) or v.get("dtype") not in NP or not isinstance(v.get("shape"), list) \
                or not isinstance(v.get("data_offsets"), list) or len(v["data_offsets"]) != 2:
            raise FormatError(f"{path}: {k}: unknown dtype or malformed entry {str(v)[:120]}")
        sh, (o0, o1) = v["shape"], v["data_offsets"]
        if not all(type(x) is int and x >= 0 for x in sh + [o0, o1]) or not o0 <= o1 <= data:
            raise FormatError(f"{path}: {k}: data_offsets {v['data_offsets']} outside the {data} data bytes")
        need = math.prod(sh) * ESIZE[v["dtype"]]  # Python ints: no overflow
        if need != o1 - o0:
            raise FormatError(f"{path}: {k}: {v['dtype']} {sh} needs {need} bytes, the entry holds {o1 - o0}")
        if o1 > o0:
            spans.append((o0, o1, k))
    spans.sort()
    for (a0, a1, ka), (b0, b1, kb) in zip(spans, spans[1:]):  # overlapping tensors would alias (gaps are tolerated)
        if b0 < a1:
            raise FormatError(f"{path}: {ka} and {kb} overlap (data_offsets [{a0}, {a1}] / [{b0}, {b1}])")
    return h, meta, 8 + n


class Source:
    """name -> tensor over a checkpoint dir or a single file (see the module doc). A directory reads model.safetensors
    when it exists, else the files of model.safetensors.index.json, else every *.safetensors; `files` overrides."""

    def __init__(self, path, files=None):
        try:
            if os.path.isfile(path):
                self.d, names = os.path.dirname(path), [os.path.basename(path)]
            else:
                self.d = path
                ix = os.path.join(path, "model.safetensors.index.json")
                if files is not None:
                    names = list(files)
                elif os.path.exists(os.path.join(path, "model.safetensors")):
                    names = ["model.safetensors"]  # single-file layout (side files such as model_mtp*.safetensors apart)
                elif os.path.exists(ix):
                    wm = json.load(open(ix)).get("weight_map") or {}
                    if not isinstance(wm, dict) or not all(isinstance(x, str) for x in wm.values()):
                        raise FormatError(f"{ix}: weight_map is not a name -> file map")
                    names = sorted(set(wm.values()))
                else:  # every shard, without the side files of a converted checkpoint / drafters
                    names = sorted(f for f in os.listdir(path) if f.endswith(".safetensors") and not f.startswith(SIDE))
            self.info, self.where, self.base, self.meta, self._mm = {}, {}, {}, {}, {}
            for fn in names:
                if os.path.basename(fn) != fn or fn in ("", ".", ".."):
                    raise FormatError(f"{path}: index names a file outside the directory: {fn!r}")
                p = os.path.join(self.d, fn)
                h, meta, base = read_header(p)
                self.meta[fn], self.base[fn] = meta, base
                for k, v in h.items():
                    if k in self.where:
                        raise FormatError(f"{k} is in both {self.where[k]} and {fn}")
                    self.where[k], self.info[k] = fn, v
        except (OSError, ValueError, TypeError) as ex:
            if isinstance(ex, FormatError):
                raise
            raise FormatError(f"{path}: {type(ex).__name__}: {ex}") from None

    def __contains__(self, k):
        return k in self.where

    def keys(self, prefix=""):
        return [k for k in self.where if k.startswith(prefix)]

    def dtype(self, k):
        return self.info[k]["dtype"]

    def shape(self, k):
        return tuple(self.info[k]["shape"])

    def nbytes(self, k):
        o = self.info[k]["data_offsets"]
        return o[1] - o[0]

    def _map(self, fn):
        if fn not in self._mm:
            with open(os.path.join(self.d, fn), "rb") as f:
                self._mm[fn] = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        return self._mm[fn]

    def raw(self, k):
        """bytes of the tensor (memoryview into the mapped file)"""
        fn, v = self.where[k], self.info[k]
        o0, o1 = v["data_offsets"]
        return memoryview(self._map(fn))[self.base[fn] + o0:self.base[fn] + o1]

    def get(self, k):
        """a numpy copy, raw values for BF16 / F8 (see NP)"""
        v = self.info[k]
        return np.frombuffer(self.raw(k), dtype=NP[v["dtype"]]).reshape(v["shape"]).copy()

    def close(self):
        for m in self._mm.values():
            try:
                m.close()
            except BufferError:  # a view still alive: the map goes with it
                pass
        self._mm = {}


def _dt(a):
    """safetensors dtype of a numpy array passed to the writers: (array, "BF16") / (array, "F8_E4M3") tag raw values"""
    if isinstance(a, tuple):
        arr, d = a
        if np.dtype(NP[d]).itemsize != arr.dtype.itemsize:
            raise ValueError(f"{d} values in a {arr.dtype} array")
        return arr, d
    for d, t in (("BOOL", np.bool_), ("U8", np.uint8), ("I8", np.int8), ("I16", np.int16), ("U16", np.uint16),
                 ("F16", np.float16), ("I32", np.int32), ("U32", np.uint32), ("F32", np.float32), ("F64", np.float64),
                 ("I64", np.int64), ("U64", np.uint64)):
        if a.dtype == t:
            return a, d
    raise ValueError(f"no safetensors dtype for {a.dtype}")


def _header(entries, metadata):
    hdr = {}
    if metadata is not None:
        hdr["__metadata__"] = metadata
    off = 0
    for name, d, shape, nb in entries:
        hdr[name] = {"dtype": d, "shape": [int(x) for x in shape], "data_offsets": [off, off + nb]}
        off += nb
    h = json.dumps(hdr, separators=(",", ":"), ensure_ascii=False).encode()
    return struct.pack("<Q", len(h) + (-len(h) % 8)) + h + b" " * (-len(h) % 8)


def save_file(tensors, path, metadata=None):
    """safetensors.torch.save_file's layout (module doc). tensors: {name: np.ndarray | (np.ndarray, dtype)}"""
    items = []
    for name, a in tensors.items():
        arr, d = _dt(a)
        if d not in _RANK:
            raise ValueError(f"{name}: {d} has no checked place in the save order")
        items.append((name, d, arr if arr.flags.c_contiguous else arr.copy(order="C")))  # (keeps 0-d shapes)
    items.sort(key=lambda t: (-_RANK[t[1]], t[0]))
    with open(path, "wb") as f:
        f.write(_header([(n, d, a.shape, a.nbytes) for n, d, a in items], metadata))
        for _, _, a in items:
            f.write(memoryview(a.reshape(-1)).cast("B") if a.size else b"")


class Writer:
    """streaming writer (module doc). plan: [(name, dtype, shape, nbytes)] in file order"""

    def __init__(self, path, plan, meta=None):
        self.plan, self.path, self.i = plan, path, 0
        self.f = open(path + ".part", "wb")
        self.f.write(_header(plan, meta))

    def put_chunks(self, name, chunks):
        """the planned tensor `name` from an iterable of row chunks (numpy arrays of its dtype, or bytes): the bytes
        must add up to the planned size"""
        pn, pd, shape, nb = self.plan[self.i]
        if pn != name:
            raise ValueError(f"writer: got {name}, planned {pn}")
        got = 0
        for c in chunks:
            b = c if isinstance(c, (bytes, memoryview)) else memoryview(
                (c if c.flags.c_contiguous else c.copy(order="C")).reshape(-1)).cast("B")
            self.f.write(b)
            got += len(b)
        if got != nb:
            raise ValueError(f"writer: {name} has {got} bytes, planned {nb}")
        self.i += 1

    def put(self, name, a):
        pn, pd, shape, nb = self.plan[self.i]
        arr, d = _dt(a) if not isinstance(a, (bytes, memoryview)) else (None, pd)
        if pn != name or d != pd or (arr is not None and list(arr.shape) != list(shape)):
            raise ValueError(f"writer: got {name} {d} {None if arr is None else list(arr.shape)}, planned {pn} {pd} {shape}")
        b = a if arr is None else memoryview((arr if arr.flags.c_contiguous else arr.copy(order="C")).reshape(-1)).cast("B")
        if len(b) != nb:
            raise ValueError(f"writer: {name} has {len(b)} bytes, planned {nb}")
        self.f.write(b)
        self.i += 1

    def close(self):
        if self.i != len(self.plan):
            raise ValueError(f"writer: {self.i} of {len(self.plan)} tensors written")
        self.f.close()
        os.replace(self.path + ".part", self.path)

    def abort(self):
        self.f.close()
        if os.path.exists(self.path + ".part"):
            os.remove(self.path + ".part")


# ---------------------------------------------------------------- bf16 / fp16 helpers (numpy)
def bf16_to_f32(u16):
    """raw bf16 bits (uint16) -> float32, exact"""
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(x):
    """float32 -> raw bf16 bits, round to nearest even (torch's .to(torch.bfloat16) for finite values); NaN stays NaN"""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    nan = np.isnan(np.asarray(x, dtype=np.float32))
    if nan.any():
        r = np.where(nan, ((u >> 16) | 0x40).astype(np.uint16), r)
    return r


def to_f32(a, d):
    """values of a raw tensor as float32 (BF16 bits, F16, F32); exact for these dtypes"""
    if d == "BF16":
        return bf16_to_f32(a)
    if d in ("F16", "F32"):
        return np.asarray(a, dtype=np.float32)
    raise FormatError(f"{d} scales: only BF16 / F16 / F32 are read")
