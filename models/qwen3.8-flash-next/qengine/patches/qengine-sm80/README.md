# qengine-sm80: Qwen3.8-Flash-Next on two CMP 170HX (sm_80)

The author's image (`ghcr.io/bpx03/qengine:2.7.1-vision`, digest in the compose) has no code for sm_80 cards.
`build.sh` rebuilds `libqflash.so` and `libqengine.so` for sm_80 from the same source commit (`6c62e6df`, QEngine
2.7.1), in the author's build environment (CUDA 13.1.1, `Dockerfile.builder`), with the patches below. The compose
mounts the result over `/app/build/` in the unchanged image. QEngine is MIT.

```bash
# from the repo root
bash scripts/setup.sh qengine/qwen38-flash-next-dual                        # weights, 129 GB
bash models/qwen3.8-flash-next/qengine/patches/qengine-sm80/build.sh 80     # ~4 min, needs only docker
f="$(bash scripts/settings.sh compose-env-file)"
docker compose --env-file "$f" -f models/qwen3.8-flash-next/qengine/compose/dual/qengine-int4/mtp-sm80.yml up -d
rm -f "$f"
```

The output folder's name carries a hash of the patches. After changing a patch, set `QENGINE_LIB_DIR` to the new folder.

| Patch | What it does | Why |
|---|---|---|
| 0001 | YaRN (context above 262,144) with the K/V pool in VRAM; `FLASH_POOL_TOKENS` sizes that pool, shared by all slots | upstream needs the pool in host RAM for it, as a 24 GB card can't hold more; 64 GB cards can |
| 0002 | Reads a prompt's n-gram rows from NVMe in parallel, ahead of the prefill | the misses were one 4 KB read at a time |
| 0003 | Copies a decode step's n-gram rows with 16 threads | that copy was half of the GPU time at 16 conversations with a cold cache |
| 0004 | `FLASH_NGRAM_WARM=1` reads the 52 GB table into the page cache after the start | close to the speed of pinned memory, and the system can take the memory back |
| 0005 | Copies serially until a step misses the page cache | 0003's threads cost more than they save on cached rows |
| 0006 | The patches' settings treat an empty value as the default | as upstream does |

- The table stays on NVMe behind the page cache: 52 GB of free host RAM is worth having, but isn't pinned.
- **Benchmark only after the log says `n-gram table warm in the page cache`** (4-7 minutes after ready).
- `FLASH_PAR=pp` (a layer pipeline) is the default here. On QEngine 1.3.4 it doubled prefill and won from about 4
  conversations up; `FLASH_PAR=tp` decoded 10-15 % faster for one.
- Measurements: the compose header.
