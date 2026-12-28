# qengine-sm80: NemoChonk-Nano-95B-A7B on two CMP 170HX (sm_80)

The author's image (`ghcr.io/bpx03/qengine:2.7.1-vision`, digest in the compose) has no code for sm_80 cards.
`build.sh` rebuilds the two-card Mistral 5 library for sm_80 from the same source commit (`6c62e6df`, QEngine 2.7.1)
with the patches below, and the compose mounts it over `/app/build_mistral5_2/libqmistral5.so` in the unchanged image.
It uses the builder image of the Flash-Next folder (`models/qwen3.8-flash-next/qengine/patches/qengine-sm80/`), so keep
both. QEngine is MIT; the weights keep Mistral's licence.

```bash
# from the repo root
bash scripts/setup.sh qengine/nemochonk-nano-95b-a7b-dual                       # weights, 63 GB
bash models/nemochonk-nano-95b-a7b/qengine/patches/qengine-sm80/build.sh 80     # ~4 min, needs only docker
f="$(bash scripts/settings.sh compose-env-file)"
docker compose --env-file "$f" -f models/nemochonk-nano-95b-a7b/qengine/compose/dual/mxfp4-fp8/mtp-sm80.yml up -d
rm -f "$f"
```

The output folder's name carries a hash of the patches. After changing a patch, set `QENGINE_M5_LIB_DIR` to the new folder.

| Patch | What it does |
|---|---|
| 0001 | `M5_FP8_ACT=0` (the compose's default): K/V in bf16 and activations not rounded to FP8, a mode upstream has for tests only. `M5_FP8_ACT=1` is upstream's FP8, with about twice the pool |
| 0002 | Uses the whole K/V pool of a 64 GB card. The prefill named rows by an address that runs out at 32 GiB, so upstream 2.7.0 and later cap the pool there. The patch names them by number and lifts the cap |

Settings that matter on these cards, all set in the compose:

- **`M5_OWN_FFN=2`** doubles prefill. Unset, a two-card start leaves it off without a log line, as it expects experts in
  host RAM. Prefill tok/s for one new prompt at a time, 9.4K / 30K / 85K tokens: 6,009 / 5,268 / 5,007 unset,
  12,077 / 10,251 / 9,709 with `2`.
- **`CUDA_DEVICE_MAX_CONNECTIONS=2`**: with CUDA's default of 8 hardware queues, waiting streams poll host memory over
  PCIe and slow the copies between the cards.
- **`QE_DECODE_COMM=p2p`** needs working P2P between the cards. `auto` picks host memory here, which was about 20 %
  slower at 8 conversations (QEngine 2.6.1).

Measurements: the compose header.
