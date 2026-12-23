# QEngine converter for the Qwen4-35B-A3B AutoRound slugs

`qengine/qwen4-35b-a3b-single-autoround` and `-dual-autoround` serve
[`wasifb/Qwen4-35B-A3B-AutoRound-W4A16`](https://huggingface.co/wasifb/Qwen4-35B-A3B-AutoRound-W4A16), the same
download as `vllm/qwen4-35b-a3b-single-fast`. QEngine reads only its own layout, and its image ships no converter, so
the composes run `prepare.sh` from this folder once, at the first start, and serve the folder it writes,
`qwen4-35b-a3b-autoround-int4-fp8ple-qengine/` next to the download (about 40 GB, about 2 minutes on the reference
rig). Later starts find its marker and go straight to the server.

## What's here

| File | Source |
|---|---|
| `tools/qformats/*.py` | [bpx03/QEngine](https://github.com/bpx03/QEngine) tag `v1.7.3` (`7058ef91`), unchanged |
| `tools/convert_flash_next.py` | `v1.7.3` + [bpx03/QEngine#76](https://github.com/bpx03/QEngine/pull/76) (ours, open): a quantized MTP block is repacked onto its INT4 grid; `--keep-bf16` takes `ple.key_proj,ple.value_proj` on Qwen4; Qwen4's own numbers in `config.json`. Plus ours, not in #76: 8-bit (W8A16) GDN / QSA projections in an AutoRound export are dequantised and kept BF16, which the engine quantizes to INT8 g128 at load (before: refused, "only 4-bit") |
| `tools/convert_ngram_fp8.py` | `v1.7.3` + bpx03/QEngine#76: the table shape and a BF16 global scale read from the file (Qwen4's FP8 table is `[1250028, 128]` with a BF16 scale) |
| `LICENSE` | QEngine's MIT license, which covers the files above |

Three of them (`convert_flash_next.py`, `convert_ngram_fp8.py`, `qformats/families.py`) carry one added line, a
`# ruff: noqa: …` naming the rules club-3090's CI lint would report in QEngine's own style; nothing else differs from
the sources above, apart from the 8-bit dense reading in `convert_flash_next.py` (`gptq_bits`, `dequant_gptq8`). Re-add both when you replace `tools/`.
| `prepare.sh` | ours: the checks, the two conversion steps and the marker |

QEngine's MTP draft vocabulary, `token_rank.bin` (its source's `data/flash-next/token_rank.bin`; the Flash-Next and
Qwen4 tokenizers are the same), isn't in the image or here: the repo tracks no binaries. `setup.sh` fetches the same bytes (1 MB, from checkpoint A's
repo) into the converted folder, which is the slugs' `autoround-int4-fp8ple-qengine` weights companion: that is also
what makes the folder exist before the first start. `weights.sh remove` deletes only `token_rank.bin` from it; delete
the folder itself to free the converted files.

## What the conversion does

| Part of the export | Served as |
|---|---|
| Routed experts (trunk and MTP), GDN `in_proj_qkv` / `in_proj_z` / `out_proj` | the export's INT4 codes as they are (sampled matrices checked bit for bit; `prepare.sh` stops otherwise) |
| Attention q/k/v/o (trunk and MTP) | the export's INT4 values as BF16, INT8 at load |
| PLE key / value | the export's BF16, INT8 at load |
| n-gram table | INT8 per row from the export's FP8 table (2.7 % mean row error against BF16, 2.66 % of it FP8's own) |
| Shared expert (trunk and MTP) | **RTN INT4** from the export's BF16 (relative error 0.14–0.19 per matrix): QEngine 1.7.3 refuses a BF16 shared expert next to INT4 experts (`CHECK(wf != 0 \|\| !sh8)`, `src/flash/flash.cu`) |

Measured 2026-12-07 on QEngine 1.7.3 (the stock image): a sign-flip copy of the converted folder (every negative
scale made positive, the codes negated) gave byte-identical greedy output, so the engine's INT4 kernels take
AutoRound's negative scales exactly; MTP drafting on and off gave byte-identical greedy output. The 8-pack on two cards
(this conversion with the n-gram table built from the BF16 original instead of the FP8 one; every other file
byte-identical) scored 111 / 123 thinking off and 127 / 135 on (pass at 1 / 3), level with the vLLM slug on the same
export. Details: bpx03/QEngine#75; the row in `docs/UPSTREAM.md`.

## When to change it

- **A QEngine release carrying #76** (in whatever shape upstream takes it): replace `tools/` with that release's files
  and update `TOOL_ID` in `prepare.sh`, which converts every folder again at its next start. The image still ships no
  converter, so this folder stays; it just stops carrying anything that isn't upstream's.
- **A new export revision:** nothing to do. The marker includes a fingerprint of the export's index and config, so a
  changed download is converted again.
- **A pin bump:** the slugs boot through `switch.sh` like any other; the converter is independent of the engine build,
  but a release that changes the checkpoint layout the Qwen4 engine reads needs a new `TOOL_ID` too.
