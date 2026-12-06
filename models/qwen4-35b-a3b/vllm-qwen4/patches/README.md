# Qwen4-35B-A3B on `vllm-qwen4`: file overlays for the patched one-card stack

The overlays of `vllm/qwen4-35b-a3b-single-fast` (`../compose/single/autoround-int4-fp8ple/humming-w8-mtp.yml`), recorded in
`scripts/lib/profiles/patches.yml` as `vllm-qwen4-humming-w4a8` and `vllm-qwen4-club3090-w8`. Every `.py` here is a WHOLE-FILE copy of a file in the image
`vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286` (vLLM's day-0
Qwen4 image, vllm-project/vllm#71659), changed and mounted read-only over the original. **They are tied to
that digest:** on any other image they would silently replace newer code. Re-derive them on a re-pin.

| File | Mounted over | What changed |
|---|---|---|
| `vllm-humming-w4a8/humming.py` | `vllm/model_executor/layers/quantization/humming.py` | club-3090's `vllm-humming-w4a8` fixes (`models/qwen3.8-27b/vllm/patches/vllm-humming-w4a8/apply.py`, applied to this image's copy, all 3 anchors matched): vllm#68194 fallback init (upstream PR vllm#68202), vllm#68195 placeholder weight, and the `[humming-w4a8] effective activations a_dtype=…` log line |
| `club3090-w8/club3090_w8.py` | new file `vllm/model_executor/layers/club3090_w8.py` | lulakien's W8 kernel (lulakien/inkling2-mini-3090-recipe `patches/w8_gemm.py` @9f246b3a, Apache-2.0, as vendored in vllm-inkling r2) + club-3090 hooks: int8 per-channel LM head / hyper-connections / shared experts (`VLLM_QWEN4_W8=head,hc,shared`), input embedding in pinned host memory (`VLLM_EMBED_HOST=1`), custom op `vllm::club3090_w8_mm` |
| `club3090-w8/logits_processor.py` | `vllm/model_executor/layers/logits_processor.py` | `_apply_head` runs the int8 head when the module carries one (4 lines) |
| `club3090-w8/loader_utils.py` | `vllm/model_executor/model_loader/utils.py` | calls `club3090_post_load(model)` at the end of `process_weights_after_loading` (2 lines) |
| `config-humming.json` | the checkpoint's `config.json` | the published config (HF wasifb/Qwen4-35B-A3B-AutoRound-W4A16 @5c860bf0) + `quantization_config.modules_to_not_convert: ["indexer.index_qk_proj"]`: humming ignores AutoRound's `extra_config`, so without it the BF16 indexer is fused into the INT4 q/k/v projection and loading fails |

**Provenance.** `vllm-humming-w4a8` is the catalogued fix set of `models/qwen3.8-27b/vllm/patches/vllm-humming-w4a8/` (vllm#68194 via the open PR vllm#68202; vllm#68195, filed by us) applied to this image's copy. `club3090-w8` vendors lulakien's W8 kernel (Apache-2.0, the one vllm-inkling bakes in) with our Qwen4 hooks: an exception to the upstream-first rule, approved by the maintainer on 2026-12-06 (one-card context 92,928 → 223,872 tokens against W4A8 alone, MTP n=1). Both go when the slug moves to vllm-stable, once a vLLM release carries Qwen4 (vllm#71659).

Measured on the stock and patched stacks (2026-12-04): the compose header's MEASURED block.
