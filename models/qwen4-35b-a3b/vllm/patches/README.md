# Qwen4-35B-A3B on `vllm-stable`: one config file

`config-humming.json` is mounted over the checkpoint's `config.json` by `vllm/qwen4-35b-a3b-single-fast`
(`../compose/single/autoround-int4-fp8ple/humming-mtp.yml`). It is the published config (HF
`wasifb/Qwen4-35B-A3B-AutoRound-W4A16`) plus one key:

```json
"quantization_config": { "modules_to_not_convert": ["indexer.index_qk_proj"], … }
```

vLLM's humming backend ignores AutoRound's `extra_config`, which is where the checkpoint says the sparse-attention indexer is
BF16. Without the key the indexer is fused into the INT4 q/k/v projection and loading fails. It is a data file, not engine code, so
it has no `patches.yml` entry.

The slug's engine patches are the shared ones in `models/qwen3.8-27b/vllm/patches/`: `vllm-humming-w4a8`, `vllm-effort-budget` and
`vllm-default-thinking-budget`.

**Gone with the move to vLLM v0.36.0 (2026-12-28):** the four whole-file overlays of the retired `vllm-qwen4` engine. vLLM now has the
int8 LM head (`--quantization-config` with a target on the head) and the input embedding in host memory (`--cpu-offload-params
embed_tokens`) as options, and its own 3090 kernels for the hyper-connection mixers, which read the BF16 weights our int8 copy used
to replace. The int8 kernel by lulakien that the overlays carried is still baked into the `vllm-inkling` image.
