# Kernel & Attention Backend Matrix (replaced)

This page (last updated 2026-05-15) was replaced by [TUNING_PLAYBOOK.md](TUNING_PLAYBOOK.md). Its main 3090 tip, "use FlashInfer wherever possible", no longer holds on vLLM: the KV dtype decides which attention backends are candidates, and the DFlash2 drafter needs `FLASH_ATTN` (playbook rows 1.2 and 1.3).

- A slow or failing config, kernel and backend choice included: [TUNING_PLAYBOOK.md](TUNING_PLAYBOOK.md)
- Dtype × kernel × hardware facts: [DTYPE_MATRIX.md](DTYPE_MATRIX.md)
- Which engine for which workload: [INFERENCE_ENGINES.md](INFERENCE_ENGINES.md) and the [engine index](engines/README.md)
