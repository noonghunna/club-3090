"""qformats: one quantization-format layer for the QEngine converters (numpy only, no torch).

  sources.py   source readers: a quantized checkpoint's format -> one intermediate form per Linear (QLinear: integer
               codes as packed words, scales, group size, zero point, bits, symmetric; plus the source's own
               dequantization for the exactness check). GPTQ v1 (AutoRound auto_gptq / gptq) and compressed-tensors
               pack-quantized; every other format is refused by name with the reason.
  targets.py   target writers per engine: the 27B / Flash-Next INT4 layout (weight_packed int32 [N, K/8], weight_scale
               [N, K/128]), the 27B INT8 layout, scale conversion, read-back checks; documented slots for GGUF (GLM,
               DSV4) and NVFP4 / MXFP8 (Inkling).
  families.py  family adapters (tensor-name map, quantized modules, the 16-bit refusal rule, config checks, tuned
               extras by shape) and the 27B import pipeline (single model.safetensors + model_mtp.safetensors).
  st.py        safetensors reader (checked headers, memory-mapped) and writers (safetensors' own byte layout).

Command line: tools/import_checkpoint.py (27B imports); tools/convert_flash_next.py reads its GPTQ sources and writes
its files through this layer.
"""
from .sources import Refused  # noqa: F401
