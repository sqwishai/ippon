"""NVIDIA ModelOpt checkpoints (`quantization_config.quant_method` "modelopt"), read as the MLX packings they are.

ModelOpt stores an NVFP4 matrix as e2m1 codes two to a byte (the even element in the low nibble), one e4m3 scale per
16 and an fp32 multiplier per tensor (`weight_scale_2`). MLX's NVFP4 is those bytes read four to a uint32, with the
multiplier ippon applies to Ollama's builds. An FP8 matrix is e4m3 values with one fp32 scale per tensor: MLX's MXFP8
with every group scale 1 (e8m0 127) and that scale as the multiplier. So a load renames and reinterprets bytes and
changes no value. The activation scales (`input_scale`) are left out: ippon multiplies fp16 or bf16 activations by the
quantized weights, where NVIDIA's NVFP4 serving on Blackwell quantizes the activations too.

`quantization` gives the per-matrix entries `quantization.Quantization.read` takes; `plan` maps stored tensors (from
their headers, or the arrays MLX loaded) to the names, dtypes and shapes ippon reads, which `Weights.modelopt` applies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .errors import UnsupportedModel
from .quantization import SCALE_2, scales_of
from .safetensors import Tensor

FORMATS = {
    "NVFP4": {"mode": "nvfp4", "bits": 4, "group_size": 16},
    "FP8": {"mode": "mxfp8", "bits": 8, "group_size": 32},
}
UNIT_SCALE = 127  # e8m0's 2^0: an MXFP8 group scale of 1, an FP8 tensor's own scale being its multiplier
E4M3 = ("F8_E4M3", "U8")  # e4m3 bytes as a header names them, and as MLX loads them
LEFT_OUT = ".input_scale"  # the activations' scales, for serving that quantizes them


def configured(config: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """A config's ModelOpt quantization, None when it has none."""
    found = config.get("quantization_config")
    return found if isinstance(found, Mapping) and found.get("quant_method") == "modelopt" else None


def quantization(found: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Each quantized matrix's MLX packing, by its name without `.weight`, from a mixed-precision export's
    `quantized_layers`; UnsupportedModel for another layout."""
    layers = found.get("quantized_layers")
    if found.get("quant_algo") != "MIXED_PRECISION" or not isinstance(layers, Mapping):
        raise UnsupportedModel(f"ModelOpt {found.get('quant_algo')!r}: ippon reads mixed-precision exports")
    if found.get("kv_cache_quant_algo") is not None:
        raise UnsupportedModel(f"ModelOpt KV cache in {found['kv_cache_quant_algo']}: ippon keeps it in fp16 or bf16")
    entries = {}
    for name, layer in layers.items():
        algo = layer.get("quant_algo") if isinstance(layer, Mapping) else None
        if algo not in FORMATS or (algo == "NVFP4" and layer.get("group_size") != 16):
            raise UnsupportedModel(f"{name}: ModelOpt {layer!r} (ippon reads NVFP4 in groups of 16 and FP8)")
        entries[name] = {**FORMATS[algo], "global_scale_convention": "multiplier"}
    return entries


@dataclass(frozen=True)
class Step:
    """One tensor as ippon reads it: its name, dtype and shape, and the stored tensor it is (None: made here, an FP8
    matrix's unit group scales)."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    source: str | None


def plan(found: Sequence[Tensor], layers: Mapping[str, Mapping[str, Any]]) -> list[Step]:
    """The tensors ippon reads from a ModelOpt checkpoint's `found` (headers or loaded arrays), its quantized matrices
    (`quantization`) packed as MLX packs them; UnsupportedModel for a matrix whose tensors don't match its format."""
    by_name = {t.name: t for t in found}
    steps, taken = [], set()
    for base, spec in layers.items():
        weight, scale = by_name.get(base + ".weight"), by_name.get(base + ".weight_scale")
        if weight is None and scale is None:
            continue  # in another file than those read
        if weight is None or scale is None or len(weight.shape) != 2 or weight.dtype not in E4M3:
            raise UnsupportedModel(f"{base}: a ModelOpt {spec['mode']} matrix needs a 2-D byte weight and its scale")
        rows, width = weight.shape
        name = base + ".weight"
        if spec["mode"] == "nvfp4":
            multiplier = by_name.get(base + ".weight_scale_2")
            if width % 8 or scale.dtype not in E4M3 or scale.shape != (rows, width // 8) or multiplier is None:
                raise UnsupportedModel(f"{base}: NVFP4 needs a width in 16s, e4m3 scales per 16 and a weight_scale_2")
            groups = Step(scales_of(name), "U8", scale.shape, scale.name)
        else:
            multiplier, scale_name = scale, None
            if scale.dtype != "F32" or scale.shape not in ((), (1,)) or width % 32:
                raise UnsupportedModel(f"{base}: FP8 needs one fp32 scale per tensor and a width in 32s")
            groups = Step(scales_of(name), "U8", (rows, width // 32), scale_name)
        if multiplier.dtype != "F32" or multiplier.shape not in ((), (1,)):
            raise UnsupportedModel(f"{base}: a per-tensor multiplier must be one fp32 value")
        steps += [
            Step(name, "U32", (rows, width // 4), weight.name),
            groups,
            Step(name + SCALE_2, "F32", multiplier.shape, multiplier.name),
        ]
        taken |= {weight.name, scale.name, multiplier.name}
    for t in found:
        if t.name in taken or t.name.endswith(LEFT_OUT):
            continue
        if t.dtype in E4M3:
            raise UnsupportedModel(f"{t.name}: a ModelOpt {t.dtype} tensor outside its quantized_layers")
        steps.append(Step(t.name, t.dtype, t.shape, t.name))
    return steps


def headers(found: Sequence[Tensor], layers: Mapping[str, Mapping[str, Any]]) -> list[Tensor]:
    """The headers of the tensors ippon reads (`plan`), as admission and `quantization.inspect` count them."""
    return [Tensor(s.name, s.dtype, s.shape) for s in plan(found, layers)]
