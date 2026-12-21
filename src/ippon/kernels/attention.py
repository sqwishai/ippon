"""Attention where MLX runs its unfused path: that path without the passes MLX makes after its softmax, and memory
paths at head size 256.

    out = unfused(q, k, v, scale, mask)           # MLX's unfused attention, without its added passes
    out = bounded(q, k, v, scale)                 # evaluated MLX query blocks, all keys, no mask

At head size 256 (the Qwen3.5 models' full-attention layers: pplx-decider flash, Clef-Flash, d3; Gemma 4's sliding
ones), MLX fuses attention of more than 8 queries only on an M5 under a causal or array mask, for 1,024 queries or
more (512 in fp16 or bf16 with 8 or more batch x query heads), and on M1 to M4 only for causal self-attention of
2,048 queries or more; at head size 512 (Gemma 4's full layers) only past `mlx_unfused`'s bounds. Every other call
(both-ways attention, shorter prompts, a branch's rows against a longer cache) multiplies q by k into a score matrix
in memory, takes its softmax and multiplies that by v (`unfused` composes it). At d3-mini's shape (16 query and 4
key/value heads, fp16) that call needs 0.53, 2.06 and 4.59 GiB beyond its inputs and output at 4,096, 8,192 and
12,288 tokens (M5 Pro).

The default attention=mlx keeps MLX's operation, and reads a call whose scores MLX could not allocate in query blocks
(`score_limit`). The explicit attention=bounded memory mode runs unmasked fp16/bf16 calls in at most QUERY_ROWS
query rows at a time, each against every key, from LARGE_SCORES bytes of scores. Each block is evaluated before the
next, and selecting this mode disables layer compilation globally, even for calls that do not reach the threshold.
Full-key MLX softmax is retained, but different query-matmul shapes can change rounding: this is not a promise of
bitwise equivalence on every model or shape.

"""

from __future__ import annotations

from contextvars import ContextVar

import mlx.core as mx

HEAD = 256
WIDE = 512  # Gemma 4's full layers
UNFUSED_HEADS = (192, HEAD, WIDE)  # MLX reads more than VECTOR_ROWS queries of these unfused unless it fuses them
WIDE_BLOCKS = 1024  # MLX's fused head-512 attention on an M5: from this many 32-query blocks over batch and heads
NAX_ROWS = 1024  # minimum query rows for MLX's fused masked attention at this head size
NAX_MANY_ROWS = 512  # the same from 8 batch x query heads in fp16 or bf16
NAX_MANY_HEADS = 8
QUERY_ROWS = 128
VECTOR_ROWS = 8
# attention=bounded reads in query blocks only from this many bytes of scores (`score_bytes`), 4,096 tokens of 16 query
# heads in fp16. MLX's unfused path holds about its score matrix beyond its inputs and output while it runs (M5 Pro,
# d3-mini's shape: 0.53, 2.06 and 4.59 GiB at 4,096, 8,192 and 12,288 tokens, for scores of 0.5, 2 and 4.5 GiB).
LARGE_SCORES = 512 * 2**20
# set while a compiled layer is traced (`Passes._traced`): `bounded` evaluates, which a trace cannot, and the pass
# chose to compile because its scores fit (`Passes._oversized`)
TRACING: ContextVar[bool] = ContextVar("tracing", default=False)


def score_bytes(q: mx.array, k: mx.array) -> int:
    """The bytes of the score matrix MLX's unfused path would hold: batch x query heads x queries x keys, in q's
    dtype."""
    return q.shape[0] * q.shape[1] * q.shape[2] * k.shape[2] * q.dtype.size


def score_limit() -> int:
    """The most bytes one score matrix can take now: MLX's largest buffer, and what the GPU working set has left.
    A both-ways pass past it ran out of memory (d3-mini at ~30,800 tokens a read wanted 30.3 GB against the M5 Pro's
    30.15 GB buffer limit); `bounded` reads it in query blocks instead."""
    info = mx.device_info()  # the CPU reports neither limit: nothing to cap there
    if "max_buffer_length" not in info or "max_recommended_working_set_size" not in info:
        return 1 << 62
    left = int(info["max_recommended_working_set_size"]) - mx.get_active_memory()
    return max(0, min(int(info["max_buffer_length"]), left))


def bounded(q: mx.array, k: mx.array, v: mx.array, scale: float) -> mx.array:
    """Unmasked MLX attention in evaluated query blocks, each against every key, with at most QUERY_ROWS score
    rows. Softmax still covers all keys in MLX's compute dtype, although query-matmul shapes can change rounding.
    Each block completes before the next allocates intermediates; `Passes._compiled_layer` keeps this explicit
    memory mode outside compiled traces."""
    length = q.shape[2]
    starts = list(range(0, length, QUERY_ROWS))
    if len(starts) > 1 and length - starts[-1] <= VECTOR_ROWS:
        starts[-1] = length - VECTOR_ROWS - 1  # keep the final block on MLX's same unfused arithmetic path
    outputs: list[mx.array] = []
    for start, end in zip(starts, [*starts[1:], length], strict=True):
        block = q[:, :, start:end]
        outputs.append(mx.fast.scaled_dot_product_attention(block, k, v, scale=scale))
        mx.eval(outputs[-1])
    return outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=2)


def mlx_fuses(q: mx.array, k: mx.array, mask: mx.array | str | None, nax: bool) -> bool:
    """Whether MLX 0.33 (`profiles.FITTED_MLX`) runs a fused kernel itself for this head-size-256 call (its
    `use_fallback`), running its kernels as a chip with (`nax`) or without neural accelerators: then its own runs."""
    if q.shape[2] <= VECTOR_ROWS:  # its vector kernel
        return True
    if nax:
        many = q.dtype != mx.float32 and q.shape[0] * q.shape[1] >= NAX_MANY_HEADS and q.shape[2] >= NAX_MANY_ROWS
        return (q.shape[2] >= NAX_ROWS or many) and isinstance(mask, (str, mx.array))
    return isinstance(mask, str) and q.shape[2] >= 2048 and q.shape[2] == k.shape[2]


def mlx_unfused(q: mx.array, k: mx.array, mask: mx.array | str | None, nax: bool) -> bool:
    """Whether MLX 0.33 (`profiles.FITTED_MLX`) reads this call on its unfused path (its `use_fallback`): more than
    VECTOR_ROWS queries at head size 192, 256 or 512 that it doesn't fuse. At 256 that is `mlx_fuses`. At 512, an M5
    fuses a causal or array mask from NAX_ROWS queries and WIDE_BLOCKS query blocks, and M1 to M4 causal
    self-attention in fp16 or bf16 from NAX_ROWS queries (its blocked kernel)."""
    head, rows = q.shape[3], q.shape[2]
    if rows <= VECTOR_ROWS or head not in UNFUSED_HEADS:
        return False
    if head == HEAD:
        return not mlx_fuses(q, k, mask, nax)
    if head == WIDE and nax:
        blocks = q.shape[0] * q.shape[1] * -(-rows // 32)
        return not (isinstance(mask, (str, mx.array)) and rows >= NAX_ROWS and blocks >= WIDE_BLOCKS)
    if head == WIDE:
        half = q.dtype in (mx.float16, mx.bfloat16)
        return not (isinstance(mask, str) and half and NAX_ROWS <= rows <= k.shape[2])
    return True


def unfused(q: mx.array, k: mx.array, v: mx.array, scale: float, mask: mx.array | str | None) -> mx.array:
    """Attention as MLX's unfused path computes it: q scaled, times k transposed (each key/value head's group of
    query heads together), the mask (MLX's lowest value where a bool mask is False, or added), a precise softmax,
    times v. MLX 0.33 follows the softmax with passes over the probabilities (NaN to zero, and zero for a row that
    sees no key) that change nothing where every query sees a key, as in every call ippon makes: without them, the
    same output to the bit, 6 to 56% faster on the M5 Pro at 300 to 2,600 rows (Strands E2B's state at 1,300 rows:
    0.90 against 1.32 ms; Gemma 4's head-512 layers, Qwen3.5's both-ways ones, a branch's tree mask)."""
    groups = q.shape[1] // k.shape[1]
    q = mx.array(scale, q.dtype) * q
    if groups > 1:
        q = q.reshape(q.shape[0], k.shape[1], groups, *q.shape[2:])
        k, v = mx.expand_dims(k, 2), mx.expand_dims(v, 2)
    scores = q @ mx.swapaxes(k, -1, -2)
    if isinstance(mask, str):  # causal: the queries aligned with the last keys
        offset = k.shape[-2] - q.shape[-2]
        mask = mx.arange(offset, offset + q.shape[-2])[:, None] >= mx.arange(k.shape[-2])[None]
    if mask is not None:
        if groups > 1 and mask.ndim >= 3 and mask.shape[-3] == 1:
            mask = mx.expand_dims(mask, -3)
        elif groups > 1 and mask.ndim >= 3:  # a mask per query head
            mask = mask.reshape(*mask.shape[:-3], k.shape[1], groups, *mask.shape[-2:])
        if mask.dtype == mx.bool_:
            scores = mx.where(mask, scores, mx.array(mx.finfo(scores.dtype).min, scores.dtype))
        else:
            scores = scores + mask
    out = mx.softmax(scores, axis=-1, precise=True) @ v
    return out.reshape(out.shape[0], -1, *out.shape[3:]) if groups > 1 else out


def applies(q: mx.array, k: mx.array, v: mx.array, mask: mx.array | str | None) -> bool:
    """Whether the bounded mode reads this call in query blocks: head size 256 for q, k and v, more than 8 queries,
    fp16 or bf16 (MLX's unfused path is exact in fp32), whole groups of query heads, a causal mask's queries no more
    than its keys, and an array mask of at most 4 dimensions, boolean or additive (of a floating dtype, taken in
    q's)."""
    if any(x.ndim != 4 or x.shape[-1] != HEAD or 0 in x.shape for x in (q, k, v)) or q.shape[2] <= VECTOR_ROWS:
        return False
    if q.dtype not in (mx.float16, mx.bfloat16) or not (q.dtype == k.dtype == v.dtype):
        return False
    if q.shape[1] % k.shape[1] or k.shape != v.shape or k.shape[0] != q.shape[0]:
        return False
    if isinstance(mask, str):
        return mask == "causal" and q.shape[2] <= k.shape[2]
    if isinstance(mask, mx.array):
        return mask.ndim <= 4 and (mask.dtype == mx.bool_ or mx.issubdtype(mask.dtype, mx.floating))
    return mask is None
