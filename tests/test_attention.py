"""Attention where MLX runs its unfused path (kernels/attention.py) on the GPU: ippon's composition of that path against
MLX's own call, which calls the memory paths take, MLX's attention in evaluated query blocks against the whole call,
and a both-ways pass whose scores can't be allocated read in blocks."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import pytest

from helpers import MLX_SWITCHES
from ippon.arch.ops import for_switches
from ippon.device import detect
from ippon.kernels import attention as attention_kernels

pytestmark = [pytest.mark.metal, pytest.mark.usefixtures("gpu")]

D = 256


def inputs(b: int, heads: int, groups: int, lq: int, lk: int, dtype: mx.Dtype) -> tuple[mx.array, mx.array, mx.array]:
    """q, k, v as attention takes them: [b, heads, n, 256] views of [b, n, heads, 256] projections."""
    q = mx.random.normal((b, lq, heads, D), key=mx.random.key(lq))
    k = mx.random.normal((b, lk, heads // groups, D), key=mx.random.key(lk + 1))
    v = mx.random.normal((b, lk, heads // groups, D), key=mx.random.key(lk + 2))
    q, k, v = (x.astype(dtype).transpose(0, 2, 1, 3) for x in (q, k, v))
    return q, k, v


def tree(lq: int, lk: int) -> mx.array:  # a branch: every cached key, then its own rows' lower triangle
    return mx.concatenate([mx.ones((lq, lk - lq), dtype=mx.bool_), mx.tril(mx.ones((lq, lq), dtype=mx.bool_))], 1)


def test_unsupported_shapes_fall_back_without_inspecting_missing_axes() -> None:
    q, k, v = inputs(1, 4, 2, 40, 40, mx.float16)
    for key in (mx.array(1, dtype=mx.float16), k[0], k[:, :0], k[:, :, :0]):
        assert not attention_kernels.applies(q, key, v, None)


@pytest.mark.parametrize(("head", "heads"), [(256, 8), (512, 32)])
@pytest.mark.parametrize("groups", [1, 8])
@pytest.mark.parametrize("rows", [300, 1100])
def test_attention_is_mlx_exactly_where_mlx_reads_it_unfused(head: int, heads: int, groups: int, rows: int) -> None:
    """ippon's attention is MLX's to the bit: its own composition where MLX reads a call unfused, and MLX's call where
    MLX fuses it. Both ways, causal, a branch's mask and a batch's mask per prompt, on both sides of the rows from
    which MLX fuses a masked call."""
    ops = for_switches(MLX_SWITCHES, mlx_nax=detect().mlx_neural_accelerators)
    q, k, v = (
        mx.random.normal((2, h, rows, head), key=mx.random.key(seed)).astype(mx.bfloat16)
        for seed, h in ((0, heads), (1, heads // groups), (2, heads // groups))
    )
    per_prompt = (mx.arange(rows)[None, :] < mx.array([rows - 7, rows])[:, None])[:, None, None, :]
    for mask in (None, "causal", tree(rows, rows), per_prompt):
        want = mx.fast.scaled_dot_product_attention(q, k, v, scale=head**-0.5, mask=mask)
        assert mx.array_equal(ops.attention(q, k, v, head**-0.5, mask), want), mask


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("shape", [(1, 8, 4, 257, 513), (2, 4, 2, 333, 517), (1, 4, 1, 4097, 4103)])
def test_bounded_queries_preserve_full_key_attention(dtype: mx.Dtype, shape: tuple[int, int, int, int, int]) -> None:
    q, k, v = inputs(*shape, dtype)
    q, k, v = (mx.stack([x, -x], axis=-1).reshape(*x.shape[:-1], 2 * D)[..., ::2] for x in (q, k, v))
    want = mx.fast.scaled_dot_product_attention(q, k, v, scale=D**-0.5)
    got = attention_kernels.bounded(q, k, v, D**-0.5)
    assert mx.allclose(got, want, atol=0.002 if dtype == mx.float16 else 0.02, rtol=0)


def test_bounded_switch_leaves_small_and_masked_attention_with_mlx() -> None:
    """Below its threshold, or with a mask (which bounded can't take), the bounded switch is MLX's attention exactly."""
    q, k, v = inputs(1, 4, 2, 257, 513, mx.float16)
    ops = for_switches(replace(MLX_SWITCHES, attention="bounded"))
    want = mx.fast.scaled_dot_product_attention(q, k, v, scale=D**-0.5)
    assert mx.array_equal(ops.attention(q, k, v, D**-0.5, None), want)
    threshold_reached = replace(ops, attention_min_scores=1)
    assert mx.allclose(threshold_reached.attention(q, k, v, D**-0.5, None), want, atol=0.002, rtol=0)
    for mask in ("causal", tree(257, 513)):
        got = threshold_reached.attention(q, k, v, D**-0.5, mask)
        want = mx.fast.scaled_dot_product_attention(q, k, v, scale=D**-0.5, mask=mask)
        assert mx.array_equal(got, want)


def test_bounded_mode_runs_eager_layers_even_when_compilation_is_requested(tmp_path: Path) -> None:
    from ippon.arch import qwen35
    from qwen35_numpy import tiny_config, tiny_weights

    config = tiny_config(["full_attention", "full_attention"]) | {"head_dim": D}
    weights = {"model." + k: mx.array(v) for k, v in tiny_weights(config).items()}
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    model = qwen35.load(str(tmp_path), config, causal=False, dtype=mx.float16)
    ids = [i % 64 for i in range(257)]
    model.ops = for_switches(replace(MLX_SWITCHES, compile="layers"))
    want = model.prefill(ids, model.new_cache(len(ids)), list(range(len(ids))))
    mx.eval(want)
    model.ops = replace(
        for_switches(replace(MLX_SWITCHES, attention="bounded", compile="layers")), attention_min_scores=1
    )
    got = model.prefill(ids, model.new_cache(len(ids)), list(range(len(ids))))
    assert mx.allclose(got, want, atol=0.002, rtol=0.002)


def test_default_mode_reads_a_both_ways_pass_in_blocks_when_its_scores_cannot_be_allocated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ippon.arch import qwen35
    from qwen35_numpy import tiny_config, tiny_weights

    config = tiny_config(["full_attention", "full_attention"]) | {"head_dim": D}
    weights = {"model." + k: mx.array(v) for k, v in tiny_weights(config).items()}
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    model = qwen35.load(str(tmp_path), config, causal=False, dtype=mx.float16)
    model.ops = for_switches(replace(MLX_SWITCHES, compile="layers"))
    ids, longer = [i % 64 for i in range(257)], [i % 64 for i in range(300)]
    want = model.prefill(ids, model.new_cache(len(ids)), list(range(len(ids))))
    want_longer = model.prefill(longer, model.new_cache(len(longer)), list(range(len(longer))))
    mx.eval(want, want_longer)
    model._compiled = None  # its traces made afresh below
    original, calls = attention_kernels.bounded, 0

    def bounded(q: mx.array, k: mx.array, v: mx.array, scale: float) -> mx.array:
        nonlocal calls
        calls += 1
        return original(q, k, v, scale)

    monkeypatch.setattr(attention_kernels, "bounded", bounded)
    monkeypatch.setattr(attention_kernels, "score_limit", lambda: 1)  # as if the GPU had no room for the scores
    got = model.prefill(ids, model.new_cache(len(ids)), list(range(len(ids))))
    assert calls == 2  # both layers, eagerly: a compiled trace cannot evaluate block by block
    assert mx.allclose(got, want, atol=0.002, rtol=0.002)
    # the scores fit when the pass chose to compile, and no longer inside its trace: MLX's own attention there
    limits = iter([1 << 62])
    monkeypatch.setattr(attention_kernels, "score_limit", lambda: next(limits, 1))
    calls, got = 0, model.prefill(longer, model.new_cache(len(longer)), list(range(len(longer))))
    assert calls == 0
    assert mx.allclose(got, want_longer, atol=0.002, rtol=0.002)
    small = mx.zeros((1, 2, 300, 128), mx.float16)  # head size 128: MLX fuses it, holding no scores, at any room
    model.ops.attention(small, small, small, 0.1, None)
    assert calls == 0


def test_bounded_queries_release_score_buffers_between_blocks() -> None:
    q, k, v = inputs(1, 16, 4, 4096, 4096, mx.float16)
    mx.eval(q, k, v)
    mx.clear_cache()
    before = mx.get_active_memory()
    mx.reset_peak_memory()
    want = mx.fast.scaled_dot_product_attention(q, k, v, scale=D**-0.5)
    mx.eval(want)
    full_peak = mx.get_peak_memory() - before
    mx.clear_cache()
    before = mx.get_active_memory()
    mx.reset_peak_memory()
    got = attention_kernels.bounded(q, k, v, D**-0.5)
    mx.eval(got)
    bounded_peak = mx.get_peak_memory() - before
    assert mx.array_equal(got, want)
    assert bounded_peak < full_peak // 2, (bounded_peak, full_peak)
