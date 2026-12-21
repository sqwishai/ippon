# Kernels chosen for your Mac's chip

There is no tuning step. When a model loads, ippon picks the kernel for each of its matrix multiplies
(`src/ippon/choices.py`). The choice depends on the chip (its GPU family and core count) and the matrix's shape and
format. It also depends on how many input rows a request multiplies by the matrix. Nothing is measured on your Mac,
and nothing is stored there. `ippon doctor` says which choices apply. `--switch gemm=mlx` turns them all off and runs
MLX's own matmuls, which are the reference path.

## Why the choice matters

MLX's own matmul uses a fixed tile for each shape, which is 64 × 128 output values per
threadgroup for an M5 Pro dense matmul. A decision request multiplies a few dozen to a few thousand rows by each matrix. At a few hundred rows,
those tiles leave GPU cores idle. On the M5 Pro's 20 cores, ippon timed every tile. Where MLX's tile filled the GPU
fewer than 4 times over, a better tile existed in 85 to 100% of the row bands. Where it filled the GPU 16 times or
more, a better tile existed in 23% of the row bands.

ippon's matmul kernels (`kernels/gemm.py`, `kernels/qgemm.py`) are MLX's own kernels, with the tile, the rows per
SIMD group and a split of K as parameters. So they fill the GPU where MLX's fixed tile does not.

## What runs where

| Mac | Quantized weights (4- to 8-bit affine, MXFP8, MXFP4 or NVFP4) | Full-precision weights (fp16, bf16) |
|---|---|---|
| any M5 (base, Pro, Max, Ultra) | ippon's quantized kernel from 16 rows for MXFP8, MXFP4, NVFP4 and an affine fused gate/up, with MXFP8 unpacked to full precision from 4,096. An affine plain multiply runs MLX's quantized matmul, apart from 128 rows and more where MLX would split its K | on an M5 with 20 GPU cores (the M5 Pro), the thin kernel to 160 rows, a 64 × 32 tile to 384, then MLX's matmul or, for a down projection, a 32 × 64 tile. Other M5s use MLX's matmul |
| M1 and M2 | MLX's quantized matmul, with MXFP8 unpacked to full precision from 224 | MLX's matmul |
| M3 | MLX's quantized matmul | MLX's matmul |
| M4, and an M5 before macOS 26.2 | MLX's quantized matmul, with MXFP8 and Q8_0 unpacked to full precision from 1,024 | on an M4 with 20 GPU cores (an M4 Pro), 32-row tiles at 65 to 96 and 129 to 160 rows. Other rows, other M4s and an M5 before macOS 26.2 use MLX's matmul |

Every Mac runs ippon's other kernels and its planning either way. These are the fused norm and convolution kernels
and one reading of a state for all of a request's questions. They also include the last layer for the answer
rows only, and kept prefixes ([architecture.md](architecture.md)).

## How the rule was fitted

The rule (`choices.py`) was fitted on the M5 Pro (20 GPU cores). The data
came from `scripts/measure_kernels.py`, which timed every variant of every matrix shape of the README's builds at 16
to 4,096 rows. It timed the quantized shapes again at 1,024 to 16,384 rows.

- For quantized weights, the variant `(64, 16, 1)` runs from 16 rows. This variant has 64 rows per threadgroup, 16
  per SIMD group and K whole. For MXFP8, `(128, 16, 1)` runs from 256 rows while the input is at most 24 MiB (3,072
  rows of a 4,096-wide matrix). Past that size, `(128, 16, 1)` fell 5 to 50% behind MLX's quantized matmul. Fewer
  than 16 rows run MLX's quantized matmul.

  An affine matrix's plain multiply runs MLX's quantized matmul, apart from 128 rows and more where MLX would split
  its K (`choices.mlx_splits_k`). MLX runs it with the schedule that ippon's kernel was built from, at the same
  `(64, 16, 1)` shape, and it splits K when a matrix has few output tiles. On the M5 Pro, across 17 shapes of Kettei
  Core, Kettei Dot and Clef-Flash 8-bit and d1-2B's Q8_0, MLX's took 1 to 48% less time at 16 rows, where its split
  pays. From 128 rows, ippon's kernel was 6% faster on average in the 14 cells MLX splits, and up to 14% faster. In
  the 112 cells MLX doesn't split, MLX's was 1% faster on average. With this rule, Kettei Core's 100-word
  requests took 3.2% less time than with MLX's at every row count. The fused gate/up keeps ippon's kernel, which was 7% faster to 2x at groups of
  64, and 20 to 43% faster from 32 rows at groups of 32.

  From 4,096 rows, MXFP8 weights are unpacked to full precision on every call. MLX's matmul then multiplies them as a
  full-precision matrix of their shape. Across 13 shapes, this was a median 8.4% faster than the kernel at 4,096 rows
  and 12 to 13% faster from 8,192 rows. It took 7.9% longer at 1,024 rows and was even at about 2,560. It was also 12
  to 14% faster than MLX's quantized matmul.

  FP16 MXFP8 matrices with a 2,560-wide input or output take the wide tile from 192 rows. On the M5 Pro, d3-mini
  MXFP8's 203-token median fell from 71.5 to 70.0 ms, and its 243-token median fell from 79.3 to 76.8 ms (3.2%).
  These results come from 8 fresh-process rounds with no regressing cell. When the wide tile started at 65 rows
  instead, 104-token requests took 12% longer (40.0 to 44.8 ms). So the smaller tile stays below 192 rows
  ([Batching evidence](../references/batching/README.md)).
- For full-precision weights, MLX's thin kernel runs from 65 to 160 rows and reads the weights once for all its
  rows. It splits K in 2 when its threadgroups fill the GPU's cores fewer than 16 times. A 64 × 32 tile runs to 384
  rows. Above that, MLX's matmul runs. For a down projection (K at least 2.5 times N), a 32 × 64 tile runs instead,
  and it is a median 8% faster there.

  Past 4,096 rows, that tile alone fell up to 30% behind MLX's matmul from 120 MiB of input. But whole requests with
  MLX's matmul there took 1 to 5% longer with 8 clients at once, and the same time with 50 questions. So the rule
  keeps the tile. A fused gate/up runs the thin kernel, the 64 × 32 tile, and from 385 rows a 32 × 32 tile. Up to
  16,384 rows, the 32 × 32 tile was 7 to 18% faster than MLX's matmul and the GLU kernel on 3 of 4 shapes. At worst,
  it took 4% longer.

Where one kernel overtakes another depends on a core's memory bandwidth against its arithmetic. This balance is about
the same on every M5 chip. How well a kernel fills the GPU depends on the chip's core count, and the rule reads that
count from the chip. The tables below show how the rule compared on the M5 Pro, per matrix.

| | Full precision (255 cells, 17 shapes) | |
|---|---:|---:|
| | median, against each cell's fastest variant | 90th percentile |
| the rule | 1.7% longer | 8.9% longer |
| tiles tuned on each Mac | 1.7% longer | 10.1% longer |
| MLX's matmul | 8.9% longer | 25.5% longer |

On Kettei Dot, the full-precision tiles ran from 6% slower to 44% faster than MLX's matmul at 96 to 512 rows.

| Quantized matrices | Cells | `(64, 16, 1)` against the best of MLX's paths, median | Slower in |
|---|---:|---:|---:|
| MXFP8, plain multiply | 48 | 1.5x | 1 cell, at 16 rows, 4% slower |
| MXFP8, fused gate/up | 12 | 1.9x | none |
| NVFP4, plain multiply | 48 | 1.6x | none |
| NVFP4, fused gate/up | 12 | 1.9x | none |
| 8-bit, groups of 64, fused gate/up | 22 | 1.4x | none |
| 8-bit, groups of 32, fused gate/up | 12 | 1.3x | 1 cell, at 16 rows, 3% slower |
| 8-bit, groups of 64, plain multiply | 128 | 0.5% slower | 79 cells |
| 8-bit, groups of 32, plain multiply | 48 | 3% slower | 36 cells |

MLX's paths are its quantized matmul, its weights unpacked to full precision and, for the affine formats, its rows
given as 2 halves of a batch. Each path was timed from 16 to 4,096 rows on Nemotron 3.5 Decision's NVFP4 build
(MXFP8 and NVFP4), Kettei Core, Kettei Dot and Clef-Flash 8-bit (groups of 64), and d1-2B's Q8_0 (groups of 32).
An affine plain multiply runs ippon's kernel only where MLX would split its K, as above.

Nemotron 3.5 Decision's MXFP8 matrices carry a per-row or per-matrix scale besides their blocks' own. At 4,096 rows,
unpacking them was 1.31 to 1.41x as fast as MLX's quantized matmul, and ippon's kernel was 1.09 to 1.19x as fast as
unpacking.

This table gives the time that the choices save on whole requests on the M5 Pro, against MLX's own matmuls
(`--switch gemm=mlx`). The runs were fresh-process A/Bs of 4 rounds of 12 requests, with 100 and 1,000 words and 1
question.

| Model | 100 words | 1,000 words | Time saved |
|---|---:|---:|---:|
| Nemotron 3.5 Decision 8B, NVFP4 | 220.6 to 152.4 ms | 1,071.0 to 702.3 ms | 31 to 34% |
| Kettei Core, q8 | 56.1 to 47.2 ms | 356.5 to 279.2 ms | 16 to 22% |
| joey-1 | 42.2 to 33.9 ms | 160.5 to 126.8 ms | 20 to 21% |
| Kettei Dot | 17.1 to 13.2 ms | 80.0 to 71.1 ms | 11 to 23% |
| Clef-Flash 9B, MLX 8-bit | 153.0 to 137.7 ms | 725.2 to 651.3 ms | 10% |

## Other M5 chips

Full-precision matrices take ippon's tiles only on an M5 with the M5 Pro's 20 GPU cores, where the tiles were
measured. On the base M5 (10 GPU cores), the same tiles made whole requests take 10 to 24% longer on d3-mini,
H2O-Lightning-4B, pplx-decider flash and Torchcast, at 1,000 words and more. On d1-2B and d1-Omni-2B, the tiles were
neutral to 20% faster.

Every M5 has about 15 GB/s of memory bandwidth per GPU core. So the difference comes from what Apple does not
publish, such as cache sizes. ippon chooses a chip's tiles only after that chip is measured. Any other M5 runs MLX's
matmul for full-precision matrices, which cannot be slower than itself. Quantized matrices take ippon's kernels on
every M5, apart from an affine plain multiply that MLX doesn't split.

## M1 to M4

M1 to M4 run MLX's matmuls. ippon's quantized kernel and its fastest tiles use the M5's neural accelerators, which
earlier chips do not have. The exceptions are MXFP8 on M1, M2 and M4, Q8_0 on M4, and short prompts on an M4 Pro.

From 65 rows, MLX's matmul on an M4 uses tiles of 64 rows. So a prompt of 65 tokens costs almost as much as one of
128. On a 48 GB M4 Pro, Kettei Core took 81 ms at 60 tokens and 134 ms at 65 tokens, and Kettei Dot took 23 ms and
34 ms. MLX's own 32-row tiles do less of this empty work. At 72 to 96 rows and at 160 rows, they were faster on every
matrix of d1-2B, Kettei Core and Kettei Dot. The matmuls took 4 to 33% less time (15% on average). The fused gate and
up projection took 20 to 28% less time. At other row counts the result changed from matrix to matrix, so MLX's matmul
stays there. Kettei Core's matmuls at 72 to 96 rows add up to about the time of a whole request, and the 32-row tiles
cut them from 139 ms to 112 ms. Whole requests with these tiles were not timed on the M4. Only an M4 with 20 GPU cores
uses them, because that is the only M4 that was measured.

On M1 and M2, MLX's MXFP8 matmul took 34% (M1) and 28% (M2 Pro) longer on d1-2B's 1,100-token prompts than the same
model in fp16. It took 44% and 16% longer than the model's Q8_0, which reads as many bytes. So from 224 rows, an
MXFP8 matrix is unpacked to full precision on every call and multiplied by MLX's matmul, as an M5 does from 4,096.

On an M1 (7 GPU cores, `scripts/measure_kernels.py --kinds qgemm,qglu --bound --rule`), d1-2B's 6 MXFP8 shapes took
6.3% longer that way at 128 rows. They took 5.0% less at 192 rows and 22 to 26% less from 1,024 rows, within 2 to 5%
of weights unpacked beforehand. Whole requests on d1-2B's MXFP8 build cross later. They took 6% longer at 205 rows
and 7% less time at 235 rows, hence the threshold of 224. They took 17 to 19% less time at 1,000 words and 22 to 25%
less at 500, with answers identical to every digit.

On a 48 GB M4 Pro, the same sweep on d1-2B's and d3-mini's MXFP8 builds took 18 to 28% longer at 256 rows. It took 2
to 6% less from 1,024 rows and 10 to 14% less at 4,096, so the M4 unpacks from 1,024. Q8_0 matrices on the same Mac
(d1-2B and H2O-Lightning-4B, 12 shapes) took 1% longer unpacked at 512 rows and were faster on all 12 from 1,024, so
the M4 unpacks Q8_0 from 1,024 rows too. Whole requests on both Q8_0 builds then took 4 to 8% less time from 2,000
words and up to 4% less at 1,000, with the same answers to the last digit. The M3 keeps MLX's quantized matmul
until an M3 is measured. `ippon suite` measures the choices on any Mac it runs on (its `ab-kernels` step), and
`--switch gemm=mlx` turns them off.

## MLX versions

The choices also need an MLX of the minor version they were checked on (`profiles.FITTED_MLX`, 0.33.0). ippon's
kernels are MLX's own with other tiles, and which tile wins moves with MLX. Any MLX 0.33 keeps the choices. Only an
install outside ippon's range brings another minor version. With that version, ippon runs MLX's own matmuls, and
`ippon doctor` says so.

The same check covers the other facts measured on MLX's kernels. These facts are which attention calls MLX fuses
itself or reads unfused, its sliding window, and which Gated DeltaNet head counts its kernels take. Under another
MLX, ippon assumes none of them.

## Attention

A sliding-window layer (d1-2B, d1-Omni-2B, Jeff 1.1, Gemma 3, ModernBERT) gives MLX's attention its window, and MLX
skips the keys outside it, where a mask visits every key. The output is the same to the bit. On the M5 Pro, a
4,000-word request took 11% less time this way on Jeff 1.1 and 6% less on d1-2B.

MLX reads the attention calls it doesn't fuse at head sizes 192, 256 and 512 on its unfused path. That path makes 2
passes over the probabilities after the softmax, which change nothing when every query sees a key, as in every call
ippon makes. Where MLX reads a call unfused, ippon composes the same operations without those passes
(`kernels/attention.unfused`), with the same output to the bit. On the M5 Pro that call was 6 to 56% faster than
MLX's own at 300 to 2,600 rows, for Gemma 4's layers read both ways and its head-512 layers, Qwen3.5's full layers
read both ways, and a branch's tree mask.

## Numbers

The choices keep the published weights, and packed formats keep their encoding. Products accumulate in fp32 before
the output cast to the compute dtype. So answers move only by the order of those sums. In the fused gate/up kernel,
answers also move by one rounding. That kernel applies the activation to the fp32 sums and rounds once, where the
unfused path rounds each matmul first. `ippon verify` checks a model with its choices applied.

## Refitting the rule (maintainers)

`uv run python scripts/measure_kernels.py --out DIR MODEL ...` times every variant of every shape of the given models
on the Mac it runs on. It runs one model per process, and it resumes.

1. If a kernel or MLX changes, or you have measurements from another chip, refit the thresholds of `choices.py` from
   the script's output.
2. Raise `choices.RULE`.

Add `--rule` to time the production path of `choices.py` in every precise round, beside the candidate variants. For
a packed matrix, this is the copy that `choices.py` chose, with fused GLUs and unpacking. For a full-precision matrix,
it is the chosen tile or MLX's matmul at each row count. Each record gives the MLX version and `choices.RULE`, and the
record of a packed matrix also gives its chosen tiles. Add `--baselines` too to time only the baselines and the
production path. This takes minutes for each model, and it checks a rule against a new MLX.

## Every Metal source

The kernels are `.metal` files in `src/ippon/kernels/metal/`, and the Python launchers beside them assemble them.
Each source below has a production caller.

| Sources | When it runs | Launcher and caller |
|---|---|---|
| `gemm.metal`, `gemm_glu.metal`, `gemm_thin.metal`, `gemm_tile_loop.metal` | an M5, at rows the rule gives a tile | `gemm.gemm`, `gemm.glu_gemm` → `Ops.mm`, `Ops.glu_mm` |
| `gemm_simd.metal`, `gemm_glu_simd.metal` | an M4 with 20 GPU cores, full-precision weights at 65 to 96 and 129 to 160 rows | `gemm.gemm`, `gemm.glu_gemm` → `Ops.mm`, `Ops.glu_mm` |
| `qgemm.metal`, `qgemm_staged.metal`, `qgemm_affine.metal`, `qgemm_affine_loader.metal`, `qgemm_fp.metal`, `qgemm_fp_loader.metal` | an M5, MXFP8, MXFP4 or NVFP4 weights and a 4- to 8-bit affine fused gate/up, from 16 rows, and an affine plain multiply MLX would split, from 128 | `qgemm.qmm`, `qgemm.glu_qmm` → `quant.mm`, `quant.glu_mm` |
| `activation_silu.metal`, `activation_gelu.metal`, `activation_gelu_tanh.metal`, `activation_identity.metal`, `erf.metal` | inside the fused matmul kernels | `activations.activation_source`, with SiLU (dense, Qwen3.5, LFM2 and LFM3), exact GELU (ModernBERT), tanh GELU (Gemma 3 and 4), none for a plain multiply |
| `norm.metal`, `norm_add_store.metal`, `norm_add_sum.metal`, `norm_weight_at.metal` | every Mac | `norm.add_norm` → `Ops.norm`, `Ops.add_norm`, for decoders, encoders, vision towers and grouped norms |
| `norm_gated.metal`, `conv_causal.metal`, `delta.metal` | every Mac | `norm.gated_norm`, `conv.causal_conv`, `delta.delta_inputs` → Qwen3.5's DeltaNet layers |
| `conv_gated.metal` | every Mac | `conv.gated_conv` → LFM2 and LFM3 mixers |
