# Benchmarks

Each speed claim on this page names the model, the runtime, the request, the Mac and how it was measured. The
benchmark kit (`benchmarks/kit/`, [its README](../benchmarks/README.md)) records the requests, answers, timings and the
environment metadata that is available.

## ippon against Ollama

<!-- speed headline: benchmarks/kit/summarize.py --readme -->
ippon against Ollama 0.40.13 on the same builds, in an agent's loop (the same ~1,000-token context sent again with one more message) and in a typical call (about 500 tokens, 3 questions).

| Model, build | Agent's loop | Typical call |
|---|---|---|
| d3-mini, MXFP8 | 518 ms against 696, ippon 34% faster | 580 ms against 835, ippon 44% faster |
| Clef-Flash 9B, MXFP8 | 123 ms against 179, ippon 46% faster | 494 ms against 510, ippon 3% faster |
| d3-flash, MXFP8 | 934 ms against 1,153, ippon 23% faster | 1,045 ms against 1,349, ippon 29% faster |
| d1-2B, BF16 | 160 ms against 174, ippon 8% faster | 67 ms against 78, ippon 17% faster |

Clef-Flash 9B answers one question about ~1,000 tokens in 654 ms on ippon, 57% faster than llama.cpp b11960 (1,028 ms) on the same Q8_0 file. Every result here was measured on an Apple M5 Pro with 48 GB and macOS 27.0.1.
<!-- /speed headline -->

## On an 8 GB M1

On a base M1 Air with 8 GB, d1-2B answers faster on ippon than on llama.cpp b11960 and Ollama 0.40.13 in every
workload measured. Over the typical, repeat, grow, burst and image workloads, ippon is 35% faster than those 2
runtimes on average. Each cell below gives how much faster ippon is. For several clients at once, each cell gives
how many more answers a second ippon gives.

ippon picks its own matmul kernels on the M5. On an M1 to M4 it runs MLX's own kernels, the same ones that every MLX
runtime uses, with three exceptions. On an M1, an M2 and an M4, ippon unpacks an MXFP8 matrix to full precision before
MLX multiplies it, from 224 rows on M1 and M2 and from 1,024 rows on M4. On an M4 it unpacks a Q8_0 matrix from 1,024
rows too. On an M4 with 20 GPU cores (an M4 Pro), full-precision matrices take 32-row tiles at 65 to 96 and 129 to 160
rows ([kernels](kernels.md)).

| Workload | llama.cpp, Q8_0 | Ollama, BF16 | Ollama, MXFP8 |
|---|---:|---:|---:|
| Typical call, about 500 tokens and 3 questions | 3.3x faster | 26% faster | 39% faster |
| The same context with a new question | 32% faster | 26% faster | 37% faster |
| The context sent again with one more message | 13% faster | 21% faster | 24% faster |
| One question with an image | 19% faster | 36% faster | 28% faster |
| 16 clients sending short requests at once | 10% more answers a second | 30% more answers a second | 38% more answers a second |
| 8 clients at once | 21% more answers a second | 26% more answers a second | 33% more answers a second |

Each rival runs the same model file as ippon. The round ran with macOS 26.5.2. The
[round's summary](../benchmarks/results/m1-2026-11-05-readme/SUMMARY.md) has the milliseconds, the waits of every
client and the recorded runs.

The MXFP8 column does not include the unpacking. With the unpacking, ippon answers a ~500-word question on MXFP8
d1-2B in 22 to 25% less time on the same M1, in fresh processes. It answers a ~1,000-word question in 17 to 19% less
time and the typical call in 16% less time, and every answer is identical to the last digit. MXFP8 d1-2B then runs at
about the speed of its Q8_0 file, which reads the same number of bytes for each weight. The
[A/B and the matrix sweep](../benchmarks/results/m1-2026-11-07-mxfp8) have the recorded runs.

Kettei Dot is the model for an 8 GB Mac. ippon keeps 2 GiB of the GPU working set for a pass's activations beside the
model and its kept prefixes. An 8 GB Mac can't spare that beside Kettei Core at 8-bit, so ippon refuses Core there
before it downloads it. On this M1, `ippon verify` gives Dot 0.0041, within its bound of 0.032. The M1 GPU reads each
new context, so those calls take seconds. A context that ippon has already read comes back fast.

| Workload | Kettei Dot |
|---|---:|
| The same context with a new question | 161 ms |
| The context sent again with one more message | 282 ms |
| Typical call, about 500 tokens and 3 questions | 1,344 ms |
| A new context of about 1,000 tokens, one question | 2,385 ms |
| The same, 50 questions | 8,168 ms |
| 16 clients sending short requests at once, the last answer | 11,185 ms |

The table gives medians, measured with macOS 26.5.2
([results](../benchmarks/results/m1-2026-11-05-kettei)).

## On a 16 GB M2 Pro

On an M2 Pro with 16 GB (16 GPU cores), every model answers faster on ippon than on llama.cpp b11960 and Ollama
0.40.13 in every workload measured. For d1-2B, ippon is 29% faster than the other runtimes on average over the
typical, repeat, grow, 8-client and 16-client workloads. Over the 5 pairs together, it is 71% faster. Each cell gives
how much faster ippon is. For several clients at once, each cell gives how many more answers a second ippon
gives.

| Workload | d1-2B, llama.cpp Q8_0 | d1-2B, Ollama BF16 | d1-2B, Ollama MXFP8 | d3-mini, Ollama MXFP8 | H2O-Lightning-4B, llama.cpp Q8_0 |
|---|---:|---:|---:|---:|---:|
| Typical call, about 500 tokens and 3 questions | 2.7x faster | 19% faster | 38% faster | 43% faster | 12% faster |
| The same context with a new question | 5% faster | 17% faster | 36% faster | 70% faster | 18x faster |
| The context sent again with one more message | 5% faster | 15% faster | 34% faster | 3.7x faster | 19x faster |
| 8 clients at once | 7% more answers a second | 23% more answers a second | 38% more answers a second | 93% more answers a second | 11% more answers a second |
| 16 clients sending short requests at once | 10% more answers a second | 30% more answers a second | 45% more answers a second | 47% more answers a second | 28% more answers a second |

d1-2B reads its context and its questions in both directions, so no runtime can keep what it read for a new
question. Its single-question cells against llama.cpp therefore come down to reading speed, and both runtimes run near
the compute limit of this GPU. ippon answers the typical call 2.7x faster than llama.cpp because it reads the context
once for all 3 questions. With several clients at once, the figure is requests answered a second. With 8 clients,
ippon's 90th-percentile wait is 6 s, against 32 s for llama.cpp. llama.cpp's median wait is lower, because it
finishes the requests of some clients while other clients wait.

Kettei Core and Dot have no rival build, so this table gives their times on ippon alone.

| Workload | Kettei Dot | Kettei Core |
|---|---:|---:|
| The same context with a new question | 42 ms | 134 ms |
| The context sent again with one more message | 68 ms | 231 ms |
| Typical call, about 500 tokens and 3 questions | 284 ms | 1,136 ms |

Each rival runs the same model file as ippon. The round ran with macOS 27.2, and its MXFP8 columns do
not include the unpacking that ippon does on an M1 and an M2. The round has no oMLX arm, because this M2 Pro has no
Xcode Metal toolchain for oMLX's build. It has no Clef-Flash 9B, because that model needs more than 16 GB. The
[round's summary](../benchmarks/results/m2pro-2026-11-07-readme/SUMMARY.md) has the milliseconds, the waits of every
client and the recorded runs.

## At the pace an agent calls

At the pace an agent calls, ippon keeps its lead over Ollama, oMLX and llama.cpp in 2 rounds. An agent calls its
decision model seconds apart, while its LLM works. After a pause, every runtime's call is a little slower (15 to 25 ms
on these models), because the GPU's clock falls while it is idle. The kit times a typical call of about 500 tokens and
3 questions after 0, 2, 5 and 15 seconds idle, with each runtime in its own server on the same build as ippon. The
second round runs the runtimes in the other order.

ippon's lead over Ollama is 18% to 21% at every pause (the geometric mean over its 4 builds). Its lead over oMLX is
19% back to back and 21% to 27% after a pause (Clef-Flash 9B's MLX 8-bit build, and the d3-mini and d3-flash
checkpoints in the second round). Over llama.cpp it is 2.4x to 2.5x on the Q8_0 files of d1-2B and Clef-Flash 9B.
The rounds ran on an Apple M5 Pro, 48 GB, with Ollama 0.40.13, oMLX 0.7.2 and llama.cpp b11960. Each pause has 8
requests after it, and the runtimes take turns. The recorded runs are in
[round 1](../benchmarks/results/m5pro-2026-11-05-agent-pace) and
[round 2](../benchmarks/results/m5pro-2026-11-05-agent-pace-r2).

## Memory beside other runtimes

On the same builds, ippon's highest memory footprint is lower than Ollama's and oMLX's on every build. On average it
is 45% less than Ollama's and 9% less than oMLX's (the geometric mean over each runtime's builds). A decision model
runs beside the agent that calls it, so the highest memory it uses while it answers matters as much as its speed.

| Build | Highest, ippon | Highest, other runtime |
|---|---:|---:|
| d3-mini, Ollama's MXFP8 | 6.8 GB | Ollama 21.0 GB |
| d1-2B, Ollama's BF16 | 5.8 GB | Ollama 7.6 GB |
| d1-2B, Ollama's MXFP8 | 4.4 GB | Ollama 6.4 GB |
| d3-mini, checkpoint | 10.6 GB | oMLX 11.7 GB |
| d3-flash, checkpoint | 17.6 GB | oMLX 19.4 GB |

"Highest" is the largest physical footprint (`lifetime_max_phys_footprint`) that each server reaches over the
typical, repeat, grow, 16-client and image-again workloads. Each workload runs in a fresh server. ippon's footprint
includes the contexts and media that it keeps to answer the next call sooner. Workload by workload, ippon's footprint
is higher only in d1-2B's MXFP8 text sessions (repeat, grow and 16 clients), by 4 to 7%. The round ran on an Apple M5
Pro, 48 GB, with macOS 27.0.1, Ollama 0.40.13 and oMLX 0.7.2.
[The round](../benchmarks/results/m5pro-2026-11-19-memory) has the recorded runs.

<!-- README round: benchmarks/kit/summarize.py -->
## Every model and runtime

Every result in this section was measured on Apple M5 Pro, 48 GiB, macOS 27.0.1.

Both workloads send the same nominal ~1,000-token text. A has one yes/no question, and B has 50 mixed yes/no, choice and score questions. Latency includes client encoding, HTTP, model execution and response decoding. Each runtime is already loaded, and warm-up requests are untimed.

A shape stops once its median's 95% interval is within ±3%, after at least 6 timed requests, or after 90 s. A round times at most 10, 20 or 32 requests for each shape. Pairs within 10% in the first round, or with overlapping intervals, can have another round in the opposite order.

Each pair pools only the paired rounds of one campaign. A timed request that overlapped another busy process is set aside in its result and the next generated request of that shape is timed instead, at most n times per shape. Past that, the busy requests stay in the run and are counted. No observation is dropped for its time. Speed change is `(other median / ippon median − 1) × 100%`, and it is not a reduction in latency. Both chart panels show milliseconds, and a 50-question request takes `50,000 / questions per second` ms. Each rival bar has ippon's time on the same build directly above it. Percentages use unrounded times, and negative values are shown as slower. The charts of 8 and 16 clients at once use requests per second, where higher is better.

### One-question latency

| Model / build | Other runtime | Other ms | ippon ms | Speed change | Top answers agree | Max probability gap |
|---|---|---:|---:|---:|---:|---:|
| Clef-Flash 9B · Q8_0 | llama.cpp b11960 | 1,028.1 | 654.1 | +57% | 6/6 | 0.000359 |
| Clef-Flash 9B · Ollama MXFP8 | Ollama 0.40.13 | 834.4 | 795.4 | +5% | 7/7 | 0.005449 |
| d3-mini · Ollama MXFP8 | Ollama 0.40.13 | 570.9 | 417.5 | +37% | 6/6 | 0.014654 |
| Clef-Flash 9B · MLX 8-bit | oMLX 0.7.2 | 795.7 | 659.9 | +21% | 10/10 | 0.003600 |
| d3-mini · checkpoint | oMLX 0.7.2 | 404.1 | 378.1 | +7% | 10/10 | 0.008309 |
| Clef-Flash 9B · MLX 8-bit | mlx-vlm 0.7.10 | 778.3 | 659.9 | +18% | 10/10 | 0.003600 |
| pplx-decider flash v1.3 · BF16 | Perplexity's package · Transformers 5.17.0 · PyTorch 2.14.0 · BF16 | 2,867.8 | 388.6 | +7.4x | 6/6 | 0.002273 |
| d3-mini · full checkpoint | vllm-sr's server · Transformers 5.17.0 · PyTorch 2.14.1 | 2,574.0 | 374.9 | +6.9x | 6/6 | 0.002964 |
| d1-2B · Q8_0 | llama.cpp b11960 | 187.7 | 119.4 | +57% | 6/6 | 0.000779 |
| d1-Omni-2B · Q8_0 | llama.cpp b11960 | 187.7 | 119.0 | +58% | 6/6 | 0.000653 |
| H2O-Lightning-4B · Q8_0 | llama.cpp b11960 | 551.7 | 342.8 | +61% | 6/6 | 0.000421 |
| d1-2B · Ollama MXFP8 | Ollama 0.40.13 | 152.4 | 131.6 | +16% | 6/6 | 0.005715 |
| d1-Omni-2B · Ollama MXFP8 | Ollama 0.40.13 | 153.2 | 136.9 | +12% | 6/6 | 0.001706 |
| d3-flash · Ollama MXFP8 | Ollama 0.40.13 | 903.3 | 750.3 | +20% | 8/8 | 0.009787 |
| d3-flash · checkpoint | oMLX 0.7.2 | 729.6 | 662.8 | +10% | 6/6 | 0.008660 |
| d1-2B · BF16 | Liquid's code · Transformers 5.19.0 · PyTorch 2.14.1 | 204.4 | 119.0 | +72% | 4/6 | 0.010738 |
| d1-Omni-2B · BF16 | Liquid's code · Transformers 5.19.0 · PyTorch 2.14.1 | 204.3 | 118.6 | +72% | 5/6 | 0.006542 |
| d3-flash · full checkpoint | vllm-sr's server · Transformers 5.17.0 · PyTorch 2.14.1 | 2,855.1 | 662.8 | +4.3x | 6/6 | 0.005297 |
| Torchcast Decision 4B · BF16 | Torchcast's server · Transformers 5.8.1 · PyTorch 2.9.1 | 963.4 | 377.5 | +2.6x | 6/6 | 0.012044 |
| elephant-1 · BF16 | Base Labs' runtime · Transformers 5.19.0 · PyTorch 2.8.0 | 3,159.8 | 700.5 | +4.5x | 4/6 | 0.005016 |
| d1-2B · Ollama BF16 | Ollama 0.40.13 | 132.6 | 115.1 | +15% | 3/6 | 0.012624 |
| d1-Omni-2B · Ollama BF16 | Ollama 0.40.13 | 132.0 | 115.0 | +15% | 4/6 | 0.006279 |
| GLiDE 9B · BF16 | Fastino's server · Transformers 5.17.0 · PyTorch 2.14.0 | 4,176.9 | 871.2 | +4.8x | 12/12 | 0.004809 |
| GLiDE 2B · BF16 | Fastino's server · Transformers 5.17.0 · PyTorch 2.14.0 | 959.8 | 143.1 | +6.7x | 6/6 | 0.008151 |
| Jeff-1.1-Qwen-4B · BF16 | Jonathan Geuter's server · Transformers 5.17.0 · PyTorch 2.13.0 | 2,621.8 | 373.8 | +7x | 6/6 | 0.000000 |
| Kev-4B · BF16 | Jared Palmer's server · kev with mlx-lm 0.31.3 | 453.3 | 341.6 | +33% | 6/6 | 0.007114 |
| Kev-9B · BF16 | Jared Palmer's server · kev with mlx-lm 0.31.3 | 785.1 | 601.9 | +30% | 6/6 | 0.005714 |
| Strands-Decider-E2B · BF16 | AWS Strands' server · Transformers 5.24.0 · PyTorch 2.15.0 | 387.7 | 91.4 | +4.2x | 6/6 | 0.003200 |
| Strands-Decider-E4B · BF16 | AWS Strands' server · Transformers 5.24.0 · PyTorch 2.15.0 | 673.9 | 286.0 | +2.4x | 6/6 | 0.006200 |
| Strands-Decider-12B · BF16 | AWS Strands' server · Transformers 5.24.0 · PyTorch 2.15.0 | 1,613.9 | 1,112.5 | +45% | 6/6 | 0.005600 |
| Kev-4B · Ollama BF16 | Ollama 0.40.13 | 432.3 | 339.8 | +27% | 6/6 | 0.006420 |
| Kev-9B · Ollama BF16 | Ollama 0.40.13 | 708.7 | 612.3 | +16% | 6/6 | 0.005700 |
| d3.1-nano · full checkpoint | vllm-sr's server · Transformers 5.17.0 · PyTorch 2.14.1 | 1,047.2 | 149.9 | +7x | 6/6 | 0.008619 |
| joey-1 · BF16 | Base Labs' runtime · Transformers 5.19.0 · PyTorch 2.8.0 | 1,061.8 | 151.4 | +7x | 6/6 | 0.006041 |
| Nemotron 3.5 Decision 8B · BF16 | NVIDIA's server · Transformers 5.23.0 · PyTorch 2.15.0 | 898.2 | 749.0 | +20% | 6/6 | 0.003717 |
| Nemotron 3.5 Decision 8B · BF16 | llama.cpp b13263 | 1,866.4 | 749.0 | +2.5x | 6/6 | 0.000541 |

### 50-question request time

| Model / build | Other runtime | Other ms | ippon ms | Other questions/s | ippon questions/s | Speed change | Top answers agree | Max probability gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Clef-Flash 9B · Q8_0 | llama.cpp b11960 | 4,905.5 | 3,238.5 | 10.2 | 15.4 | +51% | 299/300 | 0.002407 |
| Clef-Flash 9B · Ollama MXFP8 | Ollama 0.40.13 | 3,682.1 | 3,462.7 | 13.6 | 14.4 | +6% | 500/500 | 0.103344 |
| d3-mini · Ollama MXFP8 | Ollama 0.40.13 | 25,796.4 | 19,582.6 | 1.9 | 2.6 | +32% | 798/800 | 0.018509 |
| Clef-Flash 9B · MLX 8-bit | oMLX 0.7.2 | 3,669.9 | 3,352.6 | 13.6 | 14.9 | +9% | 500/500 | 0.063900 |
| d3-mini · checkpoint | oMLX 0.7.2 | 19,716.0 | 17,761.6 | 2.5 | 2.8 | +11% | 546/550 | 0.014024 |
| Clef-Flash 9B · MLX 8-bit | mlx-vlm 0.7.10 | 3,631.1 | 3,352.6 | 13.8 | 14.9 | +8% | 499/500 | 0.034800 |
| pplx-decider flash v1.3 · BF16 | Perplexity's package · Transformers 5.17.0 · PyTorch 2.14.0 · BF16 | 186,547.0 | 18,080.8 | 0.3 | 2.8 | +10x | 1680/1700 | 0.040081 |
| d3-mini · full checkpoint | vllm-sr's server · Transformers 5.17.0 · PyTorch 2.14.1 | 125,384.7 | 19,017.3 | 0.4 | 2.6 | +6.6x | 796/800 | 0.014526 |
| d1-2B · Q8_0 | llama.cpp b11960 | 9,462.3 | 738.0 | 5.3 | 67.7 | +13x | 270/300 | 0.407987 |
| d1-Omni-2B · Q8_0 | llama.cpp b11960 | 9,427.1 | 734.5 | 5.3 | 68.1 | +13x | 244/300 | 0.331452 |
| H2O-Lightning-4B · Q8_0 | llama.cpp b11960 | 4,246.9 | 1,170.9 | 11.8 | 42.7 | +3.6x | 300/300 | 0.299474 |
| d1-2B · Ollama MXFP8 | Ollama 0.40.13 | 808.5 | 730.4 | 61.8 | 68.5 | +11% | 298/300 | 0.022122 |
| d1-Omni-2B · Ollama MXFP8 | Ollama 0.40.13 | 815.8 | 747.6 | 61.3 | 66.9 | +9% | 399/400 | 0.017642 |
| d3-flash · Ollama MXFP8 | Ollama 0.40.13 | 42,831.6 | 34,076.2 | 1.2 | 1.5 | +26% | 636/650 | 0.019082 |
| d3-flash · checkpoint | oMLX 0.7.2 | 36,577.6 | 32,795.0 | 1.4 | 1.5 | +12% | 498/500 | 0.019302 |
| d1-2B · BF16 | Liquid's code · Transformers 5.19.0 · PyTorch 2.14.1 | 1,328.5 | 737.6 | 37.6 | 67.8 | +80% | 297/300 | 0.018023 |
| d1-Omni-2B · BF16 | Liquid's code · Transformers 5.19.0 · PyTorch 2.14.1 | 1,328.5 | 734.7 | 37.6 | 68.1 | +81% | 297/300 | 0.015263 |
| d3-flash · full checkpoint | vllm-sr's server · Transformers 5.17.0 · PyTorch 2.14.1 | 146,625.9 | 32,795.0 | 0.3 | 1.5 | +4.5x | 500/500 | 0.018445 |
| Torchcast Decision 4B · BF16 | Torchcast's server · Transformers 5.8.1 · PyTorch 2.9.1 | 65,361.7 | 18,082.5 | 0.8 | 2.8 | +3.6x | 499/500 | 0.602000 |
| elephant-1 · BF16 | Base Labs' runtime · Transformers 5.19.0 · PyTorch 2.8.0 | 15,548.3 | 2,453.8 | 3.2 | 20.4 | +6.3x | 298/300 | 0.016234 |
| d1-2B · Ollama BF16 | Ollama 0.40.13 | 700.7 | 707.0 | 71.4 | 70.7 | −1% | 300/300 | 0.023690 |
| d1-Omni-2B · Ollama BF16 | Ollama 0.40.13 | 700.9 | 708.9 | 71.3 | 70.5 | −1% | 299/300 | 0.014886 |
| GLiDE 9B · BF16 | Fastino's server · Transformers 5.17.0 · PyTorch 2.14.0 | 202,899.2 | 46,923.6 | 0.2 | 1.1 | +4.3x | 800/800 | 0.015192 |
| GLiDE 2B · BF16 | Fastino's server · Transformers 5.17.0 · PyTorch 2.14.0 | 46,764.2 | 7,117.4 | 1.1 | 7.0 | +6.6x | 596/600 | 0.018342 |
| Jeff-1.1-Qwen-4B · BF16 | Jonathan Geuter's server · Transformers 5.17.0 · PyTorch 2.13.0 | 131,926.4 | 18,678.4 | 0.4 | 2.7 | +7.1x | 350/350 | 0.011793 |
| Kev-4B · BF16 | Jared Palmer's server · kev with mlx-lm 0.31.3 | 1,234.3 | 746.3 | 40.5 | 67.0 | +65% | 298/300 | 0.016963 |
| Kev-9B · BF16 | Jared Palmer's server · kev with mlx-lm 0.31.3 | 2,084.3 | 1,251.0 | 24.0 | 40.0 | +67% | 300/300 | 0.017860 |
| Strands-Decider-E2B · BF16 | AWS Strands' server · Transformers 5.24.0 · PyTorch 2.15.0 | 1,958.9 | 960.6 | 25.5 | 52.0 | +2x | 398/400 | 0.016800 |
| Strands-Decider-E4B · BF16 | AWS Strands' server · Transformers 5.24.0 · PyTorch 2.15.0 | 3,410.7 | 1,838.2 | 14.7 | 27.2 | +86% | 450/450 | 0.014700 |
| Strands-Decider-12B · BF16 | AWS Strands' server · Transformers 5.24.0 · PyTorch 2.15.0 | 8,133.0 | 5,207.9 | 6.1 | 9.6 | +56% | 391/400 | 0.075200 |
| Kev-4B · Ollama BF16 | Ollama 0.40.13 | 2,208.4 | 753.9 | 22.6 | 66.3 | +2.9x | 296/300 | 0.013156 |
| Kev-9B · Ollama BF16 | Ollama 0.40.13 | 3,791.0 | 1,340.9 | 13.2 | 37.3 | +2.8x | 350/350 | 0.014452 |
| d3.1-nano · full checkpoint | vllm-sr's server · Transformers 5.17.0 · PyTorch 2.14.1 | 5,259.5 | 489.1 | 9.5 | 102.2 | +11x | 300/300 | 0.012391 |
| joey-1 · BF16 | Base Labs' runtime · Transformers 5.19.0 · PyTorch 2.8.0 | 5,527.7 | 564.7 | 9.0 | 88.5 | +9.8x | 300/300 | 0.006606 |
| Nemotron 3.5 Decision 8B · BF16 | NVIDIA's server · Transformers 5.23.0 · PyTorch 2.15.0 | 45,306.7 | 37,992.7 | 1.1 | 1.3 | +19% | 1094/1100 | 0.033037 |
| Nemotron 3.5 Decision 8B · BF16 | llama.cpp b13263 | 109,758.5 | 37,992.7 | 0.5 | 1.3 | +2.9x | 1100/1100 | 0.007221 |

Matching top answers do not establish numerical parity, and the maximum probability gap is an absolute difference. These comparisons measure runtime agreement, not task accuracy.

### Request paths and sources

#### Clef-Flash 9B · Q8_0 against llama.cpp b11960

The other runtime over native HTTP, one request, and ippon over native HTTP. 1 paired round, 6 to 10 timed requests per arm per workload.

- 1 question, per-round speed change +57.2%.
- 50 questions, per-round speed change +51.5%.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/clef-flash-llama-Q8_0.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/clef-flash-gguf-q8-ippon-serve.json)

#### Clef-Flash 9B · Ollama MXFP8 against Ollama 0.40.13

The other runtime over native HTTP, one request, and ippon over native HTTP. 1 paired round, 6 to 7 timed requests per arm per workload.

- 1 question, per-round speed change +4.9%.
- 50 questions, per-round speed change +6.3%.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/clef-flash-mxfp8-ollama.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/clef-flash-mxfp8-ollama-ippon-serve.json)

#### d3-mini · Ollama MXFP8 against Ollama 0.40.13

The other runtime over native HTTP, one request, and ippon over native HTTP. 1 paired round, 6 timed requests per arm per workload.

- 1 question, per-round speed change +36.8%.
- 50 questions, per-round speed change +31.7%.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/d3-mini-mxfp8-ollama.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/d3-mini-mxfp8-ollama-ippon-serve.json)

#### Clef-Flash 9B · MLX 8-bit against oMLX 0.7.2

The other runtime over native HTTP, one request, and ippon over native HTTP. 1 paired round, 10 timed requests per arm per workload.

- 1 question, per-round speed change +20.6%.
- 50 questions, per-round speed change +9.5%.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-28-readme/r1/clef-flash-mlx-8bit-omlx.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-28-readme/r1/clef-flash-mlx-8bit-ippon-serve.json)

#### d3-mini · checkpoint against oMLX 0.7.2

The other runtime over native HTTP, one request, and ippon over native HTTP. 1 paired round, 10 timed requests per arm per workload.

- 1 question, per-round speed change +6.9%.
- 50 questions, per-round speed change +11.0%.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-28-readme/r1/d3-mini-omlx.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-28-readme/r1/d3-mini-ippon-serve.json)

#### Clef-Flash 9B · MLX 8-bit against mlx-vlm 0.7.10

The other runtime over native HTTP, one native /v1/systemone request containing all questions, and ippon over native HTTP. 1 paired round, 10 timed requests per arm per workload.

- 1 question, per-round speed change +17.9%.
- 50 questions, per-round speed change +8.3%.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-28-readme/r1/clef-flash-mlx-8bit.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-28-readme/r1/clef-flash-mlx-8bit-ippon-serve.json)

#### pplx-decider flash v1.3 · BF16 against Perplexity's package · Transformers 5.17.0 · PyTorch 2.14.0 · BF16

The other runtime over benchmark HTTP wrapper, one decide call, the package's default mode: a separate sequence per question, and ippon over native HTTP. 1 paired round, 6 to 13 timed requests per arm per workload.

- 1 question, per-round speed change +7.4x.
- 50 questions, per-round speed change +10x.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-18-pplx-v1.3-text/r1/pplx-flash-maker-mps-bf16.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-18-pplx-v1.3-text/r1/pplx-flash-ippon-serve.json)

#### d3-mini · full checkpoint against vllm-sr's server · Transformers 5.17.0 · PyTorch 2.14.1

The other runtime over native HTTP, one native /v1/systemone request containing all questions, run in batches of up to eight questions, and ippon over native HTTP. 1 paired round, 6 timed requests per arm per workload.

- 1 question, per-round speed change +6.9x.
- 50 questions, per-round speed change +6.6x.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/d3-mini-tf.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/d3-mini-ippon-serve.json)

#### d1-2B · Q8_0 against llama.cpp b11960

The other runtime over native HTTP, one request, and ippon over native HTTP. 1 paired round, 6 timed requests per arm per workload.

- 1 question, per-round speed change +57.2%.
- 50 questions, per-round speed change +13x.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/d1-2B-llama-Q8_0.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/d1-2B-gguf-q8-ippon-serve.json)

#### d1-Omni-2B · Q8_0 against llama.cpp b11960

The other runtime over native HTTP, one request, and ippon over native HTTP. 1 paired round, 6 timed requests per arm per workload.

- 1 question, per-round speed change +57.7%.
- 50 questions, per-round speed change +13x.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/d1-omni-2B-llama-Q8_0.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/d1-omni-2B-gguf-q8-ippon-serve.json)

#### H2O-Lightning-4B · Q8_0 against llama.cpp b11960

The other runtime over native HTTP, one request, and ippon over native HTTP. 1 paired round, 6 timed requests per arm per workload.

- 1 question, per-round speed change +60.9%.
- 50 questions, per-round speed change +3.6x.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-03-h2o-llama/r1/h2o-4b-llama-Q8_0.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-03-h2o-llama/r1/h2o-4b-gguf-q8-ippon-serve.json)

#### d1-2B · Ollama MXFP8 against Ollama 0.40.13

The other runtime over native HTTP, one request, and ippon over native HTTP. 1 paired round, 6 timed requests per arm per workload.

- 1 question, per-round speed change +15.8%.
- 50 questions, per-round speed change +10.7%.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/d1-2B-mxfp8-ollama.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/d1-2B-mxfp8-ollama-ippon-serve.json)

#### d1-Omni-2B · Ollama MXFP8 against Ollama 0.40.13

The other runtime over native HTTP, one request, and ippon over native HTTP. 1 paired round, 6 timed requests per arm per workload.

- 1 question, per-round speed change +11.8%.
- 50 questions, per-round speed change +9.1%.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/d1-omni-2B-mxfp8-ollama.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/d1-omni-2B-mxfp8-ollama-ippon-serve.json)

#### d3-flash · Ollama MXFP8 against Ollama 0.40.13

The other runtime over native HTTP, one request, and ippon over native HTTP. 1 paired round, 6 timed requests per arm per workload.

- 1 question, per-round speed change +20.4%.
- 50 questions, per-round speed change +25.7%.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/d3-flash-mxfp8-ollama.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/d3-flash-mxfp8-ollama-ippon-serve.json)

#### d3-flash · checkpoint against oMLX 0.7.2

The other runtime over native HTTP, one request, and ippon over native HTTP. 1 paired round, 6 timed requests per arm per workload.

- 1 question, per-round speed change +10.1%.
- 50 questions, per-round speed change +11.5%.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/d3-flash-omlx.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/d3-flash-ippon-serve.json)

#### d1-2B · BF16 against Liquid's code · Transformers 5.19.0 · PyTorch 2.14.1

The other runtime over benchmark HTTP wrapper, one system_one call containing all questions, and ippon over native HTTP. 1 paired round, 6 to 10 timed requests per arm per workload.

- 1 question, per-round speed change +71.8%.
- 50 questions, per-round speed change +80.1%.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/d1-2B-tf.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/d1-2B-ippon-serve.json)

#### d1-Omni-2B · BF16 against Liquid's code · Transformers 5.19.0 · PyTorch 2.14.1

The other runtime over benchmark HTTP wrapper, one system_one call containing all questions, and ippon over native HTTP. 1 paired round, 6 to 10 timed requests per arm per workload.

- 1 question, per-round speed change +72.2%.
- 50 questions, per-round speed change +80.8%.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/d1-omni-2B-tf.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/d1-omni-2B-ippon-serve.json)

#### d3-flash · full checkpoint against vllm-sr's server · Transformers 5.17.0 · PyTorch 2.14.1

The other runtime over native HTTP, one native /v1/systemone request containing all questions, run in batches of up to eight questions, and ippon over native HTTP. 1 paired round, 6 timed requests per arm per workload.

- 1 question, per-round speed change +4.3x.
- 50 questions, per-round speed change +4.5x.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/d3-flash-tf.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/d3-flash-ippon-serve.json)

#### Torchcast Decision 4B · BF16 against Torchcast's server · Transformers 5.8.1 · PyTorch 2.9.1

The other runtime over native HTTP, one native /v1/systemone request containing all questions, run every question in one padded batch, and ippon over native HTTP. 1 paired round, 6 to 9 timed requests per arm per workload.

- 1 question, per-round speed change +2.6x.
- 50 questions, per-round speed change +3.6x.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/torchcast-4b-maker-mps.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/torchcast-4b-ippon-serve.json)

#### elephant-1 · BF16 against Base Labs' runtime · Transformers 5.19.0 · PyTorch 2.8.0

The other runtime over native HTTP, one native /v1/systemone request containing all questions, run as forks of the block, and ippon over native HTTP. 1 paired round, 6 to 9 timed requests per arm per workload.

- 1 question, per-round speed change +4.5x.
- 50 questions, per-round speed change +6.3x.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/elephant-1-maker-mps.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/elephant-1-ippon-serve.json)

#### d1-2B · Ollama BF16 against Ollama 0.40.13

The other runtime over native HTTP, one request, and ippon over native HTTP. 1 paired round, 6 timed requests per arm per workload.

- 1 question, per-round speed change +15.2%.
- 50 questions, per-round speed change −0.9%.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-30-new/r1/d1-2B-bf16-ollama.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-30-new/r1/d1-2B-bf16-ollama-ippon-serve.json)

#### d1-Omni-2B · Ollama BF16 against Ollama 0.40.13

The other runtime over native HTTP, one request, and ippon over native HTTP. 1 paired round, 6 timed requests per arm per workload.

- 1 question, per-round speed change +14.8%.
- 50 questions, per-round speed change −1.1%.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-30-new/r1/d1-omni-2B-bf16-ollama.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-30-new/r1/d1-omni-2B-bf16-ollama-ippon-serve.json)

#### GLiDE 9B · BF16 against Fastino's server · Transformers 5.17.0 · PyTorch 2.14.0

The other runtime over native HTTP, one native /v1/systemone request containing all questions, run batched with other requests' questions (its MicroBatcher, under a 16,384-token budget), and ippon over native HTTP. 1 paired round, 6 to 8 timed requests per arm per workload.

- 1 question, per-round speed change +4.8x.
- 50 questions, per-round speed change +4.3x.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-07-glide/r1/glide-9b-maker-mps.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-07-glide/r1/glide-9b-ippon-serve.json)

#### GLiDE 2B · BF16 against Fastino's server · Transformers 5.17.0 · PyTorch 2.14.0

The other runtime over native HTTP, one native /v1/systemone request containing all questions, run batched with other requests' questions (its MicroBatcher, under a 16,384-token budget), and ippon over native HTTP. 1 paired round, 6 to 9 timed requests per arm per workload.

- 1 question, per-round speed change +6.7x.
- 50 questions, per-round speed change +6.6x.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-07-glide/r1/glide-2b-maker-mps.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-07-glide/r1/glide-2b-ippon-serve.json)

#### Jeff-1.1-Qwen-4B · BF16 against Jonathan Geuter's server · Transformers 5.17.0 · PyTorch 2.13.0

The other runtime over native HTTP, one native /v1/systemone request containing all questions, run batched with other requests' questions (jeff.batching), and ippon over native HTTP. 1 paired round, 6 timed requests per arm per workload.

- 1 question, per-round speed change +7x.
- 50 questions, per-round speed change +7.1x.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-10-creators/r1/jeff-qwen-4b-maker-mps.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-10-creators/r1/jeff-qwen-4b-ippon-serve.json)

#### Kev-4B · BF16 against Jared Palmer's server · kev with mlx-lm 0.31.3

The other runtime over native HTTP, one native /v1/systemone request containing all questions, run the state once and every question a row after it, batched with other requests (its MLX backend), and ippon over native HTTP. 1 paired round, 6 timed requests per arm per workload.

- 1 question, per-round speed change +32.7%.
- 50 questions, per-round speed change +65.4%.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-10-creators/r1/kev-4b-maker-mps.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-10-creators/r1/kev-4b-ippon-serve.json)

#### Kev-9B · BF16 against Jared Palmer's server · kev with mlx-lm 0.31.3

The other runtime over native HTTP, one native /v1/systemone request containing all questions, run the state once and every question a row after it, batched with other requests (its MLX backend), and ippon over native HTTP. 1 paired round, 6 timed requests per arm per workload.

- 1 question, per-round speed change +30.4%.
- 50 questions, per-round speed change +66.6%.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-10-creators/r1/kev-9b-maker-mps.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-10-creators/r1/kev-9b-ippon-serve.json)

#### Strands-Decider-E2B · BF16 against AWS Strands' server · Transformers 5.24.0 · PyTorch 2.15.0

The other runtime over native HTTP, one native /v1/systemone request containing all questions, run the state once and its questions in chunks of up to 32 (strands-decider on MPS), and ippon over native HTTP. 1 paired round, 6 to 9 timed requests per arm per workload.

- 1 question, per-round speed change +4.2x.
- 50 questions, per-round speed change +2x.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-24-strands/r1/strands-e2b-maker-mps.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-24-strands/r1/strands-e2b-ippon-serve.json)

#### Strands-Decider-E4B · BF16 against AWS Strands' server · Transformers 5.24.0 · PyTorch 2.15.0

The other runtime over native HTTP, one native /v1/systemone request containing all questions, run the state once and its questions in chunks of up to 32 (strands-decider on MPS), and ippon over native HTTP. 1 paired round, 6 to 9 timed requests per arm per workload.

- 1 question, per-round speed change +2.4x.
- 50 questions, per-round speed change +85.5%.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-24-strands-e4b/r1/strands-e4b-maker-mps.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-24-strands-e4b/r1/strands-e4b-ippon-serve.json)

#### Strands-Decider-12B · BF16 against AWS Strands' server · Transformers 5.24.0 · PyTorch 2.15.0

The other runtime over native HTTP, one native /v1/systemone request containing all questions, run the state once and its questions in chunks of up to 32 (strands-decider on MPS), and ippon over native HTTP. 1 paired round, 6 to 9 timed requests per arm per workload.

- 1 question, per-round speed change +45.1%.
- 50 questions, per-round speed change +56.2%.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-24-strands-12b/r1/strands-12b-maker-mps.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-24-strands-12b/r1/strands-12b-ippon-serve.json)

#### Kev-4B · Ollama BF16 against Ollama 0.40.13

The other runtime over native HTTP, one request, and ippon over native HTTP. 1 paired round, 6 to 8 timed requests per arm per workload.

- 1 question, per-round speed change +27.3%.
- 50 questions, per-round speed change +2.9x.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-30-kev-4b-ollama/r1/kev-4b-bf16-ollama.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-30-kev-4b-ollama/r1/kev-4b-ippon-serve.json)

#### Kev-9B · Ollama BF16 against Ollama 0.40.13

The other runtime over native HTTP, one request, and ippon over native HTTP. 1 paired round, 6 to 14 timed requests per arm per workload.

- 1 question, per-round speed change +15.8%.
- 50 questions, per-round speed change +2.8x.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-12-01-kev-9b-ollama/r1/kev-9b-bf16-ollama.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-12-01-kev-9b-ollama/r1/kev-9b-ippon-serve.json)

#### d3.1-nano · full checkpoint against vllm-sr's server · Transformers 5.17.0 · PyTorch 2.14.1

The other runtime over native HTTP, one native /v1/systemone request containing all questions, run in batches of up to eight questions, and ippon over native HTTP. 1 paired round, 6 timed requests per arm per workload.

- 1 question, per-round speed change +7x.
- 50 questions, per-round speed change +11x.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-12-11-d3-1-nano/r1/d3-1-nano-tf.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-12-11-d3-1-nano/r1/d3-1-nano-ippon-serve.json)

#### joey-1 · BF16 against Base Labs' runtime · Transformers 5.19.0 · PyTorch 2.8.0

The other runtime over native HTTP, one native /v1/systemone request containing all questions, run as forks of the block, and ippon over native HTTP. 1 paired round, 6 to 12 timed requests per arm per workload.

- 1 question, per-round speed change +7x.
- 50 questions, per-round speed change +9.8x.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-12-14-joey-1/r1/joey-1-maker-mps.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-12-14-joey-1/r1/joey-1-ippon-serve.json)

#### Nemotron 3.5 Decision 8B · BF16 against NVIDIA's server · Transformers 5.23.0 · PyTorch 2.15.0

The other runtime over native HTTP, one native /v1/systemone request containing all questions, run each question its own read after the state, as the checkpoint's system_one runs them, and ippon over native HTTP. 1 paired round, 6 timed requests per arm per workload.

- 1 question, per-round speed change +19.9%.
- 50 questions, per-round speed change +19.3%.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-12-15-nemotron/r1/nemotron-8b-maker-mps.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-12-15-nemotron/r1/nemotron-8b-ippon-serve.json)

#### Nemotron 3.5 Decision 8B · BF16 against llama.cpp b13263

The other runtime over native HTTP, one request, and ippon over native HTTP. 1 paired round, 6 timed requests per arm per workload.

- 1 question, per-round speed change +2.5x.
- 50 questions, per-round speed change +2.9x.
- [Recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-12-15-nemotron/r1/nemotron-8b-llama-BF16.json)
- [Recorded run 2](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-12-15-nemotron/r1/nemotron-8b-ippon-serve.json)

### Kettei Core and Kettei Dot on ippon

| Model | 1 question, ms | 50 questions, ms | Requests per median |
|---|---:|---:|---:|
| Kettei Core | 324.8 | 1,211.5 | 6 |
| Kettei Dot | 82.0 | 349.6 | 6 to 10 |

- [Kettei Core, recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/kettei-core-ippon-serve.json)
- [Kettei Dot, recorded run 1](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/kettei-dot-ippon-serve.json)

### Runtimes that failed requests

- Clef-Flash 9B · full checkpoint with Cloudflare's code · Transformers 5.10.2 · PyTorch 2.11.0 - out of memory. [Recorded failure](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-28-readme/r1/clef-flash-tf.json).
- Jeff-1.1-Medium · BF16 with Jonathan Geuter's server · Transformers 5.17.0 · PyTorch 2.13.0 - out of memory. [Recorded failure](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-04-jeff/r1/jeff-medium-maker-mps.json).
- Clef-Flash 9B · MLX 8-bit with mlx-vlm 0.7.10 - dropped the connection on 2 of its 80 timed requests, 8 clients at once (~1,000 tokens, 1 question each). [Recorded run](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-28-readme/r1/clef-flash-mlx-8bit.c8.json).
- d3-mini · Ollama MXFP8 with Ollama 0.40.13 - returned errors on 5 of its 7 timed requests, growing images (1 to 8, one more each request, median). [Recorded run](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-18-pictures/r1/d3-mini-mxfp8-ollama.pictures.json).
- d3-flash · Ollama MXFP8 with Ollama 0.40.13 - returned errors on 6 of its 8 timed requests, growing images (1 to 8, one more each request, median). [Recorded run](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-18-pictures/r1/d3-flash-mxfp8-ollama.pictures.json).
- Strands-Decider-12B · BF16 with AWS Strands' server · Transformers 5.24.0 · PyTorch 2.15.0 - returned errors on 2 of its 20 timed requests, context grown (~1,000 tokens and one ~60-token message). [Recorded run](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-24-strands-12b/r1/strands-12b-maker-mps.grow.json).
- Torchcast Decision 4B · BF16 with Torchcast's server · Transformers 5.8.1 · PyTorch 2.9.1 - dropped the connection on 9 of its 16 warm-up requests and then answered every timed request, 8 clients at once (~1,000 tokens, 1 question each). [Recorded run](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-10-29-readme-targeted/r1/torchcast-4b-maker-mps.c8.json).
- Strands-Decider-12B · BF16 with AWS Strands' server · Transformers 5.24.0 · PyTorch 2.15.0 - returned errors on 4 of its 32 warm-up requests and then answered every timed request, 16 clients at once (short requests, 1 question each). [Recorded run](https://github.com/sqwishai/ippon/blob/main/benchmarks/results/m5pro-2026-11-24-strands-12b/r1/strands-12b-maker-mps.c16s.json).
<!-- /README round -->

## Sources and method

Each pair names its interface and build. GGUF pairs use identical files, and Ollama pairs use Ollama's imported
checkpoint.

On a full-precision checkpoint ippon reads the same files as the creator's code and computes in its default
precision, which is fp16 where the model's activations fit ([accuracy](accuracy.md#the-default-is-fp16-where-it-fits-precisionauto)).
A BF16 build therefore runs in fp16 on ippon and in bf16 in its creator's code. Kev-4B timed on ippon in bf16 comes
within 3% of its fp16 times on every workload, so the speed comparison holds in either format.

The kit generates seeded support tickets with unique state identifiers and sends the same requests to both arms.
Caller-side timing includes rendering, tokenization and, for servers, the local HTTP round trip. Each runtime loads and
warms up in its own process and environment, then answers timed requests.

By default the kit gives each shape 2 warm-ups and 10 timed requests. Close comparisons have 2 rounds, with the
runtime order swapped in the second. The raw files keep the exact sample counts and any different settings.

State sizes are nominal targets for building requests. Questions add tokens, so the final prompt length can be longer.
The tables do not interpolate a missing cell, and a truncated input does not count as a long-context result.

Run one runtime at a time. Keep unrelated work idle, and record competing activity. The kit's default cooldown is 30
seconds between runtimes. llama.cpp uses all layers on the GPU, a shared KV cache, 16 slots and a prompt batch large
enough for the complete prompt. It also gets an 8 GB prompt cache (`--cache-ram 8192`), which b11960 leaves off for
decision models. The text-only results of Clef-Flash 9B, d1-2B and d1-Omni-2B on llama.cpp ran without this cache.

With the cache on ([results](../benchmarks/results/m5pro-2026-10-31-llama-cache)), llama.cpp reuses most of the slot
of each re-sent prompt, but it still processes every token. On a re-sent ~1,000-token context, ippon is 14x faster
than llama.cpp on Clef-Flash 9B (76 ms against 1,039 ms) and 19x faster on H2O-Lightning-4B (31 ms against 584 ms),
the same as without the cache. On d1-2B, ippon answers in 120 ms against 188 ms. The results also record the
probability differences and the changed top answers. The same top answer does not mean the same probabilities.

## `ippon bench`

    ippon bench MODEL --sizes 300,1000,2000,4000 --questions 1,3,5 --scenario fresh --n 20 --out r.json

Each scenario (`--scenario`) is a different kind of traffic.

| scenario | requests | what it shows |
|---|---|---|
| `fresh` | a new state each time, starting with a unique identifier | a service answering many different tickets, where no cache can help |
| `repeat` | one state, a new set of questions each time | an agent asking about the same state again (kept prefixes) |
| `grow` | the state grows by about 40 words before each request | an agent's conversation, one turn at a time |
| `idle` | fresh requests after `--gaps` seconds idle (1,5,15,30) | a service answering now and then (GPU residency and clocks) |
| `concurrent` | `--clients` clients (1,4,8) each sending fresh requests one after another, through `serve`'s batcher in the same process | a service with several callers at once, measured as each request's latency, requests per second, and how many each pass of the model answered. `--batch-window-ms` sets the batcher's window, for an A/B of it. On an M5 Pro, a 2 ms window makes d1-3B 8-bit 5 to 11% faster with 4 or 8 clients on 100 words and every single client 3 to 7% slower, and d1-omni's single clients 25 to 50% slower, so `serve` keeps 0 |

The requests depend only on the scenario, the shape and `--seed`, so 2 runs with the same seed time the same
requests and their answers can be compared.

## Against other runtimes of the same model (`--compare`)

    ippon bench ~/models/clef-flash-mlx-8bit --compare community-clef=~/venvs/mlxvlm/bin/python

`--compare` times ippon against other runtimes of the same model. An arm is a runtime and the Python that has it
installed. Every arm, ippon included, runs in its own process from its own environment, and ippon never imports
another runtime. In a round, every arm answers the same file of requests and times each call in its own process,
around the call that the model's card documents. Each round starts from a different arm.

Each cell gives each arm's median and ippon's percentage speed change (`(arm median / ippon median − 1) × 100%`,
positive means ippon is faster), with a bootstrap 95% interval and the same change at p95. It also gives the largest
probability difference between their answers and how many most-likely answers differ. The arms are in
`src/ippon/compare_arms/`, one short script each, under one contract.

| arm | runs | for |
|---|---|---|
| `community-clef` | the build's published loader and server (executes model-repository code, so read it first) | community Clef MLX builds |
| `glide-package` | the checkpoint's own `glide` package on MPS in bf16 (executes model-repository code, so read it first) | Fastino's GLiDE models |
| `mlx-vlm-model` | mlx-vlm backbone with ippon's prompts and head | supported multimodal decoder comparisons |
| `mlx-lm-model` | mlx-lm backbone with ippon's prompts and head | bring-your-own decoders |
| `mlx-embeddings-model` | mlx-embeddings encoder with ippon's prompts and head | supported encoders |
| `transformers` | transformers model and head on MPS | supported bring-your-own models |

A model's adapter lists the arms that fit it (`compare_arms`).

## Comparing two configurations (`--ab`)

    ippon bench MODEL --ab "--switch add_norm=mlx" "--switch add_norm=kernel" --rounds 4 --n 20
    ippon bench MODEL --ab "" "MLX_METAL_FAST_SYNCH=1"

`--ab` times 2 configurations of ippon against each other. Each arm is a set of extra options, and `NAME=value` words
set environment variables for its process. Each arm runs in `--rounds` fresh processes (loading and warm-up untimed),
in the order A B, then B A, so drift affects both arms. In a round both arms time the same requests. The table gives
both medians and the percentage time change (`(B / A − 1) × 100%`, negative means B is faster), with a bootstrap 95%
interval and the same change at p95. It also gives the largest probability difference between the arms' answers to the
same requests, and the JSON keeps the underlying ratios unchanged.

The promotion rule decides each change to ippon's defaults. B is faster on a cell when its median is at least 3% below
A's and the interval of B/A lies below 1. B is slower when its median (or its p95) is more than 1% above A's, with the
interval above 1. A change ships when it is faster on the shapes it targets, slower on none, and `ippon verify` still
passes. A significant regression takes precedence, so a faster median cannot cancel out a slower p95. If only p95
flags cause a mixed verdict, run more rounds before you decide.

## What is published

Each published benchmark has its raw results (JSON, one file per runtime and request set), a summary table generated
from them, and the machine it ran on. The measured tables never include figures measured elsewhere, such as a
creator's model card or another machine. Where such figures are shown, they are in a separate table that names their
hardware and source.
