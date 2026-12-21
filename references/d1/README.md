# Liquid video and typed-question evidence

Both Liquid checkpoints pass the video references at automatic, FP16 and FP32 precision, and explicit BF16 fails
only on d1-Omni-2B. All measurements are from an Apple M5 Pro with 48 GiB and macOS 27.0.1. Model runs
went one at a time, and no benchmark ran beside them. The creator runs execute each
checkpoint's own code in the d1 environment, first CPU float32 and then bfloat16 on MPS. Neither ippon nor its
architecture supplies reference probabilities.

| Checkpoint | Pinned revision | Creator BF16 distance from CPU FP32 | Bound |
|---|---|---:|---:|
| LiquidAI/d1-2B | cfe5760ff5d5998f91d9ac56bd4b2dbd96996d41 | 0.0077631830 | 0.0100 |
| LiquidAI/d1-Omni-2B | c8d48c08dada0191c6b362820f055cfb49c99426 | 0.0139815212 | 0.0145 |

The bound is `max(0.01, round(maker_bf16_distance + 0.0005, 4))`. The video references are separate from the other
references of these checkpoints. Each has 12 requests, and none was refused. All prompt tokens, set
groups, readouts and token counts match. The cases cover three question types, several videos, repeated videos,
images before videos, odd frame counts, tiny and portrait frames, a variable-rate clip with an audio track, and 17
questions in two rows. The eight processor fixtures also cover a 20 s, 1280×720 clip that reaches the whole-video
pixel budget. The creator's sampler is recorded separately at its 768-frame cap. These last two checks run no
language model.

| Model | auto / FP16 | FP32, M4 kernels | BF16 | Bound |
|---|---:|---:|---:|---:|
| d1-2B | 0.0014555254 | 0.0000041523 | 0.0059233887 | 0.0100 |
| d1-Omni-2B | 0.0021049023 | 0.0000025025 | **0.0156162264, fails** | 0.0145 |

Automatic, FP16 and FP32 runs pass both models. Explicit BF16 passes d1-2B but exceeds Omni's bound on
`two-images-two-videos` (0.0146634936) and `video-two-question-rows` (0.0156162264). No top answer changes in any
video verification. The failed BF16 reports are in `validation/`, and the bounds are the ones above. Quantized video
builds are not verified. On the same machine, the automatic text and image references pass, with d1-2B at
0.0011681322 / 0.0015767245, Omni at 0.0017691033 / 0.0047727525, and Omni's audio reference at 0.0009853263.

## Decoder and processor

Liquid's `media.Reader` passes video paths to the processor of its checkpoint, which uses Transformers' TorchCodec
decoder with `seek_mode="exact"`, `num_ffmpeg_threads=0` and `device="cpu"`. The frame rate is the decoded frame
count divided by the presentation interval. That interval runs from the PTS of the first frame to the PTS of the last
frame plus its duration. Frames are sampled uniformly by rounded `linspace` at 2 fps, with 4 to 768 samples, capped
by the available frames. Resize uses the unpadded sample count and a pixel budget of 4,096 to 25,165,824 over the
clip, with the per-frame cap disabled. Bicubic antialiasing, RGB normalization and 16×16 patches reuse ippon's Qwen
preprocessing.

An odd final frame is repeated only after resize. Each pair becomes one temporal patch, which the LFM3 vision tower
reads with independent spatial attention and convolutions. Each merged 2×2 spatial block supplies one
text-model row.

The outer vision span of every video contains a timestamp and an inner vision span for each frame pair. A timestamp
is the mean of the source-frame times of the pair, formatted to one decimal. The model's images come before its
videos, followed by standalone audio and state text. The video list keeps its order. Omni's processor can ingest
soundtracks as an option, but the decision API leaves this disabled, so neither model reads the audio track of a
video. Omni still accepts standalone audio clips and spoken questions.

ippon's OpenCV decoder is not equivalent. Even with Liquid's sampling ceiling, three synthetic clips differ by
up to 3 RGB levels. On the Commons variable-rate clip, OpenCV reports 262 frames at 29.5833333333 fps, where
TorchCodec reports 253 at 28.5682023487 fps. This changes the sampled indices and the prompt timestamp text.

PyAV 19.0.2 and 18.1.0 both reproduce all **98 sampled frames and 120,342,816 RGB channels exactly**, with identical
indices and clocks, a maximum pixel difference of 0 and a maximum timestamp difference of 0 seconds.
`video-decoder-comparison.json` records the per-clip OpenCV/PyAV comparison through the actual ippon decoder paths.
`video-processor.npz` holds the creator's RGB frames and flattened patches, and the tests compare every pixel and
every patch without a tower. The processor source is byte-identical in both checkpoints. `video-processor.json`
records the source hashes and creator versions.

PyAV (`av>=18.1`) installs with ippon, and ippon imports it when a model first reads a video. ippon adds no
TorchCodec or PyTorch dependency. The OpenCV decoder is the path for d3. For Python 3.11 the selected PyAV
version is 18.1.0, and for Python 3.12 and later it is 19.0.2. All media are in `references/media/`, so the checks
need no download. They are synthetic CC0 files made by `make_videos.py` and the CC0 Commons clip, recorded in
`references/media/LICENSES.md`.

## Reproduction

In the creator's d1 environment, install TorchCodec for its processor. Then regenerate the requests, which runs no
model.

```sh
python references/requests/make_media_d1_video.py > references/requests/media-d1-video.json
```

Run each creator command on an otherwise idle Mac, with the Python of the d1 environment in place of `D1_PYTHON`.

```sh
D1_PYTHON references/d1/make_video_fixtures.py --model ~/models/d1-2B
D1_PYTHON references/d1/make_reference.py --model ~/models/d1-2B --repo LiquidAI/d1-2B --revision cfe5760ff5d5998f91d9ac56bd4b2dbd96996d41 --requests references/requests/media-d1-video.json --media references/media --out references/d1/d1-2B-video.json.gz --threads 8
D1_PYTHON references/d1/make_reference.py --model ~/models/d1-Omni-2B --repo LiquidAI/d1-Omni-2B --revision c8d48c08dada0191c6b362820f055cfb49c99426 --requests references/requests/media-d1-video.json --media references/media --out references/d1/d1-omni-2B-video.json.gz --threads 8
uv run python references/d1/compare_video_decoders.py
uv run ippon verify ~/models/d1-2B --reference references/d1/d1-2B-video.json.gz --precision auto --json
env IPPON_PROFILE=m4 uv run ippon verify ~/models/d1-2B --reference references/d1/d1-2B-video.json.gz --precision fp32 --json
```

Repeat the verification with the Omni checkpoint and reference, and with `--precision fp16` and `bf16`. The
exact-kernel FP32 run sets `IPPON_PROFILE=m4` before it imports MLX, as `docs/accuracy.md` requires. `validation/`
holds the full per-request reports and the machine and source hashes of the validation.

## The newest revisions

ippon pins d1-2B at revision 8d1a2371d74692795ed438fef5c425f2978c80f0 and d1-Omni-2B at revision
a0b7ef8eb06a45718a171cf08ac774a5d34432b8, the newest of each. After the revisions that made the references in this
folder, Liquid changed how its code loads on transformers 5.22 and 5.23, its model cards, and Omni's prompt.py. The
weights, tokenizer and calibration did not change. Omni's prompt.py is now the file that d1-2B already used, which takes
instructions that are other JSON. Liquid's code at the two newest revisions, on transformers 5.23.0, writes every row
of every reference in this folder the same way, tokens only. That is the 30 standard requests, 17 image requests, 12
video requests, 11 typed requests and 3 JSON requests of each checkpoint, and the 18 audio requests of d1-Omni-2B. So
the probabilities in the references hold at the newest revisions. `d1-omni-2B-json.json.gz` holds the rows of
d1-Omni-2B for the first two requests of `requests-json.json`, which are the same rows as those of d1-2B. Omni's code
reads the third request as a spoken question, so it is not in that file.

## Instructions that are other JSON

Liquid's prompt.py at d1-2B revision 10e7671d44e4b37700020b1eed3f594c5f2af0b4 and d1-Omni-2B revision
431f1d667de5afcc9b0c58b2d9c170a7b38b358b (the same file in both) takes instructions and option descriptions that are
JSON other than text and writes them with Python's `str()`. A falsy description shows its label. The only other
difference from the revisions in the table above is in lfm3.py (memory and a transformers 5.22 keyword). The weights,
tokenizer and calibration are the same files, so the answers above hold at both revisions. `d1-2B-json.json.gz` holds
the creator's rows for `requests-json.json`, tokens only, made from the code at revision 10e7671 (no weights read).

```sh
uv run --no-project --python 3.12 --with torch==2.14.1 --with transformers==5.19.0 --with torchvision==0.29.1 \
    --with pillow python -I references/d1/make_reference.py --model D1_2B_AT_10E7671 --repo LiquidAI/d1-2B \
    --revision 10e7671d44e4b37700020b1eed3f594c5f2af0b4 --requests references/d1/requests-json.json \
    --out references/d1/d1-2B-json.json.gz --tokens-only
```

## Typed questions

Liquid's api.py also answers questions that read a value from the state (`text`, `number`, `date`), estimate a number
in a range, choose several options, and find one or more boxes in an image. ippon answers them as that code does, at
d1-2B revision 10e7671d44e4b37700020b1eed3f594c5f2af0b4 and d1-Omni-2B revision
c8d48c08dada0191c6b362820f055cfb49c99426. `requests-typed.json` holds 11 requests, and the creator's code refuses
one, a box question without an image, as ippon does. The others cover reads in text and JSON states, special tokens
in the state, 18 questions in rows, estimates on number and code grids, units and dates, one box, several boxes and
a request with no state. All prompt tokens, rows and readout positions match.

| Model | auto / FP16 | FP32 | BF16 | Bound | Grid steps |
|---|---:|---:|---:|---:|---:|
| d1-2B | 0.00050 | 0.00055 | **0.00934, fails** | 0.0231 | 1 |
| d1-Omni-2B | 0.00148 | 0.00102 | 0.01184 | 0.0402 | 10 |

The distance is over each answer's probabilities. Every other part of an answer must be the same as the creator's,
except a value read from a grid (a box edge, an estimate). That value may differ by as many grid steps as the
creator's own BF16 run moves one, and `make_reference.py` records that number as `grid_steps`. At automatic
precision, one Omni box edge is 2 thousandths from the creator's, and other edges are 1 thousandth from it. Explicit
BF16 fails d1-2B on `typed-18-questions`, where a read gives "5" in place of "item 5". The creator's own BF16 run
makes the same change.

`number` and `date` reads parse the text as Liquid's parsing.py does, with the same rules for decimal marks, scales,
currencies, day and month order and the other dates and numbers in the state. `tests/test_d1.py` holds worked
answers from that file.

```sh
uv run --no-project --python 3.12 --with torch==2.14.1 --with transformers==5.19.0 --with torchvision==0.29.1 \
    --with pillow python -I references/d1/make_reference.py --model D1_2B_AT_10E7671 --repo LiquidAI/d1-2B \
    --revision 10e7671d44e4b37700020b1eed3f594c5f2af0b4 --requests references/d1/requests-typed.json \
    --media references/media --out references/d1/d1-2B-typed.json.gz
uv run ippon verify d1-2b --reference references/d1/d1-2B-typed.json.gz --precision auto
```

Repeat both with the Omni checkpoint, its revision and `d1-omni-2B-typed.json.gz`, and the verification with
`--precision fp16`, `fp32` and `bf16`.
