# Changelog

## Unreleased

## 0.6.0 (2 January 2027)

### Before you upgrade

- **d3-flash, Kev 9B and joey-1 leave the list** - `d3-flash`, `kev-9b` and `joey` are no longer names that ippon
  knows. vllm-sr's MOBIUS-1 Flash (`mobius-1-flash`) reads everything d3-flash reads, and PDFs too. Kev 4B
  (`kev-4b`) and elephant-1 (`elephant`) stay. Each removed model still loads by its Hub id, such as
  `vllm-sr/d3-flash`, as any model that ippon does not list, without a verified record.
- **Kettei answers without a context can differ** - When a request's state or context is missing or blank, Kettei Core
  and Kettei Dot now read `No additional context is provided. Answer accurately where possible.` in its place. Their
  answers to such a request can differ from 0.5.3's, and it counts 8 more input tokens on Kettei Core and 7 more on
  Kettei Dot. This includes requests from the Sqwish Labs SDK on a Mac, which runs Kettei on ippon. A request with a
  context reads the same prompt as before.

### Changes

- **Usage events name a listed model however it loads** - A model that `ippon pull --list` shows is now named by its
  family when it loads from its folder in the Hub cache or as one of its Ollama builds, as it already was by name or
  Hub id. It was reported as `own model` before ([docs/usage-data.md](docs/usage-data.md)).
- **Usage events say what kind of own model loads** - A model loaded event also names the adapter that ran the model,
  such as `generic/classifier`, and its architecture, such as `qwen3`. An adapter that doesn't come with ippon is
  reported as `other`, and an architecture is named only when ippon's own architectures cover it.
- **Usage events tell own models apart** - For a model that `ippon pull --list` does not show, a model loaded event
  also says how it was named, how many labels it has, the size and stored types of its weights, whether an
  `ippon.json` configures it, and a fingerprint that is the same for the same model on every Mac. Its Hub id is sent
  only when Hugging Face shows the model to anyone. The name of a private model or a folder is never sent
  ([docs/usage-data.md](docs/usage-data.md)).
- **Perplexity Locate** - pplx-decider flash v1.3 (`pplx-flash`) answers `locate` questions, as its creator's code
  does. A locate question gives every exact part of a text state that its instructions name, each with its
  characters and a score. ippon now pins the newest revision of the model, and the download includes its Locate
  adapter and span head, about 530 MB more.
- **Invariance of typed answers** - `ippon verify --invariance` now checks typed answers, such as Locate spans and
  d1's typed questions, as `verify` checks them against a reference. Before, it stopped with "nothing to compare".
- **MOBIUS-1 Flash verify answers in the terminal** - `ippon decide` and the server's log say a verify answer as
  "grounded" or "ungrounded", in place of "supported" or "not supported", which read like a feature ippon lacks.

## 0.5.3 (29 December 2026)

- **MOBIUS-1 Flash answers** - Two PDFs with the same words in different positions now get their own bounding
  boxes. The terminal and server log use the request's threshold for verify and span answers. At the default
  threshold, a verify answer of 0.4% reads as "not supported 99.6%".
- **Saved extension prefixes** - MOBIUS-1 Flash can reuse an extension's saved text after a restart. The new
  disk format preserves the adapter identity. Earlier caches start cold.
- **Model selection** - A matching precision keeps the exact packed build you name. Conflicting widths give an
  error. In `ippon setup`, you can switch back to the full checkpoint in the every-build list.
- **Published builds** - Python verification uses the reference bound for weights loaded as published. Opening
  a creator's pinned snapshot or a matching GGUF file by path follows the same warning policy as its short name.

## 0.5.2 (29 December 2026)

- **MOBIUS-1 Flash extensions, asked again** - A relation, extract or span question about a state that ippon read
  before now reads none of the state again. ippon keeps what an extension's adapter reads, as it keeps the state for
  every other question. On an M5 Pro with the INT4 build, a relation question takes 139 ms in place of 972 ms, and an
  extract question 134 ms in place of 290 ms, with the same answers.
- **MOBIUS-1 Flash media, sent again** - An image, video or PDF that a request sends again is not decoded again.
  ippon keeps up to 256 MB of decoded pictures. A box question about an image sent again takes 113 ms in place of
  172 ms on an M5 Pro.

## 0.5.1 (29 December 2026)

- **No 4-bit warning on a creator's own 4-bit build** - A creator's own low-bit build, such as vllm-sr's INT4 build
  (`mobius-1-flash:q4`), Liquid's Q4_0 files and NVIDIA's NVFP4 build, now loads with no drift warning, and
  `ippon setup` shows none for it. Its creator chose those bits, and ippon runs the build as published.
  [Formats](docs/formats.md) gives each build's drift. 4 or 6 bits that ippon makes, and another publisher's
  low-bit build such as `d3-mini:nvfp4`, still give the warning.

## 0.5.0 (29 December 2026)

- **MOBIUS-1 Flash** - `ippon pull mobius-1-flash` runs vllm-sr's MOBIUS-1 Flash (9B, Apache-2.0) with yes or no,
  choice, score and set questions, and the questions of its six extensions: extract, span, verify, relation, box and
  track. It reads images, videos and PDFs where the state places them, and a PDF's text layer beside its pages. Every
  prompt is the same as vllm-sr's code gives, token for token, and so is every image, PDF page and video frame as its
  vision code resizes it. The answers are 0.0045 from vllm-sr's code in fp32 on text (bound 0.028), 0.029 on images,
  videos and PDFs (bound 0.077) and 0.025 on the extensions (bound 0.083), where vllm-sr's own code in bf16 is
  0.077 and 0.082 away. ippon reads the state once for all the questions, as the
  creator's code does, and gives each read of a looped layer a cache of its own. The extensions (0.94 GB) download
  with the model, and ippon loads each one when a question needs it.
- **Set questions** - A set question (`{"type": "set", "criteria": {...}}`) asks which of its options apply. Each
  option comes back as a yes or no answer, `<question>.<option>`, and `sets` holds the options over the question's
  `threshold` (0.5 unless you give one). MOBIUS-1 Flash answers them.
- **A question can refuse a cut state** - `"require_full_input": true` on a question makes ippon refuse a request
  whose state does not fit the model's window, instead of shortening the state.
- **`:q8` takes the creator's own 8-bit build** - When a creator publishes an 8-bit build, `FAMILY:q8` now loads it,
  and ippon no longer quantizes the full model on your Mac instead. `mobius-1-flash:q8` loads vllm-sr's FP8 build
  (10.8 GB, not 17.7 GB), `d3.1-nano:q8` loads its FP8 build (3.4 GB), and `d1-omni-2b:q8` and `h2o:q8` load their
  creators' Q8_0 files.
- **`:q4` takes the creator's own 4-bit build** - When a creator publishes a 4-bit build, `FAMILY:q4` now loads it,
  as `:q8` does, and `ippon setup` steps to it. `d1-2b:q4` and `d1-omni-2b:q4` load Liquid's Q4_0 files
  (1.3 GB and 1.4 GB including their media files). `mobius-1-flash:q4` and `d3.1-nano:q4` load vllm-sr's INT4
  builds (7.8 GB and 2.5 GB), and `nemotron:q4` loads NVIDIA's NVFP4 build.
  ippon reads Liquid's files as llama.cpp b11960 reads them, within 0.0016
  on d1-2B and 0.0007 on d1-Omni-2B. ippon now also reads a GGUF file that gives every tensor four dimensions, as
  Liquid's Q4_0 files do.
- **Liquid's current d1 GGUF files** - `d1-2b:q8_0` and `d1-omni-2b:q8_0` now load the files that Liquid converted
  again with its calibration tables. Their answers stay as close to Liquid's as before. d1-Omni-2B's Q8_0 file now
  also has a measured video result, 0.035 from Liquid's code.
- **FP8 and INT4 builds in compressed-tensors** - `mobius-1-flash:fp8` and `d3.1-nano:fp8` load vllm-sr's own FP8
  builds, with one scale per row, and `mobius-1-flash:int4` and `d3.1-nano:int4` its INT4 builds, in groups of 32
  with or without zero points. ippon reads each matrix as it is stored and keeps the activations in fp16 or bf16. On
  each INT4 build its answers are within the bound of vllm-sr's own INT4 code (0.0052 on MOBIUS-1 Flash, 0.0097 on
  d3.1-nano), and on d3.1-nano's FP8 build within the bound of its FP8 code
  ([accuracy.md](docs/accuracy.md#creators-quantized-builds)).
- **MOBIUS-1 Flash on a 16 GB Mac** - `ippon setup`, `ippon recommend` and the builds `pull` suggests now judge each
  MOBIUS-1 Flash build by what it holds in memory, not by its download. ippon reads its 2.0 GB embedding from the
  file, so `mobius-1-flash:q4` holds 6.3 GB with its vision tower and all six extensions and runs on a 16 GB Mac.
  The FP8 build holds 9.1 GB and needs 24 GB, the BF16 build 15.8 GB and 32 GB. Before, setup showed every build as
  too big for a 16 GB Mac.
- **A load counts the weights in a model's subfolders** - The memory check before a load now counts the weights an
  adapter reads from subfolders, such as MOBIUS-1 Flash's vision tower and extensions, as `pull` already did. A
  server on a 16 GB Mac loaded `mobius-1-flash:fp8` from a folder, answered text, and then refused every image and
  extension. It now refuses that build when it starts.
- **`ippon serve` holds less memory** - A server kept up to a quarter of its memory budget as freed GPU buffers, 7.8
  GiB on a 48 GB Mac. It now keeps at most 1 GiB, as a model loaded in Python does. On MOBIUS-1 Flash at BF16 the
  server held 15.3 GiB in place of 22.1 GiB, with single requests, 50 questions, images and 16 clients within 1% of
  their earlier times.
- **PDFs** - Send a PDF where an image goes, in Python, from the command line (`--image scan.pdf`), through MCP or to
  `ippon serve` (`data:application/pdf`). ippon renders each page as an image 1,280 pixels on its longer side, with
  its forms and notes, as vllm-sr's MOBIUS code renders a page. A model that reads images then reads the pages in
  order. A request holds at most 12 images, pages included. MOBIUS-1 Flash reads up to 50 pages, with each page's
  text. ippon refuses a PDF with too many pages before it renders a page. ippon told you before to turn each page
  into an image yourself.
- **Long states come back after a restart** - ippon now keeps long kept prefixes on disk. When a server restarts, or
  unloads an idle model and loads it again, it does not read an agent's long state again. On an M5 Pro, new questions
  about a 16,000-token state took 165 ms on Kettei Dot after a restart, against 2.16 s to read the state again (13x
  faster). joey-1 took 170 ms against 4.8 s, and d3.1-nano took 118 ms against 7.9 s. The answers are the same as from
  memory, bit for bit. ippon keeps prefixes of 1,024 tokens or more, in its cache folder, readable only by you, in at
  most 16 GB or 1/4 of the free disk space. A file holds the tokens of the text that the model read.
  `--prefix-disk 0` or `Decider.load(..., prefix_disk=0)` turns it off, a command given `--prefix-disk 0` never sends
  its state to a server that keeps files, and `ippon remove all` deletes the files
  ([architecture.md](docs/architecture.md#kept-prefixes-on-disk-prefix_filespy)).
- **A changed request gets its own answer** - ippon answers a repeated request from the answers it keeps. It kept
  them by each question's name, type, instructions and options, so a request that changed only a field that ippon
  reads after the model, such as a set's `threshold`, got the earlier answer. ippon now keeps them by every field of
  every question, the state and its roles.
- **Browse models by what they read, newest first** - The README, model guide, setup, `ippon pull --list`,
  `ippon recommend` and the MCP `models` tool list models in groups by what they read, text only first. Each group
  lists the newest models first. Setup still starts on Kettei Core where it fits.
- **See accuracy warnings in setup** - The picker names the selected build's format. It warns when another
  publisher's build, such as Ollama's, exceeded the accuracy bound for text or media. A build that its creator
  publishes gets no warning, because it has the creator's own quantization and ippon runs it as published.
  `ippon pull --list` and `ippon recommend` show it as "creator's build", and [Models](docs/models.md) gives its
  numbers.
- **Check smaller models for the right input** - `ippon recommend` now shows each smaller build's image, video
  or audio result when you ask about that input. GGUF sizes include the media file downloaded alongside the model.
- **A 4-bit warning shows once** - At a terminal, `ippon decide` printed a 4-bit build's drift warning when the
  model loaded and again under the answer. It now prints it once. `--json` keeps it in the response.
- **Videos keep their creators' clock on a new install** - PyAV 19 times a video whose frames have no duration, such as
  a WebM that a browser recorded, a little differently from Liquid's processor (28.565 frames a second instead of
  28.568 on the reference clip), and a new install on Python 3.12 or later took it. ippon now requires PyAV below 19,
  so d1-2B, d1-Omni-2B and Clef-Flash 9B read such a video's clock as their creators' code reads it. The reference
  clips' sampled frames were the same with either version.

## 0.4.1 (21 December 2026)

- **Images and videos read faster** - the vision tower of Clef-Flash 9B, the d3 models, elephant-1, joey-1,
  H2O-Lightning-4B, Torchcast Decision 4B and pplx-decider turns its positions in one kernel, with the same bits as
  before. On d3.1-nano (M5 Pro) the tower reads a 1024 x 768 image 9% faster and a 4-second 720p video 11% faster.
- **`ippon lint` knows a catch-all however it is written** - a choice of three or more options whose catch-all was
  written `N/A`, `Other (please specify)`, `Other / unknown`, `None of these`, `Not sure` or `I don't know` was reported
  as having none, and lint (and the MCP `lint` tool) asked for an `other` it already had. A label of catch-alls alone
  now counts, and an option of its own such as `Other charges` still does not.
- **H2O-Lightning-4B v2.0.6** - ippon now runs H2O's newest release as H2O's server runs it. Each question gets H2O's
  new prompt and its calibration head, and an unsure answer is read again. A choice with an "I don't know" option
  answers it when the model is unsure. The answers match H2O's server within its bound in the default mode, `aa`, and
  in `jevbench`, and with images. `{"mode": "jevbench"}` or `{"mode": "decision_index"}` in `ippon.json` chooses
  another mode ([models.md](docs/models.md#running-each-model)). The Q8_0 GGUF build is on v2.0 too and answers as
  H2O's llama.cpp launcher runs it, with the launcher's own settings. A choice of one option is answered without the
  calibration head, as H2O's server answers it, `--window` sets how much of the state is read, and an unsure answer
  about several large images is read again where ippon refused it.
- **Questions typed on the command line** - `ippon decide kettei-core "Charged twice." --ask "Is this a refund
  request?"` asks without a request file. Each `--ask` is a yes or no question, and `--choice LABEL` or `--level LEVEL`
  after it makes it a choice or a score. The state is the text, a text file, or `-` for stdin, and `--states` takes
  `--ask` too.
- **Typed questions on d1-2B and d1-Omni-2B** - Liquid's two models now answer every question type their creator's code
  answers. A `text`, `number` or `date` question reads a value from the state, with its span and the probability that
  the state holds it. A `number` question with a `range` gives an estimate and its 80% interval. A `choice` with
  `"multiple": true` gives each option that applies, and `box` and `boxes` questions find things in an image. Answers
  match Liquid's own code within its bound at automatic, fp16 and fp32 precision. Other models refuse these questions.
- **OpenAI structured outputs** - `ippon serve` answers `POST /v1/chat/completions` and `POST /v1/responses` with a
  JSON schema, so the OpenAI SDK's `parse`, Instructor, pydantic-ai and LangChain work with a local model. Each
  property is one decision. Booleans, enums and integers with a minimum and a maximum are supported, and other
  properties are refused by name.
- **Videos on Clef-Flash** - Clef-Flash now reads videos, after the request's images, as Cloudflare's own code
  reads a video file (2 frames a second, 4 to 768 frames). Prompts match Cloudflare's code token for token.
- **d1's answer options** - d1-2B and d1-Omni-2B take the three answer options of Liquid's API in `ippon.json`.
  `score_readout` gives a score as its median (the default), expected (`mean`) or most likely (`argmax`) level.
  `abstain_below` lets a choice pick its "I don't know" option when the model is unsure. `set_size` sets how many
  questions are read with the state in one pass.
- **`--window` works for the Strands deciders** - it stopped with "its creator's code sets no window". Strands
  validates 32,768 tokens and serves up to 131,072 with `--max-length`, and ippon's `--window` is that setting.
- **pplx-decider flash v1.3 is on Perplexity's newest revision** - it changes only tokenizer.json, whose split
  Perplexity's own code replaces, so its prompts and answers are the same. Its reference now holds Hindi, Thai and
  decomposed accents too, and ippon writes them token for token as Perplexity's code does.
- **d1-2B and d1-Omni-2B are on Liquid's newest revisions** - Liquid's code at those revisions writes every prompt
  of their references the same way, and d1-Omni-2B's code now takes instructions that are other JSON, as ippon
  already did. The weights did not change.
- **Score levels can be an object keyed by level numbers** - `{"1": "low", "2": "mid", "10": "high"}` gives
  three levels in the order of their numbers, as GLiDE's and Torchcast's code read them.
- **GLiDE answers as GLiDE's server does** - a score is its most likely level, with `expected_level` beside it and
  no legend, and a yes/no answer has a `confidence`, how far P(yes) is from even.
- **Kev answers as Kev's server does** - every number is rounded to 4 decimals, a choice's and a score's confidence
  are TypeSafe's, as Kev returns them, and a score's legend gives its levels as text. A text item of a list is now
  written as it is, with its leading spaces, as Kev's code writes it since its version of 24 November.
- **A server is reused only as asked** - `ippon start` and `ippon serve --detach` with `--api-key`, `--host` or
  `--port` started nothing when any server of the model ran, so the key, address or port went unused. They now reuse
  only a server that matches. A client whose key a server refuses now stops at once, where it waited 120 s.
- **`ippon run` reuses the running server** - as `ippon decide` does, where it loaded the model again.
- **A long prompt in a compiled layer answers** - when its attention scores did not fit in memory, ippon stopped with
  an MLX error about evaluating inside a function transformation.
- **A full server refuses before it reads the request** - a request sent while the queue is full or memory is very
  short is now refused before its images, clips or videos are decoded.
- **A model that falls back to bf16 keeps its prefix memory** - on a server of several models, it took the whole
  prefix budget, where it keeps its share.
- **MCP answers every call** - when its client closed stdin, calls still being answered were dropped.
- **MCP and agent sessions close their server connections** when their answers are in.
- **A pulled model loads with no network** - the load still asked the Hub for files a repository might hold in
  Python's pickle format, and failed offline. A GGUF build's `ippon pull` with no network now reads what an earlier
  pull left, as a safetensors model's does.
- **Hermes's skill goes under `HERMES_HOME`** where it is set, as its MCP server already did. An OpenCode or Pi config
  whose MCP servers are `null` takes ippon's, where setup stopped, and `ippon remove` takes out the skill and
  extension links of an earlier ippon installation too.
- **`ippon stop --port PORT` clears a starting server ps can't confirm** - the way out that the error names now works.
  It removes the record, sends no signal, and says how to stop the process.
- **A quantized build that doesn't fit names no precision it can't run** - the memory error offered precisions that
  quantize the weights for builds that load only as stored, such as `nemotron:nvfp4` and MLX 8-bit builds.
- **`ippon verify nemotron:nvfp4` checks its throughput mode against its own reference**, as the bf16 build does.
- **An NVFP4 matrix whose width isn't in groups of 16 is refused**, where it loaded half a group.
- **The catalogue gives each build's difference on MLX 0.33.0** - 13 builds gave their MLX 0.32.4 difference.
  Kettei Core at bf16 now passes its bound, and Kettei Dot at bf16 is past it on one request.
- **Structured outputs take more of what clients send** - a `/v1/responses` request may give back the reply it got
  as an earlier turn, and `"n": null` means no value. A `$ref` to another `$ref` is followed, and a minimum beside
  an exclusive minimum gives the tighter bound. A schema that refers back to itself, a bound that is not a finite
  number, and an `input` that is not text or a list are refused with a message, where they stopped with an internal
  error.
- **`--ask` about an image alone** - `ippon decide d1-2b --image photo.jpg --ask "Is there a cat?"` needs no state.
  A JSON state that holds a list of questions is read as a state, one `--choice` given twice is refused, and `--ask`
  with `--states` checks its questions before the model loads.
- **A typed question that overflows fp16 is answered in bf16** - as other questions are. A `text`, `number` or
  `date` question stopped with an internal error, and the other typed questions gave a wrong answer.
- **An estimate's range must be countable** - a range too wide for a float, or a step wider than the range, is
  refused with a message, where it stopped with an internal error.
- **A question's name cannot hold the character `\x1f`** - ippon uses it in the names of the questions it asks
  itself, such as a re-read.
- **A server on one network address is no shared server** - a server started with `ippon serve --host 192.168.1.5`
  stopped `ippon decide` and agents on the same Mac from reaching the model. `ippon start` and `ippon serve --detach`
  refuse such an address, which no client on this Mac reaches. A server that refuses a client's key no longer hides
  a later server that asks for no key.
- **Spoken questions are batched as media** - a burst of them was read up to 64 at a time, where requests with
  images, clips or videos are read 4 at a time.

## 0.4.0 (19 December 2026)

ippon runs on MLX 0.33.0. Every build answers within the accuracy [accuracy.md](docs/accuracy.md) lists for it, as
fast as with ippon 0.3.10 or faster, and a sliding-window model reads a 4,000-word state up to 11% faster.

### Before you upgrade

- **ippon needs macOS 15 or newer** - MLX 0.33.0 runs on macOS 15 and newer, and so does ippon.

### Changes

- **MLX 0.33.0** - ippon keeps its own kernels where they stay faster than MLX's. These are the full-precision
  tiles, the MXFP8 and NVFP4 multiplies and every fused gate/up. An affine 8-bit matrix's plain multiply runs MLX's
  own, which MLX schedules as ippon's kernel did, apart from 128 rows and more where MLX splits its K
  ([kernels.md](docs/kernels.md#how-the-rule-was-fitted)). With ippon's kernel there, Kettei Core's 100-word
  requests take 3.2% less time than with MLX's. Against MLX's own matmuls everywhere, ippon's kernels take 31 to 34%
  less time on Nemotron 3.5 Decision's NVFP4 build and 16 to 22% less on Kettei Core at q8.

  M5 Pro (20 GPU cores, 48 GB), macOS 27.0.1, ippon 0.4.0 on MLX 0.33.0 against ippon 0.3.10. Each row is a
  fresh-process `ippon bench --ab` of a 1,000-word state with 1 question, 4 rounds of 12 requests (8 rounds for
  Kettei, Nemotron, Strands E2B and Strands E4B). The last column is bench's verdict on the paired rounds.

  | Model | Build | 0.3.10 | 0.4.0 | Speed | Verdict |
  |---|---|---:|---:|---:|---|
  | Kettei Core | q8 | 284.1 ms | 284.8 ms | -0.2% | same |
  | Kettei Dot | q8 | 71.9 ms | 71.4 ms | +0.7% | same |
  | Nemotron 3.5 Decision 8B | bf16 | 605.9 ms | 605.0 ms | +0.1% | same |
  | AutoTrust Decider Mini 9B | bf16 | 507.9 ms | 499.4 ms | +1.7% | same |
  | Clef-Flash | bf16 | 624.9 ms | 616.1 ms | +1.4% | same |
  | Clef-Flash | MLX 8-bit | 662.9 ms | 650.9 ms | +1.8% | same |
  | Clef-Flash | Q8_0 | 619.2 ms | 606.2 ms | +2.1% | same |
  | d1-2B | bf16 | 110.9 ms | 108.2 ms | +2.5% | same |
  | d1-2B | Q8_0 | 115.0 ms | 113.2 ms | +1.6% | same |
  | d1-Omni-2B | bf16 | 110.4 ms | 109.1 ms | +1.2% | same |
  | d1-Omni-2B | Q8_0 | 112.4 ms | 110.9 ms | +1.4% | same |
  | d3-mini | bf16 | 316.1 ms | 310.7 ms | +1.7% | same |
  | d3-flash | bf16 | 553.5 ms | 545.8 ms | +1.4% | same |
  | d3.1-nano | bf16 | 131.7 ms | 127.1 ms | +3.6% | faster |
  | elephant-1 | bf16 | 642.9 ms | 622.6 ms | +3.3% | same |
  | GLiDE 2B | bf16 | 119.2 ms | 114.9 ms | +3.7% | faster |
  | GLiDE 9B | bf16 | 790.8 ms | 778.8 ms | +1.5% | same |
  | H2O Lightning 4B | bf16 | 313.1 ms | 305.5 ms | +2.5% | same |
  | H2O Lightning 4B | Q8_0 | 323.3 ms | 310.9 ms | +4.0% | same |
  | Jeff 1.1 Medium | bf16 | 941.3 ms | 918.8 ms | +2.4% | same |
  | Jeff 1.1 Qwen 4B | bf16 | 308.4 ms | 295.5 ms | +4.4% | faster |
  | joey-1 | bf16 | 132.2 ms | 128.6 ms | +2.8% | same |
  | Kev 4B | bf16 | 295.1 ms | 287.0 ms | +2.8% | same |
  | Kev 9B | bf16 | 511.9 ms | 501.5 ms | +2.1% | same |
  | pplx-decider flash v1.3 | bf16 | 301.1 ms | 295.4 ms | +1.9% | same |
  | Strands E2B | bf16 | 79.3 ms | 78.8 ms | +0.6% | same |
  | Strands E4B | bf16 | 231.1 ms | 232.1 ms | -0.4% | same |
  | Strands 12B | bf16 | 944.5 ms | 947.6 ms | -0.3% | slower, see below |
  | Torchcast Decision 4B | bf16 | 306.0 ms | 299.1 ms | +2.3% | same |

  bench calls Strands 12B slower from its slowest requests. Its median change, 95% interval -1.9% to +3.5%, includes
  no change, and its 500-word state with 3 questions took the same time (637.0 against 637.2 ms, 8 rounds).
- **Sliding-window layers read only their window** - d1-2B, d1-Omni-2B, Jeff 1.1 Medium and models built on Gemma 3
  or ModernBERT give each sliding layer's window to MLX's attention, which skips the keys outside it. Their
  probabilities are the same to the bit as with the mask it replaces. A 4,000-word state with 1 question took 4,027 ms
  instead of 4,480 ms on Jeff 1.1 Medium and 438 ms instead of 465 ms on d1-2B (M5 Pro, the same `bench --ab` with
  and without the window, 4 rounds of 12 requests).
- **Attention that MLX doesn't fuse keeps its speed** - MLX 0.33.0's unfused attention makes 2 passes over the
  probabilities after the softmax, which change nothing for a request ippon reads. With them, Strands E2B took 5.5%
  longer at 1,000 words than with 0.3.10. ippon composes that attention without the 2 passes, with the same
  probabilities to the bit, and Strands E2B takes the same time as with 0.3.10 (78.8 against 79.3 ms).
- **A pull cut short by the network is a failed download** - after a partial download with the Hub unreachable,
  `ippon pull` said that no installed adapter matches the model (`unsupported_model`, exit 4), which tells an agent
  to take another build. It now fails as a download to run again (`download_failed`, exit 13).
- **A pulled model loads offline** - with `HF_HUB_OFFLINE=1`, the first load after `ippon pull` of d1-2B, d1-Omni-2B
  or H2O Lightning 4B's BF16 build failed, looking for a file the repository doesn't hold. It now loads.
- **`ippon verify` refuses media a model doesn't take** - a reference with images run on a text-only build stopped
  with an internal assertion (`clef-flash:q8_0`), or read each request without its images. verify now refuses the
  request as serving does ("images: ... takes text only").
- **The models table gives Kettei's measured difference** - the catalogue and `docs/models.md` gave Kettei Core
  0.0067 and Kettei Dot 0.0026 from the SDK's fp32, where `ippon verify` measures 0.0109 and 0.0048, as
  [accuracy.md](docs/accuracy.md) lists.

  M5 Pro (20 GPU cores, 48 GB), macOS 27.0.1, ippon 0.4.0 on MLX 0.33.0, `ippon verify` against each build's
  reference. A difference is the largest change in any probability against the creator's own code.

  | Model | Build | Largest difference | Bound | Top answers changed |
  |---|---|---:|---:|---|
  | AutoTrust Decider Mini 9B | bf16 | 0.0010 | 0.0137 | none |
  | d1-2B | bf16 | 0.0012 | 0.0162 | none |
  | d1-2B | Q8_0 | 0.0098 | 0.0162 | none |
  | d1-Omni-2B | bf16 | 0.0018 | 0.0172 | none |
  | d1-Omni-2B | Q8_0 | 0.0450 | 0.0172 | 2, json-state as on llama.cpp, and a near tie |
  | d3-mini | bf16 | 0.0055 | 0.0291 | none |
  | d3-flash | bf16 | 0.0034 | 0.0161 | none |
  | d3.1-nano | bf16 | 0.0026 | 0.018 | none |
  | elephant-1 | bf16 | 0.0037 | 0.0249 | none |
  | GLiDE 2B | bf16 | 0.0051 | 0.0162 | none |
  | GLiDE 9B | bf16 | 0.0032 | 0.0108 | 1, a near tie |
  | H2O Lightning 4B | bf16 | 0.0030 | 0.0193 | none |
  | H2O Lightning 4B | Q8_0 | 0.0249 | 0.0104 | none |
  | Jeff 1.1 Medium | bf16 | 0.0516 | 0.057 | none |
  | Jeff 1.1 Qwen 4B | bf16 | 0.0038 | 0.01 | none |
  | joey-1 | bf16 | 0.0036 | 0.0318 | none |
  | Kettei Core | bf16 | 0.0109 | 0.0369 | none |
  | Kettei Core | q8 | 0.0413 | 0.0369 | none |
  | Kettei Dot | bf16 | 0.0048 | 0.0324 | none |
  | Kettei Dot | q8 | 0.0498 | 0.0324 | 1, a near tie |
  | Kev 4B | bf16 | 0.0029 | 0.01 | none |
  | Kev 9B | bf16 | 0.0039 | 0.011 | none |
  | Nemotron 3.5 Decision 8B | bf16 | 0.0055 | 0.0209 | none |
  | Nemotron 3.5 Decision 8B | bf16, throughput mode | 0.0032 | 0.0254 | none |
  | Nemotron 3.5 Decision 8B | NVFP4 | 0.0035 | 0.0355 | none |
  | pplx-decider flash v1.3 | bf16 | 0.0013 | 0.0169 | none |
  | Torchcast Decision 4B | bf16 | 0.0026 | 0.0429 | none |

  Jeff 1.1 Medium's largest difference is on its state of about 3,000 tokens (0.0474 with 0.3.10). The rows past
  their bound, d1-Omni-2B's and H2O Lightning 4B's Q8_0 files and Kettei at q8, are at the drift
  [accuracy.md](docs/accuracy.md) lists for them. Every image, video and audio reference passes on the bf16 builds.
  d1-2B's Q8_0 file answers images 0.0148 and videos 0.022 away, past their bound of 0.01, as accuracy.md lists.
  Clef-Flash's reference holds token ids only, and every Clef-Flash build matches it. Strands builds ship no
  reference, and in the speed table their probabilities were the same as 0.3.10's to the last digit.

## 0.3.10 (17 December 2026)

- **A tool catalog sent before each new request is read once** - on a model that reads causally with attention
  layers only, a request now resumes inside an earlier reading, not only at the positions ippon saved, and reads
  enough tokens again after the cut that every probability stays the same. With API-Bank's 53 tools first in the state
  and a new dialogue each call, Kettei Dot answers in 98 ms instead of 363 ms and Kettei Core in 332 ms instead of
  1,298 ms (M5 Pro). [Catalog-first tool selection](docs/agents.md#catalog-first-tool-selection) shows how to lay a
  request out for it.
- **`ippon serve` shows a low-bit build's notice whole** - at a terminal, the line that gave way to the header was the
  last line of a notice printed while the model loaded, such as `nemotron:nvfp4`'s precision notice, which lost its end.
  The loading line now stays when a notice follows it.
- **A quantized build is never reported at a precision it does not run at** - `--precision q8` or `q4` on a build
  that is quantized already (`nemotron:nvfp4`, an MLX 8-bit build) loaded its stored weights and reported the precision
  asked for. ippon now refuses it and names the precisions it runs at, and `ippon pull --dry-run` no longer lists sizes
  for precisions such a build cannot load at.
- **`ippon verify nemotron` checks throughput mode against its own reference** - with
  `decision_attention_layout` set to `state_sees_no_questions`, verify compared the answers with the default mode's
  reference and reported a large miss (0.717). It now checks them against NVIDIA's throughput-mode reference, which
  the wheel ships too (0.0032, bound 0.025), and refuses a reference made in another mode than the model loads in.
- **Requests in NVIDIA's System One format work** - a request with an empty `assets` object, which that format
  sends with text, was refused as an unknown field. Nemotron now refuses a request without a state, as NVIDIA's code
  does, so it never answers questions with nothing to decide about.

## 0.3.9 (17 December 2026)

- **A fresh install works again** - tokenizers 1.0, released on 15 December, rewrote the API ippon reads every
  model's tokenizer through, so a new install of 0.3.8 failed on every model. ippon now asks for tokenizers below 1.0.
- **`ippon pull nemotron:nvfp4` and `ippon serve nemotron:nvfp4` work** - 0.3.8 refused NVIDIA's NVFP4 build before
  loading it ("unsupported packed layout F8_E4M3"), because the check before a download or load read the export's
  NVFP4 and FP8 matrices as they are stored rather than as the MLX packings they load as.

## 0.3.8 (15 December 2026)

- **Nemotron 3.5 Decision 8B** - NVIDIA's 8B decision model (`ippon pull nemotron`, and `nemotron:q8` at 8 bits),
  verified against the checkpoint's own code. The dense backbone now reads Ministral 3, both ways when a model asks.
- **NVIDIA's NVFP4 build of Nemotron 3.5 Decision runs on a Mac** - `ippon pull nemotron:nvfp4` (7.1 GB) loads
  NVIDIA's quantization-aware NVFP4 and FP8 export, which NVIDIA serves on Blackwell GPUs. ippon reads ModelOpt's
  mixed-precision exports as MLX's own NVFP4 and MXFP8, with no stored value changed. Like every build below 8 bits it
  loads only by name, with a drift warning.
- **Nemotron 3.5 Decision's throughput mode** - an `ippon.json` with
  `{"decision_attention_layout": "state_sees_no_questions"}` reads NVIDIA's throughput mode, verified against the
  checkpoint's own code in that layout. ippon reads the state once for every question of a request and keeps it for
  the next request with the same state. Its answers differ from the default accuracy mode's, as NVIDIA's card says.
- **joey-1** - Base Labs' 2B decision model for text and images (`ippon pull joey`), verified against Base Labs' own
  runtime. It runs on elephant-1's adapter, as both ship the same serving code.
- **The skill and README point to fine-tuning on Sqwish's console** - when a model keeps getting a user's labelled
  cases wrong, the agent tells them the console can fine-tune Kettei on those cases, and leaves the upload to them.

## 0.3.7 (11 December 2026)

- **Usage events carry only ippon's own names** - a command, precision or exception class that isn't named the way
  ippon names its own is sent as `other`. A program that calls ippon's usage functions directly with a file path
  sent that path before.

## 0.3.6 (9 December 2026)

- **d3.1-nano** - vllm-sr's 2B decision model for text, images and video (`ippon pull d3.1-nano`), verified against
  vllm-sr's own code. It reads the state once for every question of a request. A d3.1 checkpoint loaded by its Hub id
  before this release read every prompt whole and answered differently from vllm-sr's code.
- **Media sent inside the state is refused, not read as text** - an image, audio clip or video sent as a data: URI
  inside a request's `state` was read as text, so a 17 s clip became 705,000 tokens. On a 512 GB Mac,
  `ippon serve d1-omni-2b` read them all and stopped answering. ippon now refuses the request and names the field the
  media goes in (`images`, `audio` or `videos`).
- **Prompts past a model's trained length are refused** - Qwen, Llama, Mistral, Gemma, LFM and ModernBERT models now
  refuse a prompt longer than the positions their config says they were trained on (`max_position_embeddings`),
  with `ContextTooLong`, before reading it.
- **d1-Omni-2B's prompts are checked against the Mac's memory** - its text model keeps nothing between requests,
  so ippon had no reading size to weigh and never refused a prompt for memory. It now counts the 94 to 98 KB a
  token takes while read, so a 16 GB Mac refuses a prompt past about 63,000 tokens instead of swapping.

## 0.3.5 (9 December 2026)

- **ippon sends anonymous usage counts** - which commands run and whether they succeed, which of the listed models
  load, which agent or editor ippon runs in, and the ippon, Python and macOS versions, chip and memory, so we can see
  what people rely on and fix what fails. Requests, answers, file paths, your own models' names and error messages
  are never sent. [Usage data](docs/usage-data.md) lists every field.
- **Pi finds ippon's models with no extension** - `ippon serve` lists its models where llama.cpp's router does
  (`GET /models`), marked as decision models, so Pi's built-in llama.cpp provider offers them as classifiers once
  `LLAMA_BASE_URL` points at the server. Pi's `/llama` command loads and unloads them, through llama.cpp's
  `POST /models/load` and `/models/unload`. [Agents](docs/agents.md#agents-that-call-decision-models-themselves)
  also shows OpenCode 2 and Hermes plugins asking a served model.

## 0.3.4 (1 December 2026)

- **`ippon mcp` answers pings while its tool calls are busy** - past 16 calls at once, the 17th held the line it
  reads, so a host's ping went unanswered and the host could take ippon for hung. Calls now wait for a slot in
  their own threads.
- **Fewer ways to stall or fail on a busy Mac** - a client waiting for a server to start asks `/health` again after
  a reset rather than giving up; one-shot clients (`ippon status` each second, server checks) close their
  connections; a `--states` run asking more at once than its open-file limit holds raises it; and an agent's own
  command that `ippon setup` runs (`claude mcp add` ...) stops after 60 s, with the command to run by hand, instead
  of waiting forever on a question.
- **A shared server keeps every answer under heavy load** - 8 subagents each running `ippon decide --states ...
  --batch 64 --server` lost 39% of their answers and `ippon status` flickered to "not answering". `ippon serve`
  started from a terminal inherited macOS's limit of 256 open files, so at 244 connections it reset every new one.
  It now raises its own limit to 10,240, and checks for a caller that hung up with `poll`, which has no limit at
  1,024. A `--states` run keeps one connection per worker for all its lines, waits out a full queue (503
  `overloaded`) and sends a request that got no complete response again, each after a jittered pause; a server that
  refuses the connection still fails at once. A send that found its connection closed no longer crashes the run.
  The same 8 clients now get all 4,800 answers, and status answers every second.
- **`ippon status` counts connections, not clients** - a `--states` run with `--batch 64` holds 64, which read as
  64 clients. The skill and `--batch`'s help say to leave it out with `--server`, which a shared server answers as
  fast.
- **The agent skill says how to grow a state** - keep its earlier text exactly as it was, with the new part last. An
  OpenCode agent sorting issues after every comment put a stage label after the comments, so only 31% of Kettei
  Core's tokens came from earlier requests. Laid out with the new part last, the same job reused 74%, on an M5 Pro.
- **`ippon opencode` works with OpenCode 2** - OpenCode 2 runs every session through a background service of its
  own, started with another environment, so the session's commands and MCP servers never saw the server ippon
  started for it. Its `ippon decide --server` then started a second server, and without `ippon setup` OpenCode had
  no ippon tools. `ippon opencode` now starts OpenCode 2 on a private server (`--standalone`) that has the
  session's environment. Older OpenCode starts as before.

## 0.3.3 (30 November 2026)

- **`ippon update` updates ippon** - it upgrades ippon the way it was installed, with uv for the installer's
  install and with pip for `pip install ippon`. Then it restarts the background servers that still run the old
  version, so the next answer comes from the new one. An ippon installed from a checkout or a Git URL is left to
  its source.
- **`ippon uninstall` removes ippon** - it takes out everything `ippon remove all --models` does (agents' settings,
  the login job, servers, settings, caches and the models ippon downloaded), then the ippon command, the way it was
  installed. It asks first, and `--yes` skips the question. A checkout stays where it is.
- **No blank space for Inky in iTerm2 before 3.7.3** - its placeholder cells drew nothing for Inky's picture, so
  `ippon` showed a gap with its name pushed right of it. iTerm2 before 3.7.3 now gets the name alone on the left, as
  Apple's Terminal does, and iTerm2 3.7.3 and newer still shows Inky.

## 0.3.2 (30 November 2026)

- **`ippon decide` says how long the answer took** - at a terminal on its last line, `(186 tokens read in 31 ms)`,
  and beside the JSON it prints into a pipe as `answered in 31 ms` on stderr, so the JSON an agent or a script
  parses is unchanged. The time is the answer alone, without loading the model.
- **A repeated request says so** - ippon gives a request it answered before the same answer again without reading
  it, in about 1 ms. `ippon decide` now says `same request as before: same answer, 1 ms` for one, instead of a
  reading time, and the response's diagnostics carry `repeat`.

## 0.3.1 (30 November 2026)

- **ippon installs the MLX it is tested on** - ippon 0.3.0 took any MLX 0.32, so a new install got MLX 0.32.5,
  released on 25 November. On it, one of ippon's checks fails: the compiled layers of Qwen3.5's recurrent depth
  (GLiDE 9B's) no longer match the eager ones. ippon now requires MLX 0.32.4, on which every check passes, until a
  release is checked on a newer one.
- **Compiled layers stay compiled on a busy server** - ippon keeps the compiled layers of the request shapes it saw
  recently, and drops the oldest group when there are too many. Dropping that group also erased the newer group's
  compiled layers, so a server that answered many prompt sizes compiled the same shapes again. Each group now
  keeps its own.

## 0.3.0 (30 November 2026)

ippon now downloads a model without asking you to accept its licence, runs Hermes beside Claude Code, Codex, OpenCode
and Pi, and lists its MCP server in the MCP Registry.

### Before you upgrade

- **`--accept-license` and `accept_license` are gone** - ippon no longer asks to accept a model's licence, so take
  `--accept-license` out of your `ippon` commands, `accept_license=True` out of `Decider.load`, and
  `IPPON_ACCEPT_LICENSE` out of your environment. Nothing raises `license_not_accepted` (exit 11) any more.

### Changes

- **No licence to accept** - ippon downloads a model the way package managers do, without asking you to accept its
  licence. `pull` names the licence and its link before it downloads, setup names any licence that isn't open
  under the download, and every answer still carries the model's licence. The terms still bind whoever uses the
  weights.
- **ippon in the MCP Registry, and one click from Cursor** - A release now lists ippon's MCP server in the MCP
  Registry as `io.github.sqwishai/ippon`, so an MCP host that reads the registry can install it with `uvx`. A link in
  the README adds the same server to Cursor in one click.
- **Hermes, beside Claude Code, Codex, OpenCode and Pi** - `ippon hermes` starts Hermes with the decision model
  beside it, `ippon setup` offers Hermes like the other agents, and `ippon remove hermes` takes ippon out again. Hermes
  reads MCP servers only from its own `config.yaml`, so `ippon hermes` adds ippon's there with `hermes mcp add`, links
  ippon's skill into `~/.hermes/skills`, says so, and preloads the skill with `hermes chat --skills ippon`. The entry
  names the client and the folders you moved, since Hermes passes an MCP server almost none of its environment.
- **`ippon pi` starts where setup gave Pi ippon in every session** - Pi refuses a second extension that registers the
  same MCP server, so `ippon pi` stopped with "MCP server ippon is already registered". It now uses the extension and
  skill Pi already has, and points them at the session's server. It also leaves out its skill when Pi finds one named
  ippon in `~/.agents/skills`, where Pi warned of two.
- **`pull` refuses a precision that doesn't fit before downloading** - `ippon pull jeff:fp32` on a 48 GB Mac said
  "fp32 43.6 GB does not fit", then asked for the licence and downloaded, because the fit was checked at whichever
  full precision fit. A precision the name carries (`:fp32`, `:bf16`, `:fp16`) is now the one checked, as `:q8` was.
- **`verify` grades 8-bit as setup tags it** - `ippon verify kettei-core:q8` printed "failed" for answers that move
  4 points with every top answer the same, which setup marks "answers hold". A build quantized at load is another
  model than the one the reference ran, so verify now grades it by how far its answers move (under 10 points with no
  top answer changed passes) and lists the requests past full precision's bound.
- **The login server keeps ippon's folders** - With `IPPON_CACHE`, `IPPON_CONFIG`, `HF_HOME` or `HF_HUB_CACHE` set,
  setup's "from login" server started without them, so it registered where `ippon status` didn't look. The login job
  now carries them, and no keys or tokens.

## 0.2.1 (27 November 2026)

- **`ippon start` asks for a licence before it starts the server** - At a terminal, `ippon start` and
  `ippon serve --detach` ask for an undownloaded model's licence (Kettei's, say) before the server goes to the
  background, where it can't ask. Before, they never asked, and the background server stopped on the licence.
- **`ippon setup --yes` writes a log you can follow, and never waits on a hidden question** - Run with its output
  sent to a file (`nohup ippon setup --yes ... > setup.log 2>&1 &`), setup writes each line as it happens and the
  download's progress every few seconds, where the file stayed empty until the end. A question setup can't show,
  such as a licence, is no longer asked on the terminal behind it: setup stops and says to pass `--accept-license`.
  The installer takes the same path when its output goes to a file.
- **A model ippon admits always has room to read** - ippon admitted a model up to 1 GB short of the GPU's working
  set, then kept 2 GB for a pass and the default kept prefixes beside it, so on an 8 GB Mac Kettei Core at 8-bit
  downloaded 10 GB, then held 1 token and refused every request. Admission now keeps what loading keeps, so `pull`,
  `check`, setup and `serve` refuse such a model before downloading it. On an 8 GB Mac that is Kettei Core (Kettei
  Dot fits), and on a 16 GB Mac some 4B models only fit at 8-bit; models list as fitting a little less often.
- **ippon's name draws whole in Apple's Terminal** - Its font draws block characters short of the line, so the
  `ippon` letters came out in stripes there. A cell inked top and bottom is now a reversed space, which fills the cell
  in every terminal.
- **An 8 GB Mac gets a model it runs, unasked** - Without setup, `ippon claude`, `ippon start` and the other agent
  commands take Kettei Core at 8-bit where it fits and Kettei Dot where it doesn't (an 8 GB Mac), where they took
  Kettei Core at 8-bit on every Mac. When nothing of a family fits, `pull` names the model to start with on this Mac
  and `ippon recommend`.
- **A model too big at full precision names its 8-bit tag** - `ippon pull kettei-core --dry-run` on a Mac where
  Kettei Core's bf16 doesn't fit says `ippon pull kettei-core:q8` fits, where it suggested nothing.
- **The installer puts uv on the PATH it puts ippon on** - When it installs uv where this terminal doesn't look, it
  links uv beside ippon, so the README's `uv run --with ippon` works in the same terminal.
- **`ippon claude --model sonnet` says where the agent's own option goes** - `--model` names the decision model, and
  the refusal now shows `ippon claude -- --model sonnet` for Claude Code's (and Codex's, OpenCode's and Pi's).
- **An agent config with comments is left alone, and said so** - OpenCode reads `opencode.json` with comments, which
  setup raised JSON's own error on; it now leaves the file as it is and says how to add ippon by hand.
- **A server nobody watches keeps its recent answers only** - A server that `ippon status` never asked kept every
  answer it sent and took their median on each new one; what it keeps now ages out as it answers too.
- **AVIF images that name `mif1` first are read as AVIF** - An AVIF that names the generic still image brand first
  and AVIF among its compatible brands was refused as HEIC.
- **MCP takes raw base64 JPEGs** - An image or clip sent as base64 that starts like a path (every JPEG's starts with
  `/9j/`) was read as a file name and refused. A string is now a file only when that file exists, or when it reads as
  a path and not as base64.
- **A tag ippon refuses names the ones it runs** - `kettei-core:q3` now lists `kettei-core:q8`, `kettei-core:q6`,
  `kettei-core:q4` and `kettei-core:bf16`, where it offered only `kettei-core:bf16`.
- **Kettei's reference asks questions with many options** - Kettei Core's and Dot's references gain a 120-option and a
  255-option request (references/requests/many-options.json), from the SDK's fp32 code as before. At q8 Kettei Core
  is 0.0414 from it on the 255-option request, past its 0.0369 bound, with the same top answer; docs/accuracy.md
  gives Kettei's q8 results.
- **The licence docs match what asks** - The README, the agent and architecture docs list every licence that needs no
  acceptance (Apache-2.0, MIT, BSD, the LFM Open License and the Fastino Community License), and the Python quick
  start and examples pass `accept_license=True` for Kettei.
- **The decide API refuses what the Sqwish Labs SDK refuses** - A decision id holding a lone UTF-16 surrogate is
  refused at `decisions[i].id`, and costs whose expected cost is past the largest float are refused as
  `invalid_request`, never answered as infinite.
- **Ctrl-C stops a busy server cleanly** - `ippon serve` with agents attached ends their open connections as it
  closes, and logs nothing after "Stopped". Before, a server stopped while clients kept their connections could
  abort with "Fatal Python error: could not acquire lock for <stderr>".
- **A server restarts at once on its port** - `ippon serve` no longer says the port is in use for half a minute
  after a busy server on it stopped.
- **`ippon status` counts each agent once** - A `--states` run kept the connection it checked the model on open beside
  the one it asked on, so for half a minute status showed 16 clients connected for 8 subagents. It now says
  "1 client connected" for one, not "1 clients".
- **"Stopped" is the last line** - A second Ctrl-C while `ippon status` printed its last state left part of that
  state after the message.
- **Inky in place of the cat** - The README's banner shows Inky, Sqwish's octopus, at a MacBook as a sticker. `ippon`
  and `ippon setup` open with the same sticker beside ippon's name in terminals that draw pictures (iTerm2 3.6 and
  newer, WezTerm, kitty and Ghostty), and with the name, the tagline and the version alone elsewhere, on one left edge.
  iTerm2 gets him by kitty's picture protocol, which it draws without its "Allow Terminal-Initiated Display?" question.
  `ippon setup` names the Mac on the version's line. `ippon serve` shows the sticker beside its first lines in those
  terminals, and starts with the model, not ippon's version. `ippon status` shows him beside the server's state, as it
  showed the cat: it draws the sticker once and writes only the words around him again each second.

## 0.2.0 (26 November 2026)

**Before you upgrade** - Kettei Core and Kettei Dot now ask you to accept the Kettei Community Model License once,
before their first download: answer the prompt, or pass `--accept-license`, `accept_license=True` or set
`IPPON_ACCEPT_LICENSE=1`. A model that isn't there now raises `model_not_found` (exit code 10) where it raised
`unsupported_model`. Remove the switches `glu` and `norm_rope` from `IPPON_SWITCHES`, `--switch` and `switches=`.

- **Kettei's licence is accepted once** - The Kettei Community Model License asks for acceptance before the first
  download, as other custom licences do, so the command line, `Decider.load` and the Sqwish Labs SDK all ask the same
  way. A model already downloaded, or a licence already accepted, isn't asked about again.
- **No such model** - A Hub repository or revision that doesn't exist, and a folder or GGUF file that isn't there,
  raise `model_not_found`. `unsupported_model` now means only that no adapter runs the model.
- **A library load leaves the caller's process alone** - `Decider.load` no longer freezes the process's garbage
  collector after loading. `freeze_objects=True` asks for it, and the command line and the server pass it, since they
  own their process.
- **Fewer of ippon's own kernels** - The switches `glu` and `norm_rope` are gone. Remove them from `IPPON_SWITCHES`,
  `--switch` and `switches=`, where ippon now refuses them as unknown. MLX's own operations do that work, with the
  same fp32 arithmetic rounded once. On a 48 GB M4 Pro the GLU kernel took 1 to 4% longer than MLX's, and
  `norm_rope` was off by default and no faster.
- **Q8_0 on M4** - The M4 unpacks Q8_0 matrices from 1,024 rows, as it does MXFP8 ones. On a 48 GB M4 Pro, d1-2B's and
  H2O-Lightning-4B's Q8_0 builds answer in 4 to 8% less time from 2,000 words, with the same answers to the last
  digit.
- **Short prompts on an M4 Pro** - From 65 rows, MLX's matmul on an M4 uses tiles of 64 rows, so a 65-token prompt
  costs almost as much as a 128-token one. On an M4 with 20 GPU cores, ippon uses MLX's 32-row tiles at 65 to 96 and
  129 to 160 rows. There, the matmuls of d1-2B, Kettei Core and Kettei Dot took 4 to 33% less time, and their fused
  gate and up projections 20 to 28% less.

## 0.1.0 (25 November 2026)

This is the first release of ippon. ippon runs decision models on Macs with Apple silicon, as their creators published
them. It records how each build was checked against the creator's own code (its prompts,
and its answers in fp32 where a reference exists). It also keeps what an agent's requests have already read, so a
context sent again or grown by a message is answered from where it was left.

**Before you upgrade** - nothing, since this is the first release. ippon needs macOS on Apple silicon, Python 3.11 or
newer and MLX 0.32, which installs with it.

### Measured

Averaged over every model and workload, ippon is 34% faster than Ollama 0.40.13, 55% faster than oMLX 0.7.2, 3.4x
faster than llama.cpp b11960 and 4x faster than the creators' own code. These numbers come from an Apple M5 Pro with 48 GB,
macOS 27.0.1 and MLX 0.32.4, from 28 October to 24 November 2026. Each runtime ran in its own server over local HTTP,
on the same requests and the same model builds. Each number is a median of up to 32 timed requests after 2 warm-ups, as each round stops once its median settles
([benchmarks](docs/benchmarks.md)).

| Model | Typical call (~500 tokens, 3 questions) | Same context again | Context grown | 16 clients at once |
|---|---:|---:|---:|---:|
| Kettei Core | 183 ms | 44 ms | 48 ms | 12.0 req/s |
| Kettei Dot | 51 ms | 14 ms | 16 ms | 46.4 req/s |

With 16 agents asking at once, ippon answers 44% more requests a second than Ollama. At its peak, ippon needs 45% less
memory than Ollama and 9% less than oMLX. A support agent that asks a 9B decision model about a refund after each of
41 customer messages gets all 41 answers in 8.1 s on ippon, 14.2 s on Ollama, 148 s on oMLX and 207 s on llama.cpp.

On each model's reference requests, ippon's answers differ from its creator's code in fp32 by at most these amounts.
ippon ran at its default precision, which is fp16 where it fits and bf16 otherwise (see [accuracy](docs/accuracy.md)).

| Model, build | Largest difference | Bound |
|---|---:|---:|
| d1-2B, BF16 | 0.0012 | 0.016 |
| d1-2B, Q8_0 file | 0.010 | 0.016 |
| d1-Omni-2B, BF16 | 0.0018 | 0.017 |
| d3-mini | 0.0085 | 0.029 |
| d3-flash | 0.0017 | 0.016 |
| pplx-decider flash v1.3 | 0.0023 | 0.017 |
| Torchcast Decision 4B | 0.0024 | 0.043 |
| H2O-Lightning-4B | 0.0040 | 0.019 |
| elephant-1 | 0.0024 | 0.025 |
| AutoTrust-Decider-Mini-9B | 0.0019 | 0.014 |
| Kettei Core | 0.0067 | 0.037 |
| Kettei Dot | 0.0026 | 0.032 |

On Ollama's own default builds, Ollama 0.40.13 lands 0.0125 (d1-2B) and 0.029 (d1-Omni-2B) from Liquid's fp32 on the
same reference requests, where ippon lands 0.0012 and 0.0018. On Clef-Flash's MXFP8 build, compared with the same
weights computed in fp32, Ollama moves up to 0.378 at 4,096 tokens and ippon moves 0.0011.

### What's in it

- **Python & Decide API** - `ippon.Decider.load("kettei-core:q8", accept_license=True)` runs any supported model in
  Python with typed `YesNo`, `Choice`, and `Score` questions (`model.decide(...)`), System One requests
  (`model.systemone(...)`), or Sqwish's decide API shape (`model.sqwish(...)`). `ippon serve` answers the same decide
  request over HTTP at `POST /v1/decide` for another process or language. Images, videos, and audio clips can be passed
  directly by file path in Python, via `--image`/`--video`/`--audio` on the CLI, or in base64 over HTTP.
- **Models** - These models load by short name (`ippon pull kettei-core`). They are Sqwish's Kettei Core and Dot,
  Cloudflare's Clef-Flash 9B, vllm-sr's d3-mini and d3-flash, Liquid AI's d1-2B and d1-Omni-2B, Perplexity's
  pplx-decider flash v1.3, Torchcast Decision 4B, H2O-Lightning-4B, Base Labs' elephant-1, Fastino's GLiDE 2B and
  GLiDE 9B, Jonathan Geuter's Jeff-1.1-Medium and Jeff-1.1-Qwen-4B, Jared Palmer's Kev 4B and Kev 9B,
  AutoTrust's AutoTrust-Decider-Mini-9B, and StrandsAgents' Strands-Decider-E2B, Strands-Decider-E4B and
  Strands-Decider-12B. Clef-Flash, d1, d3, pplx-decider, Torchcast, H2O and elephant-1 read images. Their image answers
  are checked for d1, d3, pplx-decider, Torchcast, H2O and elephant-1, and their image prompts for Clef-Flash.
  d1-Omni-2B reads audio, and d1 and d3 read video. d1's questions also take instructions and option descriptions that
  are JSON other than text, written as Liquid's prompt code of 29 October writes them.
- **Strands Decider v2** - Native Apple Silicon MLX support for Gemma 4 `Strands-Decider-E2B`, `Strands-Decider-E4B`
  and `Strands-Decider-12B` (`ippon pull strands-e2b`), including per-layer embeddings kept on host so E2B uses 3.8 GB
  and E4B uses 8.0 GB GPU memory, shared KV layers, prefix-bidirectional attention and the 255-code readout head. All
  three sizes are verified against the creator's CUDA BF16 golden vectors (0.0031 to 0.0039 mean TV) and run 2.9x to
  5.0x faster than the creator's PyTorch MPS server on typical calls (13x to 17x faster on repeated context).
- **Names** - A short name loads a model's recommended build (`kettei-core`), and a tag picks one build
  (`d1-2b:q8_0`). A precision in place of the tag runs the recommended full-precision build at that precision
  (`kettei-core:q8`, as `--precision q8` does). `FAMILY:q8` first takes the family's own verified 8-bit build where
  it has one (`d1-2b:q8` loads the creator's Q8_0 file).
- **GLiDE** - Fastino's GLiDE 2B and 9B run by short name (`ippon pull glide-2b`) and read text only. The 9B reads 2
  blocks of its middle layers twice in one pass, as Fastino's own code does. Both sizes land within their bounds of
  that code in fp32.
- **pplx-decider flash v1.3** - `ippon pull pplx-flash` loads Perplexity's flash v1.3, with its chunked prompt
  (protocol 4). Each question is its own sequence after the request's context, as Perplexity's package
  reads it by default, so an answer never depends on the other questions. The sequence limit is the package's 32,768
  tokens. On an Apple M5 Pro, its answers land 0.0023 from Perplexity's fp32 (bound 0.017), and 0.0030 on images
  (bound 0.033). It has no GGUF build, because Perplexity publishes no GGUF of v1.3.
- **Less GPU memory** - ippon reads the rows of a model's vocabulary tables from the checkpoint's file on the CPU,
  and does not hold the tables on the GPU. The answers are the same either way. A decision model reads a few hundred
  rows of these tables for each prompt. At bf16 on an M5 Pro, this saves 4.1 GB on Clef-Flash 9B and elephant-1,
  2.6 GB on Kettei Core, 2.5 GB on Torchcast Decision 4B and 2.0 GB on d3-flash and Jeff-1.1-Medium. It saves 1.3 GB
  on d3-mini, H2O-Lightning-4B and pplx-decider flash, and 0.5 and 0.4 GB on d1-2B and Kettei Dot. MLX 8-bit, Ollama
  and GGUF Q8_0 builds read their tables packed. Clef-Flash 9B's Ollama MXFP8 build takes 7.6 GB, against 11.7 with
  the tables on the GPU, its MLX 8-bit build 7.8 against 10.0 and its Q8_0 file 8.3 against 10.6. d3-mini's MXFP8
  build takes 3.7 against 5.0, and d1-2B's 1.5 against 2.0. The memory estimate that admits a model leaves the tables
  out too, so Kettei Core at 8-bit is estimated at 3.74 GiB (3.7 GiB measured on an M5 Pro). That is within an 8 GB
  Mac's 4.3 GiB, where an estimate with the tables in it is 6.1.
- **A request sent again, answered at once** - By default, the decider keeps the answers to its last 1,024 requests
  (`--answer-cache`, `Decider.load(..., answer_cache=1024)`). It answers an identical request without reading it, with the
  same answers. On Kettei Dot through `ippon serve`, the README's Quick start request takes 0.5 ms, against 15 ms to read it
  again (M5 Pro). `--answer-cache 0` turns it off, so every request is read.
- **Ready between an agent's calls** - A decider loaded in your own program (`Decider.load`) keeps its model's
  memory wired for 5 minutes after each answer, then lets the Mac rest, as `ippon serve` does. The option is
  `keep_awake`, which is on by default, and None turns it off. An agent calls its decision model seconds apart.
  Without this option, a short call on Kettei Dot after a 5 to 15 s pause took 109 to 115 ms instead of 30 ms (M5
  Pro). MLX's buffer cache is capped at 1 GiB (about 0.5 GiB on an 8 GB Mac). With the cap, the speed is the same and
  d3-mini's server footprint is 5.3 GB, against 8.2 GB without it.
- **Set up in one step** - The installer ends in `ippon setup`. Setup shows the Mac's chip and memory and lists every
  model with what it reads and whether it fits, with the one for this Mac first. The ← and → keys turn a model through
  full precision, 8, 6 and 4 bits. A row turned below full precision is tagged with how far its answers move, as
  measured (✓ answers hold, ⚠ check thresholds, ⚠ answers may change). Enter takes the model. Setup then downloads
  it, answers a first question, and asks what to use it with and how the server runs. The server either starts when
  something needs it or runs from login. `curl ... | sh -s -- kettei-dot` names the model instead. Without a
  terminal, setup asks nothing and writes nothing to an agent's settings.
- **An agent in one command** - `ippon claude`, `ippon codex` and `ippon opencode` start the shared server, or reuse
  the one that runs. Then they start the agent for that session with the model that setup chose beside it, through
  ippon's MCP tools (and, in Claude Code, ippon's skill). Nothing is written to the agent's own configuration.
  Arguments after `--` go to the agent, and the server keeps running for other clients.
- **Serving your own code** - `ippon start` serves the chosen model in the background on port 8000. If another program
  holds 8000, it uses a free port and names it. `ippon status` shows the server (`ippon ps` does the same),
  `ippon logs` follows it and `ippon stop` stops it. In a terminal, `ippon serve` prints a line for each
  answer, and more lines when its answers outgrow the terminal, with each answer whole. A line gives the client's name
  (the `X-Ippon-Client` header), the model's time per decision, the tokens read and how many of them were kept from an
  earlier reading. `ippon status` watches a server live. It shows the model's time per decision and the questions it
  answers a second (a request of 10 questions counts 10). It also shows how many clients are connected and asking, and
  a bar of each client's decisions. A result's `diagnostics` gives the kept tokens as `kept_tokens`. `ippon remove
  AGENT` takes ippon out of an agent's settings, and `ippon remove login` stops serving from login. `ippon remove all
  --models` takes out everything ippon added (agents' settings, the login job, its servers, settings and caches, and
  the models it downloaded). It keeps a revision that also holds files another app downloaded, such as another
  quantization of the same model. Run it before `uv tool uninstall ippon`.
- **Safe to leave running** - A server that listens beyond this Mac (`--host 0.0.0.0`) needs an API key, and every
  request must carry it. If Python can't read a request's JSON (nested too deep, an integer too long), the request gets
  an error. A request that expands past 1,000 times its compressed size also gets an error. In both cases, the server
  and an MCP session go on. ippon refuses a crafted GGUF file and gives the reason. It clears a server record whose
  process is gone, or whose process now belongs to another user.
- **Checked on your Mac** - `ippon verify MODEL` checks a named build against the reference that its creator's code
  made. The package carries that reference, so the check needs no clone and no `--reference`.
- **Builds** - ippon loads creators' safetensors checkpoints, MLX 8-bit builds, GGUF Q8_0 files and the MLX builds
  that Ollama has already pulled (`ollama://d3:4b`). By default, it loads them as published, at full precision or
  8-bit. `ippon pull --list` marks the 8-bit files that move past their bound. A GGUF build reads images and audio from
  its mmproj file, as llama.cpp's `--mmproj` does. ippon finds that file beside a local file, or downloads it with a
  `repo:Q8_0` build (d1-2B, d1-Omni-2B, H2O-Lightning-4B), and reads it on the first image or clip. On the creators'
  reference requests on an Apple M5 Pro, d1-Omni-2B's Q8_0 files land 0.0085 from its fp32 on images and 0.0075 on
  audio. H2O-Lightning-4B's land 0.0071 on images (one-way). d1-2B's land 0.0138 on images, against 0.0016 for the
  checkpoint, with one three-question request past the full-precision bound of 0.01. Where llama.cpp b11960 reads the
  same request, ippon and llama.cpp land equally close to fp32 (0.0071 and 0.0072 on audio).
- **Fewer bits, only when you ask** - 4-, 5- and 6-bit MLX builds, NVFP4 and MXFP4 (Ollama's NVFP4 tags among them),
  GGUF Q4_K_M and Q5_K_M files, and `--precision q4` or `q6` (`kettei-core:q4`) load only by their own name, tag,
  file or precision. A bare name, `ippon pull`, `ippon recommend` and `ippon setup` never choose one.
  Every such load warns how far the model drifts from its creator's answers. The warning comes as a `LowBitWarning`,
  once on the command line, in `details["drift"]` and in each response's `warnings`. ippon's accuracy claims and speed
  charts stay at full precision and 8-bit. ippon refuses 2- and 3-bit builds and W8A8
  ([formats](docs/formats.md)).
- **Interfaces** - The command line has `setup`, `claude`, `codex`, `opencode`, `pi`, `start`, `decide`, `status`,
  `stop`, `logs`, `pull`, `recommend`, `serve`, `lint`, `eval`, `verify`, `bench`, `doctor`, `remove`, `mcp` and
  `skills`. It also has the maintenance commands `check`, `prompt`, `info`,
  `profile`, `suite` and `new-adapter`, which `ippon --help` leaves out. Python has `Decider.load`, `decide` and
  `decide_many`. HTTP has `POST /v1/systemone` in TypeSafe's System One format and `POST /v1/decisions` in
  Perplexity's and SGLang's format. `ippon mcp` is an MCP server for Claude Code, Cursor and other hosts. `ippon
  skills` gives agents skills to read on when a decision model fits, how to ask it and how to act on its
  probabilities.
- **Serving** - One shared server serves many clients and several models. It loads a model on first use and unloads
  the least recently used model under memory pressure. Requests that arrive together are answered in shared passes.
  Readings are kept in memory, images included. A request that sends the same images again, or one more after them,
  reads only what is new, and an image inside a kept reading is not encoded again. On H2O-Lightning-4B's GGUF build on
  an Apple M5 Pro, adding a painting to a wall of 39 took 344 ms instead of 695 ms. A model that reads both ways (d1,
  d3) reads its attention scores in blocks of queries, so it takes prompts longer than those scores fit in one GPU
  buffer. Read in one buffer, d3-mini stops at about 30,800 tokens a read on an Apple M5 Pro (48 GB), where those
  scores pass its 30.15 GB buffer limit.
- **Limits are the model's** - A question takes as many options and levels as the model has labels for, and ippon
  sets no limits of its own. d1-2B and d1-Omni-2B take 702 options (A to ZZ) and 10 score levels, since their prompt
  asks for one digit. elephant-1 takes 256 options, and d3, pplx-decider, H2O-Lightning-4B and Kettei take 255.
  Torchcast takes any number, asked in its creator's rounds (groups of 25, then their finalists). Jeff-1.1-Medium
  takes 256, asked as its server asks a choice past 16 options (groups of up to 16, then their winners). Clef-Flash
  and label-token models have no fixed count. `ippon prompt` reports the model's `max_options`. A request holds as
  many images and audio clips as the model's window does. ippon reads a video of any length and frame size from its
  sampled frames. A local file passed from Python or the command line has no size cap. Over HTTP and MCP, a request
  may hold up to `ippon serve --max-body-mb`, and a medium up to 1 GiB. By default, that limit is a 32nd of the Mac's
  memory, from 64 MiB to 1.5 GiB (256 MiB on an 8 GB Mac, 1 GiB on 32 GB). A served request has no deadline and waits
  for the model however long it reads, unless `ippon serve --timeout-s` sets one. For example, d3 took more than 120 s
  on a 1,000-token record with 50 questions on an M2 Pro with 16 GB.
- **Longer prompts than a creator's window, by choice** - `--window TOKENS` (`Decider.load(window=...)`) replaces the
  window that a creator's code sets below what the model reads. Examples are H2O-Lightning's 40,944 tokens (its
  server's 40,960-token context less 16 tokens of slack) and the 16,384 tokens of Clef-Flash and Torchcast. Past the creator's window the answers are
  unverified, and the load warns and records it in `details["window"]`. Without the option, every model keeps its
  creator's window.
- **Long records for H2O-Lightning-4B** - ippon fits a record past the server's 40,960-token context as that server
  fits it, and never refuses it. It cuts the record to the passages that the creator's own BM25 selection finds most
  relevant to the question (its selector_v2.py, reimplemented). Otherwise it keeps the record's head and tail.
  `truncated` says how much was left out. The server's cap of 4 images a request is not the model's, and ippon reads
  more.
- **Audio files as they come** - ippon decodes these formats in its native library. They are WAV at any rate, depth
  and channel count, MP3, M4A or AAC, FLAC, Ogg Vorbis, AIFF and CAF. It trims the encoder's priming and padding as
  FFmpeg trims them, from an edit list, Apple's iTunSMPB tag or an MP3's header. ippon reads a 16-bit or float WAV as
  Liquid's code reads it. The other formats go through Liquid's resampler, where Liquid's own code hands them to
  FFmpeg or librosa. Opus (a voice note, or a browser's WebM recording) is decoded by FFmpeg through PyAV.
- **New questions about media already sent** - A video's frames and a recording's encoded audio are kept by size
  (256 MB), so a new question about a 66-second video does not read the video again. On an M5 Pro, d1-Omni-2B answers
  that question about a low-resolution clip in 75 ms, against 242 ms when it reads the clip again, and one about a
  1080p 20-second clip takes about 1.1 s. A new question about a 30-second AAC recording takes 48 ms, against 69 ms
  when it reads the recording again. Both give the same answers. ippon reads a chained Ogg file whole, and reads a WAV
  that FFmpeg streamed without its size to its end. Resampling from an odd rate such as 47,999 Hz peaks at 0.48 GB,
  where its whole filter at once would take 3 GB. A clip longer than about 43 minutes is refused with a request to send
  it in parts. `decide --states` keeps `unsure_below` and the request's other options on every line.
- **Questions in several prompts, batched by cost** - ippon puts prompts read whole into the batches that cost least.
  It weighs a pass's padding against reading the weights again, so a short prompt does not pad to a long one's
  length. On an M5 Pro, d1-2B's 50 questions (4 prompts of up to 16) take 4.7% less time at 1,000 words than with that
  padding (590.7 ms against 619.7). With the padding, ippon was 10% behind Ollama's same build on an M4 Pro (2.95 s
  against 2.65 s).
- **A shorter command list** - `ippon --help` lists the 21 commands a user reaches for. The starter requests are in
  docs/evaluating.md, where a test lints and answers them. `ippon pull MODEL --dry-run` says what a build needs,
  whether it fits and its licence, without downloading (as `ippon check` does). `ippon lint --model MODEL --prompt`
  shows the text the model reads (as `ippon prompt` does). `ippon doctor` starts with this Mac and how ippon runs on
  it (as `ippon info` does). `check`, `prompt`, `info` and the maintainers' tools (`profile`, `suite`, `new-adapter`)
  run unlisted, and so do the tuning flags (`--switch`, `--chunk`, `--profile`, `--keep-awake`, `--settings`).
- **From a first-time user's run** (a clean home, the installer, the docs as written) - `ippon eval` shows a
  chosen threshold that flags exactly the rows that the exact threshold flags. Printed as 0.799, a threshold of 0.7985
  would leave its row out. `ippon eval` also says how many rows a held-out check covered when folds had no threshold,
  and exits 1 when a compared model didn't load. `ippon decide` checks a request before it downloads or loads anything.
  Ctrl-C while waiting stops with exit 130 and no traceback. `ippon ps` lists each model as loaded or not (`--json` has
  the rest), and `pull` points to the docs' starter requests. The docs say what a score's `score` is. It is the
  creator's score, which for d1 is its median level, while Python's `expected_level` is the mean. The docs also say that
  the Q8_0 files read images through the encoder beside them, with their image answers recorded in docs/accuracy.md. The
  README runs the server in the background.
- **Every failure names its kind** - A mistyped `--reference` or `--requests` file, a bad `--sizes`, or an `--n` below
  `--rounds` exits 3 with `invalid_request` instead of a traceback. A download that fails exits 13 with
  `download_failed`, and a second pull resumes it. A server answers a `Content-Length` that isn't a number with a 400.
  The MCP `decide` tool takes `videos` as HTTP does. A model whose warm-up answers nothing runs in bf16, so ippon never
  chooses fp16 without a measurement. A missing dependency or an MLX that doesn't load exits 14 with
  `runtime_unavailable` and the fix. The error for a damaged checkpoint or tokenizer names the file to repair. A full
  cache disk reports `insufficient_disk`. ippon refuses a bad question builder, batch request or load option before
  anything loads.
- **Send the unsure ones on** - A request's `unsure_below` lists the questions whose most likely option is under that
  value. It works in Python (`result.unsure(0.8)`), the CLI, HTTP and the MCP `decide` tool. Pass those questions to a
  person or a larger model, and settle the rest locally. `Answer.confidence` is the probability of the most likely
  option. Kettei Core, with its least sure third sent to Claude Opus, matched Opus alone at 90.8% on 600 questions.
- **Judges' thresholds in `ippon eval`** - For a yes/no question, `ippon eval` gives the precision, recall and F1 of
  flagging at P(true) >= t, across values of t. It picks the t with the highest F1 that meets `--min-precision` and
  `--min-recall`, and checks that choice on stratified held-out folds (`--folds`). It also gives the Brier score and a
  calibration table of P(true). The probabilities stay the model's own.
- **One-line install** - `curl -fsSL https://sqwish.ai/ippon/install.sh | sh` gets uv if
  it is missing and installs ippon as a tool with its own Python, so a Mac needs no Python first. `IPPON_PACKAGE`
  installs another package spec or a wheel. ippon works in the same terminal, because the installer links it into a
  folder that is already on the PATH and that you can write to, such as `~/.local/bin`. The installer does not replace
  a file to do this.
- **MXFP8 on M1 and M2** - From 224 rows, ippon unpacks an MXFP8 matrix to full precision and multiplies it with
  MLX's matmul. On an M1, d1-2B's MXFP8 build then answers in 17 to 25% less time from 500 words, with the same answers
  to the last digit. Without the unpacking, MLX's MXFP8 matmul took 34% (M1) and 28% (M2 Pro) longer on d1-2B's
  prompts than the same model in fp16, though its 8-bit weights read as many bytes as Q8_0's. `--switch gemm=mlx`
  turns the unpacking off.
- **MXFP8 on M4** - The M4 unpacks MXFP8 matrices from 1,024 rows, instead of the 224 rows of M1 and M2. On a 48 GB M4
  Pro, unpacking took 18 to 28% longer than MLX's matmul at 256 rows and 10 to 14% less time at 4,096 rows.
- **Matmul tiles only where they were measured** - Full-precision matrices use ippon's tiles only on an M5 with the M5
  Pro's 20 GPU cores, and every other M5 runs MLX's matmul for them. On the base M5, the tiles made d3-mini,
  H2O-Lightning-4B, pplx-decider flash and Torchcast take 10 to 24% longer at 1,000 words and more. Quantized builds
  keep ippon's kernels on every M5, and d1-2B's Q8_0 build is up to 28% faster with them on the base M5. With an MLX
  minor version other than 0.32, which the tiles were fitted on, ippon also runs MLX's own matmuls, and `ippon doctor`
  says why.
- **`ippon recommend` on M1 to M4** points an 8-bit build to its family's verified full-precision build when that
  build fits in half the GPU working set, and starts with it (`d1-2b:bf16` on an M4 Pro). On these Macs, 8-bit builds
  take 11% to 34% longer to read prompts (M1, M2 Pro, M4 Pro). This does not apply on an 8 GB M1, where bf16 swaps, or
  on an M5.
- **`ippon decide` reads for people** - In a terminal, it prints a line per question (`refund  yes 99.8%`, `team
  billing 98.8%  (technical 1.2%)`, `urgency  Needs help today (1) 94.1%`). Piped, or with `--json`, it prints the
  full System One response, for scripts and agents.
- **A clearer command line** - `ippon --help` lists the commands in the order a first run meets them, and ends with 3
  lines to start. Each command's own options come before the model-loading options and the server's tuning options,
  and each group has a heading. `ippon COMMAND --help` opens with what the command does and ends with examples, and
  `ippon decide --help` shows a request. If a command doesn't take an option, the error names that option. At a
  terminal, `ippon decide` and `ippon doctor` use the colours of `ippon serve`, and `ippon pull` gives sizes in GB.
  `ippon pull --list` and `ippon recommend` cut a row at the terminal's width, so no row wraps. `ippon
  stop` says how many clients were connected to the server it stopped. `ippon serve` with no model named serves the
  one that setup chose. At a terminal, `ippon serve` and the live `ippon status` open with a small lucky cat beside the
  model's name (Kettei Core) and its address. For status, the cat also sits beside the traffic in 3 short lines, with
  each client's answers as a thin bar under it. The cat has every pixel of the banner's cat where the terminal draws
  Unicode's sextants, and nothing is wider than the terminal from 50 columns up. A licence hint repeats the model as
  it was typed (`ippon pull d1-2b --accept-license`).
- **One reading of a model card** - A loaded model reads its licence from its card's front matter as YAML, as the
  Hub's metadata does for its download. So a comment after the licence, a folded value or a quoted key never names a
  different licence, or asks for an acceptance that the download did not need.
- **An option given is an option asked** - `--truncation creator`, given outright, does not reuse a running server
  that started with `--truncation error`. That server would refuse the long inputs that the client asked to have cut.
  Options left out take the running server's values.
- **A GGUF repository named alone** (`ippon pull LiquidAI/d1-Omni-2B-GGUF`) answers with the build to name
  (`LiquidAI/d1-Omni-2B-GGUF:Q8_0`).
- **One answer to whether a model fits** - Setup, `ippon pull` and a load judge a model by this Mac's memory, the
  same way every time. They never judge by what other apps hold at that moment, so a model that setup says fits always
  loads. ippon refuses a model too big for this Mac and names the precisions that fit. For a named model, it also names
  a smaller published build (`ippon pull d1-2b:q8_0` after d1-2B's bf16 checkpoint), and for a folder it names `ippon
  recommend`.
- **Wiring follows the Mac as it is** - ippon reads what to wire from this Mac's memory when a model loads. It wires
  nothing while macOS reports memory pressure or little memory is available. Otherwise it wires the model and room for
  its passes out of what is free, at most half the Mac. Without these rules, a 9.7 GB model on a 16 GB M5 wired 10.8 GB.
  Wiring and unwiring that every round of a kernel A/B while the Mac swapped ended in a kernel panic in Apple's GPU
  driver (macOS 26.2). A server lets go of what is wired while memory is short, and wires again once there is plenty.
  `Decider.details` records the `wired_limit`.
- **Small Macs** - If a batched pass of several prompts runs out of GPU memory, ippon reads it in halves.
  Torchcast-4B's 3 prompts of 4,335 tokens peak at 13.2 GB, past a 16 GB M2 Pro's 12 GB working set, where `bench`
  failed on the whole pass.
- **Ollama builds load in a third of the time after the first** - ippon checks each blob's sha256 the first time it
  sees that version of the file and remembers the result, as it does for Hub files. With this, d3:4b-mxfp8's weights
  load in 860 ms on an M5 Pro, against 2.59 s when every blob is hashed. If a blob changes after its check (another
  write, size or inode), ippon hashes it again, and a mismatch refuses the load.
- **d1 videos decode in a fifth of the time** - PyAV decodes with FFmpeg's threads, and the frames are the same bit
  for bit as without them. On an M5 Pro, the frames of a 20 s 1280x720 clip decode in 60 ms, against 315 ms without
  them.
- **Videos in `files`** - ippon reads a `data:video/...` entry of llama.cpp's `files` list as a video.
- **Batch size on small Macs** - `ippon bench --scenario concurrent --max-batch N` times the burst with serve's
  `--max-batch` set to N. Use it to choose that value for a Mac with few GPU cores.
- **Your own models** - Classifiers and label-token models run without an adapter (docs/bring-your-own.md). An
  adapter API covers other creators' models (`ippon new-adapter`, docs/adding-a-model.md).
- **Native work around the model** - A small Rust library resizes and lays out images and video as the creators'
  processors do, bit for bit, on every core. That step takes 1.4 ms for a page scan, where numpy took 29.8 ms. It
  takes 15.9 ms for a 20-second 720p clip for d3, where numpy took 638 ms. Whole requests were no faster in a
  fresh-process A/B, with the same answers (d1-2B took 175.2 against 175.0 ms a page and 1,490 against 1,498 ms a
  video). ippon reads a GGUF file's header natively. Against reading it in Python, load time is 30% lower for d1-2B's
  Q8_0 file (620 ms against 880) and 21% lower for H2O-Lightning-4B's (1.33 s against 1.68). These numbers are from an
  Apple M5 Pro.
- **Kernels** - On M5 Macs, matrix multiplies use kernels chosen at load from the chip and the matrix, with no tuning
  step. M1 to M4 Macs run MLX's own kernels. On an M1, M2 or M4, ippon first unpacks an MXFP8 matrix to full
  precision (from 224 rows, 1,024 on the M4), and `ippon suite` A/Bs that there. The M3 has nothing to A/B yet. The M5 kernel choices were
  measured on an M5 Pro, and `ippon suite` collects the same checks on any other Mac (docs/suite.md).

### Install

`pip install ippon` (or `uv add ippon`) gets a wheel for Apple silicon and macOS 11 or later, for every supported
Python. A build from source also needs Rust's cargo. Model weights keep their creators' licences and download from their
repositories. Jeff's weights do not allow commercial use.
