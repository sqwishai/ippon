<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
    <img alt="ippon, run decision models on your mac" src="assets/banner-light.svg" width="800">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/sqwishai/ippon/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/sqwishai/ippon/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="macOS on Apple silicon" src="https://img.shields.io/badge/macOS-Apple%20silicon-000000?logo=apple&logoColor=white">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776ab?logo=python&logoColor=white">
  <a href="LICENSE"><img alt="Apache-2.0 licence" src="https://img.shields.io/badge/license-Apache--2.0-2a78d6"></a>
</p>

**TL;DR:**
- Down to 15 ms for 100 tokens of text, 39 ms for 10 s of audio, 249 ms for a 1 MP image and under 1 s for a 4 s
  720p video, on an M5 Pro
- 4.2x faster than the models' own code (up to 57x), 3.3x faster than llama.cpp (up to 24x), 77% faster
  than oMLX (up to 11x) and 34% faster than Ollama (up to 2.9x), on average over every model and workload we timed
- [Accuracy checks for each build](docs/accuracy.md), including where the top answer changes
- 45% less memory than Ollama on average (up to 68% less)
- On the work agents do all day the lead grows, up to 19x faster than llama.cpp as a chat grows
- Works inside Claude Code, Codex, Cursor, OpenCode, Pi and Hermes, with an MCP server for the rest, and nothing
  you send leaves your Mac

<p align="center">
  <img alt="Claude Code runs 8 parallel subagents against one local ippon serve Kettei Core server, sorting 4,278 openai/codex issues and 5,991 comments by type, part of Codex and Windows-only bugs (30,807 questions at 70 ms median and 73% cache reuse) while ippon status shows live throughput and a bar for each subagent, then Claude Code ends on a table of the results" src="docs/assets/claude-demo.gif" width="830">
</p>

<p align="center">Claude Code spinning up 8 subagents on one local Kettei Core server, sorting 4,278 issues and 5,991 comments (30,807 questions, 70 ms median, 73% cache reuse) on a single Mac.</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-hero-dark.svg">
    <img alt="On average over every model and workload, time to answer the same requests on the same model builds, and how much faster ippon is. ippon is 34% faster than Ollama, 77% faster than oMLX, 3.3x faster than llama.cpp and 4.2x faster than the creators' own code" src="docs/assets/readme-hero-light.svg" width="700">
  </picture>
</p>

<p align="center">Every runtime answers the same requests on the same model builds. Each model's chart is under <a href="#speed-">Speed</a>.</p>

### Try it with your agent

Paste the prompt below into Claude Code, Codex, Cursor, OpenCode, Pi or Hermes. Your agent installs ippon, picks the
decision model that fits what you want judged and your Mac, and shows it answering.

<details>
<summary><b>Copy the prompt</b></summary>

```text
Set up ippon on this Mac, the runtime for local decision models at
https://github.com/sqwishai/ippon.
1. Install it with: curl -fsSL https://sqwish.ai/ippon/install.sh | sh
   If that address does not answer, run the same installer from
   https://raw.githubusercontent.com/sqwishai/ippon/main/install.sh
2. Help me choose a decision model before you download one. Ask what I want it to judge
   and what that comes as, text (messages, code, logs, documents), images (screenshots,
   photos, scans), audio (calls, voice notes), video (clips, a camera) or a mix, and if
   I am not sure, start with text. Choose the model I name, if I name one. For text
   only, choose the `start_with` of `ippon recommend text --json`. For one other kind,
   choose the `start_with` of `ippon recommend images --json` (or audio, or videos),
   and for a mix, the first model that `ippon recommend` lists for every kind I need.
   If `start_with` is empty, use the first pick's `smaller` build. Tell me which model
   you chose, why, and how big its download is.
3. Start its setup in the background. A model can be 10 GB or more, which can take 20
   minutes or more, longer than one shell command waits:
   nohup ippon setup MODEL --yes --use AGENT --every-session > ~/ippon-setup.log 2>&1 &
   where MODEL is the model you chose and AGENT is claude, codex, opencode, pi or
   hermes, whichever you are. Check `tail -n 3 ~/ippon-setup.log` every minute and tell
   me how far the download is, until the log shows the first answer. Setup adds
   ippon's MCP tools and skill to your settings for every session, and
   `ippon remove AGENT` takes them out again. In Cursor, run setup with `--use code`
   and no `--every-session`, then add ippon to ~/.cursor/mcp.json as the stdio command
   `ippon mcp MODEL`.
4. Read ippon's skill with `ippon skills ippon`. Then show me a decision on my kind of
   input, using a file I point you to or a small sample you make. Run
   `ippon decide MODEL request.json --server` (with `--image`, `--audio` or `--video`
   for media) and show me the probabilities and how long the answer took. Then write
   ask.py that uses `from ippon import Decider, YesNo` and
   `Decider.load(MODEL).decide(...)` with one yes/no question, run it with
   `uv run --with ippon ask.py`, and show me its answer and how sure it was.
5. Tell me to restart you, so the new tools load. Also tell me that if the model gets my
   cases wrong, Sqwish's console at https://console.sqwish.ai/?from=ippon can
   fine-tune a Kettei model on my own labelled examples.
```

</details>

## Highlights

- Faster than Ollama, oMLX and llama.cpp on the same models ([results](docs/benchmarks.md)).
- Check a build against its creator's reference on your Mac with `ippon verify MODEL`.
- Multimodal, with text, images, audio and video, each read the way the model's own code reads it.
- Made for agents, with many questions in one read, growing conversations and one model shared by all your agents.
- When a model gets your cases wrong, you can fine-tune a Kettei decision model on your own labelled examples at
  [console.sqwish.ai](https://console.sqwish.ai/?from=ippon) ([fine-tuning](#fine-tune-kettei-on-your-own-data)).
- Plugs in to the [Sqwish Labs SDK](https://docs.sqwish.ai/guides/sdks), the decision APIs of TypeSafe, Perplexity and
  SGLang, OpenAI's structured outputs, Claude Code, Codex, Cursor, Hermes, OpenCode, Pi and MCP.
- Private and light, because nothing you send leaves your Mac and ippon uses less memory than Ollama and oMLX
  ([memory](#memory)).

<p align="center">
  <img alt="Five runtimes answer the same 41-turn chat with Clef-Flash 9B on a 48 GB M5 Pro, played at 4x and faster once ippon and Ollama finish. ippon answers all 41 turns in 8.1 s, about 140 ms a message, Ollama in 14.2 s, oMLX in 148 s, llama.cpp in 207 s and the creator's code in 559 s, the slower runtimes taking longer with every message" src="docs/assets/agent-loop.gif" width="830">
</p>

<p align="center">41-turn agent loop on Clef-Flash 9B (48 GB M5 Pro, played at 4x then faster once ippon and Ollama finish): <b>8.1 s</b> on ippon, 75% faster than Ollama (14.2 s), 18x faster than oMLX (148 s), 26x faster than llama.cpp (207 s) and 69x faster than the creator's code (559 s).</p>

## Installation

To install ippon, run this command.

```sh
curl -fsSL https://sqwish.ai/ippon/install.sh | sh
```

The installer lists the decision models with whether each fits your Mac, downloads the one you choose and asks it a
first question. In its list, the left and right arrow keys change a model's precision and show whether its answers
hold there. Esc goes back a step.

When you download or run a model, you accept its creator's licence. ippon shows the licence and its link before it
downloads, and the Licence column under [Models](#models) lists each one.

To update ippon, run `ippon update`. To remove it, run `ippon uninstall`. It takes ippon out of your agents'
settings and your login items and stops its server. It also deletes ippon's settings, its caches and the models it
downloaded, and then the ippon command. It asks before it starts.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/cli-ready-dark.png">
    <img alt="ippon setup opens with Inky, Sqwish's octopus, beside ippon's name, its tagline, its version and this Mac (Apple M5 Pro, 48 GB memory, 37 GB for the GPU), then names Kettei Core's licence, finds the model already on this Mac, sees it answer its first question in 37 ms and lists the commands to use it with" src="docs/assets/cli-ready-light.png" width="680">
  </picture>
</p>

<details>
<summary>See the interactive setup picker</summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/cli-setup-dark.png">
    <img alt="ippon setup on an M5 Pro with 48 GB lists the 22 decision models, grouped by what they read and newest first, with their precision, size, whether they fit this Mac and what they read, Kettei Core highlighted, every model at full precision but one at 8 bits, and the 5 largest marked tight on this Mac" src="docs/assets/cli-setup-light.png" width="680">
  </picture>
</p>

</details>

To use ippon from Python 3.11 or newer on an Apple-silicon Mac with macOS 15 or newer, install `ippon`:

```sh
pip install ippon                # or uv add ippon
ippon setup                      # then choose a model, download it and see it answer
```

To install from source, first install Rust's [cargo](https://rustup.rs).

```sh
pip install git+https://github.com/sqwishai/ippon
```

Or let your coding agent install it, with the prompt under [Try it with your agent](#try-it-with-your-agent).

## Quick start

Ask about a text directly from the terminal, with no request file. Each `--ask` is a yes or no question, unless
`--choice` options or `--level` steps follow it. The text can also be a file, or `-` to read it from stdin.

```sh
ippon decide kettei-core:q8 "Charged twice, please refund." --ask "Is the customer asking for a refund?"
ippon decide kettei-core:q8 ticket.txt --ask "Which team should help?" --choice billing --choice technical
```

To use the same questions again, save them in a `request.json` file and run `ippon decide kettei-core:q8 request.json`.

```json
{
  "state": "I was charged twice. Please refund the second charge today.",
  "questions": {
    "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
    "team": {"type": "choice", "instructions": "Which team should help?", "criteria": {"billing": "Charges and refunds", "technical": "App faults"}},
    "urgency": {"type": "score", "instructions": "How urgent is the request?", "criteria": ["Can wait", "Needs help today", "Cannot continue working"]}
  }
}
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/cli-decide-dark.png">
    <img alt="ippon decide kettei-core:q8 request.json: refund yes 99.1%, team billing 98.9%, urgency Needs help today 70.5%, 153 tokens read in 51 ms, and the model's licence" src="docs/assets/cli-decide-light.png" width="680">
  </picture>
</p>

A `noul` question asks yes or no, and its answer is the probability of yes. A `choice` answer gives each option's
probability, and a `score` answer places the message on your scale. Liquid's d1-2B and d1-Omni-2B and vllm-sr's
MOBIUS-1 Flash also answer [typed questions](src/ippon/skills/ippon/references/requests.md#typed-questions), which
read a name, an amount or a date from the state and give where it is, estimate a number with an 80% interval, pick
each option that applies, and find things in an image. MOBIUS-1 Flash also checks an answer against its context and
follows a thing through a video. Add `--json` to get the whole response.
Add `:q8` after a model's name to run it at 8-bit in about half the memory.

To ask from Python, in your own process, load the model with `ippon.Decider`:

```python
from ippon import Choice, Decider, YesNo

with Decider.load("kettei-core:q8") as model:
    result = model.decide(
        "I was charged twice. Please refund the second charge today.",
        {
            "refund": YesNo("Is the customer asking for a refund?"),
            "team": Choice("Which team should help?", ["billing", "technical"]),
        },
    )
    print(result["refund"].p_yes, result["team"].top)
```

To share one model with every app and agent on your Mac, serve it. In a terminal, `ippon serve kettei-core` prints a
line for each answer it sends, and `ippon start` runs the same server in the background.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/cli-serve-dark.png">
    <img alt="ippon serve kettei-core shows Inky, Sqwish's octopus, beside Kettei Core, serving at http://127.0.0.1:8000, ready in 1.5 s, then prints a line for each of four answers to a client named support, with the time, 19 to 45 ms, the tokens read and each question's answer, and on the last line 24 tokens kept from an earlier reading" src="docs/assets/cli-serve-light.png" width="680">
  </picture>
</p>

```sh
curl -sS http://127.0.0.1:8000/v1/systemone -H 'Content-Type: application/json' -d @request.json
```

If your code already calls a System One API, point its base URL at `http://127.0.0.1:8000` and the same requests run on
your Mac.

A client that sends the `X-Ippon-Client` header has its name on each of its lines. When a request repeats a context
that the model read before, its line shows how many tokens ippon kept from that reading.

If another program uses port 8000, `ippon start` serves on a free port and prints its URL, and `ippon status` shows
that URL too. In a terminal, `ippon status` watches live throughput, cache reuse, and per-client traffic.

<details>
<summary>See live server monitoring with <code>ippon status</code></summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/cli-status-dark.png">
    <img alt="ippon status shows Inky beside Kettei Core, loaded in 7.6 GB, and its server watched live, 19 ms per decision, 32.3 questions a second, 393 answered, 21.0k tokens read with 13% from earlier requests, then 3 connections, 1 of them asking, and a bar for each client's decisions, support 306, billing 72 and triage 15" src="docs/assets/cli-status-light.png" width="680">
  </picture>
</p>

</details>

## Features

### Agents

`ippon claude` opens Claude Code with your decision model ready for that session, and `ippon codex`,
`ippon opencode`, `ippon pi` and `ippon hermes` do the same for Codex, OpenCode, Pi and Hermes.

```sh
ippon claude              # or ippon codex, ippon opencode, ippon pi, ippon hermes
```

<p align="center">
  <img alt="Hermes runs 8 subagents against one local ippon serve Kettei Core server, sorting the same 4,278 openai/codex issues (30,807 questions at 74 ms median and 75% cache reuse) while ippon's log shows each answer and its status a bar for each subagent, then Hermes ends on a table of the results" src="docs/assets/hermes-demo.gif" width="830">
</p>

<p align="center">Hermes spinning up 8 subagents on one local Kettei Core server, sorting the same 4,278 issues (30,807 questions, 74 ms median, 75% cache reuse) on a single Mac.</p>

To keep it in every session, add ippon's MCP server.

```sh
claude mcp add --transport stdio ippon -- ippon mcp kettei-core:q8
```

In Cursor, [add the same server in one click](https://cursor.com/install-mcp?name=ippon&config=eyJjb21tYW5kIjoiaXBwb24iLCJhcmdzIjpbIm1jcCIsImtldHRlaS1jb3JlOnE4Il19).

<!-- mcp-name: io.github.sqwishai/ippon -->

On Kettei Dot, `ippon serve` answers the Quick start request a second time in 0.5 ms instead of 15 ms, because it keeps
its answers by default. It returns the answer the model gave the first time, which is safe because a decision model does
not sample. Agents send the same request many times, so the saving adds up. To turn the answer cache off, use
`--answer-cache 0`.

For agents that route requests across many tools, see
[catalog-first tool selection](docs/agents.md#catalog-first-tool-selection). Keep the descriptions stable
across calls so the model can reuse their reading.

`ippon skills` teaches your agent when a decision model is worth asking, and [Agents](docs/agents.md) covers Cursor
and other MCP hosts.

### Multimodal

Add an image, an audio clip or a video to a request and ask about it as you would about text. ippon prepares each input
just as the model's own code does. [examples/multimodal.py](examples/multimodal.py) asks Liquid's d1-2B about a photo, a
document image and a short video by file path. Most models read media ahead of the text, as their creators' code does.
elephant-1 and MOBIUS-1 Flash read each image where its `<image:N>` tag sits (MOBIUS-1 Flash each video where its
`<video:N>` tag sits too), and Torchcast reads each where an `<image>` mark sits. From the command line,
`ippon decide MODEL request.json --image photo.jpg` (or `--video`, `--audio`) adds files to a request, and MCP tools
accept local file paths directly too. A request to `ippon serve` carries them in its own `images`, `audio` and `videos`
fields, each a list of base64 strings or data: URIs, beside the `state` and not inside it. A PDF goes where an image
goes, and every image model reads its pages. MOBIUS-1 Flash also reads a PDF's text, and its answers give the page and
the box the text came from.

```python
from ippon import Choice, Decider

with Decider.load("d1-2b:bf16") as model:
    result = model.decide(
        "The clip.",
        {"what": Choice("What happens in the video?", ["a ball rolls", "nothing moves"])},
        videos=["clip.mp4"],
    )
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/cli-media-dark.png">
    <img alt="A photo of the Wright brothers' first flight, page 1 of the US Constitution and a 3-second clip of a rolling ball, with d1-2B's answers, an aircraft 99.8%, a law or charter 98.5%, a ball rolls 98.7%" src="docs/assets/cli-media-light.png" width="680">
  </picture>
</p>

### SDKs and HTTP

In your own Python process, `ippon.Decider` runs any model directly via `.decide()`, `.systemone()`, or `.sqwish()`.
From another process, language, or the [Sqwish Labs SDK](https://docs.sqwish.ai/guides/sdks), `ippon serve` answers the
same decide API over HTTP at `POST /v1/decide`.

```sh
ippon serve kettei-core:q8 --port 8000
curl -s http://127.0.0.1:8000/v1/decide -H 'Content-Type: application/json' -d '{
  "context": "I was charged twice and the app crashes when I open my invoices.",
  "decisions": [{"id": "refund", "question": "Should this customer get a refund?", "kind": "binary"}]
}'
```

Kettei Core and Dot read the prompts the SDK writes token for token, and every other model ippon runs answers the same
request. ippon also serves these other decision APIs.

- [TypeSafe's System One](https://docs.typesafe.ai/api/system-one) at `POST /v1/systemone`, which TypeSafe's
  [Python SDK](https://github.com/typesafe-ai/typesafe-sdk-python) sends. The SDK adds `/v1/systemone` itself, so
  give it the server's address with no `/v1` (`base_url="http://127.0.0.1:8000"`).
- [Perplexity's Decisions API](https://docs.perplexity.ai/docs/decisions/quickstart) and
  [SGLang](https://docs.sglang.io/docs/supported-models/decision_models) at `POST /v1/decisions`.
- OpenAI's structured outputs at `POST /v1/chat/completions` and `POST /v1/responses`. Give the OpenAI SDK the
  server's address with `/v1` (`base_url="http://127.0.0.1:8000/v1"`), and its `parse` fills a Pydantic model whose
  fields are booleans, enums, or integers with a minimum and a maximum. Each field's description is its question.
- llama.cpp's model list at `GET /models`, so Pi's built-in llama.cpp provider finds ippon's models, and its `/llama`
  command loads and unloads them. Pi, OpenCode and Hermes plugins can ask them [from their own scripts and
  plugins](docs/agents.md#agents-that-call-decision-models-themselves).

### Answers you can trust

ippon checks every model it supports against its creator's own code. It runs a fixed set of requests and compares
each probability with the creator's, within a tolerance published for each model. A near tie can change the top
answer and still pass. Two probabilities inside the tolerance can also fall on opposite sides of your app's cutoff,
for example when it blocks a command at 85%.

Before you rely on a cutoff, see how closely each build matches the creator's probabilities in
[Accuracy](docs/accuracy.md). Then test your threshold on your own examples. `ippon verify MODEL` repeats the creator
check on your Mac. `ippon eval examples.jsonl --model MODEL` scores the model on your labelled examples. It then picks a
threshold for each yes/no question and checks it on examples held out from that choice. If a build is past its
tolerance, [Models](docs/models.md) marks it and gives the reason.

## Models

Models appear in groups by what they read, and each group lists the newest models first. Use `ippon recommend` to see
which models fit your Mac. Filter by input with `ippon recommend images`, `ippon recommend videos` or
`ippon recommend audio`. Run `ippon pull NAME` to download the starred build in `ippon pull --list`. The table shows
its inputs and download size, including the base model for Kev.

<!-- builds: scripts/models_table.py -->
#### Text only

| Model | Pull | Inputs | Creator | Parameters | Download | Licence |
|---|---|---|---|---:|---:|---|
| [Nemotron 3.5 Decision 8B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) | `nemotron` | text | NVIDIA | 8B | 17.0 GB | OpenMDW-1.1 |
| [Strands-Decider-E2B](https://huggingface.co/StrandsAgents/strands-decider-E2B-gemma4-v2-2611) | `strands-e2b` | text | StrandsAgents | 2B active | 10.3 GB (3.8 GB resident) | Apache-2.0 |
| [Strands-Decider-E4B](https://huggingface.co/StrandsAgents/strands-decider-E4B-gemma4-v2-2611) | `strands-e4b` | text | StrandsAgents | 4B active | 16.0 GB (8.0 GB resident) | Apache-2.0 |
| [Strands-Decider-12B](https://huggingface.co/StrandsAgents/strands-decider-12B-gemma4-v2-2611) | `strands-12b` | text | StrandsAgents | 12B | 23.9 GB (21.8 GB resident) | Apache-2.0 |
| [GLiDE 2B](https://huggingface.co/fastino/GLiDE-2B) | `glide-2b` | text | Fastino | 2B | 3.8 GB | Fastino Community License |
| [GLiDE 9B](https://huggingface.co/fastino/GLiDE-9B) | `glide-9b` | text | Fastino | 9B | 15.9 GB | Fastino Community License |
| [Jeff-1.1-Medium](https://huggingface.co/jgeuter/Jeff-1.1-Medium) | `jeff` | text | Jonathan Geuter | 12B | 25.4 GB | CC BY-NC 4.0 |
| [Jeff-1.1-Qwen-4B](https://huggingface.co/jgeuter/Jeff-1.1-Qwen-4B) | `jeff-qwen-4b` | text | Jonathan Geuter | 4B | 9.1 GB | CC BY-NC 4.0 |
| [Kettei Core](https://huggingface.co/Sqwish/Kettei-Core) | `kettei-core` | text | Sqwish Labs | 3.7B | 10.1 GB (7.6 GB resident) | Kettei Community Model License 1.0 |
| [Kettei Dot](https://huggingface.co/Sqwish/Kettei-Dot) | `kettei-dot` | text | Sqwish Labs | 0.9B | 2.2 GB (1.8 GB resident) | Kettei Community Model License 1.0 |
| [AutoTrust-Decider-Mini-9B](https://huggingface.co/autotrust/AutoTrust-Decider-Mini-9B) | `autotrust-mini-9b` | text | AutoTrust | 9B | 18.1 GB | Apache-2.0 |
| [Kev 4B](https://huggingface.co/jaredpalmer/kev-4b) | `kev-4b` | text | Jared Palmer | 4B | 9.5 GB | Apache-2.0 |

#### Text and images

| Model | Pull | Inputs | Creator | Parameters | Download | Licence |
|---|---|---|---|---:|---:|---|
| [pplx-decider flash v1.3](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3) | `pplx-flash` | text, images | Perplexity | 4B | 9.6 GB | Apache-2.0 |
| [elephant-1](https://huggingface.co/baselabs/elephant-1) | `elephant` | text, images | Base Labs | 9B | 18.8 GB | MIT |
| [Torchcast Decision 4B](https://huggingface.co/torchcast-ai/torchcast-decision-4b) | `torchcast` | text, images | Torchcast AI | 4B | 10.4 GB | Apache-2.0 |
| [H2O-Lightning-4B](https://huggingface.co/h2oai/h2o-lightning-4b) | `h2o` | text, images | H2O.ai | 4B | 9.3 GB | Apache-2.0 |

#### Text, images and video

| Model | Pull | Inputs | Creator | Parameters | Download | Licence |
|---|---|---|---|---:|---:|---|
| [MOBIUS-1 Flash](https://huggingface.co/vllm-sr/mobius-1-flash) | `mobius-1-flash` | text, images, video | vllm-sr | 9B | 17.7 GB (15.8 GB resident) | Apache-2.0 |
| [d3.1-nano](https://huggingface.co/vllm-sr/d3.1-nano) | `d3.1-nano` | text, images, video | vllm-sr | 2B | 4.4 GB | Apache-2.0 |
| [d1-2B](https://huggingface.co/LiquidAI/d1-2B) | `d1-2b` | text, images, video | Liquid AI | 2B | 3.8 GB | LFM Open License v1.0 |
| [d3-mini](https://huggingface.co/vllm-sr/d3-mini) | `d3-mini` | text, images, video | vllm-sr | 4B | 9.1 GB | Apache-2.0 |
| [Clef-Flash](https://huggingface.co/Cloudflare/clef-flash) | `clef-flash` | text, images, video | Cloudflare | 9B | 10.7 GB (8-bit) | Apache-2.0 |

#### Text, images, video and audio

| Model | Pull | Inputs | Creator | Parameters | Download | Licence |
|---|---|---|---|---:|---:|---|
| [d1-Omni-2B](https://huggingface.co/LiquidAI/d1-Omni-2B) | `d1-omni-2b` | text, images, audio, video | Liquid AI | 2B | 4.3 GB | LFM Open License v1.0 |
<!-- /builds -->

Every model answers yes or no, choice and score questions. d1-2B, d1-Omni-2B and MOBIUS-1 Flash also answer
[typed questions](src/ippon/skills/ippon/references/requests.md#typed-questions). MOBIUS-1 Flash can select
multiple options in a set and supports extract, span, verify, relation, box and track questions.

Use `:q8` or `:q4` to request fewer bits. These tags take the creator's own build when available.
You can also load a folder, a GGUF file or an `ollama://TAG`.

`mobius-1-flash:q8` pulls vllm-sr's [FP8 build](https://huggingface.co/vllm-sr/mobius-1-flash-FP8), 10.8 GB, and
`mobius-1-flash:q4` pulls its [INT4 build](https://huggingface.co/vllm-sr/mobius-1-flash-INT4), 7.8 GB. `d1-2b:q8` pulls
Liquid's [Q8_0 file](https://huggingface.co/LiquidAI/d1-2B-GGUF), 2.0 GB with the image encoder. ippon runs a creator's
build as the creator publishes it, and the [accuracy results](docs/accuracy.md#creators-quantized-builds) show how far
each one moves from the full model. ippon runs models at full precision or 8-bit unless you ask for fewer bits. When
ippon quantizes a model itself, it warns how far the model drifts from its creator's answers
([formats](docs/formats.md)). Weights keep their creators' licences, and Jeff's do not allow commercial use.
[Models](docs/models.md) lists every build and what was checked of it.

Our largest models, Kettei Chub and Kettei Fat, run on [console.sqwish.ai](https://console.sqwish.ai/?from=ippon),
where Kettei Fat leads every listed decision model on the public Decision Index and JevBench.

### Fine-tune Kettei on your own data

When a model gets your own cases wrong, [console.sqwish.ai](https://console.sqwish.ai/?from=ippon) can train a Kettei
model on your labelled examples. A new model is used only if it shows no regressions against the model it started
from, on examples held out from training. When you label more examples, you train the next model from the last one.
Only your organisation can call your models. They run in Sqwish's cloud, not on your Mac, and you call them through
the [Sqwish Labs SDK](https://docs.sqwish.ai/guides/sdks) or the OneHot API
([fine-tuning guide](https://docs.sqwish.ai/guides/fine-tuning)).
To find the cases a model gets wrong, label a few dozen real ones and run `ippon eval` on them
([evaluating](docs/evaluating.md#measure-it-on-your-examples)).

## Speed ⚡

Each model has one chart, in the section for the inputs it was timed on. Open a model to see ippon beside every
runtime that runs the same build, each in its own server and answering the same requests. Beside each model's
name is ippon's time for a typical call, about 500 tokens with 3 questions, and how much faster that is than the
model's other runtimes.
[Benchmarks](docs/benchmarks.md) has the method and the raw results.

### Text only

Per-model timings for typical calls, repeated contexts, growing agent conversations (see the 41-turn recording under
[Highlights](#highlights)), and 16 concurrent clients.

<!-- text charts: benchmarks/kit/summarize.py --readme -->

| Model | Typical call | Same context again | Context grown | 16 clients at once |
|---|---:|---:|---:|---:|
| Kettei Core | 183 ms | 44 ms | 48 ms | 12.0 req/s |
| Kettei Dot | 51 ms | 14 ms | 16 ms | 46.4 req/s |

<details>
<summary><b>Nemotron 3.5 Decision 8B</b> ~1,066 ms, 2.7x faster than llama.cpp and 23% faster than NVIDIA's server</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-nemotron-3-5-decision-8b-dark.svg">
  <img alt="Nemotron 3.5 Decision 8B: ippon beside NVIDIA's server and llama.cpp on the same builds, for typical call, same context again, context grown and 16 clients at once" src="docs/assets/readme-nemotron-3-5-decision-8b-light.svg" width="830">
</picture>

Every workload, and the model's own throughput mode, as ippon's speed-up over each runtime.

<img alt="Nemotron 3.5 Decision 8B: how much faster ippon is than llama.cpp and NVIDIA's server, in the default and throughput modes, for every workload" src="docs/assets/readme-nemotron-3-5-decision-8b-all.svg" width="830">

</details>

<details>
<summary><b>Strands-Decider-E2B</b> ~75 ms, 2.9x faster than AWS Strands' server</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-strands-decider-e2b-dark.svg">
  <img alt="Strands-Decider-E2B: ippon beside AWS Strands' server on the same builds, for typical call, same context again, context grown and 16 clients at once" src="docs/assets/readme-strands-decider-e2b-light.svg" width="830">
</picture>

</details>

<details>
<summary><b>Strands-Decider-E4B</b> ~191 ms, 2x faster than AWS Strands' server</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-strands-decider-e4b-dark.svg">
  <img alt="Strands-Decider-E4B: ippon beside AWS Strands' server on the same builds, for typical call, same context again, context grown and 16 clients at once" src="docs/assets/readme-strands-decider-e4b-light.svg" width="830">
</picture>

</details>

<details>
<summary><b>Strands-Decider-12B</b> ~677 ms, 34% faster than AWS Strands' server</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-strands-decider-12b-dark.svg">
  <img alt="Strands-Decider-12B: ippon beside AWS Strands' server on the same builds, for typical call, same context again and 16 clients at once" src="docs/assets/readme-strands-decider-12b-light.svg" width="830">
</picture>

On the 48 GB Apple M5 Pro, with a growing context, AWS Strands' server returned errors on 2 of its 20 requests, while ippon answered every request.

</details>

<details>
<summary><b>GLiDE 2B</b> ~199 ms, 7x faster than Fastino's server</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-glide-2b-dark.svg">
  <img alt="GLiDE 2B: ippon beside Fastino's server on the same builds, for typical call, same context again, context grown and 16 clients at once" src="docs/assets/readme-glide-2b-light.svg" width="830">
</picture>

</details>

<details>
<summary><b>GLiDE 9B</b> ~1,255 ms, 4.8x faster than Fastino's server</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-glide-9b-dark.svg">
  <img alt="GLiDE 9B: ippon beside Fastino's server on the same builds, for typical call, same context again, context grown and 16 clients at once" src="docs/assets/readme-glide-9b-light.svg" width="830">
</picture>

</details>

<details>
<summary><b>Jeff-1.1-Medium</b> ~1,615 ms, 69% faster than Jonathan Geuter's server</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-jeff-1-1-medium-dark.svg">
  <img alt="Jeff-1.1-Medium: ippon beside Jonathan Geuter's server on the same builds, for typical call, same context again, context grown and 16 clients at once" src="docs/assets/readme-jeff-1-1-medium-light.svg" width="830">
</picture>

</details>

<details>
<summary><b>Jeff-1.1-Qwen-4B</b> ~549 ms, 7.4x faster than Jonathan Geuter's server</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-jeff-1-1-qwen-4b-dark.svg">
  <img alt="Jeff-1.1-Qwen-4B: ippon beside Jonathan Geuter's server on the same builds, for typical call, same context again, context grown and 16 clients at once" src="docs/assets/readme-jeff-1-1-qwen-4b-light.svg" width="830">
</picture>

</details>

<details>
<summary><b>Kev-4B</b> ~187 ms, 58% faster than Ollama and 44% faster than Jared Palmer's server</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-kev-4b-dark.svg">
  <img alt="Kev-4B: ippon beside Jared Palmer's server and Ollama on the same builds, for typical call, same context again, context grown and 16 clients at once" src="docs/assets/readme-kev-4b-light.svg" width="830">
</picture>

</details>

<details>
<summary><b>elephant-1</b> ~412 ms, 5x faster than Base Labs' runtime</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-elephant-1-dark.svg">
  <img alt="elephant-1: ippon beside Base Labs' runtime on the same builds, for typical call, same context again, context grown and 16 clients at once" src="docs/assets/readme-elephant-1-light.svg" width="830">
</picture>

</details>

<details>
<summary><b>Clef-Flash 9B</b> ~437 ms, 2x faster than Cloudflare's code, 50% faster than llama.cpp, 20% faster than oMLX and 3% faster than Ollama</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-clef-flash-9b-dark.svg">
  <img alt="Clef-Flash 9B: ippon beside Cloudflare's code, Ollama, llama.cpp and oMLX on the same builds, for typical call, same context again, context grown and 16 clients at once" src="docs/assets/readme-clef-flash-9b-light.svg" width="830">
</picture>

With 16 clients at once, llama.cpp's median wait is lower than ippon's, at 759 ms against 3,986 ms. It answers some clients at once and makes others wait, so its 90th-percentile wait is 33,003 ms against ippon's 4,192 ms. It answers 2.64 requests per second, and ippon answers 4.00.

</details>
<!-- /text charts -->

### Both text and images

When a request sends the images of the request before it plus one more, ippon reads only the new image. On a 4B
vision decision model, each request stays near 450 ms however many images came before. On the same file, llama.cpp
reads every image again, takes 5 s by the eighth image and refuses a ninth
([the round](benchmarks/results/m5pro-2026-11-17-pictures)).

A model that reads images both ways, such as d1-2B or d1-Omni-2B, must read the earlier images again, but ippon still
keeps the encoding of each image. With 8 images, the model answers in 820 to 910 ms on ippon. Ollama takes 1.5 s on
its own MLX build, and llama.cpp takes 2.1 s on the same Q8_0 file. On d3-mini, oMLX takes 3.6 s and ippon takes
2.2 s on the same checkpoint. From the sixth image, Ollama's d3 runner stopped instead of answering or refusing the
request ([the round](benchmarks/results/m5pro-2026-11-18-pictures),
[oMLX's](benchmarks/results/m5pro-2026-11-18-pictures-omlx)).

<!-- text-images charts: benchmarks/kit/summarize.py --readme -->
<details>
<summary><b>pplx-decider flash v1.3</b> ~507 ms, 7.6x faster than Perplexity's package</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-pplx-decider-flash-v1-3-dark.svg">
  <img alt="pplx-decider flash v1.3: ippon beside Perplexity's package on the same builds, for typical call, same context again, context grown, an image, growing images and same image again" src="docs/assets/readme-pplx-decider-flash-v1-3-light.svg" width="830">
</picture>

These timings use the full BF16 checkpoint. Perplexity publishes no GGUF or MLX build of flash v1.3, so its own package is the other runtime.

</details>

<details>
<summary><b>Torchcast Decision 4B</b> ~488 ms, 2.9x faster than Torchcast's server</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-torchcast-decision-4b-dark.svg">
  <img alt="Torchcast Decision 4B: ippon beside Torchcast's server on the same builds, for typical call, same context again, context grown, 16 clients at once, an image and same image again" src="docs/assets/readme-torchcast-decision-4b-light.svg" width="830">
</picture>

</details>

<details>
<summary><b>H2O-Lightning-4B</b> ~229 ms, 89% faster than llama.cpp</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-h2o-lightning-4b-dark.svg">
  <img alt="H2O-Lightning-4B: ippon beside llama.cpp on the same builds, for typical call, same context again, context grown, 16 clients at once, an image, growing images and same image again" src="docs/assets/readme-h2o-lightning-4b-light.svg" width="830">
</picture>

</details>
<!-- /text-images charts -->

### Text, images and video

Each model is timed beside its creator's own code and every other runtime that reads its video, with 3 questions
about a new 4-second 720p clip ([the round](benchmarks/results/m5pro-2026-11-18-video),
[oMLX and llama.cpp](benchmarks/results/m5pro-2026-11-19-video-rivals)). oMLX reads video for d3, llama.cpp reads it
for d1, and Ollama refuses video for every decision model. vllm-sr's server runs MOBIUS-1 Flash on a Mac's CPU only,
so ippon times each of its builds alone ([the round](benchmarks/results/m5pro-2026-12-29-mobius)). MOBIUS-1 Flash
reads the questions before the context, as vllm-sr's code gives them, so a new question about the same context reads
the context again.

<!-- text-images-video charts: benchmarks/kit/summarize.py --readme -->

| Model | Typical call | Same context again | Context grown | 16 clients at once | An image | A video | Same image again | Same video again |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MOBIUS-1 Flash, BF16 | 588 ms | 986 ms | 1,444 ms | 2.73 req/s | 2,063 ms | 1,811 ms | 1,324 ms | 1,358 ms |
| MOBIUS-1 Flash, FP8 | 656 ms | 1,067 ms | 1,585 ms | 2.82 req/s | 2,317 ms | 2,023 ms | 1,515 ms | 1,536 ms |
| MOBIUS-1 Flash, INT4 | 579 ms | 932 ms | 1,417 ms | 3.14 req/s | 2,115 ms | 1,846 ms | 1,340 ms | 1,379 ms |

| MOBIUS-1 Flash extension | One question | BF16 | FP8 | INT4 |
|---|---|---:|---:|---:|
| Extract | a value from ~1,000 tokens | 1,355 ms | 1,417 ms | 1,312 ms |
| Span | names marked in ~1,000 tokens | 1,396 ms | 1,500 ms | 1,362 ms |
| Verify | an answer checked against ~1,000 tokens | 1,144 ms | 1,359 ms | 1,101 ms |
| Relation | how two names in ~1,000 tokens connect | 1,884 ms | 1,982 ms | 1,782 ms |
| Box | a thing boxed in a 1024×768 image | 2,051 ms | 2,236 ms | 2,001 ms |
| Track | a thing followed through a 4-second 1280×720 video, a box a second | 1,635 ms | 1,624 ms | 1,563 ms |

<details>
<summary><b>d3.1-nano</b> ~92 ms, 7.3x faster than vllm-sr's server</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-d3-1-nano-dark.svg">
  <img alt="d3.1-nano: ippon beside vllm-sr's server on the same builds, for typical call, same context again, context grown, 16 clients at once, an image, a video, same image again and same video again" src="docs/assets/readme-d3-1-nano-light.svg" width="830">
</picture>

</details>

<details>
<summary><b>d1-2B</b> ~67 ms, 4.3x faster than llama.cpp, 79% faster than Liquid's code and up to 21% faster than Ollama</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-d1-2b-dark.svg">
  <img alt="d1-2B: ippon beside Liquid's code, Ollama and llama.cpp on the same builds, for typical call, same context again, context grown, 16 clients at once, an image, a video, growing images, same image again and same video again" src="docs/assets/readme-d1-2b-light.svg" width="830">
</picture>

With 16 clients at once, llama.cpp's median wait is lower than ippon's, at 121 ms against 515 ms. It answers some clients at once and makes others wait, so its 90th-percentile wait is 5,278 ms against ippon's 518 ms. It answers 16.5 requests per second, and ippon answers 31.0.

</details>

<details>
<summary><b>d3-mini</b> ~513 ms, 7.6x faster than vllm-sr's server, 44% faster than Ollama and 18% faster than oMLX</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-d3-mini-dark.svg">
  <img alt="d3-mini: ippon beside Ollama, oMLX and vllm-sr's server on the same builds, for typical call, same context again, context grown, 16 clients at once, an image, a video, growing images, same image again and same video again" src="docs/assets/readme-d3-mini-light.svg" width="830">
</picture>

On the 48 GB Apple M5 Pro, with growing images, Ollama returned errors on 5 of its 7 requests, while ippon answered every request.

</details>
<!-- /text-images-video charts -->

### Text, images, video and audio

A question about 10 seconds of audio takes d1-Omni-2B 39 ms on ippon. It takes 70 ms in Liquid's code on the same
checkpoint and 76 ms on llama.cpp with the same Q8_0 file.

<!-- text-images-video-audio charts: benchmarks/kit/summarize.py --readme -->
<details>
<summary><b>d1-Omni-2B</b> ~67 ms, 4.4x faster than llama.cpp, 71% faster than Liquid's code and up to 19% faster than Ollama</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-d1-omni-2b-dark.svg">
  <img alt="d1-Omni-2B: ippon beside Liquid's code, Ollama and llama.cpp on the same builds, for typical call, same context again, context grown, 16 clients at once, an image, a video, an audio clip, growing images, same image again and same video again" src="docs/assets/readme-d1-omni-2b-light.svg" width="830">
</picture>

With 16 clients at once, llama.cpp's median wait is lower than ippon's, at 122 ms against 513 ms. It answers some clients at once and makes others wait, so its 90th-percentile wait is 5,286 ms against ippon's 517 ms. It answers 16.5 requests per second, and ippon answers 31.2.

</details>
<!-- /text-images-video-audio charts -->

## Memory

A decision model runs beside your agent, its editor and a browser full of tabs. On the same builds, Ollama needs 80%
more memory than ippon at its peak while answering. oMLX, which runs the same MLX checkpoints as ippon, needs 10% more.
ippon's peak includes the contexts it keeps to answer the next call sooner.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-memory-dark.svg">
  <img alt="On average, the most memory used while answering, relative to ippon on the same builds. Ollama needs 80% more" src="docs/assets/readme-memory-light.svg" width="830">
</picture>

Ollama's bar averages its highest memory on each build it shares with ippon, over the typical, repeat, grow,
16-client and image-again workloads ([details](docs/benchmarks.md#memory-beside-other-runtimes)).

## Getting help

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/cli-help-dark.png">
    <img alt="ippon --help lists every command with one line on what it does, and 3 to start with, ippon setup, ippon claude and ippon start" src="docs/assets/cli-help-light.png" width="760">
  </picture>
</p>

- `ippon --help` lists the main commands, and `ippon COMMAND --help` explains one and ends with examples.
- `ippon doctor` checks your Mac's setup and says what stands between it and full speed.
- `ippon skills` teaches your agent to use ippon.
- To report a bug or ask for a model, [open an issue](https://github.com/sqwishai/ippon/issues/new/choose).
- Report security problems as [SECURITY.md](SECURITY.md) describes, never in a public issue.

## Documentation

- [Examples](examples/) - a quick start, an agent loop that re-sends its conversation, a client of `ippon serve`
  over HTTP, and images and a video in one script.
- [Choosing and evaluating](docs/evaluating.md) - pick a model and measure it on your own examples.
- [Models](docs/models.md) - every build, what it reads and what was checked of it.
- [Agents](docs/agents.md) - MCP, the shared server and the errors an agent can get.
- [Accuracy](docs/accuracy.md) - the references, the tolerances and every result.
- [Benchmarks](docs/benchmarks.md) - how each timing was taken, with the raw results.
- [Architecture](docs/architecture.md) - the command line, HTTP and Python reference, and how a request runs.
- [Kernels](docs/kernels.md) and [Packed formats](docs/formats.md) - what runs on your Mac's GPU, and the files it reads.
- [Bring your own](docs/bring-your-own.md) and [Adding a model](docs/adding-a-model.md) - run another model.
- [Model creators](docs/creators.md) - your model on Macs the day you publish it, and the badge for its model card.
- [Errors](docs/errors.md) - exit codes, HTTP statuses and what to retry.
- [Contributing](CONTRIBUTING.md) - prepare, check and measure a change.

ippon is licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for attribution and [SECURITY.md](SECURITY.md) to report a
vulnerability. Model weights keep their creators' licences and are downloaded separately. When you download or run a
model with ippon, you accept its licence.

<br>

<p align="center">
  <a href="https://sqwish.ai">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/sqwish-labs-dark.png">
      <img alt="Made by Sqwish Labs" src="assets/sqwish-labs-light.png" width="212">
    </picture>
  </a>
</p>
