"""H2O-Lightning-4B reference answers, from v2.0 on, from the creator's own shim with a stand-in for its vLLM engine,
never inside ippon.

    VENV=path/to/an/environment/with/the/shim's/pins
    $VENV/bin/python -I make_reference.py --model <the checkpoint at its revision, with its .py files> \\
        --requests references/h2o/requests.json --out h2o-lightning-4b-v2.json.gz \\
        --repo h2oai/h2o-lightning-4b --revision 16910602afefc1ac381cc2a2e6f4fd51856b8ac4 \\
        [--mode aa|decision_index|jevbench] [--media DIR] [--tokens-only] [--bf16] \\
        [--package DIR --package-from h2oai/h2o-lightning-4b-gguf@<revision>]

Image requests (../requests/media-h2o.json) take --media ../media/images, the folder their file names are in.

The environment has the shim's engine pins (h2o_lightning_shim.py ENGINE): torch 2.14.0, torchvision 0.29.0,
transformers 5.19.0, tokenizers 0.23.3, and pillow and numpy. The reference runs on the CPU in fp32 (about 18 GB of
weights); --bf16 then reads again in bf16 on the Mac's GPU (--bf16-device, MPS), the output rows kept in fp32, for
the bound.

What runs:

- The shim itself, unmodified, loaded by path from the checkpoint folder with its sha256-pinned siblings (the
  calibration head among them). Each request goes through `Shim.decide(body)` of the mode's own contract, built as
  serve.sh builds it (`mode_env`), with no other SHIM_* or LIGHTNING_* setting but the yes/no commit floor off: the
  probabilities recorded are before the floor, as ippon compares them (the floor jumps at 0.5), and the served
  answers are the shim's own `commit_floor_last` at the mode's floor on them, which is all the floor changes. So the
  prompts, the state cut, the temperatures, the calibration head, the re-reads, the "I don't know" rule and the usage
  are all the shim's own.
- `Engine` stands in for the vLLM the shim talks to, the h2oai/vllm build serve.sh runs (the methods of
  h2o_lightning_shim.VLLM the shim calls):
  - its tokenizer: AutoTokenizer on <model>/tokenizer, as serve.sh passes --tokenizer (TokenizersBackend: the
    tokenizer.json as written), for /tokenize, /detokenize and the chat;
  - a read: Qwen3_5ForConditionalGeneration in fp32, the chat rendered by the checkpoint's template with the
    generation prompt and thinking off, each image pad expanded to its image's rows; the logits at the last prompt
    position are the final hidden state times the tied output matrix in fp32 (serve.sh's head_dtype float32). Under
    the shim's letter mask the options' log-probabilities are the log-softmax over their labels, which the shim's own
    `letter_logprobs` floors; a wide read's come from the whole vocabulary through `wide_logprobs`;
  - a two-way read: the full-attention layers' mask keeps every key, the Gated DeltaNet layers stay causal;
  - a read of 26 options or fewer also returns the residual stream entering layers 10, 16, 21 and 26 (each decoder
    layer's input, by a forward pre-hook) at the last prompt position, in fp16, as the engine's VLLM_H2O_RESIDUAL_*
    capture does;
  - images: decoded as the h2oai/vllm build loads them (an EXIF turn, transparency composited on white), resized by
    the checkpoint's image processor within 65,536 pixels and the read's max_pixels (1,638,400; an image re-read's
    3,276,800).

The shim checks this stand-in before its first answer: the chat rendering, its 255-label wide read, the two-way
flag's separation (0.01 at least) and the residual capture. A failed check stops the run.

The GGUF build (h2oai/h2o-lightning-4b-gguf) takes --package, its repository's package/ folder at the revision
--package-from names (recorded as maker.package): the shim and serve_config.json come from there and the weights from
--model (the GGUF's source release, whose weights, config and
tokenizer are those of --model). The shim is then run as the package's launcher runs it (h2o_lightning_llamacpp.py
`main`): its `llama_profiles` (the long-context modes' state cap 32,000, no image re-read) and its LlamaShim (an
image counted as 1,602 tokens) and LlamaContract (no head), with this stand-in in place of llama-server. The stand-in
then reads one way (serve_config.json's attention_mode), reports the llamacpp block's 40,960-token context, and the
launcher checks the tokenizer against its pinned probes (tokenizer_contract.json). Images are still read by the
checkpoint's image processor, where llama.cpp resizes them its own way. The launcher takes 4 images a request unless
its operator sets MAX_IMAGES (1 to 16); ippon reads as many as the context holds, so --max-images 8 (the full build's
number) lets the request of 5 images be compared.

Recorded for each request, in the mode's contract:

- its first read's prompt token ids per question (images expanded), and the re-reads' (`reread_prompts`);
- each question's probabilities in the request's option order (a noul as true, false; a choice in the request's
  order; a score in level order), before the yes/no floor: the shim's final answer otherwise (the head, the
  re-reads and the "I don't know" rule applied);
- the shim's served answers, its usage (input_tokens counts the shared head once) and its effort report.

A choice given as a list of labels, which the shim refuses (it takes a map), is asked as the map of those labels
without descriptions, as ippon reads it. A request the shim refuses is recorded with its status (400 or 422) and
detail. --tokens-only loads no weights and records only the prompts and token counts: every label alike, so every
question the mode reads again when unsure is read again, and its re-read prompt recorded too.
"""

from __future__ import annotations

import argparse
import base64
import copy
import gzip
import hashlib
import importlib.util
import io
import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from runpy import run_path
from typing import Any

# Load just the stdlib serializer without importing ippon or changing runtime module discovery.
dumps = run_path(str(Path(__file__).resolve().parents[2] / "src/ippon/_portable.py"))["dumps"]
MAX_MODEL_LEN = 131072  # serve.sh's MAX_LEN
LAYERS = (10, 16, 21, 26)  # the engine's residual capture (serve.sh: VLLM_H2O_RESIDUAL_LAYERS)
MIN_BOUND = 0.01


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_environment() -> None:
    """The shim reads SHIM_* and LIGHTNING_* settings from the environment, some at import: none may leak in."""
    for key in [k for k in os.environ if k.startswith(("SHIM_", "LIGHTNING_"))]:
        del os.environ[key]
    os.environ["SHIM_QUESTION_THREADS"] = "1"  # one model behind the stand-in: reads one at a time, in order
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def load_module(root: Path, name: str) -> Any:
    """<root>/<name>.py by path, as the module `name` (its siblings are found beside it and checked by sha256)."""
    spec = importlib.util.spec_from_file_location(name, root / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def two_way_mask(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, Any]:
    """A flagged (two-way) read: the full-attention layers see every key of the prompt, with no causal mask, and the
    linear-attention (Gated DeltaNet) layers stay causal (no padding mask: one unpadded sequence)."""
    import torch

    if args or kwargs.get("past_key_values") is not None:
        raise RuntimeError("the two-way mask expects keyword inputs and no cache")
    x = kwargs.get("inputs_embeds")
    x = kwargs["input_ids"] if x is None else x
    keys = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)[:, None, None, :]
    kwargs["attention_mask"] = {"full_attention": keys, "linear_attention": None}
    return args, kwargs


class Engine:
    """The vLLM 0.30 server serve.sh starts, as the shim calls it (the methods of h2o_lightning_shim.VLLM it uses),
    on transformers in fp32 on the CPU. Every read is recorded in `reads`."""

    def __init__(self, shim: Any, root: Path, served: str, weights: bool, context: int = MAX_MODEL_LEN):
        import torch
        from transformers import AutoTokenizer

        self.maker, self.torch = shim, torch
        self.base, self.model_name = "transformers stand-in", served  # VLLM.base, quoted in the shim's messages
        self.root, self.served, self.context = root, served, context
        # serve.sh: vllm --tokenizer <model>/tokenizer
        self.tok = AutoTokenizer.from_pretrained(str(root / "tokenizer"))
        self.letter_ids = [self.tokenize(letter) for letter in shim.LETTERS]  # the letter mask's tokens, one each
        if any(len(ids) != 1 for ids in self.letter_ids):
            raise SystemExit("an option letter is not one token")
        config = json.loads((root / "config.json").read_text())
        self.image_token = int(config["image_token_id"])
        pre = json.loads((root / "preprocessor_config.json").read_text())
        self.min_pixels = int(pre["size"]["shortest_edge"])  # 65,536
        self.merge = int(pre["merge_size"])
        self.processors: dict[int, Any] = {}
        self.lock = threading.Lock()
        self.model: Any = None
        self.device = torch.device("cpu")
        self.head: Any = None  # the output rows the logits are read with, fp32
        self.reads: list[dict[str, Any]] = []
        if weights:
            self.load()

    @property
    def model_id(self) -> str:
        return self.served

    def load(self) -> None:
        from transformers import Qwen3_5ForConditionalGeneration

        torch = self.torch
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(self.root), dtype=torch.float32, attn_implementation="sdpa"
        )  # on the CPU (no device_map, CUDA hidden)
        model.eval()
        text = model.model.language_model
        if model.lm_head.weight.data_ptr() != text.embed_tokens.weight.data_ptr():
            raise SystemExit("expected the output matrix tied to the input embedding (tie_word_embeddings)")
        self.model, self.head = model, model.lm_head.weight

    def bf16(self, device: str) -> None:
        """The backbone and vision tower in bf16 on `device`, the output rows kept in fp32 on the CPU: vLLM's bf16
        weights with config.json's head_dtype float32 (the bf16 checkpoint's rows, upcast exactly)."""
        torch = self.torch
        self.head = self.head.detach().clone()
        self.model.to(device=device, dtype=torch.bfloat16)
        self.device = torch.device(device)

    # -- the vLLM endpoints the shim calls --------------------------------------------------------------------------
    def call(self, method: str, path: str, body: Any = None) -> tuple[int, Any]:
        if method == "GET" and path == "/v1/models":
            return 200, {"object": "list", "data": [{"id": self.served, "max_model_len": self.context}]}
        if method == "POST" and path == "/tokenize" and isinstance(body, dict) and "messages" in body:
            urls = image_urls(body["messages"])
            mp = int((body.get("mm_processor_kwargs") or {}).get("max_pixels") or 0)
            return 200, {"tokens": self.expand(self.tokenize_chat(body["messages"]), self.images(urls, mp)["rows"])}
        raise RuntimeError(f"the stand-in does not serve {method} {path}")

    def letters(self) -> list[int]:
        """The letters' tokens, as the launcher's llama-server engine gives them (`LlamaCpp.letters`)."""
        return [ids[0] for ids in self.letter_ids]

    def tokenize(self, text: str) -> list[int]:
        """vLLM's /tokenize: add_special_tokens false; special-token text is still read as those tokens."""
        return list(self.tok.encode(text, add_special_tokens=False))

    def detokenize(self, ids: list[int]) -> str:
        return str(self.tok.decode(list(ids)))

    def chat_text(self, messages: list[dict[str, Any]]) -> str:
        """The chat as vLLM renders it with the checkpoint's template, the generation prompt and thinking off."""
        return str(
            self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        )

    def tokenize_chat(self, messages: list[dict[str, Any]]) -> list[int]:
        return self.tokenize(self.chat_text(messages))

    def read(self, messages, n, max_pixels=0, item_errors=(), attention_mode=None):
        """(log P(letter) for the n option letters, usage): the shim's letter mask leaves only the n letters, so their
        log-softmax, through the shim's own `letter_logprobs`; the usage with the residual capture."""
        tokens, vision = self.prompt(messages, max_pixels)
        logits, residual = self.forward(tokens, attention_mode, vision, capture=True)
        lp = self.torch.log_softmax(logits[[ids[0] for ids in self.letter_ids[:n]]], dim=-1).tolist()
        out = self.maker.letter_logprobs([(self.maker.LETTERS[i], lp[i]) for i in range(n)], n)
        usage = {"prompt_tokens": len(tokens), "residual_features": residual}
        self.record(tokens, n, attention_mode, max_pixels, vision, out)
        return out, usage

    def read_wide(self, messages, groups, max_pixels=0, item_errors=(), attention_mode=None):
        """(log P(label) for each label group, usage): every label's ids read from the whole vocabulary's
        log-softmax, as vLLM's `logprob_token_ids` returns them, through the shim's own `wide_logprobs`."""
        tokens, vision = self.prompt(messages, max_pixels)
        logits, _ = self.forward(tokens, attention_mode, vision, capture=False)
        full = self.torch.log_softmax(logits, dim=-1)
        lp = {i: float(full[i]) for _, ids in groups for i in ids}
        out = self.maker.wide_logprobs(lp, groups)
        self.record(tokens, len(groups), attention_mode, max_pixels, vision, out)
        return out, {"prompt_tokens": len(tokens)}

    def record(self, tokens: list[int], n: int, flag: Any, max_pixels: int, vision: Any, lp: list[float]) -> None:
        self.reads.append(
            {
                "prompt": tokens,
                "n": n,
                "attention_mode": flag,
                "max_pixels": max_pixels,
                "image_grids": vision["grids"] if vision else None,
                "pixel_values_sha256": vision["pixels"] if vision else None,
                "logprobs": lp,
            }
        )

    # -- the model --------------------------------------------------------------------------------------------------
    def prompt(self, messages: list[dict[str, Any]], max_pixels: int) -> tuple[list[int], Any]:
        urls = image_urls(messages)
        vision = self.images(urls, max_pixels) if urls else None
        tokens = self.tokenize_chat(messages)
        if vision is not None:
            tokens = self.expand(tokens, vision["rows"])
        if len(tokens) > MAX_MODEL_LEN - 1:  # vLLM: the prompt and the one token asked for within --max-model-len
            raise self.maker.Unprocessable(f"over the server's context limit: {len(tokens)} > {MAX_MODEL_LEN - 1}")
        return tokens, vision

    def processor(self, max_pixels: int) -> Any:
        from transformers import AutoImageProcessor

        mp = int(max_pixels)
        if mp not in self.processors:
            self.processors[mp] = AutoImageProcessor.from_pretrained(
                str(self.root), min_pixels=self.min_pixels, max_pixels=mp
            )
        return self.processors[mp]

    def images(self, urls: list[str], max_pixels: int) -> dict[str, Any]:
        if not max_pixels:
            raise RuntimeError("the shim sends a pixel budget with every image read")
        pictures = [vllm_image(base64.b64decode(url.partition(",")[2])) for url in urls]
        out = self.processor(max_pixels)(images=pictures, return_tensors="pt")
        grids = [[int(x) for x in g] for g in out["image_grid_thw"].tolist()]
        return {
            "pixel_values": out["pixel_values"],
            "grid": out["image_grid_thw"],
            "grids": grids,
            "rows": [t * h * w // (self.merge * self.merge) for t, h, w in grids],
            "pixels": hashlib.sha256(out["pixel_values"].float().numpy().astype("<f4").tobytes()).hexdigest(),
        }

    def expand(self, tokens: list[int], rows: list[int]) -> list[int]:
        """Each image token expanded to its image's rows, in order (what the processor does to the prompt)."""
        at = [i for i, t in enumerate(tokens) if t == self.image_token]
        if len(at) != len(rows):
            raise RuntimeError(f"{len(at)} image tokens in the prompt for {len(rows)} images")
        out, last = [], 0
        for i, n in zip(at, rows, strict=True):
            out += tokens[last:i] + [self.image_token] * n
            last = i + 1
        return out + tokens[last:]

    def forward(self, tokens: list[int], attention_mode: Any, vision: Any, capture: bool) -> tuple[Any, Any]:
        """The logits at the last prompt position, fp32, and with `capture` the residual entering LAYERS there."""
        torch = self.torch
        if self.model is None:  # --tokens-only: every label alike, no residual worth reading
            res = {"layers": list(LAYERS), "pooling": ["last"], "dtype": "float16", "dim": 2560}
            zeros = base64.b64encode(bytes(2 * 2560 * len(LAYERS))).decode()
            return torch.zeros(len(self.tok)), dict(res, data=zeros) if capture else None
        taken: dict[int, Any] = {}
        hooks = []
        with self.lock, torch.inference_mode():
            ids = torch.tensor([tokens], dtype=torch.long, device=self.device)
            kwargs: dict[str, Any] = {"input_ids": ids, "use_cache": False}
            if vision is not None:
                kwargs["pixel_values"] = vision["pixel_values"].to(self.device, self.model.dtype)
                kwargs["image_grid_thw"] = vision["grid"].to(self.device)
                kwargs["mm_token_type_ids"] = (ids == self.image_token).to(torch.int32)  # 1 = image, 0 = text
            text = self.model.model.language_model
            if attention_mode == "bidirectional":
                hooks.append(text.register_forward_pre_hook(two_way_mask, with_kwargs=True))
            if capture:
                for layer in LAYERS:

                    def take(module: Any, args: Any, kw: Any, layer: int = layer) -> None:
                        x = args[0] if args else kw["hidden_states"]
                        taken[layer] = x[0, -1].detach().float().cpu()

                    hooks.append(text.layers[layer].register_forward_pre_hook(take, with_kwargs=True))
            try:
                hidden = self.model.model(**kwargs).last_hidden_state[0, -1]  # after the final norm
            finally:
                for hook in hooks:
                    hook.remove()
            logits = self.head.float() @ hidden.float().cpu()
        residual = None
        if capture:
            stacked = torch.stack([taken[layer] for layer in LAYERS]).to(torch.float16).numpy().astype("<f2")
            residual = {
                "layers": list(LAYERS),
                "pooling": ["last"],
                "dtype": "float16",
                "dim": int(stacked.shape[1]),
                "data": base64.b64encode(stacked.tobytes()).decode(),
            }
        return logits, residual


def image_urls(messages: list[dict[str, Any]]) -> list[str]:
    return [
        part["image_url"]["url"]
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if isinstance(part, dict) and part.get("type") == "image_url"
    ]


def vllm_image(raw: bytes) -> Any:
    """An image's bytes as the h2oai/vllm build loads them (ImageMediaIO.load_bytes with image_mode RGB and the white
    default background; normalize_image, rgba_to_rgb and convert_image_mode of vllm/multimodal/image.py)."""
    import contextlib

    from PIL import Image, ImageOps

    image = Image.open(io.BytesIO(raw))
    with contextlib.suppress(Exception):
        image = ImageOps.exif_transpose(image)
    image.load()
    if image.mode == "RGB":
        return image
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in getattr(image, "info", {}):
        return image.convert("RGB")
    if image.mode != "RGBA":
        image = image.convert("RGBA")
    flat = Image.new("RGB", image.size, (255, 255, 255))
    flat.paste(image, mask=image.split()[3])
    return flat


def as_maps(request: dict[str, Any]) -> dict[str, Any]:
    """A choice given as a list of labels asked as the map of those labels without descriptions, as ippon reads it:
    the shim takes a map only."""
    questions = {
        k: dict(q, criteria=dict.fromkeys(str(c) for c in q["criteria"]))
        if isinstance(q, dict) and q.get("type", "choice") == "choice" and isinstance(q.get("criteria"), list)
        else q
        for k, q in (request.get("questions") or {}).items()
    }
    return dict(request, questions=questions)


def with_media(case: dict[str, Any], media: Path | None, maker: Any) -> dict[str, Any]:
    """The request with the media files it names (ippon's media request files: `images` by file name, `media` with
    each one's sha256) as data URIs; a choice's list of labels as a map (`as_maps`)."""
    request = as_maps(copy.deepcopy(case["request"]))
    named = {m["name"]: m["sha256"] for m in case.get("media", [])}
    if not named:
        return request
    if media is None:
        raise SystemExit(f"{case['name']}: --media is needed for its images")
    out = []
    for name in request.get("images", []):
        if name not in named:
            out.append(name)
            continue
        raw = (media / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != named[name]:
            raise SystemExit(f"{media / name}: not the file the request names (sha256)")
        mime = maker.sniff_image(raw) or "image/png"
        out.append(f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}")
    request["images"] = out
    return request


def options(question: dict[str, Any]) -> list[str]:
    """A question's options in ippon's order (Question.options): a noul's true and false, a choice's names, a
    score's levels."""
    kind = question.get("type", "choice")
    if kind == "noul":
        return ["true", "false"]
    if kind == "score":
        return [str(i) for i in range(len(question["criteria"]))]
    return [str(k) for k in question["criteria"]]


def ask(maker: Any, shim: Any, engine: Engine, request: dict[str, Any], floor: float) -> dict[str, Any]:
    """The request through the mode's shim (the floor off), with the handler's tail: what ippon compares (before
    the floor) and what the server returns (the floor on)."""
    engine.reads.clear()
    try:
        out = shim.decide(copy.deepcopy(request))
    except maker.BadRequest as e:
        return {"error": {"status": 400, "detail": str(e)}}
    except maker.Unprocessable as e:
        return {"error": {"status": 422, "detail": str(e)}}
    out["effort_used"].pop("residual_features", None)
    maker.strip_internal(out)
    out["usage"].pop("latency_ms", None)
    served = maker.commit_floor_last(copy.deepcopy(out), floor)
    keys = list(request["questions"])
    first, again = engine.reads[: len(keys)], engine.reads[len(keys) :]
    for q, r in zip(keys, first, strict=True):
        shown = len(shim.c.options(request["questions"][q])[0])
        assert r["n"] == shown, (q, r["n"], shown)
    marked = [q for q in keys if {"reread", "image_reread"} & set(out["answers"][q])]
    assert len(marked) == len(again), (marked, len(again))
    probabilities = {}
    for q in keys:
        a, question = out["answers"][q], request["questions"][q]
        if a["type"] == "noul":
            probabilities[q] = [float(a["noul"]), 1.0 - float(a["noul"])]
        else:
            probabilities[q] = [float(a["probabilities"][name]) for name in options(question)]
    return {
        "keys": keys,
        "prompts": [r["prompt"] for r in first],
        "reread_prompts": {q: r["prompt"] for q, r in zip(marked, again, strict=True)},
        "image_grids": {q: r["image_grids"] for q, r in zip(keys, first, strict=True) if r["image_grids"]},
        "pixel_values_sha256": {
            q: r["pixel_values_sha256"] for q, r in zip(keys, first, strict=True) if r["pixel_values_sha256"]
        },
        "reread_image_grids": {q: r["image_grids"] for q, r in zip(marked, again, strict=True) if r["image_grids"]},
        "probabilities": probabilities,
        "answers": served["answers"],
        "usage": out["usage"],
        "effort_used": out["effort_used"],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, type=Path, help="the h2oai/h2o-lightning-4b checkpoint folder")
    p.add_argument("--requests", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--repo", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--media", type=Path, help="the folder of the media files the requests name")
    p.add_argument("--mode", choices=("aa", "decision_index", "jevbench"), default="aa", help="serve.sh's default: aa")
    p.add_argument("--tokens-only", action="store_true")
    p.add_argument("--bf16", action="store_true", help="read again in bf16, for the bound")
    p.add_argument("--bf16-device", default="mps", help="where the bf16 reading runs (the CPU's bf16 is far slower)")
    p.add_argument("--bound", type=float, default=MIN_BOUND, help="the bound without --bf16")
    p.add_argument("--threads", type=int)
    p.add_argument("--only", nargs="*", help="request names to run")
    p.add_argument("--package", type=Path, help="the GGUF repository's package/ folder, for the GGUF build")
    p.add_argument("--package-from", help="the GGUF repository at the package's revision (repo@revision)")
    p.add_argument("--max-images", type=int, help="the server's MAX_IMAGES (else serve_config.json's)")
    a = p.parse_args()
    if bool(a.package) != bool(a.package_from):
        p.error("--package and --package-from go together")

    root = a.model.expanduser().resolve()
    package = a.package.expanduser().resolve() if a.package else None
    clean_environment()
    maker = load_module(package or root, "h2o_lightning_shim")
    if package is not None:  # as the launcher's main() runs the shim, with this stand-in for llama-server
        launcher = load_module(package, "h2o_lightning_llamacpp")
        launcher.llama_profiles()
        maker.Shim, maker.Contract = launcher.LlamaShim, launcher.LlamaContract
    import torch
    import transformers

    if a.threads:
        torch.set_num_threads(a.threads)
    cfg = json.loads(((package or root) / "serve_config.json").read_text())
    context = int((cfg.get("llamacpp") or {}).get("context") or MAX_MODEL_LEN)
    engine = Engine(maker, root, cfg["model"], not a.tokens_only, context)
    started = {"MAX_IMAGES": str(a.max_images)} if a.max_images else {}  # the server's settings
    served = maker.Contract(cfg, maker.mode_env(a.mode, started, "image" in cfg))  # the mode as serve.sh builds it
    floorless = maker.Contract(cfg, maker.mode_env(a.mode, {**started, "SHIM_NOUL_FLOOR": "0"}, "image" in cfg))
    shim = maker.Shim(floorless, engine, 4096)
    if not a.tokens_only:
        shim.check_backend()
    else:  # the startup checks read the model: without it, the context it would report
        shim.max_model_len, shim.ready = context, True

    cases = json.loads(a.requests.read_text())
    if a.only:
        if missing := set(a.only) - {c["name"] for c in cases}:
            p.error(f"unknown request names: {sorted(missing)}")
        cases = [c for c in cases if c["name"] in a.only]

    out: list[dict[str, Any]] = []
    for case in cases:
        request = with_media(case, a.media, maker)
        t0 = time.time()
        found = ask(maker, shim, engine, request, served.noul_floor)
        entry: dict[str, Any] = {"name": case["name"], "request": case["request"], "mode": a.mode}
        if case.get("media"):
            entry["media"] = case["media"]
        if "error" in found:
            entry["error"] = found["error"]
            print(f"{case['name']}: refused {found['error']['status']} ({found['error']['detail'][:120]})", flush=True)
        else:
            entry.update({k: v for k, v in found.items() if k not in ("probabilities", "answers", "effort_used")})
            entry["input_tokens"] = found["usage"]["input_tokens"]
            if not a.tokens_only:
                entry["probabilities"] = found["probabilities"]
                entry["answers"] = found["answers"]
                entry["effort_used"] = found["effort_used"]
            print(f"{case['name']}: {entry['input_tokens']} tokens, {time.time() - t0:.1f} s", flush=True)
        out.append(entry)

    def write(bound: float, worst: float | None) -> None:
        reference = {
            "schema": "ippon-reference/1",
            "adapter": "h2oai/h2o-lightning",
            "model": {"repo": a.repo, "revision": a.revision},
            "maker": {
                "code": "h2o_lightning_shim.py (Contract by mode_env, Shim.decide, the handler's tail) with a "
                "transformers stand-in for "
                + ("llama-server, as h2o_lightning_llamacpp.py runs it" if package else "vLLM"),
                "shim_sha256": sha256_file((package or root) / "h2o_lightning_shim.py"),
                "serve_config_sha256": sha256_file((package or root) / "serve_config.json"),
                "package": a.package_from,
                "launcher_sha256": sha256_file(package / "h2o_lightning_llamacpp.py") if package else None,
                "calhead_sha256": sha256_file(root / "calhead_4b_yfr.npz") if "calibrators" in cfg else None,
                "mode": a.mode,
                "noul_floor": served.noul_floor,
                "tokenizer": f"AutoTokenizer(<model>/tokenizer): {type(engine.tok).__name__}",
                "transformers": transformers.__version__,
                "torch": torch.__version__,
                "device": "cpu",
                "dtype": "float32",
                "attention_mode": served.attention_mode,
                "max_model_len": context,
                "image_decode": "vLLM b05cc29 ImageMediaIO.load_bytes: EXIF turn, transparency composited on white",
                "image_pixels": {"min": engine.min_pixels, "max": served.max_pixels},
                "max_images": served.max_images,
                "two_way_separation": shim.two_way_separation,
                "bf16_distance": worst,
                "bf16_device": a.bf16_device if a.bf16 else None,
            },
            "bound": bound,
            "tokens_only": a.tokens_only,
            "requests": out,
        }
        if a.media is not None:
            reference["media_format"] = {
                "directory": "references/media/images",
                "decode": reference["maker"]["image_decode"],
                "image_token": engine.image_token,
                "prompts": "the engine's input ids, each image's <|image_pad|> expanded to its rows (ippon's "
                "placeholders, arch/common.media_id, stand where these ids are image_token)",
                "images": "per question, its images' image_grid_thw and the sha256 of their pixel_values rows "
                "(float32, little-endian)",
            }
        data = dumps(reference, ensure_ascii=False, allow_nan=False).encode()
        a.out.write_bytes(gzip.compress(data) if a.out.suffix == ".gz" else data)
        print(f"{len(out)} requests -> {a.out} (mode {a.mode}, bound {bound})")

    write(a.bound, None)  # fp32 first: a failed bf16 run keeps it
    bound, worst = a.bound, None
    if a.bf16 and not a.tokens_only:
        engine.bf16(a.bf16_device)
        for entry in out:
            if "probabilities" not in entry:
                continue
            case = next(c for c in cases if c["name"] == entry["name"])
            found = ask(maker, shim, engine, with_media(case, a.media, maker), served.noul_floor)
            entry["probabilities_bf16"] = found["probabilities"]
            print(f"bf16 {entry['name']}", flush=True)
        worst = max(
            (
                abs(x - y)
                for e in out
                if "probabilities_bf16" in e
                for q in e["probabilities"]
                for x, y in zip(e["probabilities"][q], e["probabilities_bf16"][q], strict=True)
            ),
            default=0.0,
        )
        bound = round(max(MIN_BOUND, worst + 5e-4), 4)
    if not math.isfinite(bound):
        raise SystemExit("non-finite probabilities")
    write(bound, worst)


if __name__ == "__main__":
    main()
