"""Reference answers for the Locate questions of Perplexity's pplx-decider v1.3 (the checkpoint's locate-span/), from
the creator's own code: the file `ippon verify` checks.

The creator's package ships in the checkpoint (source/src/pplx_decider, Apache-2.0). This script runs its reference
path (`Decider.decide`, which loads `LocateAdapter` on the first Locate question) in an environment with the creator's
requirements.txt, never inside ippon:

    python -I make_locate_reference.py --model DIR --requests REQUESTS.json --out NAME.json.gz --repo ID --revision SHA

With --tokens-only, only the prompts (the creator's encoder and Locate's `_plan`, no weights loaded).

fp32 on the CPU (the creator's dtype off CUDA) for the reference, then bf16 for the bound, with the adapter and the
span head kept in fp32 as the creator evaluates them: the larger of 0.01 and bf16's distance from fp32 plus 0.0005,
rounded to four decimals, over the decision questions' probabilities and the scores of the spans both runs find. A
span only one run finds is printed. Prompts are in ippon's order: the decision questions' sequences (one per
question, as make_reference.py records them), then Locate's. Each Locate sequence's read rows are the state's tokens,
then each question's marker.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import sys
from pathlib import Path
from runpy import run_path
from typing import Any

import torch

# Load just the stdlib serializer without importing ippon or changing runtime module discovery.
dumps = run_path(str(Path(__file__).resolve().parents[2] / "src/ippon/_portable.py"))["dumps"]


def ordered(question: dict[str, Any], probabilities: list[float]) -> list[float]:
    return [probabilities[1], probabilities[0]] if question["type"] == "noul" else probabilities


def split(request: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The request's decision questions and its Locate questions, by name."""
    located = {k: q for k, q in request["questions"].items() if q.get("type") == "locate"}
    return {k: q for k, q in request["questions"].items() if k not in located}, located


def plans(encoder: Any, locate: Any, request: dict[str, Any], limit: int) -> dict[str, Any]:
    """The prompts as the creator's code builds them, decision questions' first, and each Locate sequence's rows."""
    decisions, located = split(request)
    instructions = locate.validate(request, located)  # first, as Decider.decide checks them
    prompts = []
    if decisions:
        prompts += [chunk.input_ids.tolist() for chunk in encoder.plan({**request, "questions": decisions}, limit)]
    groups = locate._plan(request["state"], instructions)
    prompts += [encoded.input_ids.tolist() for encoded, _, _ in groups]
    return {
        "prompts": prompts,
        "input_tokens": sum(len(p) for p in prompts),
        "locate_rows": [list(positions) + encoded.markers.tolist() for encoded, positions, _ in groups],
        "locate_offsets": [list(pair) for pair in groups[0][2]],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--requests", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--repo", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--tokens-only", action="store_true")
    p.add_argument("--max-length", type=int, help="the creator's per-sequence limit; omitted: its default")
    p.add_argument("--threads", type=int, help="torch's CPU threads")
    a = p.parse_args()
    if a.max_length is not None and a.max_length <= 0:
        p.error("--max-length must be positive")
    if a.threads:
        torch.set_num_threads(a.threads)
    model = Path(a.model)
    sys.path.insert(0, str(model / "source" / "src"))
    cases = json.loads(Path(a.requests).read_text())
    if a.tokens_only:
        tokens_only(model, cases, a)
        return
    from pplx_decider.model import DEFAULT_MAX_LENGTH, Decider  # the creator's package, from the checkpoint
    from pplx_decider.protocol import LengthError, RequestError
    from safetensors.torch import load_file

    decider = Decider(model, device="cpu", max_length=a.max_length or DEFAULT_MAX_LENGTH)
    found: dict[str, dict[str, Any]] = {}
    for dtype, suffix in ((torch.float32, ""), (torch.bfloat16, "_bf16")):
        if dtype is torch.bfloat16:
            decider.backbone.to(dtype)
            decider.readout.to(dtype)
            # the adapter's tensors (in the backbone since the first Locate question) back to its fp32 file; its
            # span head is a module of its own, never cast
            state = load_file(str(model / "locate-span" / "adapter.safetensors"))
            for name, parameter in decider.backbone.language_model.named_parameters():
                if f"language_model.{name}" in state:
                    parameter.data = state[f"language_model.{name}"]
        for case in cases:
            name, request = case["name"], case["request"]
            try:
                response = decider.decide(request)
            except (RequestError, LengthError) as error:
                found[name] = {"name": name, "request": request, "error": str(error)}
                print(f"{name}: refused ({error})", flush=True)
                continue
            assert decider.locate is not None
            entry = found.setdefault(name, {"name": name, "request": request})
            decisions, located = split(request)
            if not suffix:
                entry |= plans(decider.encoder, decider.locate, request, decider.max_length)
                if entry["input_tokens"] != response["usage"]["input_tokens"]:
                    raise SystemExit(f"{name}: the prompts hold another count than the creator's usage")
            logits = decider.logits([{**request, "questions": decisions}])[0] if decisions else {}
            entry["probabilities" + suffix] = {
                q: ordered(request["questions"][q], (torch.tensor(v) / decider.temperature).softmax(-1).tolist())
                for q, v in logits.items()
            }
            entry["answers" + suffix] = {k: response["answers"][k] for k in located}
            print(f"{name}{suffix}: {response['usage']['input_tokens']} tokens", flush=True)
    worst, flips = 0.0, []
    for entry in found.values():
        if "error" in entry:
            continue
        for q, values in entry["probabilities"].items():
            worst = max([worst, *(abs(x - y) for x, y in zip(values, entry["probabilities_bf16"][q], strict=True))])
        for q, answer in entry["answers"].items():
            ours = {(s["start"], s["end"]): s["score"] for s in answer["spans"]}
            theirs = {(s["start"], s["end"]): s["score"] for s in entry["answers_bf16"][q]["spans"]}
            worst = max([worst, *(abs(ours[k] - theirs[k]) for k in ours.keys() & theirs.keys())])
            flips += [(entry["name"], q, k, ours.get(k), theirs.get(k)) for k in ours.keys() ^ theirs.keys()]
    for flip in flips:
        print("found by one precision only (request, question, span, fp32 score, bf16 score):", flip)
    reference = {
        "schema": "ippon-reference/1",
        "adapter": "perplexity/pplx-decider",
        "model": {"repo": a.repo, "revision": a.revision},
        "maker": {
            "code": "pplx_decider (source/src) reference path, Locate's LocateAdapter",
            "tokenizer": "transformers AutoProcessor, with <|locate|> added as Locate adds it",
            "device": "cpu",
            "dtype": "float32",
            "transformers": __import__("transformers").__version__,
            "escapes": list(decider.locate.encoder._escapes) if decider.locate else [],
            "questions": "decision questions one per sequence, Locate questions together (halved past max_length)",
            "max_length": decider.max_length,
        },
        "bound": round(max(0.01, worst + 5e-4), 4),
        "typed_probabilities": ["score"],
        "tokens_only": False,
        "requests": list(found.values()),
    }
    Path(a.out).write_bytes(gzip.compress(dumps(reference).encode()))
    print(f"{a.out}: {len(found)} requests, bound {reference['bound']} (bf16 from fp32: {worst}), {len(flips)} flips")


class Planner:
    """What `LocateAdapter.validate` and `_plan` read of a LocateAdapter, set up as its __init__ sets them, without the
    model's weights."""

    def __init__(self, model: Path, limit: int) -> None:
        from types import SimpleNamespace

        from pplx_decider.locate import LOCATE_MARKER, LocateAdapter
        from pplx_decider.protocol import Encoder, load_json
        from transformers import AutoProcessor

        self.validate = LocateAdapter.validate.__get__(self)
        self._plan = LocateAdapter._plan.__get__(self)
        self._encode = LocateAdapter._encode.__get__(self)
        self.decider = SimpleNamespace(max_length=limit)
        processor = AutoProcessor.from_pretrained(str(model))
        processor.tokenizer.padding_side = "left"  # as Decider.__init__ sets it up
        codes = load_json(model / "decision_config.json")["codes"]
        self.plain = Encoder(copy.deepcopy(processor), codes)  # the decision questions' encoder, untouched
        processor.tokenizer.add_special_tokens(
            {"extra_special_tokens": [LOCATE_MARKER]}, replace_extra_special_tokens=False
        )
        self.tokenizer = processor.tokenizer
        self.encoder = Encoder(processor, codes)
        self.marker_id = self.encoder._single_token(LOCATE_MARKER)
        config = load_json(model / "locate-span" / "locate_config.json")
        if self.marker_id != int(config["marker_id"]):
            raise SystemExit("The Locate marker id differs from training")


def tokens_only(model: Path, cases: list[dict[str, Any]], a: argparse.Namespace) -> None:
    """The prompts as the creator's code builds them, without the model's weights (`Planner`)."""
    from pplx_decider.model import DEFAULT_MAX_LENGTH
    from pplx_decider.protocol import LengthError, RequestError

    limit = a.max_length or DEFAULT_MAX_LENGTH
    planner = Planner(model, limit)
    found = []
    for case in cases:
        try:
            entry = {"name": case["name"], "request": case["request"]}
            entry |= plans(planner.plain, planner, case["request"], limit)
        except (RequestError, LengthError) as error:
            found.append({"name": case["name"], "request": case["request"], "error": str(error)})
            print(f"{case['name']}: refused ({error})", flush=True)
            continue
        found.append(entry)
        print(f"{case['name']}: {entry['input_tokens']} tokens in {len(entry['prompts'])} sequences", flush=True)
    reference = {
        "schema": "ippon-reference/1",
        "adapter": "perplexity/pplx-decider",
        "model": {"repo": a.repo, "revision": a.revision},
        "maker": {
            "code": "pplx_decider (source/src) Encoder and LocateAdapter's _plan",
            "tokenizer": "transformers AutoProcessor, with <|locate|> added as Locate adds it",
            "transformers": __import__("transformers").__version__,
            "escapes": list(planner.encoder._escapes),
            "questions": "decision questions one per sequence, Locate questions together (halved past max_length)",
            "max_length": limit,
        },
        "tokens_only": True,
        "requests": found,
    }
    Path(a.out).write_bytes(gzip.compress(dumps(reference).encode()))
    print(f"{a.out}: {len(found)} requests, prompts only")


if __name__ == "__main__":
    main()
