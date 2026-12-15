"""Nemotron 3.5 Decision reference answers, from the checkpoint's own code (modeling_nemotron_decision.py and
decision_utils.py at the revision below, loaded with trust_remote_code), never inside ippon:

    python -I make_reference.py \\
        --model ~/.cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-3.5-Decision-8B-BF16/snapshots/REVISION \\
        --requests ../requests/standard.json ../requests/nemotron.json --out decision-8b.json.gz

Run it in a venv with the card's pins: transformers[torch] 5.23.0 (the card allows 5.23 up to 5.25) and torch 2.15.0.
The model loads as the card loads it (AutoModel, trust_remote_code), in fp32 on the CPU, with SDPA attention, and each
request is answered as `system_one` answers it in the default layout, decision.json's state_sees_own_question: every
question its own fully bidirectional read of the state and that question. The prompt tokens come from the
checkpoint's `prepare_decisions`, the probabilities from its `decide` (temperatures from decision.json) and a softmax,
as its `decode_decision` takes them, unrounded, in ippon's option order (a noul as true, false; the checkpoint's own
order is false, true). A request the checkpoint's code refuses is recorded with its reason (`error`), but for one
ippon reads otherwise on purpose, left out (LEFT_OUT, with why). requests/nemotron.json adds requests that write the
template's control tokens (`<|im_start|>`, `<think>`, the readout token's text) in the state, an option and the
instructions, which the checkpoint encodes as ordinary text.

The bound: the same code in bf16 (on --bf16-device); the larger of 0.01 and that distance plus 0.0005, rounded to four
decimals.

With --weights, the same code reads NVIDIA's NVFP4 export (ModelOpt, NVFP4_REVISION) instead, for a reference on that
build's own weights: every parameter from its file, each NVFP4 or FP8 projection decoded by the formats' definitions,
apart from ippon's reading of them (an e2m1 code, the even element in the low nibble, times its e4m3 scale per 16 and
weight_scale_2; an e4m3 value times its fp32 scale), and the activations unquantized (input_scale unused), as ippon
runs the build:

    python -I make_reference.py --model BF16_SNAPSHOT --weights NVFP4_SNAPSHOT \\
        --requests ../requests/standard.json ../requests/nemotron.json --out decision-8b-nvfp4.json.gz

With --layout state_sees_no_questions (NVIDIA's throughput mode), the checkpoint's code reads each request as it packs
it: the state once, then every question after it, each reading the state and itself. The packed read is recorded as
one prompt a question (the state's tokens, then that question's), after checking that the checkpoint's positions are
those of that reading; the input tokens are the packed read's.

    python -I make_reference.py --model BF16_SNAPSHOT --layout state_sees_no_questions \\
        --requests ../requests/standard.json ../requests/nemotron.json --out decision-8b-throughput.json.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

REPO, REVISION = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16", "23d5cfcfa6df559b92b1d4be81c7d980055f829e"
NVFP4_REPO, NVFP4_REVISION = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4", "ef1a265d1bb1cf78685ef48cf249a9e3e0b28535"
E2M1 = (0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6)  # an FP4 code's value
# ippon's request schema reads a choice's labels given as a list as labels without meanings, the same request as
# {"label": null, ...}, which the checkpoint answers: it refuses only the list form
LEFT_OUT = {"choice-list"}


def unpacked(inputs: dict[str, Any]) -> list[list[int]]:
    """A packed read's prompts, one a question: the state's tokens, then the question's, each with the positions the
    checkpoint gives it (the state's, then going on from them)."""
    ids, positions = inputs["input_ids"][0].tolist(), inputs["position_ids"][0].tolist()
    state = inputs["decision_layout"]["state_length"]
    prompts, start = [], state
    for end in inputs["marks"]:
        prompt = ids[:state] + ids[start:end]
        if positions[:state] + positions[start:end] != list(range(len(prompt))):
            raise SystemExit("the packed read's positions are not each question's own prompt's")
        prompts.append([int(t) for t in prompt])
        start = end
    return prompts


def run(model: Any, tok: Any, cases: list[dict[str, Any]], layout: str | None = None) -> list[dict[str, Any]]:
    import torch

    out = []
    for case in cases:
        request = case["request"]
        entry: dict[str, Any] = {"name": case["name"], "request": request}
        try:
            batches = model.prepare_decisions(
                {"state": request.get("state"), "questions": request.get("questions")},
                tokenizer=tok,
                decision_attention_layout=layout,
            )
        except (ValueError, TypeError) as error:
            entry["error"] = f"{type(error).__name__}: {error}"
            out.append(entry)
            continue
        entry["prompts"], entry["probabilities"], entry["answers"], read = [], {}, {}, 0
        with torch.no_grad():
            for batch in batches:
                inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in batch.model_inputs.items()}
                scores = model.decide(**inputs)
                ids = batch.model_inputs["input_ids"][0].tolist()
                read += len(ids)
                packed = "decision_layout" in batch.model_inputs
                entry["prompts"] += unpacked(batch.model_inputs) if packed else [[int(t) for t in ids]]
                answers = model.decode_decision(scores, batch.questions)
                for question, score in zip(batch.questions, scores, strict=True):
                    p = [float(x) for x in score.float().softmax(-1).cpu().tolist()]
                    entry["probabilities"][question["name"]] = [p[1], p[0]] if question["type"] == "noul" else p
                entry["answers"].update(json.loads(json.dumps(answers, default=str)))
        entry["input_tokens"] = read
        out.append(entry)
        print(case["name"], flush=True)
    return out


def load(root: Path, dtype: Any, device: str = "cpu") -> Any:
    from transformers import AutoModel

    model = AutoModel.from_pretrained(str(root), trust_remote_code=True, dtype=dtype, attn_implementation="sdpa")
    return model.eval().to(device)


def load_fp32(root: Path) -> Any:
    """The checkpoint computing in fp32 with its linear layers' weights kept as published (bf16) and widened at
    each use: bf16 to fp32 is exact, so every product is the fp32 model's, in half its memory. Every other parameter
    and buffer is fp32."""
    import torch
    from torch import nn

    model = load(root, torch.bfloat16)
    for module in model.modules():
        if isinstance(module, nn.Linear):
            module.forward = lambda x, m=module: nn.functional.linear(  # type: ignore[method-assign]
                x, m.weight.float(), None if m.bias is None else m.bias.float()
            )
            continue
        for name, param in module.named_parameters(recurse=False):
            setattr(module, name, nn.Parameter(param.data.float(), requires_grad=False))
        for name, buffer in module.named_buffers(recurse=False):
            if buffer is not None and buffer.is_floating_point() and buffer.dtype != torch.float32:
                raise SystemExit(f"{name}: a {buffer.dtype} buffer, not recoverable as fp32")
    return model


def load_modelopt(root: Path, weights: Path, dtype: Any, device: str = "cpu") -> Any:
    """The checkpoint's code at `root` with every parameter from the ModelOpt export at `weights`, computing in `dtype`
    (fp32, or bf16 for the bound). A projection's code times its group scale (NVFP4) or its e4m3 value (FP8) is exact in
    fp16, so it is kept there and multiplied by its fp32 per-tensor scale at each use: the products are the fp32
    decode's, in half its memory. The activations' scales are not applied."""
    import torch
    from safetensors import safe_open
    from torch import nn

    model = load(root, torch.bfloat16)
    config = json.loads((weights / "config.json").read_text())["quantization_config"]
    layers = config["quantized_layers"]
    table = torch.tensor(E2M1, dtype=torch.float32)
    modules = dict(model.named_modules())
    assigned = set()
    with safe_open(str(weights / "model.safetensors"), framework="pt") as f:
        stored = set(f.keys())
        for base, layer in layers.items():
            w = f.get_tensor(base + ".weight")
            if layer["quant_algo"] == "NVFP4":
                codes = torch.stack((w & 0xF, w >> 4), dim=-1).flatten(-2).int()
                groups = f.get_tensor(base + ".weight_scale").float().repeat_interleave(16, dim=-1)
                exact = table[codes] * groups
                scale = f.get_tensor(base + ".weight_scale_2").float()
            else:
                exact, scale = w.float(), f.get_tensor(base + ".weight_scale").float()
            half = exact.half()
            if not torch.equal(half.float(), exact):
                raise SystemExit(f"{base}: its decoded values are not exact in fp16")
            module = modules[base]
            if not isinstance(module, nn.Linear) or module.bias is not None or module.weight.shape != half.shape:
                raise SystemExit(f"{base}: not a bias-free linear layer of the export's shape")
            del module.weight
            module.register_buffer("decoded", half.to(device))
            module.register_buffer("scale", scale.to(device))
            module.forward = lambda x, m=module: nn.functional.linear(  # type: ignore[method-assign]
                x, (m.decoded.float() * m.scale).to(dtype)
            )
            assigned |= {base + ".weight", base + ".weight_scale", base + ".weight_scale_2", base + ".input_scale"}
        for name, param in list(model.named_parameters()):
            if name not in stored:
                raise SystemExit(f"{name}: not in the export")
            owner, _, leaf = name.rpartition(".")
            value = f.get_tensor(name).to(dtype)
            assert value.shape == param.shape, name
            setattr(modules[owner], leaf, nn.Parameter(value, requires_grad=False))
            assigned.add(name)
    if stored - assigned:
        raise SystemExit(f"tensors of the export left unread: {sorted(stored - assigned)[:5]}")
    for name, buffer in model.named_buffers():
        if buffer is not None and buffer.is_floating_point() and buffer.dtype not in (torch.float32, torch.float16):
            raise SystemExit(f"{name}: a {buffer.dtype} buffer")
    return model.to(device)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--requests", required=True, type=Path, nargs="+")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--bf16-device", default="cpu", help="where the bf16 run that sets the bound runs (cpu, mps)")
    p.add_argument("--weights", type=Path, help="NVIDIA's NVFP4 export, read in place of --model's weights")
    p.add_argument("--layout", choices=("state_sees_no_questions",), help="a layout other than decision.json's")
    args = p.parse_args()

    import torch
    from transformers import AutoTokenizer

    root = args.model.expanduser()
    cases = [c for path in args.requests for c in json.loads(path.read_text()) if c["name"] not in LEFT_OUT]
    tok = AutoTokenizer.from_pretrained(str(root))
    weights = None if args.weights is None else args.weights.expanduser()
    model = load_fp32(root) if weights is None else load_modelopt(root, weights, torch.float32)
    out = run(model, tok, cases, args.layout)
    del model
    if weights is None:
        model = load(root, torch.bfloat16, args.bf16_device)
    else:
        model = load_modelopt(root, weights, torch.bfloat16, args.bf16_device)
    bf16 = run(model, tok, cases, args.layout)
    distance = 0.0
    for a, c in zip(out, bf16, strict=True):
        if a.get("prompts") != c.get("prompts"):
            raise SystemExit(f"{a['name']}: the bf16 run tokenized differently")
        for qid, got in c.get("probabilities", {}).items():
            a.setdefault("probabilities_bf16", {})[qid] = got
            distance = max(distance, *(abs(x - y) for x, y in zip(got, a["probabilities"][qid], strict=True)))
    bound = max(0.01, round(distance + 5e-4, 4))
    reference = {
        "schema": "ippon-reference/1",
        "adapter": "nvidia/nemotron-decision",
        "model": {"repo": REPO, "revision": REVISION}
        if weights is None
        else {"repo": NVFP4_REPO, "revision": NVFP4_REVISION, "code": f"{REPO}@{REVISION}"},
        "maker": {
            "code": "the checkpoint's modeling_nemotron_decision.py (prepare_decisions, decide, decode_decision)",
            "layout": args.layout or "state_sees_own_question",
            "device": "cpu",
            "dtype": "float32 (bf16 weights widened at each use)"
            if weights is None
            else "float32 (the NVFP4 and FP8 weights decoded by their definitions; activations unquantized)",
            "bound_from": f"bfloat16 on {args.bf16_device}",
            "torch": torch.__version__,
        },
        "bound": bound,
        "tokens_only": False,
        "requests": out,
    }
    data = json.dumps(reference, ensure_ascii=False).encode()
    args.out.write_bytes(gzip.compress(data, mtime=0) if args.out.suffix == ".gz" else data)
    refused = sum("error" in e for e in out)
    print(f"{len(out)} requests ({refused} refused) -> {args.out} (bound {bound}, bf16 distance {distance:.5f})")


if __name__ == "__main__":
    main()
