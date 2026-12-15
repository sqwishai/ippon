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
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

REPO, REVISION = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16", "23d5cfcfa6df559b92b1d4be81c7d980055f829e"
# ippon's request schema reads a choice's labels given as a list as labels without meanings, the same request as
# {"label": null, ...}, which the checkpoint answers: it refuses only the list form
LEFT_OUT = {"choice-list"}


def run(model: Any, tok: Any, cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    import torch

    out = []
    for case in cases:
        request = case["request"]
        entry: dict[str, Any] = {"name": case["name"], "request": request}
        try:
            batches = model.prepare_decisions(
                {"state": request.get("state"), "questions": request.get("questions")}, tokenizer=tok
            )
        except (ValueError, TypeError) as error:
            entry["error"] = f"{type(error).__name__}: {error}"
            out.append(entry)
            continue
        entry["prompts"], entry["probabilities"], entry["answers"] = [], {}, {}
        with torch.no_grad():
            for batch in batches:
                inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in batch.model_inputs.items()}
                scores = model.decide(**inputs)
                entry["prompts"].append([int(t) for t in batch.model_inputs["input_ids"][0].tolist()])
                answers = model.decode_decision(scores, batch.questions)
                for question, score in zip(batch.questions, scores, strict=True):
                    p = [float(x) for x in score.float().softmax(-1).cpu().tolist()]
                    entry["probabilities"][question["name"]] = [p[1], p[0]] if question["type"] == "noul" else p
                entry["answers"].update(json.loads(json.dumps(answers, default=str)))
        entry["input_tokens"] = sum(len(ids) for ids in entry["prompts"])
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--requests", required=True, type=Path, nargs="+")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--bf16-device", default="cpu", help="where the bf16 run that sets the bound runs (cpu, mps)")
    args = p.parse_args()

    import torch
    from transformers import AutoTokenizer

    root = args.model.expanduser()
    cases = [c for path in args.requests for c in json.loads(path.read_text()) if c["name"] not in LEFT_OUT]
    tok = AutoTokenizer.from_pretrained(str(root))
    model = load_fp32(root)
    out = run(model, tok, cases)
    del model
    model = load(root, torch.bfloat16, args.bf16_device)
    bf16 = run(model, tok, cases)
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
        "model": {"repo": REPO, "revision": REVISION},
        "maker": {
            "code": "the checkpoint's modeling_nemotron_decision.py (prepare_decisions, decide, decode_decision)",
            "device": "cpu",
            "dtype": "float32 (bf16 weights widened at each use)",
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
