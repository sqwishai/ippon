"""Fastino's GLiDE against the creator's own `glide` package (references/glide): every prompt's tokens and the
tokens it counts."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import pytest

from adapter_fixtures import renderings, snapshot
from ippon.adapters.glide import GlideFormat, codes, decision_config
from ippon.model_dir import ModelDir
from ippon.readout import CODE_ROWS, CodeReadout
from ippon.schema import parse_request
from ippon.tokenizer import Tokenizer
from ippon.verify import load_reference

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("file", ["glide-2b", "glide-9b"])
def test_prompts_and_counts_are_the_packages(file: str) -> None:
    found = load_reference(ROOT / f"references/glide/{file}.json.gz")
    files = ("decision_config.json", "tokenizer.json", "tokenizer_config.json")
    model = ModelDir.open(snapshot(found["model"]["repo"], found["model"]["revision"], *files))
    config = decision_config(model)
    tokenizer = Tokenizer.from_file(model.file("tokenizer.json"), model.json("tokenizer_config.json"))
    readout = CodeReadout(mx.zeros((CODE_ROWS, 1)), tuple(codes(model, config, tokenizer)), 1.0)
    renderings(GlideFormat(tokenizer, readout), found["requests"], 20)


def test_answers_are_in_the_packages_shape() -> None:
    """model._answer, worked: a noul's confidence is |2 P(true) - 1|, a score is its most likely level with the
    expected level beside it and no legend, a choice's and a score's confidence the top two's margin."""
    request = parse_request(
        {
            "state": "s",
            "questions": {
                "go": {"type": "noul"},
                "team": {"type": "choice", "criteria": {"a": None, "b": None, "c": None}},
                "level": {"type": "score", "criteria": ["low", "mid", "high"]},
            },
        }
    )
    fmt = GlideFormat.__new__(GlideFormat)
    go, team, level = request.questions
    assert fmt.answer(go, [0.25, 0.75])[1] == {"type": "noul", "noul": 0.25, "confidence": 0.5}
    assert fmt.answer(team, [0.25, 0.5, 0.25])[1] == {
        "type": "choice",
        "choice": "b",
        "confidence": 0.25,
        "probabilities": {"a": 0.25, "b": 0.5, "c": 0.25},
    }
    assert fmt.answer(level, [0.125, 0.25, 0.625])[1] == {
        "type": "score",
        "score": 2,
        "expected_level": 1.5,
        "confidence": 0.375,
        "probabilities": {"0": 0.125, "1": 0.25, "2": 0.625},
    }
