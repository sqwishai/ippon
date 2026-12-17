"""Nemotron 3.5 Decision against the checkpoint's own code (references/nemotron): every prompt's tokens, control-token
text in the state, options and instructions included, the tokens it counts and the requests it refuses."""

from __future__ import annotations

from pathlib import Path

import pytest

from adapter_fixtures import renderings, snapshot
from ippon.adapters.nemotron import nemotron_format
from ippon.errors import InvalidRequest
from ippon.model_dir import ModelDir
from ippon.schema import parse_request
from ippon.tokenizer import Tokenizer
from ippon.verify import load_reference

ROOT = Path(__file__).resolve().parents[1]


def test_prompts_refusals_and_counts_are_the_checkpoints() -> None:
    found = load_reference(ROOT / "references/nemotron/decision-8b.json.gz")
    files = ("config.json", "decision.json", "decision_template.jinja", "tokenizer.json", "tokenizer_config.json")
    model = ModelDir.open(snapshot(found["model"]["repo"], found["model"]["revision"], *files))
    tokenizer = Tokenizer.from_file(model.file("tokenizer.json"), model.json("tokenizer_config.json"))
    fmt = nemotron_format(model, tokenizer, None)
    refused = [c for c in found["requests"] if "error" in c]
    assert [c["name"] for c in refused] == ["noul-without-instructions"]
    for case in refused:
        with pytest.raises(InvalidRequest):
            fmt.render(parse_request(case["request"]))
    asked = found["requests"][0]["request"]
    with pytest.raises(InvalidRequest, match="needs one"):  # the checkpoint refuses a request without a state
        fmt.render(parse_request({k: v for k, v in asked.items() if k != "state"}))
    # and takes the empty assets System One's HTTP schema sends with a text request
    assert fmt.render(parse_request({**asked, "assets": {}})) == fmt.render(parse_request(asked))
    renderings(fmt, [c for c in found["requests"] if "error" not in c], 25)
