"""What the sqwishai SDK's Kettei calls in ippon (sdks/python/sqwishai/kettei/_ippon.py in sqwishai's
decisionone-workbench). The SDK takes any ippon from 0.4 on, with no upper bound, so a change to one of these calls
reaches every installed SDK: change them only with a release of the SDK that no longer needs the old form."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ippon import Decider, errors
from test_generic_adapters import LABELS, qwen3_classifier

# the SDK's _ippon.LOAD_OPTIONS, with which it loads every model, and the error kinds its _ippon.CODES maps
LOAD_OPTIONS: dict[str, Any] = {"truncation": "error", "keep_awake": None, "answer_cache": 0, "pin_memory": False}
KINDS = {
    "invalid_request",
    "context_too_long",
    "model_not_found",
    "unsupported_model",
    "insufficient_memory",
    "insufficient_disk",
    "download_failed",
    "runtime_unavailable",
}


def test_the_sdk_loads_a_model_answers_its_decide_body_and_closes_it(tmp_path: Path) -> None:
    """Loaded at a precision with the SDK's options, a model answers the decide body the SDK sends (`sqwish`), whose
    answer the SDK returns as its own: each decision by id, with its probability of each outcome and its top one.
    Every error kind the SDK maps is one ippon raises."""
    qwen3_classifier(tmp_path)
    decider = Decider.load(tmp_path, precision="fp32", **LOAD_OPTIONS)
    outcomes = list(LABELS.values())
    decision = {"id": "team", "question": "Which team should take this?", "kind": "single", "outcomes": outcomes}
    answer = decider.sqwish({"context": "w1 w2", "decisions": [decision], "temperature": 1.0})
    team = answer["decisions"]["team"]
    assert sorted(team["probabilities"]) == sorted(outcomes)
    assert sum(team["probabilities"].values()) == pytest.approx(1.0)
    assert team["top"] == max(team["probabilities"], key=team["probabilities"].get)
    assert team["p_top"] == pytest.approx(team["probabilities"][team["top"]])
    decider.close()
    assert set(errors.KINDS) >= KINDS
