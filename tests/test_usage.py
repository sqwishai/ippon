"""What ippon's usage events carry: what `docs/usage-data.md` promises, whatever a caller hands them."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ippon import registry, usage


class CallersAdapter:
    name = "acme/fraud"


def test_events_send_ippons_own_names_and_nothing_a_caller_hands_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A path, a number or an object given as a command, a precision or an exception's class is sent as `other`, so
    no file path or other text of the caller's leaves the Mac, and so is an adapter that doesn't come with ippon or an
    architecture not shaped like a model_type. ippon's own names go out unchanged, and a listed model
    is sent as its family however it is loaded: by its Hub id at any revision, by an Ollama build that has no name of
    its own, or from its folder in the Hub cache. Another publisher's copy of it is an own model."""
    sent: list[dict[str, Any]] = []
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    monkeypatch.setenv("IPPON_CONFIG", str(tmp_path))
    monkeypatch.setattr(usage, "_post", lambda data: sent.append(json.loads(data)["batch"][0]["properties"]))
    usage.command("/tmp/secret/probe", "/opt/models/mine", 3, "/tmp/secret", 0.1)
    usage.command({}, None, 0, None, 0.1)  # type: ignore[arg-type]
    usage.command("-1", None, 1, "A" * 200, 0.1)
    usage.loaded("/opt/models/mine", "/tmp/secret", 1.0, CallersAdapter(), "/tmp/secret")
    usage.command("new-adapter", "kettei-core", 130, "KeyboardInterrupt", 0.1)
    usage.loaded("kettei-core:q8", "q8", 1.0, registry.adapters()["sqwish/kettei"], None)
    usage.loaded("/opt/models/mine", "bf16", 1.0, registry.adapters()["generic/classifier"], "xlm-roberta")
    assert [(event.get("command"), event.get("exception"), event.get("precision")) for event in sent] == [
        ("other", "other", None),
        ("other", None, None),
        ("other", "other", None),
        (None, None, "other"),
        ("new-adapter", "KeyboardInterrupt", None),
        (None, None, "q8"),
        (None, None, "bf16"),
    ]
    assert "/tmp/secret" not in json.dumps(sent)
    assert "/opt/models" not in json.dumps(sent)
    assert "acme" not in json.dumps(sent)
    assert [event["model"] for event in sent] == [
        "own model",
        None,
        None,
        "own model",
        "kettei-core",
        "kettei-core",
        "own model",
    ]
    assert [(event["adapter"], event["architecture"]) for event in sent if "adapter" in event] == [
        ("other", "other"),
        ("sqwish/kettei", None),
        ("generic/classifier", "xlm-roberta"),
    ]
    snapshot = "/Volumes/models/hub/models--Sqwish--Kettei-Dot/snapshots/" + "0" * 40
    loads = ["sqwish/kettei-dot@main", "ollama://d1-omni:2b", snapshot, "mlx-community/Kettei-Dot-8bit"]
    assert [usage.model_name(load) for load in loads] == ["kettei-dot", "d1-omni-2b", "kettei-dot", "own model"]
