"""What ippon's usage events carry: what `docs/usage-data.md` promises, whatever a caller hands them."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ippon import usage


def test_events_send_ippons_own_names_and_nothing_a_caller_hands_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A path, a number or an object given as a command, a precision or an exception's class is sent as `other`, so
    no file path or other text of the caller's leaves the Mac. ippon's own names go out unchanged."""
    sent: list[dict[str, Any]] = []
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    monkeypatch.setenv("IPPON_CONFIG", str(tmp_path))
    monkeypatch.setattr(usage, "_post", lambda data: sent.append(json.loads(data)["batch"][0]["properties"]))
    usage.command("/tmp/secret/probe", "/opt/models/mine", 3, "/tmp/secret", 0.1)
    usage.command({}, None, 0, None, 0.1)  # type: ignore[arg-type]
    usage.command("-1", None, 1, "A" * 200, 0.1)
    usage.loaded("/opt/models/mine", "/tmp/secret", 1.0)
    usage.command("new-adapter", "kettei-core", 130, "KeyboardInterrupt", 0.1)
    usage.loaded("kettei-core:q8", "q8", 1.0)
    assert [(event.get("command"), event.get("exception"), event.get("precision")) for event in sent] == [
        ("other", "other", None),
        ("other", None, None),
        ("other", "other", None),
        (None, None, "other"),
        ("new-adapter", "KeyboardInterrupt", None),
        (None, None, "q8"),
    ]
    assert "/tmp/secret" not in json.dumps(sent)
    assert "/opt/models" not in json.dumps(sent)
    assert [event["model"] for event in sent] == ["own model", None, None, "own model", "kettei-core", "kettei-core"]
