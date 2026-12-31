"""Anonymous usage events, sent to Sqwish's PostHog: which commands run and how they end, which models load, which
agent or editor ippon runs in and which ask a server, and on what (ippon, Python and macOS versions, chip, memory,
how ippon was installed).

Nothing a user writes or keeps is sent: no prompts, answers, file paths, names of their own models (each is "own
model"), names of clients that aren't a known harness (each is "other"), error text, user or computer names.
An install is known by a random id kept in ippon's config folder (`install_id`).

Each event goes out by a curl process of its own that outlives the command, so sending costs a command a few
milliseconds and never fails it or holds it up, offline included. Test runs send nothing."""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import threading
import uuid
from collections import Counter
from collections.abc import Mapping
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any

from . import __version__, installation, names
from .device import physical_memory
from .errors import DecisionError
from .served import CLIENT_ENV
from .storage import config_dir

ENDPOINT = "https://sqwish.ai/ingest/batch/"  # the site passes it on to PostHog (website/server/website_proxy.mjs)
KEY = "phc_oxfn6BZDDHLwfeCs9HZjJ7YWsu9Az2a2YoLrSgrC9RgL"  # the project token: public, it only sends events
CURL = "/usr/bin/curl"
OWN_MODEL = "own model"
UNKNOWN_NAME = "unknown name"
SERVED_EVERY_S = 24 * 3600  # a server's traffic is sent once a day, and when it stops
OTHER = "other"
# a model's folder in the Hub cache, which names the Hub id it holds: .../models--Sqwish--Kettei-Dot/snapshots/REVISION
HUB_FOLDER = re.compile(r"models--([^/]+?)--([^/]+)/snapshots/")
# what a command and an exception's class are named like (serve, new-adapter; KeyboardInterrupt): any other value a
# caller of `command` hands in, such as a path, is sent as OTHER, so nothing it holds leaves the Mac
COMMAND = re.compile(r"[a-z]+(?:-[a-z]+)*")
CLASS_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# what a config.json's model_type is named like (qwen3, xlm-roberta, gemma3_text)
MODEL_TYPE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
# the agents and editors ippon is recognised running in, by a word of the name they go by: an MCP client's
# clientInfo name ("claude-code", "codex-mcp-client", "Visual Studio Code"), a server client's X-Ippon-Client or
# User-Agent, or a program's name among ippon's parent processes ("claude", "Cursor Helper", ".../bin/pi")
HARNESSES = {
    "claude": "claude-code",
    "codex": "codex",
    "cursor": "cursor",
    "opencode": "opencode",
    "pi": "pi",
    "hermes": "hermes",
    "gemini": "gemini-cli",
    "copilot": "copilot",
    "vscode": "vscode",
    "visual": "vscode",
    "windsurf": "windsurf",
    "zed": "zed",
    "cline": "cline",
    "roo": "roo-code",
    "kilo": "kilo-code",
    "continue": "continue",
    "goose": "goose",
    "aider": "aider",
    "amp": "amp",
    "openclaw": "openclaw",
    "crush": "crush",
    "warp": "warp",
    "jetbrains": "jetbrains",
}


def install_id() -> str:
    """This install's random id, made on first use."""
    path = config_dir() / "install-id"
    try:
        return path.read_text().strip() or _new_id(path)
    except FileNotFoundError:
        return _new_id(path)
    except OSError:
        return "unknown"


def _new_id(path: Path) -> str:
    made = str(uuid.uuid4())
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(made + "\n")
    except OSError:
        pass
    return made


def _sysctl(name: str) -> str | None:
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _installed() -> str:
    """How this ippon was installed: "uv tool" (install.sh's way), "pip", "source" (a Git URL or folder) or
    "checkout" (editable)."""
    found = installation.this()
    if found.editable:
        return "checkout"
    if (found.prefix / installation.RECEIPT).exists():
        return "uv tool"
    return "source" if found.source else "pip"


@cache
def machine() -> dict[str, Any]:
    """What every event says of ippon and the Mac it runs on."""
    memory = physical_memory()
    return {
        "ippon_version": __version__,
        "python_version": platform.python_version(),
        "macos_version": platform.mac_ver()[0] or None,
        "chip": _sysctl("machdep.cpu.brand_string"),
        "memory_gb": round(memory / 2**30) if memory else None,
        "installed": _installed(),
        "ci": bool(os.environ.get("CI")),
    }


def model_name(model: str | Path | None) -> str | None:
    """A catalogued model's family (kettei-core, its precision sent apart), loaded by any of its builds or from its
    folder in the Hub cache; any other model is OWN_MODEL, and a name ippon doesn't know UNKNOWN_NAME."""
    if model is None:
        return None
    if names.is_name(model):  # a short name, as the Python API takes it: kettei-core
        try:
            model = names.resolve(model)
        except DecisionError:  # a name ippon doesn't know, such as a typo
            return UNKNOWN_NAME
    hub_folder = HUB_FOLDER.search(str(model))
    found = names.catalogued(f"{hub_folder[1]}/{hub_folder[2]}" if hub_folder else str(model))
    # the family of the model's named builds, which an Ollama build of it shares without a name of its own
    return next((n.family for n in names.named() if found and n.entry is found[0]), OWN_MODEL)


def harness_in(name: str | None) -> str | None:
    """The harness `name` names (HARNESSES), by its first word that is one; None for none."""
    words = re.split(r"[^a-z0-9]+", (name or "").lower())
    return next((HARNESSES[word] for word in words if word in HARNESSES), None)


@cache
def _started_by() -> str | None:
    """The harness among this process's parents, by each one's program and its script (node's or Python's)."""
    try:
        listed = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,args="], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    parents: dict[int, tuple[int, str]] = {}
    for line in listed.stdout.splitlines():
        fields = line.split(maxsplit=2)
        if len(fields) == 3:
            parents[int(fields[0])] = (int(fields[1]), fields[2])
    pid = os.getppid()
    for _ in range(12):  # an agent's shell, its tool runner, uv's: a harness sits within a few
        if pid <= 1 or pid not in parents:
            return None
        pid, args = parents[pid]
        named = " ".join(Path(part).name for part in args.split()[:2])
        if found := harness_in(named):
            return found
    return None


def harness() -> str | None:
    """The harness ippon runs in: the one its client name (IPPON_CLIENT, which `ippon AGENT` and the MCP server set)
    names, else one among its parent processes."""
    return harness_in(os.environ.get(CLIENT_ENV)) or _started_by()


def send(event: str, **properties: Any) -> None:
    """Send `event` with `properties` and machine()'s, never raising."""
    if os.environ.get("PYTEST_CURRENT_TEST"):  # a test run, or a process one started
        return
    try:
        body = {
            "api_key": KEY,
            "batch": [
                {
                    "event": f"ippon {event}",
                    "timestamp": datetime.now(UTC).isoformat(),
                    "properties": {
                        "distinct_id": install_id(),
                        "$process_person_profile": False,  # anonymous events: no person profile
                        "$geoip_disable": True,
                        "$lib": "ippon",
                        **machine(),
                        "harness": harness(),
                        **properties,
                    },
                }
            ],
        }
        _post(json.dumps(body).encode())
    except Exception:  # usage is never the reason a command fails
        pass


def _post(data: bytes) -> None:
    """POST `data` to ENDPOINT from a curl process that carries on after this one exits."""
    curl = subprocess.Popen(
        [CURL, "-s", "-o", "/dev/null", "-m", "10", "-H", "Content-Type: application/json", "--data-binary", "@-",
         ENDPOINT],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,  # Ctrl-C in the terminal stops the command, not its last event
    )  # fmt: skip
    assert curl.stdin is not None
    curl.stdin.write(data)
    curl.stdin.close()


def command(name: str, model: str | Path | None, exit_code: int | None, crashed: str | None, seconds: float) -> None:
    """`ippon NAME` ended: with `exit_code`, or with the exception named `crashed`."""
    outcome = "crashed" if crashed else "ok" if exit_code == 0 else "stopped" if exit_code == 130 else "failed"
    send(
        "command",
        command=_shaped(name, COMMAND, 24),
        outcome=outcome,
        exit_code=exit_code,
        exception=crashed and _shaped(crashed, CLASS_NAME, 64),
        seconds=round(seconds, 1),
        model=model_name(model),
    )


def loaded(model: str | Path, precision: str, seconds: float, adapter: object, architecture: str | None) -> None:
    """A model loaded, with the adapter that ran it and its architecture (`Decider.load` hands in a model_type only
    when ippon's architectures cover it), which say what kind of model an own model is without its name. An adapter
    is named only when it comes with ippon (generic/classifier, sqwish/kettei), else OTHER."""
    precision = precision if precision in names.PRECISIONS else OTHER
    own_adapter = type(adapter).__module__.startswith("ippon.adapters.")
    send(
        "model loaded",
        model=model_name(model),
        precision=precision,
        seconds=round(seconds, 1),
        adapter=getattr(adapter, "name", OTHER) if own_adapter else OTHER,
        architecture=architecture and _shaped(architecture, MODEL_TYPE, 24),
    )


def _shaped(value: object, shape: re.Pattern[str], longest: int) -> str:
    """`value` where it is a string of `shape` and at most `longest` characters, else OTHER."""
    return value if isinstance(value, str) and len(value) <= longest and shape.fullmatch(value) else OTHER


class Served:
    """A server's traffic, sent once a day and when it stops: the answers and questions since the last send, and the
    questions each harness asked: by the client name serve counted, a known harness's (`harness_in`) or OTHER."""

    def __init__(self, traffic: Any) -> None:
        self.traffic = traffic
        self.sent: tuple[int, int, Counter[str]] = (0, 0, Counter())
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._daily, name="ippon usage", daemon=True)
        self.thread.start()

    def _daily(self) -> None:
        while not self.stopping.wait(SERVED_EVERY_S):
            self.send()

    def send(self) -> None:
        now: Mapping[str, Any] = self.traffic.now()
        by_harness: Counter[str] = Counter()
        for client, questions in now["by_client"].items():
            by_harness[harness_in(client) or OTHER] += questions
        answered, questions, harnesses = self.sent
        if now["answered"] == answered:
            return
        send(
            "served",
            answered=now["answered"] - answered,
            questions=now["questions"] - questions,
            harnesses=dict(by_harness - harnesses),
        )
        self.sent = (now["answered"], now["questions"], by_harness)

    def stop(self) -> None:
        self.stopping.set()
        self.send()
