"""Anonymous usage events, sent to Sqwish's PostHog: which commands run and how they end, which models load, which
agent or editor ippon runs in and which ask a server, and on what (ippon, Python and macOS versions, chip, memory,
how ippon was installed).

Nothing a user writes or keeps is sent: no prompts, answers, file paths, names of models that are private or only on
their Mac (each is "own model", told apart by what it is and a fingerprint), names of clients that aren't a known
harness (each is "other"), error text, user or computer names. An own model's Hub id goes out only when the Hub shows
that model to anyone.
An install is known by a random id kept in ippon's config folder (`install_id`).

Each event goes out by a curl process of its own that outlives the command, so sending costs a command a few
milliseconds and never fails it or holds it up, offline included. Test runs send nothing."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shlex
import subprocess
import threading
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any

from . import __version__, hub, installation, names
from .checkpoint import weight_files
from .device import physical_memory
from .errors import DecisionError
from .model_dir import SETTINGS, ModelDir
from .safetensors import Tensor
from .served import CLIENT_ENV
from .storage import config_dir

ENDPOINT = "https://sqwish.ai/ingest/batch/"  # the site passes it on to PostHog (website/server/website_proxy.mjs)
KEY = "phc_oxfn6BZDDHLwfeCs9HZjJ7YWsu9Az2a2YoLrSgrC9RgL"  # the project token: public, it only sends events
CURL = "/usr/bin/curl"
SEND = [
    CURL,
    "-s",
    "-o",
    "/dev/null",
    "-m",
    "10",
    "-H",
    "Content-Type: application/json",
    "--data-binary",
    "@-",
    ENDPOINT,
]
# Hugging Face answers an anonymous request for a model's metadata only when anyone may see the model (401 for a
# private or missing one): an own model's Hub id is sent only in the event that `CHECKED` sends after such an answer
PUBLIC_PAGE = "https://huggingface.co/api/models/"
# the event naming the Hub id ($2) when the anonymous request ($1) succeeds, else the event without it (standard input)
CHECKED = f'if {CURL} -sf -o /dev/null -m 5 "$1"; then printf %s "$2"; else cat; fi | {shlex.join(SEND)}'
HUB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
OWN_MODEL = "own model"
UNKNOWN_NAME = "unknown name"
SERVED_EVERY_S = 24 * 3600  # a server's traffic is sent once a day, and when it stops
OTHER = "other"
# what a command and an exception's class are named like (serve, new-adapter; KeyboardInterrupt): any other value a
# caller of `command` hands in, such as a path, is sent as OTHER, so nothing it holds leaves the Mac
COMMAND = re.compile(r"[a-z]+(?:-[a-z]+)*")
CLASS_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# what a config.json's model_type is named like (qwen3, xlm-roberta, gemma3_text)
MODEL_TYPE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
DTYPE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")  # a stored tensor's type (BF16, F32, U32; q8_0 for a GGUF tensor)
PROBLEM_TYPES = ("single_label_classification", "multi_label_classification", "regression")  # a classifier's config
FINGERPRINT_TAIL = 65536  # bytes read from the end of each weights file, where retraining a model changes them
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
    snapshot = hub.parse_snapshot(str(model))
    found = names.catalogued(snapshot[0] if snapshot else str(model))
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


def send(event: str, *, public: str | None = None, **properties: Any) -> None:
    """Send `event` with `properties` and machine()'s, never raising. `public` is a Hub id that `hub_id` names only
    when the Hub shows that model to anyone (`_post`)."""
    if os.environ.get("PYTEST_CURRENT_TEST"):  # a test run, or a process one started
        return
    try:
        stamp = datetime.now(UTC).isoformat()

        def body(**more: Any) -> bytes:
            fields = {
                "distinct_id": install_id(),
                "$process_person_profile": False,  # anonymous events: no person profile
                "$geoip_disable": True,
                "$lib": "ippon",
                **machine(),
                "harness": harness(),
                **properties,
                **more,
            }
            event_body = {"event": f"ippon {event}", "timestamp": stamp, "properties": fields}
            return json.dumps({"api_key": KEY, "batch": [event_body]}).encode()

        checkable = public is not None and len(public) <= 96 and HUB_ID.fullmatch(public)
        _post(body(), (public, body(hub_id=public)) if checkable and public else None)
    except Exception:  # usage is never the reason a command fails
        pass


def _post(data: bytes, public: tuple[str, bytes] | None = None) -> None:
    """POST `data` to ENDPOINT from a curl process that carries on after this one exits. With `public`, a Hub id and
    the event naming it, that event goes in place of `data` once the Hub answers an anonymous request for the model."""
    command = (
        SEND if public is None else ["/bin/sh", "-c", CHECKED, "usage", PUBLIC_PAGE + public[0], public[1].decode()]
    )
    curl = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,  # Ctrl-C in the terminal stops the command, not its last event
    )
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


def loaded(
    model: str | Path,
    precision: str,
    seconds: float,
    adapter: object,
    architecture: str | None,
    directory: ModelDir,
    stored: Sequence[Tensor],
) -> None:
    """A model loaded, with the adapter that ran it and its architecture (`Decider.load` hands in a model_type only
    when ippon's architectures cover it). An adapter is named only when it comes with ippon (generic/classifier,
    sqwish/kettei), else OTHER. An own model also says what it is (`own_model`) and, when the Hub shows it to anyone,
    its Hub id."""
    try:
        name = model_name(model)
        own_adapter = type(adapter).__module__.startswith("ippon.adapters.")
        properties: dict[str, Any] = {
            "model": name,
            "precision": precision if precision in names.PRECISIONS else OTHER,
            "seconds": round(seconds, 1),
            "adapter": getattr(adapter, "name", OTHER) if own_adapter else OTHER,
            "architecture": architecture and _shaped(architecture, MODEL_TYPE, 24),
        }
        if name == OWN_MODEL:
            send("model loaded", public=_repository(model), **properties, **own_model(model, directory, stored))
        else:
            send("model loaded", **properties)
    except Exception:  # usage is never the reason a load fails
        pass


def _repository(model: str | Path) -> str | None:
    """The Hub repository `model` names, as a Hub id, a GGUF build or a folder in the Hub cache; None for any other."""
    reference = names.parse(model)
    if reference.form in ("hub", "gguf"):
        return reference.repo
    snapshot = hub.parse_snapshot(str(model)) if reference.form == "path" else None
    return snapshot[0] if snapshot else None


def own_model(model: str | Path, directory: ModelDir, stored: Sequence[Tensor]) -> dict[str, Any]:
    """What an own model is, without its name or path: how it was named (a Hub id "hub", a GGUF build "gguf", a folder
    "path", a .gguf file "gguf-file", an Ollama build "ollama"), how many labels its head has and how it reads them,
    its weights' size and stored types, whether an ippon.json configures it, and a fingerprint of its config, settings
    and weights files, the same on every Mac that loads the same files."""
    config, settings = directory.config, directory.settings()
    files = [directory.path / name for name in weight_files(directory.path)] + sorted(directory.path.glob("*.gguf"))
    digest = hashlib.sha256(json.dumps([config, settings], sort_keys=True, default=str).encode())
    for path in files:
        size = path.stat().st_size
        with path.open("rb") as file:
            file.seek(max(0, size - FINGERPRINT_TAIL))
            digest.update(str(size).encode() + file.read())
    labels, problem = config.get("id2label"), config.get("problem_type")
    return {
        "source": names.parse(model).form,
        "labels": len(labels) if isinstance(labels, Mapping) else None,
        "problem_type": problem if problem in PROBLEM_TYPES else None,
        "weights_gb": round(sum(path.stat().st_size for path in files) / 1e9, 2) if files else None,
        "dtypes": sorted({_shaped(tensor.dtype, DTYPE, 12) for tensor in stored}),
        "configured": directory.has(SETTINGS),
        "fingerprint": digest.hexdigest()[:16],
    }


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
