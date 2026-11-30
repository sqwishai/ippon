"""How this ippon was installed, for `ippon update` and `ippon uninstall`: each runs the command that installed it.

install.sh installs ippon as a uv tool, so uv upgrades it (`uv tool upgrade`, which keeps a version the install
pinned) and uninstalls it. An ippon pip installed is upgraded from PyPI and uninstalled by that environment's pip, or
by uv where the environment has no pip. An ippon installed from a Git URL or a folder is updated only from its source,
and one from a checkout (editable) stays in that checkout, which is the user's to delete.

An update replaces this process's files under it, and an uninstall deletes them, so everything either runs after its
command is imported first. After an update to a new version, the background servers that still run the old one stop.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, distribution
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from . import daemon, onboarding, processes
from .errors import InvalidRequest, RuntimeUnavailable

INSTALLER = "curl -fsSL https://sqwish.ai/ippon/install.sh | sh"
RECEIPT = "uv-receipt.toml"  # what uv writes at the root of a tool's environment


@dataclass(frozen=True)
class Command:
    """A command that changes this ippon's installation, and what to add to its environment."""

    argv: list[str]
    env: dict[str, str]


@dataclass(frozen=True)
class Installed:
    """Where this ippon is: its environment's folder (`sys.prefix`), the source it came from when that is not a
    package index (a checkout, a folder or a Git URL), whether that source is a checkout it runs from, and the pip
    and uv that can change it."""

    prefix: Path
    source: str | None = None
    editable: bool = False
    pip: bool = False
    uv: str | None = None

    def _tool(self) -> dict[str, str] | None:
        """For a uv tool, as install.sh makes it, the folders uv must be told: the tool's, and the one its command was
        linked into, as the receipt records it. uv links into the folder this shell names otherwise, so a folder set
        only at install time would leave a second `ippon` in ~/.local/bin. None for any other installation."""
        receipt = self.prefix / RECEIPT
        if not receipt.exists():
            return None
        if self.uv is None:
            raise RuntimeUnavailable(
                f"uv installed ippon and isn't on this Mac now. Run the installer again: {INSTALLER}"
            )
        env = {"UV_TOOL_DIR": str(self.prefix.parent)}
        commands = tomllib.loads(receipt.read_text())["tool"].get("entrypoints", [])
        if linked := next((c["install-path"] for c in commands if c.get("name") == "ippon"), None):
            env["UV_TOOL_BIN_DIR"] = str(Path(linked).parent)
        return env

    def _pip(self, *argv: str) -> Command:
        if self.pip:
            return Command([sys.executable, "-m", "pip", *argv], {})
        if self.uv is not None:
            return Command([self.uv, "pip", *argv[:1], "--python", sys.executable, *argv[1:]], {})
        raise RuntimeUnavailable(f"this Python has neither pip nor uv to change ippon with: {sys.executable}")

    def upgrade(self) -> Command:
        """The command that upgrades this ippon to the newest version its installation takes."""
        if (tool := self._tool()) is not None:
            assert self.uv is not None  # _tool raised otherwise
            return Command([self.uv, "tool", "upgrade", "ippon"], tool)
        if self.source is not None:
            raise InvalidRequest(
                f"this ippon was installed from {self.source}, so only that source updates it: "
                "`git pull` in a checkout, or install it from there again"
            )
        return self._pip("install", "--upgrade", "ippon")

    def removal(self) -> Command | None:
        """The command that removes the ippon command, or None for a checkout, which stays where it is."""
        if (tool := self._tool()) is not None:
            assert self.uv is not None
            return Command([self.uv, "tool", "uninstall", "ippon"], tool)
        if self.editable:
            return None
        return self._pip("uninstall", "-y", "ippon") if self.pip else self._pip("uninstall", "ippon")


def _direct_url() -> dict[str, Any]:
    """pip's record of the source this ippon came from (PEP 610), empty for one from a package index."""
    try:
        recorded = distribution("ippon").read_text("direct_url.json")
    except PackageNotFoundError:
        return {}
    return dict(json.loads(recorded)) if recorded else {}


def uv() -> str | None:
    """The uv on the PATH, else the one install.sh installed where uv's installer puts it."""
    places = (os.environ.get("UV_INSTALL_DIR"), os.environ.get("XDG_BIN_HOME"), str(Path.home() / ".local" / "bin"))
    found = shutil.which("uv")
    return found or next((str(Path(p) / "uv") for p in places if p and os.access(Path(p) / "uv", os.X_OK)), None)


def this() -> Installed:
    """This ippon's installation."""
    recorded = _direct_url()
    source = str(recorded["url"]) if "url" in recorded else None
    if source is not None and source.startswith("file://"):
        source = source.removeprefix("file://")
    editable = bool(recorded.get("dir_info", {}).get("editable"))
    return Installed(Path(sys.prefix), source, editable, find_spec("pip") is not None, uv())


def run(command: Command, doing: str) -> None:
    """Run `command`, its output shown as it goes; RuntimeUnavailable naming `doing` when it fails."""
    if subprocess.run(command.argv, env={**os.environ, **command.env}, check=False).returncode != 0:
        raise RuntimeUnavailable(f"the {doing} stopped: {' '.join(command.argv)} failed, as it says above")


def installed_version() -> str:
    """The version installed now, which an upgrade may have changed under this process."""
    done = processes.spawn([*processes.command(), "--version"])
    if done.returncode != 0:
        raise RuntimeUnavailable(f"ippon doesn't start after the update: {done.stderr.strip()}")
    return done.stdout.split()[-1]


def restart_servers(version: str) -> list[str]:
    """Stop each background server that runs an older ippon, so the next request starts it on `version`, and start
    the login server again at once. A server in a terminal of its own is the user's to restart. What was done, a line
    each."""
    done = []
    for server in daemon.running():
        if server.version == version:
            continue
        if server.log is None:
            done.append(f"the server on port {server.port} runs in a terminal: restart it there to run {version}")
            continue
        daemon.stop(server)
        if Path(server.log).name == onboarding.LOGIN_LOG and onboarding.from_login():
            onboarding.start_from_login()
            done.append(f"restarted the server ippon starts at login, on port {server.port}")
        else:
            done.append(f"stopped the server on port {server.port}: the next request starts it on {version}")
    return done
