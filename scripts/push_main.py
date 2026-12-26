"""Push the committed HEAD to main once the full suite has passed on this Mac's GPU, and mark the commit so.

    uv run python scripts/push_main.py

GitHub's macOS runners have no usable Apple GPU, so CI cannot run the tests marked `metal` (and `nax` on an M5). This
script runs every check CI runs, plus those, on an Apple-silicon Mac with Metal, against the committed tree (tracked
files unchanged). When they pass, it pushes HEAD to origin's main and posts the commit status `Mac GPU suite` on it
with `gh`. scripts/release_main.py releases only a commit that carries that status (docs/releasing.md).
"""

from __future__ import annotations

import platform
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ElementTree
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTEXT = "Mac GPU suite"  # the commit status the release workflow looks for
CHECKS = [
    ["uv", "sync", "--locked"],
    ["uv", "run", "ruff", "format", "--check", "."],
    ["uv", "run", "ruff", "check", "."],
    ["uv", "run", "mypy"],
]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def run(command: list[str]) -> None:
    print("$", " ".join(command), flush=True)
    if subprocess.run(command, cwd=ROOT, check=False).returncode:
        raise SystemExit(f"{' '.join(command)} failed: nothing pushed")


def main() -> None:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise SystemExit("the suite that marks a commit runs on an Apple-silicon Mac")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("tracked files have changes: commit or stash them, so the suite runs on the commit it marks")
    commit = git("rev-parse", "HEAD")
    for command in CHECKS:
        run(command)
    metal = ["uv", "run", "python", "-c", "import mlx.core as mx; raise SystemExit(not mx.metal.is_available())"]
    if subprocess.run(metal, cwd=ROOT, check=False).returncode:
        raise SystemExit("Metal isn't available here, so the GPU tests would be skipped: nothing pushed")
    with tempfile.TemporaryDirectory() as folder:
        # the tests that need no GPU on every core (976 in 11 s instead of 76 s on an M5 Pro), then the GPU's one at a
        # time, so no two of them share the GPU
        cpu, gpu = Path(folder) / "cpu.xml", Path(folder) / "gpu.xml"
        run(["uv", "run", "pytest", "-q", "-n", "auto", "-m", "not metal and not nax", f"--junitxml={cpu}"])
        run(["uv", "run", "pytest", "-q", "-m", "metal or nax", f"--junitxml={gpu}"])
        counts = [
            {key: int(suite.get(key, 0)) for key in ("tests", "failures", "errors", "skipped")}
            for report in (cpu, gpu)
            for suite in ElementTree.parse(report).getroot().iter("testsuite")
        ]
        passed = sum(c["tests"] - c["failures"] - c["errors"] - c["skipped"] for c in counts)
    if git("rev-parse", "HEAD") != commit or git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("the checkout changed during the suite: nothing pushed")
    run(["git", "push", "origin", "HEAD:main"])
    chip = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True
    ).stdout.strip()
    description = f"{passed} passed on {chip}, macOS {platform.mac_ver()[0]}"
    fields = {"state": "success", "context": CONTEXT, "description": description}
    flags = [part for name, value in fields.items() for part in ("-f", f"{name}={value}")]
    run(["gh", "api", f"repos/{{owner}}/{{repo}}/statuses/{commit}", "--silent", *flags])
    print(f"pushed {commit[:8]} to main, marked {CONTEXT!r}: {description}")


if __name__ == "__main__":
    main()
