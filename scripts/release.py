"""Set ippon's version everywhere it is written, for a release.

    uv run python scripts/release.py 0.3.0          # the version, uv.lock, ## Unreleased dated as 0.3.0's section and
                                                    # a new, empty ## Unreleased above it
    uv run python scripts/release.py --notes 0.3.0  # print a version's notes, its changelog section (the release
                                                    # workflow's GitHub release text)

A version is 3 numbers, MAJOR.MINOR.PATCH, higher than the last release's, with no pre-release or development forms.
It lives in pyproject.toml, src/ippon/__init__.py and server.json, the MCP Registry's entry (a test holds them
equal), and in uv.lock, which `uv lock` rewrites. A release needs a non-empty ## Unreleased section;
docs/releasing.md has the rest.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = re.compile(r"\d+\.\d+\.\d+")
TAG = re.compile(r"v(\d+\.\d+\.\d+)")
UNRELEASED = "## Unreleased\n"


def numbers(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def last_release() -> str:
    """The version the next release follows: the newest tag's, or main's own (pyproject.toml) when that is higher,
    after a release whose build failed and whose tag was deleted, so a number is never used twice."""
    tags = subprocess.run(
        ["git", "tag", "--list", "v*", "--sort=-v:refname"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    tagged = next(found[1] for tag in tags if (found := TAG.fullmatch(tag)))
    pinned = re.search(r'^version = "([^"]+)"$', (ROOT / "pyproject.toml").read_text(), re.MULTILINE)
    return max(tagged, pinned[1] if pinned else tagged, key=numbers)


def replace_once(path: Path, pattern: str, new: str) -> None:
    text = path.read_text()
    changed, count = re.subn(pattern, new, text, count=1, flags=re.MULTILINE)
    if count != 1:
        raise SystemExit(f"{path.relative_to(ROOT)}: no line matches {pattern!r}")
    path.write_text(changed)


def section(text: str, heading: str) -> str:
    """The body of the CHANGELOG section whose heading line starts with `heading`, or "" when there is none."""
    for part in text.split("\n## ")[1:]:
        if part.startswith(heading.removeprefix("## ")):
            return part.partition("\n")[2].strip()
    return ""


def notes(version: str) -> str:
    """A version's release notes: its dated section of CHANGELOG.md."""
    body = section((ROOT / "CHANGELOG.md").read_text(), f"## {version} (")
    if not body:
        raise SystemExit(f"CHANGELOG.md has no notes for {version}")
    return body


def changelog(version: str, today: dt.date) -> None:
    path = ROOT / "CHANGELOG.md"
    head, found, rest = path.read_text().partition(UNRELEASED)
    if not found or not rest.split("\n## ", 1)[0].strip():
        raise SystemExit("CHANGELOG.md has no ## Unreleased section with entries to release")
    # the next changes collect in a new, empty ## Unreleased above the release's own section
    path.write_text(f"{head}{UNRELEASED}\n## {version} ({today.day} {today:%B %Y})\n{rest}")


def main() -> None:
    args = sys.argv[1:]
    if len(args) == 2 and args[0] == "--notes" and VERSION.fullmatch(args[1]):
        print(notes(args[1]))
        return
    if len(args) != 1 or not VERSION.fullmatch(args[0]):
        raise SystemExit(__doc__)
    version = args[0]
    if numbers(version) <= numbers(last := last_release()):
        raise SystemExit(f"{version} isn't higher than the last release, {last}")
    replace_once(ROOT / "pyproject.toml", r'^version = "[^"]+"$', f'version = "{version}"')
    replace_once(ROOT / "src/ippon/__init__.py", r'^__version__ = "[^"]+"$', f'__version__ = "{version}"')
    server = json.loads((ROOT / "server.json").read_text())
    server["version"] = server["packages"][0]["version"] = version
    (ROOT / "server.json").write_text(json.dumps(server, indent=2, ensure_ascii=False) + "\n")
    changelog(version, dt.date.today())
    subprocess.run(["uv", "lock"], cwd=ROOT, check=True)
    print(f"ippon {version}: pyproject.toml, src/ippon/__init__.py, server.json, uv.lock and CHANGELOG.md updated")


if __name__ == "__main__":
    main()
