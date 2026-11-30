"""ippon's public surface, and the changes from one to the next that break a caller. The automatic release holds a
patch whose surface breaks the last release's (scripts/release_main.py), since a patch must break nothing a caller
relies on.

    python -I scripts/surface.py SRC               # the surface of the ippon source tree SRC (its src folder), as JSON
    python -I scripts/surface.py --breaks OLD NEW  # the breaking changes from surface file OLD to NEW, one a line

The surface is every name `ippon` exports (`__all__`), with the parameters of each function, class and public method,
and every command of the command line with its options and arguments. A change breaks a caller when it removes a name,
a method, a command, an option or a parameter, or makes a call give a parameter or argument it could leave out before.
Both trees are read as source, so neither is built or installed.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Any

VARIADIC = ("VAR_POSITIONAL", "VAR_KEYWORD")


class Built(Exception):
    """The command line's parser, caught as `main` is about to read the arguments with it."""

    def __init__(self, parser: argparse.ArgumentParser) -> None:
        super().__init__()
        self.parser = parser


def parameters(value: Any) -> list[list[Any]] | None:
    """A callable's parameters as [name, kind, has a default], or None when it has no signature to read."""
    try:
        signature = inspect.signature(value)
    except (TypeError, ValueError):
        return None
    return [[p.name, p.kind.name, p.default is not inspect.Parameter.empty] for p in signature.parameters.values()]


def python(ippon: Any) -> dict[str, Any]:
    exported: dict[str, Any] = {}
    for name in ippon.__all__:
        value = getattr(ippon, name)
        entry: dict[str, Any] = {"parameters": parameters(value) if callable(value) else None}
        if inspect.isclass(value):
            entry["members"] = {
                member: parameters(attribute) if callable(attribute) else None
                for member, attribute in inspect.getmembers(value)
                if not member.startswith("_")
            }
        exported[name] = entry
    return exported


def commands(cli: Any) -> dict[str, Any]:
    def built(parser: argparse.ArgumentParser, *args: Any, **kwargs: Any) -> Any:
        raise Built(parser)

    cli.Parser.parse_args = built
    try:
        cli.main(["--help"])
    except Built as caught:
        parser = caught.parser
    else:
        raise SystemExit("ippon's command line returned before it read its arguments")
    found: dict[str, Any] = {}

    def walk(name: str, parser: argparse.ArgumentParser) -> None:
        actions = parser._actions
        found[name] = {
            "options": sorted(o for a in actions for o in a.option_strings),
            "arguments": [
                [a.dest, a.nargs not in ("?", "*", argparse.REMAINDER)]
                for a in actions
                if not a.option_strings and not isinstance(a, argparse._SubParsersAction)
            ],
        }
        for action in actions:
            if isinstance(action, argparse._SubParsersAction):
                for command, sub in action.choices.items():
                    walk(f"{name} {command}", sub)

    walk("ippon", parser)
    return found


def surface(src: Path) -> dict[str, Any]:
    sys.path.insert(0, str(src))  # this tree's ippon, before any installed one
    import ippon
    from ippon import cli

    return {"python": python(ippon), "commands": commands(cli)}


def calls(where: str, before: list[list[Any]] | None, after: list[list[Any]] | None) -> list[str]:
    if before is None or after is None:
        return [] if before is None else [f"{where} can no longer be called"]
    now = {name: (kind, optional) for name, kind, optional in after}
    absorbs = any(kind == "VAR_KEYWORD" for _, kind, _ in after)
    found = []
    for name, kind, optional in before:
        if kind in VARIADIC:
            continue
        if name not in now and not absorbs:
            found.append(f"{where}() no longer takes {name}")
        elif optional and name in now and not now[name][1]:
            found.append(f"{where}() now needs {name}")
    had = {name for name, _, _ in before}
    found += [
        f"{where}() now needs {n}"
        for n, kind, optional in after
        if n not in had and not optional and kind not in VARIADIC
    ]
    return found


def breaks(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """What a caller of `old` would find broken in `new`, one line each."""
    found = []
    for name, entry in old["python"].items():
        if name not in new["python"]:
            found.append(f"ippon.{name} is gone")
            continue
        now = new["python"][name]
        found += calls(f"ippon.{name}", entry["parameters"], now["parameters"])
        for member, signature in (entry.get("members") or {}).items():
            members = now.get("members") or {}
            if member not in members:
                found.append(f"ippon.{name}.{member} is gone")
            else:
                found += calls(f"ippon.{name}.{member}", signature, members[member])
    for command, entry in old["commands"].items():
        if command not in new["commands"]:
            found.append(f"`{command}` is gone")
            continue
        now = new["commands"][command]
        found += [f"`{command} {option}` is gone" for option in entry["options"] if option not in now["options"]]
        if sum(required for _, required in now["arguments"]) > sum(required for _, required in entry["arguments"]):
            found.append(f"`{command}` needs another argument")
    return found


def main() -> None:
    args = sys.argv[1:]
    if len(args) == 3 and args[0] == "--breaks":
        old, new = (json.loads(Path(path).read_text()) for path in args[1:])
        print("\n".join(breaks(old, new)))
    elif len(args) == 1:
        print(json.dumps(surface(Path(args[0]).resolve()), indent=1, sort_keys=True))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
