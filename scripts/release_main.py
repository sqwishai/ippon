"""Release main: every week from a maintainer's Mac, or by hand for a bigger release (docs/releasing.md).

    uv run python scripts/release_main.py                    # the automatic release: the next patch, if main is ready
    uv run python scripts/release_main.py --version 0.3.0    # a bigger release, with the version you choose
    uv run python scripts/release_main.py --dry-run [...]    # make the release commit and tag, and push nothing

main is ready when CHANGELOG.md's ## Unreleased has entries and main's newest commit passed CI's checks and carries
the `Mac GPU suite` status that scripts/push_main.py posts. The automatic release only moves the patch number. It holds
a ## Unreleased with a `### Before you upgrade` part, and a main whose public surface breaks a caller of the last
release (scripts/surface.py), for a maintainer to release by hand with a bigger version. The release is made in
a temporary clone, so no checkout is touched: scripts/release.py sets the version, and the commit `Release X.Y.Z` and
its tag `vX.Y.Z` are pushed together with the maintainer's own access, which the rulesets on main and on v* tags let
through. The pushed tag starts the release workflow. It prints, and shows as a macOS notification, whether it released
or holds a release, and exits 1 only on a failure.
"""

from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "sqwishai/ippon"
CHECKS = (  # CI's jobs (.github/workflows/ci.yml), as the branch ruleset requires them
    "Format, lint, types and tests",
    "Tests (Python 3.11)",
    "Tests (Python 3.13)",
    "Tests (Python 3.14)",
    "Tests (Python 3.15)",
    "Package",
)
GPU_SUITE = "Mac GPU suite"  # scripts/push_main.py's status


def run(*command: str, cwd: Path) -> str:
    done = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False)
    if done.returncode:
        raise SystemExit(f"{' '.join(command[:4])} failed: {(done.stderr or done.stdout).strip()}")
    return done.stdout.strip()


def not_ready(commit: str) -> str | None:
    """Why `commit` can't be released, or None when CI and the Mac GPU suite both passed on it."""
    for check in CHECKS:
        conclusion = run(
            "gh", "api", f"repos/{REPOSITORY}/commits/{commit}/check-runs?filter=latest&per_page=100",
            "--jq", f'[.check_runs[] | select(.name == "{check}") | .conclusion][0] // "missing"', cwd=ROOT,
        )  # fmt: skip
        if conclusion != "success":
            return f"CI's {check!r} is {conclusion}"
    state = run(
        "gh", "api", f"repos/{REPOSITORY}/commits/{commit}/status",
        "--jq", f'[.statuses[] | select(.context == "{GPU_SUITE}") | .state][0] // "missing"', cwd=ROOT,
    )  # fmt: skip
    return None if state == "success" else f"its {GPU_SUITE!r} status is {state} (scripts/push_main.py)"


def tell(message: str) -> None:
    """Print `message` and show it as a notification, for a run nobody watches (launchd's)."""
    print(message)
    script = f'display notification {json.dumps(message)} with title "ippon release"'
    subprocess.run(["osascript", "-e", script], capture_output=True, check=False)


def breaks(clone: Path, folder: Path) -> tuple[str, list[str]]:
    """The last release's tag, and what `clone` (main) breaks of that release's public surface (scripts/surface.py),
    each read from its source tree."""
    tags = run("git", "tag", "--list", "v*", "--sort=-v:refname", cwd=clone).split()
    last = next(tag for tag in tags if re.fullmatch(r"v\d+\.\d+\.\d+", tag))
    archive = subprocess.run(["git", "archive", last, "src"], cwd=clone, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(folder / "last", filter="data")
    surfaces = []
    for src, name in ((folder / "last" / "src", "last.json"), (clone / "src", "main.json")):
        (folder / name).write_text(run(sys.executable, "-I", "scripts/surface.py", str(src), cwd=clone))
        surfaces.append(str(folder / name))
    found = run(sys.executable, "-I", "scripts/surface.py", "--breaks", *surfaces, cwd=clone)
    return last, [line for line in found.splitlines() if line]


def main() -> None:
    args = sys.argv[1:]
    dry_run = "--dry-run" in args
    args = [arg for arg in args if arg != "--dry-run"]
    if args and (len(args) != 2 or args[0] != "--version"):
        raise SystemExit(__doc__)
    chosen = args[1] if args else None
    with tempfile.TemporaryDirectory(prefix="ippon-release-") as folder:
        clone = Path(folder) / "ippon"
        run("git", "clone", "--quiet", "--no-checkout", str(ROOT), str(clone), cwd=ROOT)  # local objects, no download
        run("git", "remote", "set-url", "origin", f"https://github.com/{REPOSITORY}.git", cwd=clone)
        run("git", "fetch", "--quiet", "--tags", "--force", "origin", "main", cwd=clone)
        run("git", "checkout", "--quiet", "--detach", "FETCH_HEAD", cwd=clone)
        commit = run("git", "rev-parse", "HEAD", cwd=clone)
        if chosen:
            version = chosen
        else:
            command = [sys.executable, "-I", "scripts/release.py", "--next"]
            picked = subprocess.run(command, cwd=clone, capture_output=True, text=True, check=False)
            if picked.returncode:  # a ### Before you upgrade part: the maintainer's release to make
                tell(f"ippon's automatic release holds main ({commit[:8]}): {picked.stderr.strip()}")
                return
            version = picked.stdout.strip()
        if not version:
            print(f"nothing to release: ## Unreleased has no entries on main ({commit[:8]})")
            return
        if reason := not_ready(commit):
            tell(f"not releasing ippon {version}: on main ({commit[:8]}), {reason}")
            return
        if not chosen:  # a patch breaks nothing; a bigger release, chosen by hand, may
            last, found = breaks(clone, Path(folder))
            if found:
                print("\n".join(found))
                more = f" and {len(found) - 2} more" if len(found) > 2 else ""
                tell(
                    f"ippon's automatic release holds main ({commit[:8]}): it breaks callers of {last} "
                    f"({'; '.join(found[:2])}{more}). Add a ### Before you upgrade entry and release it by hand "
                    "with a bigger version (scripts/release_main.py --version X.Y.Z)"
                )
                return
        run(sys.executable, "-I", "scripts/release.py", version, cwd=clone)
        # the maintainer who runs it, as their checkout names them
        name, email = (run("git", "config", key, cwd=ROOT) for key in ("user.name", "user.email"))
        identity = ["-c", f"user.name={name}", "-c", f"user.email={email}"]
        run("git", *identity, "commit", "--quiet", "-am", f"Release {version}", cwd=clone)
        run("git", *identity, "tag", "-a", f"v{version}", "-m", f"ippon {version}", cwd=clone)
        if dry_run:
            print(
                f"dry run: would release {version} from {commit[:8]}\n"
                + run("git", "show", "--stat", "HEAD", cwd=clone)
            )
            return
        # both or neither: if main moved meanwhile, the push fails and the next run tries again
        run("git", "push", "--quiet", "--atomic", "origin", "HEAD:main", f"v{version}", cwd=clone)
        tell(f"ippon {version} released: v{version} pushed on top of {commit[:8]}, the release workflow publishes it")


if __name__ == "__main__":
    main()
