"""Release main as the version a maintainer chooses (docs/releasing.md).

    uv run python scripts/release_main.py --version 0.3.0              # release main as 0.3.0
    uv run python scripts/release_main.py --version 0.3.0 --dry-run    # make the release commit and tag, push nothing

It releases only a main whose newest commit passed CI's checks and carries the `Mac GPU suite` status that
scripts/push_main.py posts, with entries under CHANGELOG.md's ## Unreleased. The release is made in a temporary clone,
so no checkout is touched: scripts/release.py sets the version, and the commit `Release X.Y.Z` and its tag `vX.Y.Z` are
pushed together with the maintainer's own access, which the rulesets on main and on v* tags let through. The pushed tag
starts the release workflow. It exits 1 when it releases nothing.
"""

from __future__ import annotations

import subprocess
import sys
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


def main() -> None:
    args = sys.argv[1:]
    dry_run = "--dry-run" in args
    args = [arg for arg in args if arg != "--dry-run"]
    if len(args) != 2 or args[0] != "--version":
        raise SystemExit(__doc__)
    version = args[1]
    with tempfile.TemporaryDirectory(prefix="ippon-release-") as folder:
        clone = Path(folder) / "ippon"
        run("git", "clone", "--quiet", "--no-checkout", str(ROOT), str(clone), cwd=ROOT)  # local objects, no download
        run("git", "remote", "set-url", "origin", f"https://github.com/{REPOSITORY}.git", cwd=clone)
        run("git", "fetch", "--quiet", "--tags", "--force", "origin", "main", cwd=clone)
        run("git", "checkout", "--quiet", "--detach", "FETCH_HEAD", cwd=clone)
        commit = run("git", "rev-parse", "HEAD", cwd=clone)
        if reason := not_ready(commit):
            raise SystemExit(f"not releasing ippon {version}: on main ({commit[:8]}), {reason}")
        # refuses an empty ## Unreleased and a version that isn't higher than the last release's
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
        # both or neither: if main moved meanwhile, the push fails and nothing is released
        run("git", "push", "--quiet", "--atomic", "origin", "HEAD:main", f"v{version}", cwd=clone)
        print(f"ippon {version} released: v{version} pushed on top of {commit[:8]}, the release workflow publishes it")


if __name__ == "__main__":
    main()
