# Releasing

ippon releases itself. Every Monday, a maintainer's Mac runs `scripts/release_main.py`, which releases `main` as the
next patch when `## Unreleased` in CHANGELOG.md has entries and `main`'s newest commit passed CI and the full suite on
a Mac's GPU, so a week's changes ship together. A bigger release is a maintainer's, with the same command and the version they choose. Either way it
pushes a version tag, and [.github/workflows/release.yml](../.github/workflows/release.yml) does the rest. This page
is for maintainers. It tells how a version of ippon is numbered, checked and published, and how its release notes are
written.

## Versions

A version is 3 numbers, `MAJOR.MINOR.PATCH`, such as `0.2.2`, and nothing else: no release candidates and no
development versions. Each release's number is higher than the last one's.

- The automatic release moves only the patch number, for fixes and for additions that change nothing a caller already
  relies on (`scripts/release.py --next`).
- A maintainer makes the bigger releases by hand and chooses their number. Before 1.0, the minor number moves for a
  release worth announcing and for anything a caller has to act on, such as a change to the request schema, a
  command's options or the Python API, a Python version dropped, or a cache that no longer loads.
- Between releases, `main` keeps the last released version, and changes collect under `## Unreleased` until the
  next one.

Integrations that wrap ippon (such as the Sqwish Labs SDK's Mac backend) rely on 5 stable calls, so every ippon release
must keep them working as they do: `Decider.load(model, precision=...)`, `Decider.sqwish(body)`,
`Decider.close()`, `Decider.name` and `DecisionError.kind`. If a release has to change one of them, coordinate the
change with downstream callers.

The version is written in 3 files, and `scripts/release.py` changes all of them together. One is `version` in
`pyproject.toml`, which is the package's version and the one that the release workflow checks the tag against. One is
`__version__` in `src/ippon/__init__.py`, which `ippon --version`, `info` and every bench and suite result report. The
third is `server.json`, the entry of the MCP Registry, which gives the version twice. The script also updates
`uv.lock` and `CHANGELOG.md`.

## What every release has passed

A release takes only a commit that passed both of these, so every change pushed to `main` has to be ready to ship.

1. CI on every supported Python, including installing and repairing the built wheel (`Format, lint, types and
   tests`, `Tests (Python 3.11)`, `Tests (Python 3.13)`, `Tests (Python 3.14)`, `Tests (Python 3.15)` and `Package`).
2. The full suite on an Apple-silicon Mac, with the tests that need a real GPU (`metal`, and `nax` on an M5). GitHub's
   macOS runners can't run those, so push to `main` with `uv run python scripts/push_main.py`. It runs
   `uv sync --locked`, format, lint, types and `pytest` on the committed tree, pushes it, and marks the commit with
   the status `Mac GPU suite`. After merging a pull request, run it on an up-to-date `main`: it pushes nothing and
   marks the merge commit.

Before such a push, the change itself meets the rest. A change to what a model computes passes
`ippon verify MODEL --reference R` within its bound on every model it reaches ([accuracy.md](accuracy.md)), and
`uv run python scripts/models_table.py docs/models.md` leaves no change. Any speed the README states was measured on
the code being released, as installed (`benchmarks/kit/summarize.py --docs --readme`, `benchmarks/kit/chart.py`).

To check the package by hand, for example after a change to how it is built, run these commands. They check that the
package builds, that its PyPI page has no relative link or image left, and that it installs into a clean environment.
CI's Package job and the release workflow check the first 2 on every build.

   ```sh
   uv build
   unzip -p dist/ippon-*.whl '*/METADATA' | grep -nE '\]\([^h#]|(src|srcset|href)="[^h#]'   # prints nothing
   uvx twine check --strict dist/*
   uv run python scripts/check_package.py --wheel dist/*.whl --out /tmp/ippon-release-checks --tests --seconds 60
   ```

`check_package.py` creates separate environments for Python 3.11, 3.12, 3.13, 3.14 and 3.15. It installs the wheel with
the dependencies in `uv.lock`, removes and restores MLX and NumPy, damages and repairs the native library, and
checks checkpoint errors. A tiny classifier answers against independent NumPy probabilities. CLI, HTTP and MCP
clients exercise idle unloading, concurrent requests, large-body rejection, forced termination, automatic restart
and clean shutdown. `--tests` also runs the full suite against each installed wheel. `--python 3.15` selects one
version. Each command's exit status gates the check, and JSON reports and logs remain under `--out` on failure.
Use `--install-only` to finish installation and dependency-repair checks without inference or server workloads.
Its reports say `scope: installation` and `serving: false`. You cannot combine it with `--tests`, and it does not
replace the full lifecycle release gate.

GitHub's macOS runners have no usable Apple GPU, so CI and the release workflow run `--install-only`. The serving
lifecycle, its load and the full installed-wheel suite run on a real Mac with the command above after a change to how
ippon is packaged, installed or served.

For a sustained check of a downloaded model, run this command with its text probability reference.

```sh
uv run python scripts/serving_lifecycle.py /absolute/path/to/model \
  --reference references/d1/d1-2B.json.gz --seconds 600 --clients 8 --out /tmp/ippon-load.json
```

Run it with the GPU otherwise idle. The check keeps 8 clients active, exercises queue backpressure and malformed
requests, and checks every successful answer against the reference's existing bound. It samples health and memory
every 5 seconds and fails if median footprint grows by more than 256 MiB between the first and last quarters.
The report records counts, probability error, latency observations and memory samples. These observations are
reliability evidence, with no benchmark speed claim. A finite run cannot establish the absence of a slow memory leak.
The check uses an isolated cache and offline model loading, then stops its servers and preserves their logs.

PyPI shows README.md without the repository around it, so the build rewrites its relative links
(`[tool.hatch.metadata.hooks.fancy-pypi-readme]` in `pyproject.toml`). Images point to
`raw.githubusercontent.com/sqwishai/ippon/main/...`, folders to `github.com/sqwishai/ippon/tree/main/...`
and files to `.../blob/main/...`. They point at `main`, so a file the README links to keeps its path, or every
published page that links to it breaks.

## The changelog

[CHANGELOG.md](../CHANGELOG.md) collects a line under `## Unreleased` for each change a caller can see or measure,
as it lands ([CONTRIBUTING.md](../CONTRIBUTING.md)).

1. Lines a caller has to act on (a renamed option, a dropped command) go under `### Before you upgrade` at the top of
   `## Unreleased`, each saying what to do. That part holds the automatic release, so a maintainer releases it by hand
   with a higher minor or major number.
2. Each line keeps its numbers and the machine they came from, and nothing is rounded into an adjective.
3. At a release, `scripts/release.py 0.2.0` makes `## Unreleased` the version's section, with its date, as in
   `## 0.2.0 (3 November 2026)`, and puts a new, empty `## Unreleased` above it.

## How a release is made

Every Monday at 03:17, `uv run python scripts/release_main.py` runs on a maintainer's Mac, from the launchd job below. In a
temporary clone of `main`, it releases nothing when `## Unreleased` has no entries, or when `main`'s newest commit
lacks a passing CI check or the `Mac GPU suite` status. It holds the release for a maintainer when `## Unreleased`
has a `### Before you upgrade` part, or when `main` breaks a caller of the last release. `scripts/surface.py` reads
both source trees and compares every name `ippon` exports, with its parameters, and every command with its options. A
name, method, command, option or parameter taken away, or one that a call must now give, holds the release, and the
notification names it. If such a change was meant, add a `### Before you upgrade` entry and release it by hand.
Otherwise it runs `scripts/release.py` with the next patch version, commits that
as `Release 0.2.2`, tags it `v0.2.2` and pushes both at once, with the maintainer's own access, which the rulesets on
`main` and on `v*` tags let through. If `main` moved meanwhile, the push fails and nothing is released, so run it again
by hand, or the next week's run tries again. The pushed tag starts the release workflow. A release, a held release and a release waiting on
its checks each show as a macOS notification.

For a bigger release, choose its number and run the same command with it. It makes the same checks, then releases
that version.

```sh
uv run python scripts/release_main.py --version 0.3.0
```

With `--dry-run`, either command makes the release commit and tag in the clone, shows them and pushes nothing.

A tag is `v` and the version exactly, for example `v0.3.0`. The release workflow refuses any other tag.

## What the release workflow does

A pushed tag that starts with `v` runs 4 jobs, only in the public repository.

| Job | Runs on | Does |
|---|---|---|
| Build | macOS 15 (Apple silicon) | stops unless the tag is `v` + `pyproject.toml`'s version, 3 numbers, and `CHANGELOG.md` has the version's notes. Runs `uv sync --locked`, format, lint, types and tests, `uv build`, `twine check --strict` and no relative links in the PyPI description. Builds with no cache, attests the sdist and wheel (`gh attestation verify FILE --repo sqwishai/ippon` checks one), writes `SHA256SUMS` and keeps `dist/` and the notes |
| Publish to PyPI | Ubuntu, environment `pypi` | uploads the sdist and wheel through trusted publishing, with GitHub's OIDC token and no stored PyPI token |
| Publish the GitHub release | Ubuntu | publishes the release for the tag, titled `ippon v0.2.0`, with the version's changelog section as its text and the sdist, wheel and `SHA256SUMS` attached |
| List the MCP server in the MCP Registry | Ubuntu | waits until PyPI serves the version, checks that `server.json` names it, then publishes `server.json` as `io.github.sqwishai/ippon` with `mcp-publisher` (pinned, its signature verified) and GitHub's OIDC token. The registry accepts the PyPI package because README.md, its PyPI description, has the line `mcp-name: io.github.sqwishai/ippon` |

Nothing is published unless the build and its tests pass.

### When a release goes wrong

A pushed tag can't be taken back cleanly, and PyPI never takes the same file name twice, even after a deletion. So a
release that goes wrong moves forward to the next number, never back to the same one.

- **The build failed.** Nothing is published. The tag and the release commit stay on `main`. Delete the tag with
  `git push origin :refs/tags/v0.2.2`, move the `## 0.2.2` section's entries back under `## Unreleased` with the fix's
  own, and release again. `scripts/release.py` counts from the higher of the last tag and `main`'s own version, so
  the next release takes 0.2.3 and 0.2.2 is never used.
- **PyPI has the version, and a later job failed** (the GitHub release or the MCP Registry). Run the failed jobs
  again from the workflow run's page. If one fails again because what it publishes is already there, check the
  release on GitHub or the listing in the registry, and the release is complete.
- **The PyPI upload failed part way**, with one of the sdist and wheel uploaded. Running the job again fails on the
  file PyPI already has. Yank the version on pypi.org, from the project's release page, then release the next patch.
- **A published release is broken.** Yank it on PyPI with the reason, so pip and uv skip it unless it is pinned, and
  release the fix as the next patch. Mark the GitHub release as broken in its title or notes rather than deleting it.
- **The automatic release's push failed** because `main` moved. Nothing was released. Run
  `uv run python scripts/release_main.py` again, or the next week's run tries again.

## One-time setup

PyPI publishes the project through a trusted publisher with these values. Change them on pypi.org under the
project's **Settings > Publishing**.

| Field | Value |
|---|---|
| PyPI project name | `ippon` |
| Owner | `sqwishai` |
| Repository name | `ippon` |
| Workflow name | `release.yml` |
| Environment name | `pypi` |

Add at least one other maintainer as an owner of the PyPI project.

Set up the GitHub environment. In the repository's **Settings > Environments**, create `pypi`, with no required
reviewers, so the automatic release runs on its own, and limit its deployments to tags matching `v*`, so a workflow on
any branch can't publish.

Set these repository settings.

- Branch protection on `main` requires a pull request and the CI checks to pass, with no force-pushes. The checks
  are `Format, lint, types and tests`, `Tests (Python 3.11)`, `Tests (Python 3.13)`, `Tests (Python 3.14)`,
  `Tests (Python 3.15)` and `Package`.
- A tag ruleset lets only maintainers create, move or delete tags matching `v*`, since a pushed tag publishes.
- The automatic release runs on a maintainer's Mac, whose access the rulesets let through, from a launchd job.
  GitHub's own Actions app can't be let through a repository's rulesets, which is why the release isn't made in a
  workflow. Save this as `~/Library/LaunchAgents/ai.sqwish.ippon-release.plist` with your checkout's path, then run
  `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/ai.sqwish.ippon-release.plist`. It runs every Monday at
  03:17, and a Mac asleep then runs it when it wakes.

  ```xml
  <?xml version="1.0" encoding="UTF-8"?>
  <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
  <plist version="1.0">
  <dict>
    <key>Label</key><string>ai.sqwish.ippon-release</string>
    <key>ProgramArguments</key>
    <array><string>/opt/homebrew/bin/uv</string><string>run</string><string>python</string><string>scripts/release_main.py</string></array>
    <key>WorkingDirectory</key><string>/path/to/ippon</string>
    <key>EnvironmentVariables</key>
    <dict><key>PATH</key><string>/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin</string></dict>
    <key>StartCalendarInterval</key><dict><key>Weekday</key><integer>1</integer><key>Hour</key><integer>3</integer><key>Minute</key><integer>17</integer></dict>
    <key>StandardOutPath</key><string>/tmp/ippon-release.log</string>
    <key>StandardErrorPath</key><string>/tmp/ippon-release.log</string>
  </dict>
  </plist>
  ```
- Private vulnerability reporting is on, as [SECURITY.md](../SECURITY.md) promises. Discussions are on, with Q&A
  and Ideas categories, where the issue forms and docs/suite.md send questions and suite results.

The workflow's jobs run only in a public repository (macOS runners are free there). The README's images on PyPI load from `raw.githubusercontent.com`, which serves a public repository only.

## Release notes

The notes are the version's changelog section, written for someone who decides whether to upgrade. They use the
changelog's voice, in plain sentences with every claim next to its measurement. The notes have these parts, in order.

1. An opening of 1 or 2 sentences on what the release does for a caller.
2. Before you upgrade, which says what a caller has to do (a dropped Python, a changed option), or nothing.
3. Measured changes as tables, each under a line that names the machine and versions. That line gives chip and
   memory, macOS, MLX, the 2 ippon versions compared, and how it was timed (for example, a fresh-process `bench --ab` with its
   rounds and requests). A speed table gives the model and build, the state size and question count, both medians
   and the percentage speed increase. An accuracy table gives the model, build and precision, the largest difference from the creator's
   fp32, the bound and the top answers that changed. Figures from another machine or a model card never go in these
   tables.
4. Everything else from the changelog section, as it is written there.
5. Install, which gives `pip install ippon==0.2.0`, and credit for
   contributors and for anyone who reported a vulnerability fixed in it ([SECURITY.md](../SECURITY.md)).
