"""A model's licence: what it is called and where to read it at the revision that runs, as one resolver (`resolve`)
that a download (pull, from the Hub's metadata) and a loaded model's provenance (`Result.diagnostics`, `/v1/models`,
from its folder) both read. ippon names the licence and links it, as `pull` and every answer show it, and never asks
to accept it: the terms bind whoever uses the weights, as with any package manager's downloads.

The catalogue's licence names it, for a repository one of its builds is in (verified.py); else the model card's
`license` (Hugging Face's identifier, shown as verified.LICENCES names it), or for a custom licence (`other`) its
`license_name`.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .names import in_repository
from .verified import LICENCES, OPEN

# what earlier versions wrote in ippon's settings, the licences a person accepted: `ippon remove all` still clears them
WRITES = ("licenses.json", "licenses.json.lock")
FILES = frozenset({"license", "license.md", "license.txt", "licence"})  # a repository's own licence file, any case
UNSTATED = "not stated: read the model's page"
URL = re.compile(r"[a-z][a-z0-9+.-]*://")
# a model card's front matter, as huggingface_hub's repocard finds it (REGEX_YAML_BLOCK); that module isn't imported
# for it, as it takes 230 ms where yaml takes 17 (M5 Pro)
FRONT_MATTER = re.compile(r"^(\s*---(?:\r\n|\r|\n))([\S\s]*?)((?:\r\n|\r|\n)---[ \t]*(\r\n|\n|$))")


@dataclass(frozen=True)
class Licence:
    name: str
    url: str
    key: str  # the licence's identity (sha256): one licence that several repositories share is listed once
    repo: str
    open: bool = False  # a permissive open-source licence (verified.OPEN)

    def to_json(self) -> dict[str, str]:
        return {"name": self.name, "url": self.url}


def resolve(
    repo: str | None,
    revision: str | None,
    card: Mapping[str, Any],
    files: Collection[str],
    *,
    known: str = "",
    folder: Path | None = None,
) -> Licence:
    """The licence of Hub repository `repo` at `revision` (or of a folder of no repository), from its model card's
    front matter (`card`) and the files it holds (`files`, by path in it): `known` names it when the caller knows the
    build, else the catalogue's (`names.in_repository`), else the card. Its URL is the repository's own licence file at
    `revision`, else the card's license_link, else the repository's page; for a folder of no repository, its
    licence file or model card."""
    listed = in_repository(repo)
    known = known or (listed.licence if listed else "")
    published = str(card.get("license") or "")
    custom = str(card.get("license_name") or "") if published in ("", "other") else ""
    if custom and " " not in custom:  # a slug (kettei-community-model-license-1.0): its words, versions kept
        custom = " ".join(w if any(c.isdigit() for c in w) else w.capitalize() for w in custom.split("-"))
    name = known or custom or LICENCES.get(published, published) or UNSTATED
    link = str(card.get("license_link") or "")
    if known or (published and published != "other"):  # a standard licence, the same wherever it is
        identity = (known or published).casefold().strip()
    else:  # a link to a file in the repository (LICENSE) is that repository's own licence: a URL can be shared
        identity = link if URL.match(link) else f"{repo}@{revision}/{link}"
    own = next((f for f in sorted(files) if Path(f).name.lower() in FILES), None) or (
        link if link and not URL.match(link) else None
    )
    page = f"https://huggingface.co/{repo}" if repo else ""
    if own and page:
        url = f"{page}/blob/{revision or 'main'}/{own}"
    elif own and folder is not None:
        url = str(folder / own)
    elif link:
        url = link
    elif page:
        url = f"{page}#license"
    else:
        url = str(folder / "README.md") if folder is not None and (folder / "README.md").is_file() else ""
    return Licence(name, url, hashlib.sha256(identity.encode()).hexdigest(), repo or "", identity in OPEN)


def of_metadata(metadata: Any) -> Licence:
    """The licence of a Hub repository at the commit its metadata (huggingface_hub's ModelInfo) resolved to."""
    raw = metadata.card_data
    card = raw.to_dict() if hasattr(raw, "to_dict") else dict(raw or {})
    files = [s.rfilename for s in metadata.siblings or ()]
    return resolve(str(metadata.id), str(metadata.sha), card, files)


def card(folder: Path) -> dict[str, Any]:
    """A model card's front matter (the YAML at the top of README.md, between `---` lines), found and read as
    huggingface_hub's repocard reads it for the Hub's metadata, so a loaded model's licence is the one its download
    asked about; {} for a card without front matter, or with front matter that isn't a YAML mapping."""
    import yaml

    try:
        found = FRONT_MATTER.search((folder / "README.md").read_text(encoding="utf-8-sig", errors="replace"))
        read = yaml.safe_load(found[2]) if found else None
    except (OSError, yaml.YAMLError):
        return {}
    return read if isinstance(read, dict) else {}


def of_folder(folder: Path, repo: str | None, revision: str | None, known: str = "") -> Licence:
    """The licence of a model read from `folder`, the snapshot of Hub repository `repo` at `revision` when it is one;
    `known` as `resolve` takes it."""
    files = [p.name for p in folder.iterdir()] if folder.is_dir() else []
    return resolve(repo, revision, card(folder), files, known=known, folder=folder)
