"""H2O-Lightning-4B's calibration head Y_FR (calhead_head.py in the checkpoint, Apache-2.0), which its server applies
to every choice and yes/no answer in every mode: a per-question temperature from the answer's own probabilities and
the residual stream entering layers 10, 16, 21 and 26 at the prompt's last token, as the creator's numpy computes it.

The answer, formed at its type's temperature t, is taken back to T = 1 (p ** t, normalized); 16 features of it (12
used) and the residual's PCA projection feed a linear base plus the mean of small tanh nets, z = log(1 / T) clipped to
[zlo, zhi], and the served probabilities are p1 ** exp(z), normalized: the top option never changes.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import UnsupportedModel

FEATURES = [
    "log_top1", "margin", "entropy", "norm_entropy", "log_K", "is_yesno", "is_image", "log1p_input_tokens",
    "tw_gap_top1", "tw_tv", "tw_agree", "has_twoway", "rr_gap_top1", "rr_tv", "rr_disagree", "has_reread",
]  # fmt: skip
FEATURE_INDEX = [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15]
LAYERS = (10, 16, 21, 26)
POSITION = "last prompt token of the question's first engine call"


def to_t1(p: Sequence[float], t: float) -> list[float]:
    """Probabilities formed at temperature t taken back to T = 1."""
    q = [max(float(x), 1e-300) ** t for x in p]
    s = sum(q)
    return [x / s for x in q]


def rereads(first: Sequence[float], again: Sequence[float], top: int) -> list[float]:
    """The re-read features of a question read twice (each read at T = 1): the gap at the served top option, the
    total variation and whether the reads' top options differ, then 1 (a re-read happened)."""
    a = max(range(len(first)), key=first.__getitem__)
    b = max(range(len(again)), key=again.__getitem__)
    gap, tv = abs(first[top] - again[top]), 0.5 * sum(abs(x - y) for x, y in zip(first, again, strict=True))
    return [gap, tv, 1.0 - float(a == b), 1.0]


def features(p1: Sequence[float], yesno: bool, image: bool, tokens: int, reread: Sequence[float]) -> list[float]:
    """The 16 features of one answer at T = 1 (in its options' order; a yes/no answer as [P(yes), 1 - P(yes)]):
    its output block, the two-way block (constant in the fit) and the re-read block."""
    k = len(p1)
    ranked = sorted(p1, reverse=True)
    entropy = -sum(x * math.log(max(x, 1e-300)) for x in p1)
    out = [math.log(max(ranked[0], 1e-300)), ranked[0] - ranked[1], entropy, entropy / math.log(k), math.log(k)]
    out += [float(yesno), float(image), math.log1p(max(tokens, 0))]
    return [*out, 0.0, 0.0, 1.0, 0.0, *reread]


@dataclass(frozen=True)
class Head:
    """Y_FR's weights, from calhead_4b_yfr.json and the .npz it names."""

    d: int
    ep: int
    zlo: float
    zhi: float
    weights: dict[str, Any]
    nets: list[list[tuple[np.ndarray, np.ndarray]]]

    @classmethod
    def load(cls, manifest: Path, md5: str | None) -> Head:
        """The head the serve_config pins (`md5` of the manifest), refused when a file is not the pinned one or its
        capture is not this one."""
        raw = manifest.read_bytes()
        if md5 is not None and hashlib.md5(raw).hexdigest() != md5:
            raise UnsupportedModel(f"{manifest}: not the calibration head serve_config.json pins")
        d = json.loads(raw)
        r = d.get("residual") or {}
        if (d.get("kind"), d.get("features"), d.get("feature_index")) != ("Y_FR", FEATURES, FEATURE_INDEX) or (
            tuple(r.get("layers") or ()),
            r.get("position"),
        ) != (LAYERS, POSITION):
            raise UnsupportedModel(f"{manifest}: a calibration head other than Y_FR on layers {LAYERS}")
        path = manifest.parent / d["weights"]
        if hashlib.md5(path.read_bytes()).hexdigest() != d["weights_md5"]:
            raise UnsupportedModel(f"{path}: not the weights {manifest.name} pins")
        z = dict(np.load(path, allow_pickle=False))
        nets = [
            [(z[f"net{n}_W{k}"], z[f"net{n}_b{k}"]) for k in range(int(z["n_layers"]))] for n in range(int(z["n_nets"]))
        ]
        return cls(int(z["d"]), int(z["ep"]), float(z["zlo"]), float(z["zhi"]), z, nets)

    @property
    def width(self) -> int:
        """The residual's values: 4 layers of the model's hidden size."""
        return int(self.weights["pca_mu"].shape[-1])

    def z(self, x16: Sequence[float], residual: np.ndarray) -> float:
        """log(1 / T) for one answer: its 16 features and its residual [4 x hidden] (float16 values), as the
        creator's YFR.zs computes it."""
        w = self.weights
        f = np.atleast_2d(np.asarray([x16], float))[:, FEATURE_INDEX]
        zs = (np.atleast_2d(residual).astype(np.float32) - w["pca_mu"].astype(np.float32)) / w["pca_sd"].astype(
            np.float32
        )
        pc = (zs - w["pca_mean"]) @ w["pca_comp"][: self.d].T
        x = np.column_stack([f, pc])
        zb = np.clip(
            np.column_stack([np.ones(len(x)), (x - w["base_mu"]) / w["base_sd"]]) @ w["base_th"], self.zlo, self.zhi
        )
        if self.ep <= 0:
            return float(zb[0])
        xs = (x - w["scale_mu"]) / w["scale_sd"]
        outs = []
        for layers in self.nets:
            h = xs
            for k, (weight, bias) in enumerate(layers):
                h = h @ weight.T + bias
                if k < len(layers) - 1:
                    h = np.tanh(h)
            outs.append(h[:, 0])
        return float(np.clip(zb + np.mean(outs, 0), self.zlo, self.zhi)[0])

    def apply(self, p1: Sequence[float], x16: Sequence[float], residual: np.ndarray) -> list[float]:
        """The served probabilities: p1 ** exp(z), normalized."""
        beta = math.exp(self.z(x16, residual))
        q = [max(v, 1e-300) ** beta for v in p1]
        s = sum(q)
        return [v / s for v in q]
