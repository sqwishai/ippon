"""Answers checked against a reference: the accuracy contract every supported model and build is held to.

The reference is the model creator's own code run in fp32. A model's support in ippon, and each of its
precisions, is accepted only when on a fixed set of requests it renders the reference's tokens exactly,
every probability is within a stated bound of the reference's, and the most likely option is the same. A question
whose two most likely options are within the bound of each other in the reference is a near tie: a difference the
bound allows can swap them, so a changed top answer there is reported but is not a failure.
A precision that quantizes the weights as they load (q8, q6, q4) makes another model than the one the reference ran,
so it is graded by how far its answers move (drift.py): it passes when they stay close, under 10 points with no top
answer changed, and the requests past full precision's bound are listed.
Speed measured with other answers would not be a comparison.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from . import _emulate, drift
from ._portable import record
from .adapters.d1_typed import EDGE_STEP, grid
from .arch.common import is_placeholder, media_digest, media_of
from .compare_arms import ARM_DTYPE, agreement, answers, difference, lookup
from .decider import Decider
from .errors import DecisionError, InvalidRequest, UnsupportedModel
from .processes import run_json
from .questions import with_media
from .schema import Question, Request, Result, parse_request


@dataclass(frozen=True)
class Comparison:
    """One request: the largest difference of any probability, and whether every question's most likely
    option is the reference's."""

    max_abs_difference: float
    top_agrees: bool  # every question's top answer is the reference's, near ties aside
    near_ties: int = 0  # questions whose top answer changed where the reference's top two are within `tie`
    threshold_crossings: tuple[tuple[float, int], ...] = ()  # diagnostic: option probabilities crossing each threshold


def _margin(probabilities: Sequence[float]) -> float:
    first, second = sorted(probabilities, reverse=True)[:2] if len(probabilities) > 1 else (1.0, 0.0)
    return first - second


def compare(
    got: Sequence[Sequence[float]],
    want: Sequence[Sequence[float]],
    tie: float = 0.0,
    thresholds: Sequence[float] = (),
) -> Comparison:
    """Compare a request's answers, one probability list per question, with the reference's. A changed top answer
    where the reference's top two are at most `tie` apart counts as a near tie, not a disagreement."""
    diff, changed = difference(got, want)  # ValueError when they differ in shape
    if not got or any(not g for g in got):
        raise ValueError("nothing to compare")
    pairs = list(zip(got, want, strict=True))
    if any(not math.isfinite(p) for g, w in pairs for values in (g, w) for p in values):
        raise ValueError("answers and reference must contain finite probabilities")
    ties = sum(_margin(want[i]) <= tie for i in changed)
    crossings = tuple(
        (t, sum((a >= t) != (b >= t) for g, w in pairs for a, b in zip(g, w, strict=True))) for t in thresholds
    )
    return Comparison(
        max_abs_difference=diff, top_agrees=ties == len(changed), near_ties=ties, threshold_crossings=crossings
    )


# a typed answer's probabilities, held to the bound with all they hold (a choice of several's, each option's); the rest
# of a typed answer (a span and its text, a value, the choices, a box's edges, a count) is its pick, which must be the
# reference's, but for a value read off a grid (a box's edge, an estimate's) as many steps of its grid from it as the
# creator's own bf16 moves one (the reference's "grid_steps", one at least): a near tie, its mass reaching the level
# read about a step's edge. A reference names more of them in "typed_probabilities": values its model reads as a
# probability-weighted mean, not off a grid (vllm-sr MOBIUS's box edges)
TYPED_PROBABILITIES = frozenset(("found", "confidence", "presence", "probabilities", "probability", "noul", "visible"))


def typed_difference(
    got: Any,
    want: Any,
    step: float | None = None,
    probability: bool = False,
    keys: frozenset[str] = TYPED_PROBABILITIES,
) -> tuple[float, bool, bool]:
    """The largest difference of a typed answer's probabilities (those under `keys`) from the reference's, whether
    the rest of it is the same, and whether a value of its read off a grid is another but no more than `step` from the
    reference's (a near tie)."""
    if isinstance(want, Mapping) and isinstance(got, Mapping) and set(got) == set(want):
        parts = [typed_difference(got[k], want[k], step, probability or k in keys, keys) for k in want]
    elif isinstance(want, list) and isinstance(got, list) and len(got) == len(want):
        parts = [typed_difference(g, w, step, probability, keys) for g, w in zip(got, want, strict=True)]
    elif probability and _real(got) and _real(want):
        return abs(got - want), True, False
    elif step is not None and _real(got) and _real(want) and got != want:
        near = abs(got - want) <= step * (1 + 1e-9)
        return 0.0, near, near
    else:
        return 0.0, got == want, False
    return max((d for d, _, _ in parts), default=0.0), all(s for _, s, _ in parts), any(n for _, _, n in parts)


def grid_step(question: Question) -> float | None:
    """How far apart the values of a typed question's grid are: a box's edges' thousandths, an estimate's values (as
    Liquid's d1 lays them out, the one model that answers them); None for a question read off no grid."""
    if question.type in ("box", "boxes"):
        return EDGE_STEP
    if question.kind == "estimate" and question.range is not None:
        values = grid(*question.range, question.step)
        return values[1] - values[0]
    return None


def _real(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def compare_result(
    request: Request,
    result: Result,
    probabilities: Mapping[str, Sequence[float]],
    typed: Mapping[str, Any],
    tie: float,
    thresholds: Sequence[float] = (),
    grid_steps: int = 1,
    keys: frozenset[str] = TYPED_PROBABILITIES,
) -> Comparison:
    """A request's answers against expected ones: its plain questions' probabilities by `compare`, its typed
    questions' answers by `typed_difference` (a value read off a grid may be `grid_steps` of its steps away)."""
    plain = [question for question in request.questions if not question.typed]
    got = [list(result[question.id].probabilities) for question in plain]
    want = [list(probabilities[question.id]) for question in plain]
    scored = compare(got, want, tie=tie, thresholds=thresholds) if plain else Comparison(0.0, True)
    for question in (question for question in request.questions if question.typed):
        step = grid_step(question)
        step = None if step is None else step * max(1, grid_steps)
        far, same, near = typed_difference(result[question.id].typed, typed[question.id], step, keys=keys)
        scored = replace(
            scored,
            max_abs_difference=max(scored.max_abs_difference, far),
            top_agrees=scored.top_agrees and same,
            near_ties=scored.near_ties + near,
        )
    return scored


# -- a model against its creator's reference file ---------------------------------------------------------------------
#
# A reference file (made by references/<adapter>/make_reference.py, which runs the creator's own code in fp32 in its own
# environment) holds requests and, for each, the token ids of every prompt the creator's code reads, each question's
# probabilities in the request's option order (the model's, before the creator's server shapes its answer: a yes/no
# floor, which jumps at 0.5, or rounding; a format's `answer` returns them the same way), and the creator's input-token
# count, and for a typed question (Question.typed) its answer as the creator's server shapes it, compared by
# `typed_difference` (its probabilities, in "probabilities", only give the bound, and "grid_steps" how far the
# creator's own bf16 moves a value read off a grid):
#
#   {"schema": "ippon-reference/1", "model": {"repo": ..., "revision": ...}, "maker": {...}, "bound": 0.01,
#    "requests": [{"name": ..., "request": {...}, "prompts": [[ids...], ...], "probabilities": {"q": [...]},
#                  "answers": {"read": {"type": "text", ...}}, "input_tokens": 412}, ...]}
#
# and optionally "thresholds": [0.5, 0.7, 0.9] (probabilities whose crossings are counted, a diagnostic),
# "typed_probabilities": ["top", ...] (more keys of a typed answer held to the bound, `TYPED_PROBABILITIES`) and
# "reference_kind": "serving", "checkpoint_dequantized" or "original_fp32" (what the probabilities came from; the
# first two name an Ollama build's checkpoint identity as the model's "revision", which the loaded build must
# match: the SHA-256 of the sorted digests of its tensor blobs and the assets its adapter reads, ollama.py).

REFERENCE_SCHEMA = "ippon-reference/1"
# how far a probability may be from the reference's where the reference names no bound, and for --against, --invariance
BOUND = 0.01


def load_reference(path: str | Path) -> dict[str, Any]:
    """The reference at `path`; InvalidRequest when it can't be read or isn't a complete reference."""
    path = Path(path)
    try:
        raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
        reference = json.loads(raw)
    except (OSError, EOFError, ValueError) as error:  # unreadable, a broken gzip, or not JSON
        raise InvalidRequest(f"{path}: can't read a {REFERENCE_SCHEMA} file ({error})") from None
    if not isinstance(reference, dict) or reference.get("schema") != REFERENCE_SCHEMA:
        raise InvalidRequest(f"{path}: not a {REFERENCE_SCHEMA} file")
    requests = reference.get("requests")
    if not isinstance(requests, list) or not requests:
        raise InvalidRequest(f"{path}: the reference contains no requests")
    if reference.get("complete") is False or any(
        reference.get(key, len(requests)) != len(requests) for key in ("planned_requests", "completed_requests")
    ):
        raise InvalidRequest(f"{path}: reference generation is incomplete")
    return dict(reference)


def media_files(path: str | Path, reference: Mapping[str, Any]) -> Callable[[Mapping[str, Any]], dict[str, bytes]]:
    """A function giving a reference request's files by name: each of its `media` ([{name, sha256}]) read from the
    reference's `media_format.directory` (relative to a folder above the file: the repository's) and checked by its
    sha256. The request names them: its `images` (in order, an image sent twice named twice), its `audio` clip, its
    `videos`, and a spoken question's clip as {"type": "input_audio", "input_audio": {"file": NAME}}
    (`reference_request`)."""
    directory = reference.get("media_format", {}).get("directory")
    found = None
    if directory:
        found = next((d / directory for d in Path(path).resolve().parents if (d / directory).is_dir()), None)

    def read(case: Mapping[str, Any]) -> dict[str, bytes]:
        if not case.get("media"):
            return {}
        if found is None:
            raise FileNotFoundError(f"{path}: its media directory {directory!r} is not beside it")
        files = {}
        for item in case["media"]:
            data = (found / item["name"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError(f"{found / item['name']}: not the file the reference was made with")
            files[item["name"]] = data
        return files

    return read


def reference_request(case: Mapping[str, Any], files: Mapping[str, bytes]) -> Request:
    """A reference request as ippon takes it: its images, clip and videos, named in the reference, from `files`, and
    each spoken question's clip, named as its input_audio part's `file`, as that part's base64 `data`."""
    body: dict[str, Any] = dict(case["request"], images=None, audio=None, videos=None)
    questions = {}
    for name, q in body["questions"].items():
        said = q.get("instructions") if isinstance(q, Mapping) else None
        if isinstance(said, Mapping) and said.get("type") == "input_audio" and "file" in said.get("input_audio", {}):
            data = base64.b64encode(files[said["input_audio"]["file"]]).decode()
            q = dict(q, instructions={"type": "input_audio", "input_audio": {"data": data}})
        questions[name] = q
    clip = case["request"].get("audio")
    images = [files[n] for n in case["request"].get("images") or ()]
    videos = [files[n] for n in case["request"].get("videos") or ()]
    request = parse_request(dict(body, questions=questions))
    return with_media(request, images, None if clip is None else files[clip], videos)


@dataclass(frozen=True)
class RequestReport:
    name: str
    tokens_match: bool
    comparison: Comparison | None
    input_tokens_match: bool


@dataclass(frozen=True)
class Report:
    model: str
    bound: float
    requests: tuple[RequestReport, ...]
    against: str = "the reference"  # what the answers are compared with: a reference file, or another runtime
    notes: tuple[str, ...] = ()  # how the bound was found, when it was measured here
    # the precision ippon quantized the weights to as they loaded (q8), None for weights as published. Such a build is
    # another model than the one the reference ran, so full precision's bound only describes it: it is graded on
    # drift.py's scale, which `ippon setup` also shows for locally quantized builds
    quantized: str | None = None

    def _past(self, request: RequestReport) -> str | None:
        """How `request` misses the bound, said as a line; None within it."""
        found = request.comparison
        if found is None or (found.max_abs_difference <= self.bound and found.top_agrees):
            return None
        bound = f"full precision's bound {self.bound}" if self.quantized else f"bound {self.bound}"
        changed = "" if found.top_agrees else ", a different top answer"
        return f"{request.name}: {found.max_abs_difference:.5f} from {self.against} ({bound}){changed}"

    @property
    def failures(self) -> list[str]:
        out = []
        for r in self.requests:
            if not r.tokens_match:
                out.append(f"{r.name}: prompt tokens differ from the creator's")
            if self.quantized is None and (past := self._past(r)):
                out.append(past)
            if not r.input_tokens_match:
                out.append(f"{r.name}: input token count differs from the creator's")
        return out

    @property
    def level(self) -> drift.Level | None:
        """How far a build quantized here moves from full precision; None for weights as published."""
        compared = [r.comparison for r in self.requests if r.comparison is not None]
        if self.quantized is None or not compared:
            return None
        return drift.measured(self.worst, any(not c.top_agrees for c in compared))

    @property
    def passed(self) -> bool:
        return not self.failures and self.level in (None, "close")

    @property
    def worst(self) -> float:
        return max((r.comparison.max_abs_difference for r in self.requests if r.comparison), default=0.0)

    def text(self) -> str:
        if all(r.comparison is None for r in self.requests):
            lines = [f"{self.model}: {len(self.requests)} requests, prompt tokens and counts only"]
        else:
            versus = "" if self.against == "the reference" else f" against {self.against}"
            at, bound = (f" at {self.quantized}", "full precision's bound") if self.quantized else ("", "bound")
            lines = [
                f"{self.model}{at}{versus}: {len(self.requests)} requests, worst {self.worst:.5f} "
                f"({bound} {self.bound})"
            ]
        lines += [f"  {n}" for n in self.notes] + [f"  {f}" for f in self.failures]
        if self.quantized:
            lines += [f"  {past}" for r in self.requests if (past := self._past(r))]
        ties = [r.name for r in self.requests if r.comparison is not None and r.comparison.near_ties]
        if ties:
            lines.append(f"  a different top answer in a near tie (not a failure): {', '.join(ties)}")
        if self.level is not None:
            lines.append(f"{drift.TAG[self.level][0]} at {self.quantized}: {drift.SAYS[self.level]}")
        lines.append("passed" if self.passed else "failed")
        return "\n".join(lines)

    def to_json(self) -> dict[str, Any]:
        return record(
            {
                "model": self.model,
                "against": self.against,
                "notes": self.notes,
                "bound": self.bound,
                "worst": self.worst,
                "quantized": self.quantized,
                "level": self.level,
                "passed": self.passed,
                "failures": self.failures,
                "requests": [
                    {
                        "name": r.name,
                        "tokens_match": r.tokens_match,
                        "input_tokens_match": r.input_tokens_match,
                        "max_abs_difference": r.comparison.max_abs_difference if r.comparison else None,
                        "top_agrees": r.comparison.top_agrees if r.comparison else None,
                        "near_ties": r.comparison.near_ties if r.comparison else None,
                        "threshold_crossings": dict(r.comparison.threshold_crossings) if r.comparison else {},
                    }
                    for r in self.requests
                ],
            }
        )


def verify_model(
    model: str, reference: str | Path, *, layouts: Mapping[str, Path] | None = None, **load: Any
) -> Report:
    """Run every request of a reference file through `model` and compare tokens, probabilities and token counts;
    a tokens-only reference (no probabilities) checks the prompts and their count without running the model.
    `layouts` are references by attention layout (names.layout_references), one of which replaces `reference` when
    the model loads in its layout; a reference made in another layout than the model loads in is refused. `load` are
    `Decider.load`'s options (precision, profile, switches, chunk, ...)."""
    ref = load_reference(reference)
    tokens_only = all("probabilities" not in case for case in ref["requests"])
    reports = []
    options: dict[str, Any] = {"pin_memory": False, "prefix_disk": 0, **load, "warm_up": not tokens_only}
    with Decider.load(model, **options) as decider:
        layout = decider.details.get("attention_layout")
        chosen = (layouts or {}).get(layout) if layout is not None else None
        if chosen is not None:
            reference, ref = chosen, load_reference(chosen)
        made = ref.get("maker", {}).get("layout")
        if layout is not None and made is not None and made != layout:
            raise InvalidRequest(
                f"{model} loads in the {layout} layout and {Path(reference).name} was made in {made}: verify it "
                f"against a reference made in {layout} (--reference)"
            )
        media = media_files(reference, ref)
        image_token = ref.get("media_format", {}).get("image_token")
        audio_token = ref.get("media_format", {}).get("audio_token")
        video_token = ref.get("media_format", {}).get("video_token")
        bound = float(ref.get("bound", BOUND))
        typed_keys = TYPED_PROBABILITIES | frozenset(ref.get("typed_probabilities", ()))
        checkpoint = decider.details.get("checkpoint")
        same_checkpoint = ref.get("reference_kind") in ("serving", "checkpoint_dequantized")
        if same_checkpoint and checkpoint and ref.get("model", {}).get("revision") != checkpoint:
            raise UnsupportedModel("this same-checkpoint reference names a different Ollama checkpoint")
        with decider.uncached():  # every request read, even with kept answers on
            for case in ref["requests"]:
                request = reference_request(case, media(case))
                if "error" in case:  # a request the creator's code refuses: it matches when ippon refuses it too
                    try:
                        decider.render(request)
                    except DecisionError:
                        reports.append(RequestReport(case["name"], True, None, True))
                    else:
                        reports.append(RequestReport(case["name"], False, None, False))
                    continue
                decider.check_media(request)  # the format reads only the media it takes
                rendering = decider.format.render(request)
                # a media reference names the creator's image token (and audio and video tokens): its prompts are the
                # whole prompt with that token where the placeholders (arch/common) are, the clip's rows' the audio
                # token, the pictures' the image token, a picture made of two frames (a moment of a video, its
                # pixels [2, H, W, 3]) the video token, as is the rest (a video's frame pairs)
                if image_token is None:
                    text = [list(p.tokens) for p in rendering.prompts]
                else:
                    clips = [*request.audio, *(q.spoken for q in request.questions)]
                    heard = {media_digest(c.sha256) for c in clips if c is not None}
                    pictures = {media_digest(i.sha256) for i in request.images}
                    other = image_token if video_token is None else video_token
                    parts = {d: other if p.ndim == 4 else image_token for d, p in rendering.pixels.items()}
                    found = parts | dict.fromkeys(heard, audio_token) | dict.fromkeys(pictures, image_token)
                    text = [
                        [found.get(media_of(t)[0], other) if is_placeholder(t) else t for t in p.tokens]
                        for p in rendering.prompts
                    ]
                tokens_match = text == case["prompts"]
                if "probabilities" in case:
                    result = decider.answer(request)
                    comparison: Comparison | None = compare_result(
                        request,
                        result,
                        case["probabilities"],
                        case.get("answers", {}),
                        tie=bound,
                        thresholds=ref.get("thresholds", ()),
                        grid_steps=int(ref.get("grid_steps", 1)),
                        keys=typed_keys,
                    )
                    counted = result.response["usage"]["input_tokens"]
                else:  # a tokens-only reference: the prompts and their count, without running the model
                    comparison, counted = None, decider.format.usage(rendering)["input_tokens"]
                reports.append(
                    RequestReport(case["name"], tokens_match, comparison, case.get("input_tokens") in (None, counted))
                )
    kinds = {
        "serving": "the published runtime on this checkpoint",
        "checkpoint_dequantized": "this checkpoint dequantized in FP32",
        "original_fp32": "the creator's original FP32 checkpoint",
    }
    return Report(
        model,
        bound,
        tuple(reports),
        against=kinds.get(str(ref.get("reference_kind", "")), "the reference"),
        quantized=decider.details.get("weights"),  # only weights quantized by this load get a drift assessment
    )


# -- a build against another runtime of the same weights ------------------------------------------------------------
#
# A quantized build has no fp32 reference of its own: its creator's fp32 model is another model. What can be checked is
# that ippon computes, on the build's own weights, what the runtime the build was published for computes (the
# creator's MLX path for its MLX builds, a community port for a community build), the way a reference file holds a
# model to its creator's code: the arm (`compare_arms/`) runs in its own environment, as `bench --compare` runs it,
# once in fp32 on the build's weights (ARM_DTYPE, on the M4's exact kernels on an M5: the reference) and once as
# published (its own precision, as people run it), and the bound is the larger of BOUND and that published
# run's distance from its fp32 one. An arm that can't compute in fp32 is compared as published, with BOUND.


def _exact_environment() -> dict[str, str]:
    """An arm's environment for its fp32 run: ARM_DTYPE set and, on an M5, the M4's kernels (whose fp32 matmuls are
    exact where the M5's round to about TF32) unless a family is chosen already."""
    env = {**os.environ, ARM_DTYPE: "float32"}
    family = _emulate.architecture_for("m4", _emulate.chip_name())
    if family is not None and _emulate.VARIABLE not in env:
        env[_emulate.VARIABLE] = family
    return env


def verify_against(
    model: str,
    arm: str,
    cases: Sequence[Mapping[str, Any]],
    *,
    bound: float | None = None,
    **load: Any,
) -> Report:
    """Answer `cases` ([{name, request}]) with ippon and with `arm` ("name=python", an arm the model's adapter
    lists) on the same model directory, and compare each question's probabilities with the arm's in fp32; `bound`
    replaces the measured one. `load` are `Decider.load`'s options for ippon's side."""
    ((name, (python, script)),) = lookup.arms_for(model, [arm]).items()
    items = [{"warm": False, "gap": 0.0, "body": c["request"]} for c in cases]
    with tempfile.TemporaryDirectory(prefix="ippon-verify-") as tmp:
        requests = Path(tmp) / "requests.json"
        requests.write_text(json.dumps(items))

        def run(tag: str, env: dict[str, str] | None) -> dict[str, Any]:
            out = Path(tmp) / f"{tag}.json"
            return run_json([python, "-I", script, model, str(requests), str(out)], out, f"arm {name}", env)

        reference = run("fp32", _exact_environment())
        notes = []
        if reference.get("dtype") == "float32":
            published = run("published", None)
            distance = agreement(
                [r["answers"] for r in published["results"]], [r["answers"] for r in reference["results"]]
            )["max_probability_difference"]
            measured = round(distance + 5e-4, 4)
            notes.append(f"{name} as published ({published['runtime']}) is {measured - 5e-4:.5f} from its fp32")
            limit = max(BOUND, measured)
            against = f"{name} in fp32 ({reference['runtime']})"
        else:
            limit, against = BOUND, f"{name} ({reference['runtime']}; it has no fp32 run)"
    limit = limit if bound is None else bound
    reports = []
    options: dict[str, Any] = {"pin_memory": False, "prefix_disk": 0, **load}
    with Decider.load(model, **options) as decider, decider.uncached():
        for case, theirs in zip(cases, reference["results"], strict=True):
            response = decider.systemone(dict(case["request"]))
            mine, given = answers(response), theirs["answers"]
            if set(mine) != set(given) or any(set(mine[q]) != set(given[q]) for q in mine):
                raise UnsupportedModel(f"{case['name']}: {name} names other questions or options than ippon")
            got = [list(mine[q].values()) for q in mine]
            want = [[given[q][o] for o in mine[q]] for q in mine]
            counted = response["usage"]["input_tokens"]
            matched = theirs["input_tokens"] in (None, counted)
            reports.append(RequestReport(case["name"], True, compare(got, want, tie=limit), matched))
    return Report(model, limit, tuple(reports), against=against, notes=tuple(notes))
