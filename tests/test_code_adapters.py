"""Perplexity, d3 and MOBIUS: pinned creator prompts, code readouts, calibration and admission contracts."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from adapter_fixtures import cases, renderings, snapshot
from adapter_fixtures import question as q
from ippon import hub, locate
from ippon.adapter import AdapterBase, Hidden
from ippon.adapters.d3 import D3Format
from ippon.adapters.mobius import IMAGE, MobiusFormat
from ippon.adapters.mobius_extensions import EXTENSIONS, Extension
from ippon.adapters.mobius_values import normalize
from ippon.adapters.perplexity import (
    DEFAULT_MAX_LENGTH,
    LOCATE_FILES,
    MARKER,
    PROTOCOL,
    SEPARATOR,
    Located,
    Perplexity,
    PerplexityFormat,
    SpanHead,
    descriptions,
    escapes,
    located,
    sequence_limit,
    spans,
)
from ippon.answers import Answers
from ippon.arch.common import media_of
from ippon.arch.qwen35 import places
from ippon.errors import ContextTooLong, DecisionError, InvalidRequest, UnsupportedModel
from ippon.media.mobius import place
from ippon.media.qwen import ImageConfig, QwenImages
from ippon.model_dir import ModelDir
from ippon.readout import CODE_ROWS, CodeReadout
from ippon.schema import parse_request
from ippon.tokenizer import Tokenizer
from ippon.verify import load_reference, media_files, reference_request
from media_references import hub_files, load, no_tower

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "references" / "perplexity" / "pplx-decider-flash-v1.3.json.gz"
CODES = tuple([chr(65 + i) for i in range(26)] + [chr(65 + i // 26) + chr(65 + i % 26) for i in range(CODE_ROWS - 26)])
CONFIG = {  # the special-token fields of flash v1.3's tokenizer_config.json
    "bos_token": None,
    "eos_token": "<|im_end|>",
    "pad_token": "<|endoftext|>",
    "unk_token": None,
    "image_token": "<|image_pad|>",
    "video_token": "<|video_pad|>",
    "audio_token": "<|audio_pad|>",
    "vision_bos_token": "<|vision_start|>",
    "model_specific_special_tokens": {"audio_bos_token": "<|audio_start|>", "audio_eos_token": "<|audio_end|>"},
    "pad_token_type_id": 0,
}


def text_format() -> PerplexityFormat:
    """The format without a tokenizer: enough for the prompt's text and the answers."""
    return PerplexityFormat(None, CodeReadout(mx.zeros((CODE_ROWS, 4)), CODES, 1.5), escapes(CONFIG), 0, 1)  # type: ignore[arg-type]


def test_escapes_are_read_from_every_special_token_field_longest_first() -> None:
    """transformers' all_special_tokens, the marker and the separator (the set flash v1.3's config gives is held
    against the creator's by test_prompts_and_escapes_match_the_makers_path): an extra token given as text or as an
    object, longest first, so a token that contains another is neutralized whole."""
    lengths = [len(t) for t in escapes(CONFIG)]
    assert lengths == sorted(lengths, reverse=True)
    assert escapes({"extra_special_tokens": ["<x>", {"content": "<yy>"}]}) == (SEPARATOR, MARKER, "<yy>", "<x>")


def test_option_texts_follow_the_maker() -> None:
    assert descriptions(q({"type": "choice", "criteria": {"a": None, "b": {"why": 1}}})) == ["a", 'b: {"why": 1}']
    assert descriptions(q({"type": "noul", "instructions": "x"})) == ["No / false", "Yes / true"]
    assert descriptions(q({"type": "noul", "instructions": "x", "criteria": {"true": "It is"}})) == [
        "No / false",
        "It is",
    ]


def test_answers_have_the_makers_shape() -> None:
    fmt = text_format()
    probabilities, yes = fmt.answer(q({"type": "noul", "instructions": "x"}), [0.25, 0.75])
    assert probabilities == (0.75, 0.25)  # option order: true, false
    assert yes == {"type": "noul", "noul": 0.75}
    _, choice = fmt.answer(q({"type": "choice", "criteria": {"a": None, "b": None, "c": None}}), [0.2, 0.6, 0.2])
    assert choice["choice"] == "b"
    assert choice["confidence"] == pytest.approx((0.6 - 1 / 3) / (2 / 3))
    _, score = fmt.answer(q({"type": "score", "criteria": ["low", "mid", "high"]}), [0.0, 0.5, 0.5])
    assert score["score"] == pytest.approx(1.5)
    assert score["confidence"] == pytest.approx(1.0 - 0.5 / (2 / 3))
    assert list(score["legend"].values()) == ["low", "mid", "high"]


def test_scores_take_the_first_codes_at_the_calibrated_temperature() -> None:
    from ippon.adapter import Rendering

    readout = mx.array([[1.0, 0.0], [0.0, 1.0], [5.0, 5.0]])
    fmt = PerplexityFormat(None, CodeReadout(readout, CODES, 2.0), escapes({}), 0, 1)  # type: ignore[arg-type]
    request = parse_request({"state": "s", "questions": {"q": {"type": "noul", "instructions": "x"}}})
    out = fmt.scores(Rendering(request, ()), Hidden({"q": mx.array([[9.0, 9.0], [3.0, 1.0]])}))
    assert mx.allclose(out["q"], mx.softmax(mx.array([3.0, 1.0]) / 2.0)).item()


def test_recognised_by_its_protocol(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    assert not Perplexity().matches(ModelDir.open(tmp_path))
    (tmp_path / "joint_config.json").write_text(json.dumps({**PROTOCOL, "max_questions": None}))
    assert Perplexity().matches(ModelDir.open(tmp_path))
    (tmp_path / "joint_config.json").write_text(json.dumps({**PROTOCOL, "version": 3}))
    assert not Perplexity().matches(ModelDir.open(tmp_path))


def real_format(file: Path = FULL) -> tuple[PerplexityFormat, dict[str, Any]]:
    reference = load_reference(file)
    files = hub_files(reference["model"], ("tokenizer.json", "tokenizer_config.json"))
    config = json.loads(Path(files["tokenizer_config.json"]).read_text())
    tok = Tokenizer.from_file(Path(files["tokenizer.json"]), config)  # as LoadContext.tokenizer loads it
    marker, separator = tok.token_id(MARKER), tok.token_id(SEPARATOR)
    assert marker is not None
    assert separator is not None
    readout = CodeReadout(mx.zeros((CODE_ROWS, 4)), CODES, 1.5)
    window = reference["maker"].get("max_length", DEFAULT_MAX_LENGTH)
    return PerplexityFormat(tok, readout, escapes(config), marker, separator, window=window), reference


def test_overlength_plans_match_the_maker_before_any_inference(tmp_path: Path) -> None:
    for name in ("overlength.json.gz", "overlength-default.tokens.json.gz"):
        fmt, reference = real_format(FULL.with_name(name))
        for case in reference["requests"]:
            request = parse_request(case["request"])
            if "error" in case:
                with pytest.raises(ContextTooLong, match="with the state and images"):
                    fmt.render(request)
                continue
            rendering = fmt.render(request)
            assert [list(p.tokens) for p in rendering.prompts] == case["prompts"], case["name"]
            assert fmt.input_tokens(rendering) == case["input_tokens"]
            assert [r.question for p in rendering.prompts for r in p.readouts] == [q.id for q in request.questions]

    fmt, reference = real_format(FULL.with_name("overlength.json.gz"))
    request = parse_request(reference["requests"][0]["request"])
    length = max(len(p.tokens) for p in fmt.render(request).prompts)
    fmt.window = length
    assert len(fmt.render(request).prompts) == len(request.questions)  # equal to the limit is allowed
    fmt.window -= 1
    with pytest.raises(ContextTooLong):
        fmt.render(request)
    fmt.window = None
    assert len(fmt.render(request).prompts) == len(request.questions)

    (tmp_path / "config.json").write_text("{}")
    model = ModelDir.open(tmp_path)
    assert sequence_limit(model) == DEFAULT_MAX_LENGTH
    for value in (False, 0, -1, 1.5, "256"):
        with pytest.raises(UnsupportedModel, match="max_length"):
            sequence_limit(ModelDir.open(tmp_path, {"ippon.json": {"max_length": value}}))


def test_prompts_and_escapes_match_the_makers_path() -> None:
    fmt, reference = real_format()
    assert set(fmt.neutralized) == set(reference["maker"]["escapes"])
    renderings(fmt, reference["requests"], 12)


def test_locate_prompts_rows_and_offsets_match_the_makers_path() -> None:
    """flash v1.3's Locate code (references/perplexity/make_locate_reference.py): the decision questions' sequences,
    then the Locate questions in one, halved where they do not fit the window (a 180-token one), each half with the
    whole state; the rows the span head reads (the state's tokens, then each marker) and their characters in the
    state; the marker neutralized in the state and in the instructions; the usage. A request the creator refuses is
    refused, a lone question past the window too."""
    for name in ("pplx-decider-flash-v1.3-locate.json.gz", "locate-split.tokens.json.gz"):
        fmt, reference = real_format(FULL.with_name(name))
        folder = hub_files(reference["model"], (LOCATE_FILES[0],))[LOCATE_FILES[0]].parents[1]
        loaded = located(ModelDir.open(folder), None, None, fmt.tokenizer, fmt.neutralized)  # type: ignore[arg-type]
        fmt.locate = dataclasses.replace(loaded, load=lambda: SpanHead({}, 128, 128))  # rendering reads no weights
        assert set(fmt.locate.neutralized) == set(reference["maker"]["escapes"])
        for case in reference["requests"]:
            request = parse_request(case["request"])
            if "error" in case:
                with pytest.raises(DecisionError):
                    fmt.render(request)
                continue
            rendering = fmt.render(request)
            assert isinstance(rendering.meta, Located)
            assert [list(p.tokens) for p in rendering.prompts] == case["prompts"], case["name"]
            rows = [[r.position for r in p.readouts] for p in rendering.prompts if p.adapter]
            assert rows == case["locate_rows"], case["name"]
            assert [list(pair) for pair in rendering.meta.offsets] == case["locate_offsets"], case["name"]
            assert fmt.input_tokens(rendering) == case["input_tokens"], case["name"]


def test_locate_spans_follow_the_makers_span_head() -> None:
    """Locate's span head and spans against a numpy port of the creator's SpanHead.predict (recipe v3) and of how
    LocateAdapter._forward reads its spans: each question's best starts and ends (fewer than the state's tokens), the
    spans no longer than max_span, past the question's threshold, as characters less the whitespace at their ends, one
    span for the same characters at its best score, in order."""
    rng = np.random.default_rng(7)
    hidden, width, proposals, max_span = 24, 16, 8, 6
    shapes = {"ts": width, "te": width, "qs": width, "qe": width, "qp": width, "thresholds": 3}
    w = {f"{k}.weight": rng.normal(0, 0.4, (n, hidden)) for k, n in shapes.items()}
    w |= {f"{k}.bias": rng.normal(0, 0.1, n) for k, n in shapes.items()}
    w |= {"start_bias": np.array(0.3), "end_bias": np.array(-0.2), "width_bias.weight": rng.normal(1.0, 0.5, (32, 1))}
    w["thresholds.bias"][2] = -2.0  # most spans pass: those that trim to the same characters keep the best score
    words = ["Ana", " ", "met", "  ", "Wei", " in", " Oslo", "\n", " on", " 1", " May", " ", "."]
    text = "".join(words)
    ends = np.cumsum([len(word) for word in words])
    offsets = [(int(e) - len(word), int(e)) for word, e in zip(words, ends, strict=True)]
    document, labels = rng.normal(0, 1, (len(words), hidden)), rng.normal(0, 1, (3, hidden))

    def linear(x: np.ndarray, name: str) -> np.ndarray:
        return np.asarray(x @ w[f"{name}.weight"].T + w[f"{name}.bias"])

    ts, te, qs, qe, qp = (linear(document if k[0] == "t" else labels, k) for k in ("ts", "te", "qs", "qe", "qp"))
    start = qs @ ts.T / np.sqrt(width) + w["start_bias"]
    end = qe @ te.T / np.sqrt(width) + w["end_bias"]
    thresholds = linear(labels, "thresholds")
    head = SpanHead({k: mx.array(v, dtype=mx.float32) for k, v in w.items()}, proposals, max_span)
    found = np.array(head.candidates(mx.array(document, mx.float32), mx.array(labels, mx.float32)))
    kept = 0
    for i in range(len(labels)):
        firsts, lasts = np.argsort(-start[i])[:proposals], np.argsort(-end[i])[:proposals]
        grid = (ts[firsts] * np.tanh(qp[i])) @ te[lasts].T / np.sqrt(width)
        widths = lasts[None, :] - firsts[:, None] + 1
        buckets = np.clip(np.floor(np.log2(np.maximum(widths, 1))), 0, 31).astype(int)
        grid += start[i][firsts][:, None] + end[i][lasts][None, :] + w["width_bias.weight"][buckets, 0]
        grid = np.where((widths <= 0) | (widths > max_span), -np.inf, grid)
        probabilities = 1 / (1 + np.exp(-(grid - thresholds[i, 2])))
        assert not np.any(np.abs(probabilities - 0.5) < 1e-3)  # no span this close to the cutoff
        best: dict[tuple[int, int], float] = {}
        for r, c in zip(*np.nonzero(probabilities >= 0.5), strict=True):
            a, b = offsets[firsts[r]][0], offsets[lasts[c]][1]
            a += len(text[a:b]) - len(text[a:b].lstrip())
            b -= len(text[a:b]) - len(text[a:b].rstrip())
            if a < b:
                best[a, b] = max(probabilities[r, c], best.get((a, b), 0.0))
        got = spans(text, offsets, found[i], proposals, 0.5)
        assert [(s["start"], s["end"]) for s in got] == sorted(best)
        assert [s["text"] for s in got] == [text[a:b] for a, b in sorted(best)]
        np.testing.assert_allclose([s["score"] for s in got], [best[k] for k in sorted(best)], atol=1e-5)
        kept += len(got)
    assert kept > 5


def test_image_prompts_and_positions_match_the_makers_path() -> None:
    """flash v1.3's own Encoder on image requests (references/perplexity/make_media_reference.py): every sequence's
    ids with each image's rows, their multimodal positions, each image's pixels, and the usage."""
    from ippon.adapters.qwen import MIN_PIXELS
    from ippon.media import qwen
    from ippon.media.qwen import QwenImages
    from media_references import check_image_requests, hub_files, load, no_tower

    reference = load(FULL.with_name("pplx-decider-flash-v1.3-media.json.gz"))
    names = ("tokenizer_config.json", "processor_config.json", "config.json", "decision_config.json")
    files = hub_files(reference["model"], ("tokenizer.json", *names))
    configs = {n: json.loads(files[n].read_text()) for n in names}
    tok = Tokenizer.from_file(files["tokenizer.json"], configs["tokenizer_config.json"])
    marker, separator = tok.token_id(MARKER), tok.token_id(SEPARATOR)
    assert marker is not None
    assert separator is not None
    ceiling = configs["decision_config.json"]["max_pixels"]
    image = qwen.ImageConfig.from_hf(configs["processor_config.json"]).pixels(MIN_PIXELS, ceiling)
    assert reference["maker"]["pixels"] == {"min": MIN_PIXELS, "max": ceiling}
    images = QwenImages(image, False, configs["config.json"]["image_token_id"], no_tower)
    assert images.token == tok.token_id("<|image_pad|>")
    readout = CodeReadout(mx.zeros((CODE_ROWS, 4)), CODES, 1.5)
    fmt = PerplexityFormat(tok, readout, escapes(configs["tokenizer_config.json"]), marker, separator, images)
    assert check_image_requests(fmt, reference, image) >= 25


SIZES = {  # the checkpoints the references were made from
    "d3-mini": "c5aa751c277d26905c28747706023709ea56324b",
    "d3.1-nano": "2235850e24a41221d669e87578e87f845dd3388b",  # prefix_bidir: a state block, then each question
}


def d3_format(name: str = "d3-mini") -> D3Format:
    directory = snapshot(f"vllm-sr/{name}", SIZES[name], "tokenizer.json", "decision_config.json")
    config = json.loads((directory / "decision_config.json").read_text())
    readout = CodeReadout(mx.zeros((255, 1)), tuple(config["codes"]), 1.0)
    blocked = config.get("attention_mode") == "prefix_bidir"
    return D3Format(Tokenizer.from_file(directory / "tokenizer.json"), readout, blocked=blocked)


@pytest.mark.parametrize("name", list(SIZES))
def test_prompts_and_token_counts_match_vllm_srs_own_runtime(name: str) -> None:
    fmt = d3_format(name)
    renderings(fmt, cases(ROOT / f"references/d3/{name}.json.gz"), 18)


def test_answers_take_d3s_shape() -> None:
    fmt = D3Format(None, CodeReadout(mx.zeros((255, 1)), ("A",), 1.0))  # type: ignore[arg-type]
    probs, answer = fmt.answer(q({"type": "noul"}), [0.25, 0.75])  # prompt order: false, true
    assert probs == (0.75, 0.25)
    assert answer == {"type": "noul", "noul": 0.75}
    _, answer = fmt.answer(q({"type": "choice", "criteria": ["a", "b"]}), [0.5, 0.5])
    assert answer["confidence"] == pytest.approx(0.0)  # 1 - normalized entropy
    _, answer = fmt.answer(q({"type": "score", "criteria": ["low", "mid", "high"]}), [0.0, 0.0, 1.0])
    assert answer["score"] == 2.0
    assert answer["confidence"] == 1.0


MOBIUS = "4b60ab29d4ad62381f4af3deffca7c731031cc88"  # vllm-sr/mobius-1-flash, which its reference was made from


def mobius_format() -> MobiusFormat:
    directory = snapshot("vllm-sr/mobius-1-flash", MOBIUS, "tokenizer.json", "decision_config.json")
    config = json.loads((directory / "decision_config.json").read_text())
    return MobiusFormat.of(directory / "tokenizer.json", config, CodeReadout(mx.zeros((255, 1)), config["codes"], 1.0))


def test_mobius_prompts_and_token_counts_match_its_creators_code() -> None:
    """Every prompt of the reference, with its state block, the questions listed in front of the state (none past
    64, or when the list would pass 65,536 tokens) and each set read as one question an option."""
    renderings(
        mobius_format(), [c for c in cases(ROOT / "references/mobius/mobius-1-flash.json.gz") if "prompts" in c], 20
    )


def test_a_mobius_set_answers_as_its_creators_server_gives_it() -> None:
    """A set comes back as a noul for each option, "<set>.<option>", in its place among the answers, with the
    options over its threshold in "sets" and the threshold in "thresholds"."""
    fmt = mobius_format()
    request = parse_request(
        {
            "state": "Order 1182 arrived with a cracked lid and a missing charger.",
            "questions": {
                "broken": {"type": "noul", "instructions": "Is anything broken?"},
                "issues": {"type": "set", "criteria": {"damage": "damaged", "missing": "missing", "late": "late"}},
            },
        }
    )
    rendering = fmt.render(request)
    issues = request.questions[1]
    typed = fmt.typed_answer(rendering, issues, mx.array([[0.1, 0.9], [0.4, 0.6], [0.8, 0.2]]))
    response = fmt.respond(rendering, {"answers": {"broken": {"type": "noul", "noul": 0.7}, "issues": typed}})
    assert response["answers"] == {
        "broken": {"type": "noul", "noul": 0.7},
        **{
            f"issues.{o}": {"type": "noul", "noul": pytest.approx(p)}
            for o, p in (("damage", 0.9), ("missing", 0.6), ("late", 0.2))
        },
    }
    assert response["sets"]["issues"]["selected"] == ["damage", "missing"]
    assert response["thresholds"] == {"issues": 0.5}
    # a question with the name of a set's option would lose one of the two answers: refused, whichever comes first
    questions = (*request.questions, dataclasses.replace(request.questions[0], id="issues.damage"))
    for order in (questions, questions[::-1]):
        with pytest.raises(InvalidRequest, match=r"issues\.damage: two answers"):
            fmt.render(dataclasses.replace(request, questions=order))


def test_a_mobius_value_reads_as_its_creators_code_reads_it() -> None:
    """A number in a locale's marks reads as vllm-sr's normalizer reads it, and one written with an exponent past the
    28 digits a decimal holds, where that code raises, reads whole."""
    assert normalize("number", "1.234,50 €", "de") == {"value": "1234.50", "unit": "€", "ambiguous": False}
    assert (normalize("number", "1.50e2", "en") or {}).get("value") == "150"
    assert (normalize("number", "3e100", "en") or {}).get("value") == "3" + "0" * 100


def distinct(pictures: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each picture once, in the order it is first shown: the creator's code resizes a picture again for each read and
    each place that shows it, where ippon resizes it once."""
    return list({p["sha256"]: p for p in pictures}.values())


def shown(rendering: Any) -> list[dict[str, Any]]:
    """Each picture ippon gives the model, as its vision code resized it, in the order the prompts first show it, and
    a track moment as its two frames (`distinct`)."""
    starts = [media_of(t)[0] for p in rendering.prompts for t in p.tokens if t < 0 and media_of(t)[1] == 0]
    frames = [f for d in starts for p in [rendering.pixels[d]] for f in (p if p.ndim == 4 else [p])]
    return distinct([{"size": list(f.shape[:2]), "sha256": hashlib.sha256(f.tobytes()).hexdigest()} for f in frames])


def test_mobius_media_prompts_positions_and_pictures_match_its_creators_code() -> None:
    """vllm-sr's code on image, video and PDF requests (references/mobius/make_reference.py): every prompt, with a
    picture's rows where the creator's has its image token; every row's (t, h, w) position; each picture's size and
    pixels as its vision code resizes them, in order; the usage. A request the creator refuses is refused. A request
    sent again shows the same pictures."""
    path = ROOT / "references/mobius/mobius-1-flash-media.json.gz"
    reference = load(path)
    directory = snapshot("vllm-sr/mobius-1-flash", MOBIUS, "processor_config.json")
    fmt = mobius_format()
    image = ImageConfig.from_hf(json.loads((directory / "processor_config.json").read_text()))
    fmt.images = QwenImages(image, False, fmt.control[IMAGE], no_tower, budget=None)
    token, files = reference["media_format"]["image_token"], media_files(path, reference)
    for case in reference["requests"]:
        request = reference_request(case, files(case))
        if "error" in case:
            with pytest.raises(DecisionError):
                fmt.render(request)
            continue
        rendering = fmt.render(request)
        assert shown(rendering) == distinct(case["pictures"]), case["name"]
        grids = {d: (1, p.shape[0] // 32, p.shape[1] // 32) for d, p in rendering.pixels.items()}
        for prompt, ids, positions in zip(rendering.prompts, case["prompts"], case["positions"], strict=True):
            assert [t if t >= 0 else token for t in prompt.tokens] == ids, case["name"]
            assert places(np.array(prompt.tokens, np.int64), 0, 0, grids)[0].tolist() == positions, case["name"]
        assert fmt.input_tokens(rendering) == case["input_tokens"], case["name"]
        if case["name"] in ("video-and-image", "pdf-text"):
            # Repeated requests should reuse the decoded pictures, including a PDF's pages and a video's frames.
            before = place(request, fmt.decoded).visuals
            again = place(reference_request(case, files(case)), fmt.decoded).visuals
            assert before
            assert all(np.shares_memory(a.rgb, b.rgb) for a, b in zip(before, again, strict=True))


def test_mobius_extension_prompts_blocks_and_adapters_match_its_creators_code() -> None:
    """vllm-sr's code on the six extensions' requests (references/mobius/make_reference.py): every prompt whole, with
    the image token where a picture's rows are and the video token where a track moment's are; where its blocks end;
    the adapter it runs with and the first token that adapter changes; every row's position; each frame the vision
    code resizes, in order; the usage. A request the creator refuses is refused."""
    path = ROOT / "references/mobius/mobius-1-flash-extensions.json.gz"
    reference = load(path)
    directory = snapshot("vllm-sr/mobius-1-flash", MOBIUS, "processor_config.json", "extensions/*/extension.json")
    fmt = mobius_format()
    image = ImageConfig.from_hf(json.loads((directory / "processor_config.json").read_text()))
    fmt.images = QwenImages(image, False, fmt.control[IMAGE], no_tower, budget=None)
    rules = [json.loads((directory / f"extensions/{name}/extension.json").read_text()) for name in EXTENSIONS]
    fmt.extensions = {r["type"]: Extension.of(f"extensions/{r['type']}", r, 32) for r in rules}
    tokens, files = reference["media_format"], media_files(path, reference)
    for case in reference["requests"]:
        request = reference_request(case, files(case))
        if "error" in case:
            with pytest.raises(DecisionError):
                fmt.render(request)
            continue
        rendering = fmt.render(request)
        if case["name"] == "extract-from-pdf":
            # Same words at a different height. The answer includes the box even when only text reaches the model.
            name = case["request"]["images"][0]
            moved = files(case)[name].replace(b"72 720 Td", b"72 520 Td")
            other = fmt.render(reference_request(case, {name: moved}))
            assert Answers.key(rendering, 512, "auto") != Answers.key(other, 512, "auto")
        moving = {d for d, p in rendering.pixels.items() if p.ndim == 4}  # a track's moments, two frames each
        assert shown(rendering) == distinct(case.get("pictures", [])), case["name"]
        token = {True: tokens["video_token"], False: tokens["image_token"]}
        ids = [[t if t >= 0 else token[media_of(t)[0] in moving] for t in p.tokens] for p in rendering.prompts]
        assert ids == case["prompts"], case["name"]
        assert [list(p.marks) for p in rendering.prompts] == case["marks"], case["name"]
        adapters = [[p.adapter, p.adapt_from] if p.adapter else None for p in rendering.prompts]
        assert adapters == case["adapters"], case["name"]
        if "positions" in case:
            grids = {d: (1, p.shape[-3] // 32, p.shape[-2] // 32) for d, p in rendering.pixels.items()}
            positions = [places(np.array(p.tokens, np.int64), 0, 0, grids)[0].tolist() for p in rendering.prompts]
            assert positions == case["positions"], case["name"]
        assert fmt.input_tokens(rendering) == case["input_tokens"], case["name"]


class Lora:
    """An adapter whose model is a LoRA on a pinned base, as Kev's `base` names it from head.pt."""

    def base(self, model: ModelDir) -> tuple[str, str]:
        return "Qwen/Qwen3.5-9B", "c2022362"


def test_the_base_is_downloaded_at_its_revision_before_the_model_is_admitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetched: list[tuple[str, tuple[str, ...]]] = []
    (tmp_path / "base").mkdir()

    def fetch(name: str, patterns: Any) -> Path:
        fetched.append((name, tuple(patterns)))
        return tmp_path / "base"

    monkeypatch.setattr(hub, "fetch", fetch)
    (tmp_path / "lora").mkdir()
    lora = ModelDir.open(tmp_path / "lora")
    base = locate.open_base(Lora(), lora)  # type: ignore[arg-type]
    assert base is not None
    assert base.path == tmp_path / "base"
    assert [name for name, _ in fetched] == ["Qwen/Qwen3.5-9B@c2022362"]  # the base at its pinned revision
    assert locate.open_base(AdapterBase(), lora) is None  # type: ignore[arg-type]  # no base: nothing fetched
