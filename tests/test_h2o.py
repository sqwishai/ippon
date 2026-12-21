"""H2O-Lightning-4B against its own server (h2o_lightning_shim.py, references/h2o): the checkpoint's as serve.sh runs
it, and the GGUF build's as its llama.cpp launcher runs it. Its prompts, re-reads and usage per server mode, its
images at the server's pixel budgets, and what each mode does to an answer."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from adapter_fixtures import question as q
from adapter_fixtures import snapshot
from ippon.adapters.h2o import WHITE, rereading
from ippon.adapters.h2o_cygnet import H2OCygnet, Read, shown
from ippon.adapters.qwen import MIN_PIXELS
from ippon.errors import InvalidRequest
from ippon.media import as_media, load_rgb
from ippon.media.qwen import ImageConfig, QwenImages
from ippon.rounds import again_id
from ippon.schema import Request, parse_request
from ippon.tokenizer import Tokenizer
from ippon.verify import load_reference, media_files, reference_request
from media_references import load, no_tower

ROOT = Path(__file__).resolve().parents[1]
CYGNET = ROOT / "references/h2o/h2o-lightning-4b.json.gz"
CYGNET_JEVBENCH = ROOT / "references/h2o/h2o-lightning-4b-jevbench.json.gz"
CYGNET_MEDIA = ROOT / "references/h2o/h2o-lightning-4b-media.json.gz"
CYGNET_GGUF = ROOT / "references/h2o/h2o-lightning-4b-gguf.json.gz"
CYGNET_GGUF_JEVBENCH = ROOT / "references/h2o/h2o-lightning-4b-gguf-jevbench.json.gz"
CYGNET_GGUF_MEDIA = ROOT / "references/h2o/h2o-lightning-4b-gguf-media.json.gz"


def cygnet(found: dict[str, Any], mode: str = "aa", **reading: Any) -> tuple[H2OCygnet, dict[str, Any]]:
    """The v2.0 format as the loader builds it from the reference's revision, and its serve_config.json: the GGUF
    build's, a reference made with its package (maker.package), from its own repository."""
    model, package = found["model"], found["maker"].get("package")
    tokenizer_files = ("tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json")
    d = snapshot(model["repo"], model["revision"], "serve_config.json", "preprocessor_config.json", *tokenizer_files)
    settings = json.loads((d / "tokenizer/tokenizer_config.json").read_text())
    own = snapshot(*package.split("@"), "package/serve_config.json") / "package" if package else d
    config = json.loads((own / "serve_config.json").read_text())
    config["preprocessor"] = json.loads((d / "preprocessor_config.json").read_text())
    tokenizer = Tokenizer.from_file(d / "tokenizer/tokenizer.json", settings)
    return H2OCygnet.of(tokenizer, settings, config, mode, **reading), config


def reread(fmt: H2OCygnet, request: Request) -> dict[str, list[int]]:
    """Each question the format reads again when every read is unsure (all options alike), by id: its re-read's
    prompt."""
    rendering = fmt.render(request)
    tokens = fmt.input_tokens(rendering)
    unsure = {q.id: Read((0.0,) * len(shown(q)[0]), bool(request.images), tokens).flat() for q in request.questions}
    again = fmt.again(rendering, unsure)
    if again is None:
        return {}
    ids = {again_id(q.id): q.id for q in request.questions}
    return {ids[q.id]: list(p.tokens) for q, p in zip(again.questions, fmt.render(again).prompts, strict=True)}


@pytest.mark.parametrize(
    ("path", "mode"),
    [(CYGNET, "aa"), (CYGNET_JEVBENCH, "jevbench"), (CYGNET_GGUF, "aa"), (CYGNET_GGUF_JEVBENCH, "jevbench")],
    ids=["aa", "jevbench", "gguf-aa", "gguf-jevbench"],
)
def test_v2_prompts_rereads_and_usage_are_the_servers(path: Path, mode: str) -> None:
    """Every question's prompt and the usage (the shared start once) as the server renders them, and the request it
    refuses (a yes/no question with only "false") refused. In aa every question the server read again is one ippon
    reads again when unsure (a choice or yes/no question of a request of 2,000 tokens or fewer), with the server's
    prompt (the input twice). jevbench reads no text again."""
    found = load_reference(path)
    fmt, _ = cygnet(found, mode)
    assert [c["name"] for c in found["requests"] if "error" in c] == ["noul-false-first"]
    for case in found["requests"]:
        request = reference_request(case, {})
        if "error" in case:
            with pytest.raises(InvalidRequest):
                fmt.render(request)
            continue
        rendering = fmt.render(request)
        assert [list(p.tokens) for p in rendering.prompts] == case["prompts"], case["name"]
        assert fmt.input_tokens(rendering) == case["input_tokens"], case["name"]
        again = reread(fmt, request)
        assert {q: again[q] for q in case["reread_prompts"]} == case["reread_prompts"], case["name"]
        assert mode == "aa" or not again
    assert (sum(len(c.get("reread_prompts", {})) for c in found["requests"]) > 10) == (mode == "aa")


@pytest.mark.parametrize("path", [CYGNET_MEDIA, CYGNET_GGUF_MEDIA], ids=["two-way", "gguf"])
def test_v2_images_are_read_at_the_servers_pixel_budgets(path: Path) -> None:
    """The image requests as the server reads them (vLLM's loading: an EXIF turn, transparency composited on white):
    each question's prompt with its images' rows, their grids and pixels within 1,638,400 pixels, and the usage; on
    the checkpoint an unsure answer read again with the same images within 3,276,800 pixels, as the server's image
    re-read (three camera photos too, past ippon's 8,192 tokens over a request's images, as the server's context
    holds them), and on the GGUF build, whose launcher reads images once, none. No tower runs."""
    found = load(path)
    token = found["media_format"]["image_token"]
    _, config = cygnet(found)
    image = ImageConfig.from_hf(config["preprocessor"])
    first = QwenImages(image.pixels(MIN_PIXELS, config["image"]["max_pixels"]), True, token, no_tower, matte=WHITE)
    budget = int(config["image"]["reread_budget"])
    second = rereading(first, budget) if budget else None
    fmt, _ = cygnet(found, images=first, again_images=second)
    files = media_files(path, found)
    for case in found["requests"]:
        request = reference_request(case, files(case))
        rendering = fmt.render(request)
        assert [[t if t >= 0 else token for t in p.tokens] for p in rendering.prompts] == case["prompts"], case["name"]
        assert fmt.input_tokens(rendering) == case["input_tokens"], case["name"]
        pictures = [load_rgb(m, exif=True, matte=WHITE) for m in request.images]
        patches = [first.patches(p) for p in pictures]
        pixels = hashlib.sha256(np.concatenate([p.pixels for p in patches]).astype("<f4").tobytes()).hexdigest()
        for qid in case["keys"]:
            assert [list(p.grid) for p in patches] == case["image_grids"][qid], case["name"]
            assert pixels == case["pixel_values_sha256"][qid], case["name"]
        again = {q: [t if t >= 0 else token for t in tokens] for q, tokens in reread(fmt, request).items()}
        assert {q: again[q] for q in case["reread_prompts"]} == case["reread_prompts"], case["name"]
        if second is not None:
            grids = [list(second.patches(p).grid) for p in pictures]
            assert all(g == grids for g in case["reread_image_grids"].values()), case["name"]
    assert (sum(len(c["reread_prompts"]) for c in found["requests"]) > 0) == bool(budget)
    if second is not None:
        photo = as_media(np.full((1600, 2400, 3), 128, np.uint8), "image")
        assert sum(len(rows) for rows in second.rows([photo] * 3)[0]) > 8192  # each 2,208 x 1,472, 3,174 rows


@pytest.mark.parametrize(
    ("path", "kept", "long", "window"),
    [(CYGNET, None, (126976, 114168), 131071), (CYGNET_GGUF, 0.801, (32000, 30456), 40959)],
    ids=["two-way", "gguf"],
)
def test_v2_modes_answer_as_the_server_modes(
    path: Path, kept: float | None, long: tuple[int, int], window: int
) -> None:
    """What each server mode does to an answer, without the head: in aa a choice whose real options' top is under
    0.8 answers "I don't know" at 0.8, the rest shared out, and a yes/no answer under 0.801 either way is served at
    the floor (a tie to yes) while its probabilities stay the model's; decision_index has neither, but the GGUF
    build's launcher (the v2.0.4 shim) keeps the floor there; jevbench the floor only. The state's cap without
    images and with 4: jevbench's 16,000; the long modes' 126,976 within vLLM's context less 4,096 and 3,202 an
    image, or on the GGUF build 32,000 within llama.cpp's 40,960 less 4,096 and 1,602 an image. A one-option choice
    is answered without the head, which the server skips under two options."""
    found = load_reference(path)
    idk = parse_request(
        {
            "state": "s",
            "questions": {
                "q": {"type": "choice", "criteria": {"a": "laptop", "b": "phone", "c": "router", "d": "Not sure."}}
            },
        }
    ).questions[0]
    sure = Read((0.0, -9.0, -9.0, -1.0), False, 50).flat()  # a well above the other real options
    noul = q({"type": "noul"})
    tie = Read((0.0, 0.0), False, 50).flat()
    for mode, abstains, floor in (("aa", True, 0.801), ("decision_index", False, kept), ("jevbench", False, 0.801)):
        fmt, _ = cygnet(found, mode)
        assert (fmt.cap(0), fmt.cap(4)) == ((16000, 16000) if mode == "jevbench" else long), mode
        assert fmt.window == window
        assert replace(fmt, window=8191).cap(0) == 4096  # a caller's window: its context less the prompt's room
        probabilities, answer = fmt.answer(idk, Read((0.0,) * 4, False, 50).flat())
        third = 0.2 / 3
        assert probabilities == pytest.approx((third, third, third, 0.8) if abstains else (0.25,) * 4), mode
        assert answer["choice"] == ("d" if abstains else "a"), mode
        assert fmt.answer(idk, sure)[1]["choice"] == "a", mode  # a's share of the real options is over 0.8
        probabilities, answer = fmt.answer(noul, tie)
        assert probabilities == pytest.approx((0.5, 0.5)), mode
        assert answer["noul"] == pytest.approx(floor or 0.5), mode

    class Unread:
        def apply(self, *_: Any) -> Any:
            raise AssertionError("the head read one option")

    only = parse_request({"state": "s", "questions": {"q": {"type": "choice", "criteria": ["only"]}}}).questions[0]
    fmt = replace(cygnet(found)[0], head=Unread())  # type: ignore[arg-type]
    assert fmt.answer(only, Read((0.0,), False, 50, residual=(1.0,)).flat())[1]["choice"] == "only"
