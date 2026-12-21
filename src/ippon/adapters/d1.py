"""Liquid AI's d1 decision models on LFM3 (LFM Open License v1.0): d1-2B and d1-Omni-2B, read at their answer slots
under "set" attention (arch/lfm3.py). A reimplementation of the text path of their own code (prompt.py, attention.py,
runner.py, api.py, calibration.py; its defaults: no system turn, states as JSON, options by description), checked
token for token against it:

- the prompt is "<|startoftext|><|im_start|>user\\n<state>\\n\\n\\nQUESTION:\\n<question><|im_end|>\\n<|im_start|>
  assistant\\n<think></think>", the state as given when it is text, else JSON indented by 2 (the state and
  "QUESTION:" left out when there is none), and the answer read at its last token;
- up to 16 questions share one prompt: the first tokenized with the state as one string, each further one as
  "QUESTION:\\n<question>..." of its own, appended. The state's tokens are the prompt's but the first question's own
  (its tokens counted alone), and the model's full attention layers read it with every question while each question
  reads the state and itself (`plan.Prompt.groups`);
- the caller's text (the state and each question) has a zero-width space after the first character of every
  special token's string in it, so it never reads as that token;
- a choice lists "<code> <description, or the label with _ as spaces>" under "Options:", then "Reply with the
  option code only."; the codes are the labels themselves when they are single letters, else A..Z, else A..Z, AA,
  AB, ..., each replaced by the first free single-token code of a fixed pool when it isn't one token;
- a noul is the instructions (then "Yes: <true>" and "No: <false>" when it has criteria), then "Reply with yes
  or no only."; a score lists "<i> <level>", then "Reply with a single digit 0-<n-1> only.";
- each option is scored by the best of its single-token forms at its slot (yes, Yes, YES; no, No, NO; the code
  and " <code>"; the digit), divided by calibration.json's temperature, and softmaxed; a score answers its median
  level, the first whose cumulative probability reaches one half.

Liquid's API also takes three answer options, and ippon reads them from `ippon.json` (`--settings FILE`, or
`settings=` in code): `score_readout` ("median", "mean" for the expected level unrounded, "argmax" for the likeliest
level), `abstain_below` (a choice with an explicit "I don't know" option picks it when the best other option holds
less than this share of the other options' mass) and `set_size` (how many questions a prompt reads after the state,
from 1).

Instructions and option descriptions are written as Liquid's current prompt.py writes them (both checkpoints'
revisions use it; the token checks of such requests are against both): text as it is, any other JSON value
with Python's str(), and a description that is falsy (null, "", 0, false, [], {}) as its label. Instructions that are
missing, blank, or an object Liquid's code reads as media ("type" image, audio or video) are refused. Liquid's code
needs a map for a choice's criteria and text for a score's levels. Two extensions: a choice given as a list of labels
is accepted, shown as the labels without descriptions, and levels that are not text are written with str() too.

Pictures (both models): each at the head of the user turn, in order, as the chat template writes it,
"<|vision_start|><|image|><|vision_end|>", the image token expanded to the picture's rows (one placeholder each,
arch/common.media_id), which are state tokens like the text after them; the picture turned by its EXIF orientation
(the card's load_image) and capped at the checkpoint's pixel budget before Qwen2-VL's resize (media/lfm3.py).

An audio clip (d1-Omni-2B): after the pictures, "<|vision_start|><|audio|><|vision_end|>" with the audio token
expanded to the clip's rows, about 12.5 a second and no cut at any length (media/lfm3_audio.py). A spoken question
(its instructions a clip): that span where its text would be, after the escaping, its rows among its question's
tokens.

Videos (both models): after the pictures and before the audio clip, each video's span contains timestamped
frame-pair spans. Each pair is one temporal patch through the picture tower, with its own spatial attention and
convolutions. The decision API does not read the video's audio track (media/lfm3_video.py).

Typed questions (prompt.py, grid.py, box.py; only with calibration.json's tables): a read (text, number, date), an
estimate (a number with a range), a choice of several options and a box or boxes, each written as the creator's
prompt writes it and read at the colon of each slot name it lists after the question ("start:", "present:", "top:",
an option's label, ...), an estimate at its last token, every slot raw (temperature 1). Their arithmetic is in
adapters/d1_typed.py.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import mlx.core as mx
import numpy as np

from ..adapter import AdapterBase, FormatBase, Hidden, LoadContext, Loaded, Rendering
from ..arch import lfm3
from ..arch.common import MEDIA_ROW_BITS, Kept, expand, media_digest, media_id
from ..errors import InvalidRequest, UnsupportedModel
from ..formulas import median_level
from ..gguf.header import Header, close
from ..gguf.names import Reads, Rule, lfm3_media_rules, lfm3_rules
from ..gguf.source import lfm3_differences
from ..media import lfm3_audio
from ..media.decode import Media
from ..media.lfm3 import TOWER, Lfm3Vision, VisionConfig, capped, picture_rows
from ..media.lfm3_audio import clip_rows, samples
from ..media.lfm3_video import load_frames
from ..media.paths import Sampling, Seen, config_token, encode_kept, encoder_loader
from ..media.qwen import ImageConfig, QwenImages, QwenVideos, VideoConfig, frame_pair_times, preprocess
from ..media.video import Clip
from ..model_dir import API_VERSION, ModelDir
from ..plan import Prompt, Readout
from ..quant import Table
from ..readout import LabelSet, label_logits, option_probabilities
from ..schema import Question, QuestionType, Request, systemone_answer
from ..tokenizer import Tokenizer
from .d1_typed import (
    BLOCKS,
    EDGES,
    SPAN_CAPS,
    THOUSANDTHS,
    StatePositions,
    box_answer,
    boxes_answer,
    estimate_answer,
    grid,
    multiple_answer,
    read_answer,
    span,
    state_positions,
)

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
LEAD = "<think></think>"  # what the template writes after the assistant header with thinking off: the answer slot
QUESTION = "QUESTION:\n"
BREAK = "\u200b"  # after a special token's first character in the caller's text
YES_FORMS, NO_FORMS = ("yes", "Yes", "YES"), ("no", "No", "NO")
LETTERS = tuple(chr(ord("A") + i) for i in range(26))
POOL = (
    [*LETTERS]
    + [f"{i:02d}" for i in range(100)]
    + [chr(c) for c in range(ord("a"), ord("z") + 1)]
    + [f"#{i}" for i in range(200)]
    + [a + b for a in LETTERS for b in LETTERS]
)
SET_SIZE = 16  # questions a prompt holds at most (config.json's d1_set_size)
SCORE_READOUTS = ("median", "mean", "argmax")  # how a score answers (Liquid's api.py), the first by default
# a choice's explicit "I don't know" option, by its description (else its label): what `abstain_below` picks
IDK_TEXTS = frozenset({"i don't know", "i do not know", "i don't know the answer", "i do not know the answer"})
VISION = "<|vision_start|><|image|><|vision_end|>"  # one picture, as the chat template writes it
AUDIO = "<|vision_start|><|audio|><|vision_end|>"  # one clip, as the Omni's chat template writes it
SPOKEN = "\ue000"  # a spoken question's place in its block until its clip's span takes it (Liquid's media.SPOKEN)
LIQUID_MEDIA = ("image", "audio", "video")  # an instructions object of these types is media to Liquid (media.KINDS)
MAX_PIXELS = 1_638_400  # a picture's pixel budget when config.json names no d1_vision_max_pixels
READS = frozenset(("text", "number", "date"))  # the kinds a pointer reads from the state
TYPED = READS | {"estimate", "multiple"}  # the typed questions ippon answers as Liquid's code does (d1_typed.py)
BOXES = frozenset(("box", "boxes"))  # with them on a build that writes each thousandth as one number token
EDGE_LEGEND = (
    "Each edge is a number from 0 to 999, in thousandths of the picture: top and bottom from its top edge, left and "
    "right from its left edge."
)
STATE = "\x00state:"  # a prompt's state readouts, for a read's pointer: never a question id (those are non-empty text)


@dataclass
class Pictures(QwenImages):
    """LFM3-VL's pictures: Qwen2-VL's processor (media/qwen.QwenImages), each picture first capped at the
    checkpoint's pixel budget (media/lfm3.capped), its rows from media/lfm3.Lfm3Vision."""

    max_pixels: int = MAX_PIXELS

    def count_size(self, width: int, height: int) -> int:
        return picture_rows(width, height, self.config, self.max_pixels)

    def prepare(self, rgb: np.ndarray) -> np.ndarray:
        return super().prepare(capped(rgb, self.max_pixels))

    def patches(self, rgb: np.ndarray) -> Any:
        return preprocess(capped(rgb, self.max_pixels), self.config)


@dataclass
class Videos(QwenVideos):
    """Liquid's video frames, sharing the picture tower and Qwen's temporal patch processor; each video's frame pairs
    inside one more vision span of their own."""

    def text(self, seen: Seen) -> str:
        return "<|vision_start|>" + super().text(seen) + "<|vision_end|>"


def omni_times(clip: Clip, temporal: int) -> tuple[float, ...]:
    """d1-Omni-2B's frame pair times: (first + last source index) / (2 fps) for each pair, the indices padded to a
    multiple of `temporal` with the last. The same times as Qwen's mean of the two frames' times (`timestamps`, which
    d1-2B's prompts carry), in another order of operations whose last bit can differ; kept as the Omni's prompts were
    checked token for token against Liquid's (12 of 12 video prompts)."""
    indices = list(clip.indices)
    indices += [indices[-1]] * (-len(indices) % temporal)
    return tuple((indices[i] + indices[i + temporal - 1]) / (2 * clip.fps) for i in range(0, len(indices), temporal))


def option_codes(labels: Sequence[str], scheme: int) -> list[str]:
    """Each option's code: the labels when they are single letters, else A..Z, else scheme 1's 00, 01, ... or
    scheme 2's A..Z, AA, AB, ... (config.json's d1_codes)."""
    labs = [label.strip() for label in labels]
    if labs and all(len(k) == 1 and k.isalpha() for k in labs):
        return labs
    if len(labs) <= 26:
        return list(LETTERS[: len(labs)])
    if scheme == 2:
        return ([*LETTERS] + [a + b for a in LETTERS for b in LETTERS])[: len(labs)]
    return [f"{i:02d}" for i in range(len(labs))]


def state_block(state: Any) -> str:
    return f"{state}\n\n" if isinstance(state, str) else json.dumps(state, ensure_ascii=False, indent=2) + "\n\n"


@dataclass
class Clips:
    """d1-Omni-2B's audio clips: each clip's placeholders (one per row of media/lfm3_audio.Lfm3Audio, which `loader`
    builds on the first clip) and its rows, the last few kept by digest."""

    token: int  # <|audio|>
    loader: Callable[[], Any]
    _kept: Kept = field(default_factory=Kept, init=False, repr=False)
    _counts: dict[str, int] = field(default_factory=dict, init=False, repr=False)  # each clip's rows, by sha256

    def rows(self, clip: Media, waves: dict[int, np.ndarray | Media]) -> tuple[int, ...]:
        """The clip's placeholders; into `waves` by digest, its 16 kHz samples, decoded to count them, or the clip
        itself when it was counted before, so a new question about it decodes it only if its rows are not kept.
        InvalidRequest for a clip longer than its placeholders can address (about 43 minutes)."""
        digest = media_digest(clip.sha256)
        n = self._counts.get(clip.sha256)
        if n is None:
            wave = samples(clip)
            n = clip_rows(len(wave))
            waves[digest] = wave
            if len(self._counts) >= 4096:
                self._counts.clear()  # counts are cheap to redo; this only bounds the memory
            self._counts[clip.sha256] = n
        waves.setdefault(digest, clip)
        most = 1 << MEDIA_ROW_BITS
        if n > most:
            minutes = most * lfm3_audio.HOP * lfm3_audio.STRIDE // lfm3_audio.SAMPLE_RATE // 60
            raise InvalidRequest(
                f"an audio clip takes {n:,} input tokens, over the {most:,} one clip may take (about {minutes} "
                "minutes); send it in parts"
            )
        return tuple(media_id(digest, row) for row in range(n))

    def encode(self, renderings: Sequence[Rendering]) -> dict[int, mx.array]:
        """Every clip of the renderings' requests (the state's and the spoken questions'), by digest: its rows from
        the encoder, unless kept from before."""
        needed: dict[int, np.ndarray | Media] = {}
        for rendering in renderings:
            for digest, wave in rendering.meta["waves"].items():
                needed.setdefault(digest, wave)
        return encode_kept(self._kept, needed, self._through_encoder)

    def _through_encoder(self, new: dict[int, np.ndarray | Media]) -> dict[int, dict[int, mx.array]]:
        encoder = self.loader()
        return {
            digest: {digest: encoder(wave if isinstance(wave, np.ndarray) else samples(wave))}
            for digest, wave in new.items()
        }


def bucket(q: Question) -> str:
    """The calibration bucket of `q` (calibration.py's): its type, and for a choice its size."""
    if q.type in ("noul", "score"):
        return "noul" if q.type == "noul" else f"score:{len(q.options)}"
    k = len(q.options)
    return "choice:" + ("small" if k <= 3 else "mid" if k <= 8 else "large" if k <= 26 else "inventory")


@dataclass
class D1Format(FormatBase):
    tokenizer: Tokenizer
    bos: str
    output: Table  # the output matrix [vocabulary, hidden] (the tied embedding), maybe quantized
    temperature_default: float
    temperatures: Mapping[str, float] = field(default_factory=dict)  # by `bucket`
    codes: int = 2  # config.json's d1_codes
    set_size: int = SET_SIZE
    pictures: Pictures | None = None  # None for a build without the vision tower
    clips: Clips | None = None  # None for a build without the speech encoder (d1-2B)
    videos: Videos | None = None
    tables: Mapping[str, Any] = field(default_factory=dict)  # calibration.json's, for the typed answers
    numbers: bool = False  # config.json's d1_numbers: grids read as the tokenizer's own number tokens
    score_readout: str = SCORE_READOUTS[0]  # ippon.json's, as Liquid's API takes it
    abstain_below: float | None = None  # ippon.json's, as Liquid's API takes it: off by default
    _aliases: dict[tuple[str, ...], list[tuple[str, int]]] = field(default_factory=dict, repr=False)
    _numbers: dict[tuple[Any, ...], tuple[tuple[int, ...], ...] | None] = field(default_factory=dict, repr=False)

    @property
    def typed(self) -> frozenset[str]:
        """Every typed question Liquid trained d1 for, when its calibration tables are at hand (a GGUF build may
        carry none: its typed answers would not be Liquid's); boxes where each edge's thousandth is a number token."""
        if not self.tables:
            return frozenset()
        return TYPED | BOXES if self.numbers and self.number_tokens(THOUSANDTHS, 1000) else TYPED

    def number_tokens(self, values: Sequence[float], scale: int = 1) -> tuple[tuple[int, ...], ...] | None:
        """Each value times `scale` as the tokenizer writes it, plain and after a space, each form one token (Liquid's
        number_ids); None when a value is no whole number or is not one token."""
        key = (tuple(values), scale)
        if key not in self._numbers:
            whole = [round(v * scale) for v in values]
            texts = [str(n) for n in whole]
            ok = all(math.isclose(n, v * scale, abs_tol=1e-6) for n, v in zip(whole, values, strict=True))
            alone = self.tokenizer.encode_batch(texts) if ok else []
            ok = ok and all(len(ids) == 1 for ids in alone)
            self._numbers[key] = tuple(tuple(self.single([t, f" {t}"])) for t in texts) if ok else None
        return self._numbers[key]

    def grid_labels(self, q: Question) -> tuple[list[float], tuple[tuple[int, ...], ...], list[str] | None]:
        """An estimate's grid values, the tokens each is scored by, and the codes its question lists them by (None when
        they are the values' own number tokens): digits up to 10 values, else option codes (Liquid's grid_slot)."""
        assert q.range is not None
        values = grid(*q.range, q.step)
        numbers = self.number_tokens(values) if self.numbers else None
        if numbers is not None:
            return values, numbers, None
        if len(values) <= 10:
            codes = [str(i) for i in range(len(values))]
            return values, tuple(tuple(self.single([c])) for c in codes), codes
        aliases = self.aliases([str(i) for i in range(len(values))])
        groups = tuple((token, *(i for i in self.single([f" {code}"]) if i != token)) for code, token in aliases)
        return values, groups, [code for code, _ in aliases]

    def slot_labels(self, q: Question) -> list[tuple[tuple[int, ...], ...]]:
        """The tokens each of a question's answer slots is scored by, in slot order."""
        if q.kind == "estimate":
            return [self.grid_labels(q)[1]]
        if q.multiple:
            return [self.yes_no] * len(q.options)
        if q.type in BOXES:
            edges = self.number_tokens(THOUSANDTHS, 1000)
            assert edges is not None, "the decider refuses boxes a format does not answer"
            return [self.yes_no, *[edges] * len(EDGES)] * (1 if q.type == "box" else q.most or BLOCKS)
        return [self.label_tokens(q)]

    @cached_property
    def yes_no(self) -> tuple[tuple[int, ...], ...]:
        """A noul's tokens: each form of yes, then of no."""
        return tuple(self.single(YES_FORMS)), tuple(self.single(NO_FORMS))

    def most_options(self, kind: QuestionType) -> int | None:
        if kind == "score":
            return 10  # "Reply with a single digit"
        return 26 + 26 * 26 if self.codes == 2 else 100  # A..ZZ, or 00..99

    @property
    def media(self) -> frozenset[str]:
        kinds = (("images", self.pictures), ("audio", self.clips), ("spoken", self.clips), ("videos", self.videos))
        return frozenset(kind for kind, path in kinds if path is not None)

    @cached_property
    def _specials(self) -> re.Pattern[str] | None:
        names = [s for s in self.tokenizer.special_strings if len(s) > 1 and BREAK not in s]
        return re.compile("|".join(map(re.escape, names))) if names else None

    def plain(self, text: str) -> str:
        """The caller's text with every special token's string broken by a zero-width space after its first
        character, again until none is left (one broken may make another)."""
        if self._specials is None:
            return text
        n = 1
        while n:
            text, n = self._specials.subn(lambda m: m[0][0] + BREAK + m[0][1:], text)
        return text

    def single(self, texts: Sequence[str]) -> list[int]:
        """The texts that are one token each, as ids, without repeats."""
        out: list[int] = []
        for ids in self.tokenizer.encode_batch(list(texts)):
            if len(ids) == 1 and ids[0] not in out:
                out.append(ids[0])
        return out

    def aliases(self, labels: Sequence[str]) -> list[tuple[str, int]]:
        """Every option's code and its token: distinct single tokens, a code that isn't one replaced from POOL."""
        codes = tuple(option_codes(labels, self.codes))
        if codes not in self._aliases:
            used: set[int] = set()
            out: list[tuple[str, int]] = []

            def take(raw: str) -> bool:
                ids = self.tokenizer.encode(raw)
                if len(ids) != 1 or ids[0] in used:
                    return False
                out.append((raw, ids[0]))
                used.add(ids[0])
                return True

            for code in codes:
                if not take(code) and not any(take(raw) for raw in POOL):
                    raise InvalidRequest(f"no single-token code left for {len(codes)} options")
            self._aliases[codes] = out
        return self._aliases[codes]

    def label_tokens(self, q: Question) -> tuple[tuple[int, ...], ...]:
        """The tokens each option is scored by, max-pooled; a choice of several options at each slot by yes or no."""
        if q.type == "noul":
            return self.yes_no
        if q.type == "score":
            return tuple(tuple(self.single([str(i)])) for i in range(len(q.criteria)))
        return tuple(
            (token, *(i for i in self.single([f" {code}"]) if i != token)) for code, token in self.aliases(q.options)
        )

    def question_block(self, q: Question) -> str:
        said = SPOKEN if q.spoken is not None else q.instructions
        if q.type == "box":
            return (
                f"{said}\n\nPresence is yes or no. {EDGE_LEGEND} Reply with yes or no at present, then one number at "
                "top, bottom, left and right."
            )
        if q.type == "boxes":
            return (
                f"{said}\n\nEvery one of them, {BLOCKS} at most, in reading order (left edge, then top). Present k is "
                f"yes when there are at least k. {EDGE_LEGEND} Reply with yes or no at each present, then its top, "
                "bottom, left and right."
            )
        if q.kind == "estimate":
            assert q.range is not None
            values, _, listed = self.grid_labels(q)
            (low, high), step = q.range, (q.range[1] - q.range[0]) / (len(values) - 1)
            span = f"{said}\n\nEstimate from {low:g} to {high:g}{f' {q.unit}' if q.unit is not None else ''}"
            if listed is None:
                return f"{span}, in steps of {step:g}. Reply with the number only."
            return (
                f"{span} on {len(values)} equally spaced values, step {step:g}: {listed[0]} is {low:g}, "
                f"{listed[-1]} is {high:g}. Reply with the code only."
            )
        if q.kind in READS:
            unit = f" (unit: {q.unit})" if q.type == "number" and q.unit else ""
            return f"{said}\n\nRead the {q.type}{unit} from the state, or nothing if it is absent."
        if q.multiple:
            lines = "\n".join(
                f"{json.dumps(label, ensure_ascii=False)}: {description or label}" for label, description in q.criteria
            )
            return f"{said}\n\nOptions:\n{lines}\n\nReply with yes or no for each option."
        if q.type == "choice":
            codes = self.aliases(q.options)
            lines = "\n".join(
                f"{code} {description or label.replace('_', ' ')}"
                for (code, _), (label, description) in zip(codes, q.criteria, strict=True)
            )
            return f"{said}\n\nOptions:\n{lines}\n\nReply with the option code only."
        if q.type == "noul":
            given = dict(q.criteria)
            extra = f"\nYes: {given.get('true')}\nNo: {given.get('false')}" if given else ""
            return f"{said}{extra}\n\nReply with yes or no only."
        legend = "\n".join(f"{i} {level}" for i, (_, level) in enumerate(q.criteria))
        return f"{said}\n\n{legend}\n\nReply with a single digit 0-{len(q.criteria) - 1} only."

    def prefix(self, state: Any, pictures: int = 0, clips: int = 0, videos: str = "") -> str:
        body = "" if state is None else f"{self.plain(state_block(state))}\n{QUESTION}"
        return f"{self.bos}{IM_START}user\n{VISION * pictures}{videos}{AUDIO * clips}{body}"

    def suffix(self, q: Question) -> str:
        block = self.plain(self.question_block(q))
        if q.spoken is not None:  # the clip's span in its place, after the escaping (Liquid's Reader.place)
            block = block.replace(SPOKEN, AUDIO, 1)
        text = f"{block}{IM_END}\n{IM_START}assistant\n{LEAD}"
        for i, name in enumerate(slot_names(q)):  # a typed answer's named slots, each read at its colon
            text += ("\n" if i else "") + self.plain(name) + ":"
        # fewer boxes than 16 end on the newline a next block would follow, where the tokenizer writes ":\n" as one
        if q.type == "boxes" and (q.most or BLOCKS) < BLOCKS:
            last = self.tokenizer.encode(text + "\n")[-1]
            text += "\n" if self.tokenizer.decode([last]).rstrip().endswith(":") else ""
        return text

    def slots(self, q: Question, suffix: str) -> list[int]:
        """Each answer slot's place counted back from the question's last token (0): the last token alone, or the
        colon token of each of a typed answer's named slots (Liquid's prompt.marked_suffix)."""
        names = slot_names(q)
        if not names:
            return [0]
        ids, offsets = self.tokenizer.encode_offsets([suffix])[0]
        colons, at = [], len(suffix.removesuffix("\n"))
        for name in reversed(names):  # each name's colon, from the end: "...\n<name>:"
            colons.append(at - 1)
            at -= len(self.plain(name)) + 2
        out = []
        for colon in reversed(colons):
            held = [i for i, (a, b) in enumerate(offsets) if a <= colon < b]
            if len(held) != 1 or suffix[colon + 1 : offsets[held[0]][1]].strip():
                raise RuntimeError(f"{q.id}: a slot's colon must end its own token")
            out.append(held[0] - len(ids) + 1)
        return out

    def render(self, request: Request) -> Rendering:
        for q in request.questions:
            said = q.instructions
            if said is None or (isinstance(said, str) and not said.strip()):
                raise InvalidRequest(f"{q.id}: this model needs instructions, as text or other JSON, or spoken")
            if q.type in BOXES and len(request.images) != 1:
                raise InvalidRequest(
                    f"{q.id}: a box or boxes question reads exactly one picture, not {len(request.images)}"
                )
            if q.type == "boxes" and (q.most or BLOCKS) > BLOCKS:
                raise InvalidRequest(f'{q.id}: "max" is a whole number from 1 to {BLOCKS} on this model')
            if isinstance(said, Mapping) and said.get("type") in LIQUID_MEDIA:
                raise InvalidRequest(
                    f"{q.id}: Liquid's code reads instructions of type {said['type']!r} as media; a spoken question "
                    'is {"type": "input_audio", "input_audio": {"data": ...}}'
                )
        pictures: list[tuple[int, ...]] = []
        pixels: dict[int, np.ndarray] = {}
        if request.images:
            assert self.pictures is not None, "the decider refuses media a format does not take"
            pictures, pixels = self.pictures.rows(request.images)
        waves: dict[int, np.ndarray | Media] = {}
        heard: dict[str, tuple[tuple[int, ...], ...]] = {q.id: () for q in request.questions}  # each question's clip
        state_clips: tuple[tuple[int, ...], ...] = ()
        if request.audio or any(q.spoken is not None for q in request.questions):
            assert self.clips is not None, "the decider refuses media a format does not take"
            state_clips = tuple(self.clips.rows(clip, waves) for clip in request.audio)
            heard |= {q.id: (self.clips.rows(q.spoken, waves),) for q in request.questions if q.spoken is not None}
        video_text = ""
        video_rows: list[tuple[int, ...]] = []
        clips: dict[str, Clip] = {}
        video_info: tuple[dict[str, Any], ...] = ()
        if request.videos:
            assert self.videos is not None, "the decider refuses media a format does not take"
            seen, clips = self.videos.seen(request.videos)
            video_info = self.videos.summary(seen)
            video_text = "".join(self.videos.text(s) for s in seen)
            video_rows = [p for v, s in zip(request.videos, seen, strict=True) for p in self.videos.rows(v, s)]
        prefix = self.prefix(request.state, len(pictures), len(request.audio), video_text)
        header = "" if request.state is None else QUESTION
        prompts: list[Prompt] = []
        reads: dict[str, tuple[str, StatePositions]] = {}  # each read's state readouts and the state they map
        for start in range(0, len(request.questions), self.set_size):
            row = request.questions[start : start + self.set_size]
            suffixes = [self.suffix(q) for q in row]
            slots = [self.slots(q, suffix) for q, suffix in zip(row, suffixes, strict=True)]
            first, alone, *rest = self.tokenizer.encode_batch(
                [prefix + suffixes[0], suffixes[0], *(header + s for s in suffixes[1:])]
            )
            unexpanded = first
            if pictures:  # each image token as its picture's rows
                assert self.pictures is not None
                first = self.pictures.expand(first, pictures)
            if video_rows:
                assert self.videos is not None
                first = expand(first, self.videos.token, video_rows)
            if self.clips is not None:  # each audio token as its clip's rows: the state's, then a spoken question's
                first = expand(first, self.clips.token, [*state_clips, *heard[row[0].id]])
                alone = expand(alone, self.clips.token, heard[row[0].id])
                rest = [expand(own, self.clips.token, heard[q.id]) for q, own in zip(row[1:], rest, strict=True)]
            state = len(first) - len(alone)  # the first question's own tokens, counted alone, are the row's last
            ids, groups = list(first), [-1] * state + [1] * (len(first) - state)
            readouts = [Readout(row[0].id, len(ids) - 1 + o) for o in slots[0]]
            for k, (q, own, at) in enumerate(zip(row[1:], rest, slots[1:], strict=True), 2):
                ids += own
                groups += [k] * len(own)
                readouts.extend(Readout(q.id, len(ids) - 1 + o) for o in at)
            if any(q.kind in READS for q in row):  # its reads point at its state's own tokens
                key = f"{STATE}{len(prompts)}"
                positions = self.positions(request.state, prefix, suffixes[0], unexpanded, first)
                readouts = [Readout(key, i) for i in positions.keys] + readouts
                reads |= {q.id: (key, positions) for q in row if q.kind in READS}
            prompts.append(Prompt(tuple(ids), tuple(readouts), groups=tuple(groups)))
        labels = {q.id: self.slot_labels(q) for q in request.questions if q.kind not in READS}
        return Rendering(
            request,
            tuple(prompts),
            {"labels": labels, "waves": waves, "reads": reads},
            pixels=pixels,
            clips=clips,
            videos=video_info,
        )

    def positions(
        self, state: Any, prefix: str, suffix: str, unexpanded: Sequence[int], ids: Sequence[int]
    ) -> StatePositions:
        """The positions of a prompt row (`ids`, its media expanded from `unexpanded`) that hold its state's text, each
        mapped to the state's characters (Liquid's pointer.state_positions)."""
        if state is None:
            return StatePositions("", (None,))
        block = state_block(state)
        text, boundaries = block[:-2], self.plain_boundaries(block)
        escaped = self.plain(block)
        prompt = prefix + suffix
        offsets = self.tokenizer.encode_offsets([prompt])[0][1]
        found = state_positions(
            text,
            boundaries,
            prompt,
            offsets,
            len(prefix) - len(escaped) - 1 - len(QUESTION),
            not isinstance(state, str),
        )
        at = expanded_positions(unexpanded, ids)  # media rows come before the state: its tokens move past them
        moved = {i: at[i] for i, place in enumerate(found.offsets) if place is not None or i == 0}
        spans: list[tuple[int, int] | None] = [None] * (max(p for p in moved.values() if p is not None) + 1)
        for i, place in enumerate(found.offsets):
            where = moved.get(i)
            if place is not None and where is not None:
                spans[where] = place
        return StatePositions(found.text, tuple(spans), found.paths)

    def plain_boundaries(self, text: str) -> list[int]:
        """Each character boundary of `plain(text)` mapped to `text`'s: a break inserted takes its place's."""
        boundaries = list(range(len(text) + 1))
        if self._specials is None:
            return boundaries
        n = 1
        while n:
            for at in reversed([m.start() + 1 for m in self._specials.finditer(text)]):
                boundaries.insert(at, boundaries[at])
            text, n = self._specials.subn(lambda m: m[0][0] + BREAK + m[0][1:], text)
        return boundaries

    def encode_media(self, renderings: Sequence[Rendering]) -> dict[int, mx.array]:
        """Every picture's and clip's rows by digest (the last few of each kept)."""
        out = self.pictures.encode(renderings) if self.pictures is not None else {}
        if self.videos is not None:
            out |= self.videos.encode(renderings)
        return out | (self.clips.encode(renderings) if self.clips is not None else {})

    def temperature(self, q: Question) -> float:
        return float(self.temperatures.get(bucket(q), self.temperature_default))

    def scores(self, rendering: Rendering, hidden: Hidden) -> dict[str, mx.array]:
        out = {}
        for q in rendering.request.questions:
            rows = hidden.rows(q.id)
            if q.kind in READS:  # a read: its start and end slots against its state's positions
                keys = hidden.rows(rendering.meta["reads"][q.id][0]).astype(mx.float32)
                logits = rows.astype(mx.float32) @ keys.T / math.sqrt(rows.shape[-1])
                out[q.id] = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                continue
            if not q.typed:  # each option's forms, read by the largest of their logits
                labels = LabelSet(rendering.meta["labels"][q.id][0])
                logits = label_logits(rows[-1:], self.output, labels.flat)
                out[q.id] = option_probabilities(logits, labels, self.temperature(q), pool=strongest)[0]
                continue
            # each slot raw (its table calibrates it), the slots sharing tokens at once; [slots, widest], 0 past each
            slots = rendering.meta["labels"][q.id]
            width = max(len(tokens) for tokens in slots)
            read: list[mx.array] = [mx.array(0)] * len(slots)
            for tokens in dict.fromkeys(slots):
                at = [i for i, t in enumerate(slots) if t == tokens]
                labels = LabelSet(tokens)
                logits = label_logits(rows[mx.array(at)], self.output, labels.flat)
                p = mx.pad(option_probabilities(logits, labels, pool=strongest), [(0, 0), (0, width - len(tokens))])
                for k, i in enumerate(at):
                    read[i] = p[k]
            out[q.id] = mx.stack(read)
        return out

    def typed_answer(self, rendering: Rendering, question: Question, scores: mx.array) -> dict[str, Any]:
        rows = np.array(scores).tolist()
        if question.multiple:  # each option's P(yes)
            return multiple_answer(question.options, [row[0] for row in rows], self.tables)
        if question.kind == "estimate":
            values = self.grid_labels(question)[0]
            return estimate_answer(values, rows[0][: len(values)], question.unit, self.tables)
        if question.type == "box":
            return box_answer(rows, self.tables)
        if question.type == "boxes":
            return boxes_answer(rows, self.tables)
        _, positions = rendering.meta["reads"][question.id]
        cap = SPAN_CAPS[question.type]
        first, last, found = span(np.array(scores), len(positions.offsets), positions.keys, cap)
        read = {**positions.read(first, last, cap), "found": found}
        return read_answer(question.type, read, question.unit, positions.text, self.tables)

    def answer(self, question: Question, scores: Any) -> tuple[tuple[float, ...], dict[str, Any]]:
        """Liquid's api.py answer: a score's level under `score_readout` (the expected level for "mean"); a choice's
        likeliest option, or with `abstain_below` its "I don't know" option when the best other option holds less
        than that share of the other options' mass."""
        p = tuple(float(x) for x in scores)
        shaped = systemone_answer(question, p)
        if question.type == "score" and self.score_readout != "mean":
            top = max(range(len(p)), key=p.__getitem__)
            shaped["score"] = float(median_level(p) if self.score_readout == "median" else top)
        if (
            question.type == "choice"
            and self.abstain_below is not None
            and (idk := abstain_option(question)) is not None
        ):
            others = [x for i, x in enumerate(p) if i != idk]
            if sum(others) <= 0 or max(others) < self.abstain_below * sum(others):
                shaped["choice"], shaped["confidence"] = question.options[idk], p[idk]
        return p, shaped


def abstain_option(question: Question) -> int | None:
    """The index of a choice's explicit "I don't know" option, by its description, else its label (Liquid's
    abstain_option), or None."""
    for i, (label, text) in enumerate(question.criteria):
        if str(text or label).strip().lower().replace("\u2019", "'").rstrip(".!") in IDK_TEXTS:
            return i
    return None


def answer_settings(model: ModelDir) -> dict[str, Any]:
    """The answer options Liquid's API takes, from `ippon.json`: `score_readout`, `abstain_below` and `set_size`
    (config.json's d1_set_size without it)."""
    settings = model.settings()
    readout = settings.get("score_readout", SCORE_READOUTS[0])
    if readout not in SCORE_READOUTS:
        raise UnsupportedModel(f"{model.path}: score_readout is one of {', '.join(SCORE_READOUTS)}")
    abstain = settings.get("abstain_below")
    if abstain is not None and (
        isinstance(abstain, bool) or not isinstance(abstain, (int, float)) or not 0 < abstain <= 1
    ):
        raise UnsupportedModel(f"{model.path}: abstain_below is a share above 0 and at most 1")
    size = settings.get("set_size", model.config.get("d1_set_size", SET_SIZE))
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise UnsupportedModel(f"{model.path}: set_size is a whole number from 1")
    return {"score_readout": readout, "abstain_below": abstain if abstain is None else float(abstain), "set_size": size}


def slot_names(q: Question) -> list[str]:
    """A typed question's named answer slots, in order (Liquid's prompt.suffix_layout): a read's start and end, each
    option of a choice of several by its JSON-written label, a box's presence and edges, each block's of boxes;
    none for the others, read at their last token."""
    if q.kind in READS:
        return ["start", "end"]
    if q.multiple:
        return [json.dumps(label, ensure_ascii=False) for label in q.options]
    if q.type == "box":
        return ["present", *EDGES]
    if q.type == "boxes":
        return [f"{name} {k}" for k in range(1, (q.most or BLOCKS) + 1) for name in ("present", *EDGES)]
    return []


def expanded_positions(before: Sequence[int], after: Sequence[int]) -> list[int | None]:
    """Where each token of `before` is in `after`, its media tokens expanded to their placeholder rows (negative ids,
    arch/common.media_id): None for a media token."""
    out: list[int | None] = []
    at = 0
    for _ in before:
        if after[at] < 0:  # this token is a medium, now its rows
            while at < len(after) and after[at] < 0:
                at += 1
            out.append(None)
            continue
        out.append(at)
        at += 1
    return out


def strongest(grouped: mx.array) -> mx.array:
    """Each option's label logits [rows, options, tokens] combined as d1 reads its label variants: the largest."""
    return grouped.max(axis=-1)


def gguf_tensors(header: Header) -> tuple[list[Rule], int]:
    """A GGUF build's LFM3 text model, and its blocks."""
    return lfm3_rules(), int(header.get("block_count"))


class D1(AdapterBase):
    api = API_VERSION
    name = "liquid/d1"
    gguf_rules = Reads(gguf_tensors, lfm3_media_rules)
    files = (
        "config.json",
        "calibration.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "processor_config.json",
        "model*.safetensors",
        "*.safetensors.index.json",
    )

    def matches(self, model: ModelDir) -> bool:
        config = model.config
        return (
            isinstance(config, dict)
            and config.get("model_type") in ("lfm3_vl", "lfm3_omni")
            and config.get("architectures") == ["D1Model"]
        )

    def gguf_check(self, header: Header, model: ModelDir) -> list[str]:
        """A GGUF build's LFM3 against the config, its attention (set, both ways), and its decision type and
        temperatures against the checkpoint's calibration.json."""
        differ = lfm3_differences(header, model.config)
        if header.get("attention.causal") is not False:
            differ.append("its attention is not d1's set attention")
        decision = {"lfm3_vl": "lfm3-d1", "lfm3_omni": "lfm3-d1-omni"}.get(str(model.config.get("model_type")))
        if header.get("decision.type") != decision:
            differ.append(f"decision type {header.get('decision.type')!r}")
        t = float((model.json("calibration.json") or {}).get("default", 1.0))
        for kind in ("noul", "choice", "score"):
            if not close(header.get(f"decision.temperature.{kind}", 0.0), t):
                differ.append(f"{kind} temperature {header.get(f'decision.temperature.{kind}')} against {t}")
        return differ

    def load(self, model: ModelDir, ctx: LoadContext) -> Loaded:
        config = model.config
        if config.get("d1_attention") != "set":
            raise UnsupportedModel(f"{model.path}: d1 attention {config.get('d1_attention')!r}; ippon reads 'set'")
        weights = ctx.weights(model)
        backbone = ctx.backbone(lfm3, model, weights=weights)
        calibration = model.json("calibration.json")
        bos = (model.json("tokenizer_config.json") or {}).get("bos_token") or ""
        tokenizer = ctx.tokenizer(model)
        picture_path = pictures(model, ctx, backbone, weights, tokenizer)
        fmt = D1Format(
            tokenizer,
            bos if isinstance(bos, str) else "",
            backbone.output_matrix,
            float(calibration.get("default", 1.0)),
            {k: float(t) for k, t in (calibration.get("temperatures") or {}).items()},
            int(config.get("d1_codes", 1)),
            pictures=picture_path,
            clips=clips(model, ctx, backbone, weights, tokenizer),
            videos=videos(model, picture_path, tokenizer) if picture_path is not None else None,
            tables=calibration.get("tables") or {},
            numbers=bool(config.get("d1_numbers", False)),
            **answer_settings(model),
        )
        details = {"architecture": "lfm3 (set attention)", "temperature": fmt.temperature_default}
        return Loaded(backbone, fmt, details)


def videos(model: ModelDir, pictures: Pictures, tokenizer: Tokenizer) -> Videos:
    """The checkpoint's video path, using its processor settings and its picture tower."""
    p = (model.json("processor_config.json") or {}).get("video_processor", {})
    if p.get("video_processor_type") != "Lfm3VlVideoProcessor" or not p.get("do_sample_frames", True):
        raise UnsupportedModel("Liquid's video processor must be Lfm3VlVideoProcessor with frame sampling")
    if p.get("num_frames") is not None:
        raise UnsupportedModel("Liquid's video processor with a fixed num_frames is not supported")
    image = ImageConfig.from_hf({**p, "image_processor_type": "Lfm3VlImageProcessor"})
    VisionConfig.from_hf(model.config).check(image)
    config = VideoConfig(image, int(p.get("max_video_tokens", 768)) if p.get("cap_pixels_per_frame") else None)
    token = config_token(model, tokenizer, "<|video|>", "video_token_id")
    sampling = Sampling(float(p.get("fps", 2.0)), int(p.get("min_frames", 4)), int(p.get("max_frames", 768)))
    times = omni_times if model.config["model_type"] == "lfm3_omni" else frame_pair_times
    return Videos(config, sampling, token, pictures, decoder=load_frames, pad="<|video|>", times=times)


def pictures(model: ModelDir, ctx: LoadContext, backbone: Any, weights: Any, tokenizer: Tokenizer) -> Pictures | None:
    """The checkpoint's picture path, or None for a build without one (no processor_config.json or no vision tower
    among its weights)."""
    config = model.config
    if not model.has("processor_config.json") or not ctx.has_media(model, weights, TOWER + "patchifier.weight"):
        return None
    image = ImageConfig.from_hf(model.json("processor_config.json"))
    VisionConfig.from_hf(config).check(image)
    token = config_token(model, tokenizer, "<|image|>", "image_token_id")
    tower = encoder_loader(Lfm3Vision.load, model, ctx, backbone)
    return Pictures(image, True, token, tower, int(config.get("d1_vision_max_pixels") or MAX_PIXELS))


def clips(model: ModelDir, ctx: LoadContext, backbone: Any, weights: Any, tokenizer: Tokenizer) -> Clips | None:
    """The checkpoint's audio path, or None for a build without one (d1-2B: no speech encoder among its weights)."""
    if not ctx.has_media(model, weights, lfm3_audio.ENCODER + "downsample.conv_in.weight"):
        return None
    lfm3_audio.check_front_end(model.json("processor_config.json"))
    token = config_token(model, tokenizer, "<|audio|>", "audio_token_id")
    return Clips(token, encoder_loader(lfm3_audio.Lfm3Audio.load, model, ctx, backbone))
