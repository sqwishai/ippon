"""H2O-Lightning-4B from v2.0 (H2O.ai, Apache-2.0): the "cygnet" contract its server (h2o_lightning_shim.py with
serve_config.json) reads every question by, checked against it:

- every question is its own prompt: Qwen's chat template around serve_config.json's system_override and the user turn
  "<state>\\n\\n<instructions>\\n\\nA. <option>\\n...\\n\\nAnswer with exactly one letter:", the assistant's turn opened
  with thinking off; in the user turn each of the tokenizer's control spellings (<|im_end|>, <|vision_start|>, ...) is
  written with \\u003c and \\u003e for its angle brackets, so no text can close the turn or open an image;
- the state as written, anything else as compact JSON, cut to its head and tail around a "\\n...\\n" line past the
  mode's cap (16,000 tokens in jevbench, 126,976 otherwise), within the context less 4,096 and each image's tokens
  (3,202); the instructions as written,
  as JSON otherwise, nothing when empty; each option shows its description (its name when it has none, Python's text
  of a value that is not text), a score its levels; a yes/no question its "true" and "false" in the caller's order, or
  "the statement holds" and "it does not" when it has no criteria;
- the answer is read at the last token: the final hidden state times the output matrix's rows of the options' labels
  (A-Z, then a-z, Greek letters and common subwords: 255), in fp32, each probability floored at 1e-12, then softmax at
  the temperature of the question's type and option count (with images, of its option count);
- H2O's calibration head (h2o_head.py) then sets each choice and yes/no answer's own temperature from the answer and
  the residual stream entering layers 10, 16, 21 and 26 at the read token (`Passes.taps`); a choice over 26 options
  keeps its type's, as the server's wide read returns no residual;
- an unsure answer is read again (`again`, `merge`): in a request with images, any answer whose top probability is
  under 0.80, with the images at up to 3,276,800 pixels; without images, in decision_index and aa, a choice or yes/no
  answer under 0.90 in a request of 2,000 tokens or fewer, its user turn written twice around "Read the same input
  again before answering:". Each option's probability is the mean of the two reads' at the type's temperature, and the
  head reads how the two reads differ;
- in aa, a choice with one "I don't know" option answers it, at 0.80, when its other options' top (renormalised over
  them) is under 0.80; in jevbench and aa a yes/no answer under 0.801 either way moves to 0.801 on its side, last.

The mode is ippon.json's `mode` (jevbench, decision_index or aa, the server's default; auto is aa). The model reads
two ways, as the server serves it.

The creator's GGUF build is read one way, as its launcher (h2o_lightning_llamacpp.py) serves it on llama.cpp, with
its own serve_config.json: temperatures fitted to one-way reads, no calibration head, no image re-read (an image
counts 1,602 tokens), and the llamacpp block's context (40,960) and long-mode state cap (32,000). Its launcher runs
the shim of v2.0.4, which keeps the yes/no floor in decision_index too.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import mlx.core as mx
import numpy as np

from ..adapter import Cut, Hidden, Rendering
from ..errors import InvalidRequest, UnsupportedModel
from ..formulas import above_chance
from ..media.qwen import QwenImages
from ..plan import Prompt, Readout
from ..readout import label_logits
from ..rounds import again_id
from ..schema import Question, QuestionType, Request, systemone_answer
from ..tokenizer import Tokenizer
from .h2o_head import Head, features, rereads, to_t1
from .qwen import QwenImageFormat, chat

CONTEXT = 131072  # serve.sh's MAX_LEN, vLLM's max_model_len
HEADROOM = 4096  # the server's STATE_HEADROOM: the context's tokens kept free of the state
LONG_STATE = CONTEXT - HEADROOM  # decision_index's and aa's state cap
IMAGE_TOKEN_PIXELS = 32 * 32  # the server's bound on an image's tokens against the state's cap: 1 per 32 x 32, + 2
LETTERS = 26  # the options a read returns the residual for (`VLLM.read`); wider choices are read without it
FLOOR = 1e-12
READ_AGAIN = "\n\nRead the same input again before answering:\n"
REREAD_BELOW, REREAD_MOST = 0.9, 2000  # the decision-index profile's text re-read: under this top, up to these tokens
NOUL_DEFAULTS = ("the statement holds", "it does not")
IDK_LABELS = (
    "i don't know", "i do not know", "don't know", "do not know", "dont know", "idk", "not sure", "i'm not sure",
    "i am not sure", "unsure", "no idea",
)  # fmt: skip
MODES = {"auto": "aa", "aa": "aa", "decision_index": "decision_index", "jevbench": "jevbench"}
HEADER = 7  # a read's fields after its options' values (`Read.flat`)


@dataclass(frozen=True)
class Mode:
    """What a server mode changes (h2o_lightning_shim.py `mode_env`): the state's cap in tokens, the text re-read's
    threshold (0 for none), the yes/no commit floor (0 for none) and the "I don't know" cutoff (0 for none)."""

    name: str
    state_tokens: int
    reread_below: float
    noul_floor: float
    idk_below: float

    @classmethod
    def of(cls, name: str, config: Mapping[str, Any]) -> Mode:
        """Mode `name` as serve_config.json sets it; with a llamacpp block, as the GGUF build's launcher serves it."""
        floor, idk = float(config.get("noul_floor") or 0), float((config.get("idk") or {}).get("cutoff") or 0)
        launcher = config.get("llamacpp") or {}
        if name == "jevbench":
            return cls(name, int(config["prompt"]["max_state_tokens"]), 0.0, floor, 0.0)
        long = min(int(launcher.get("profile_max_state_tokens") or LONG_STATE), context_of(config) - HEADROOM)
        kept = floor if launcher or name != "decision_index" else 0.0  # v2.0.6 serves decision_index without it
        return cls(name, long, REREAD_BELOW, kept, idk * (name == "aa"))


def context_of(config: Mapping[str, Any]) -> int:
    """The server's context: vLLM's, or the llama.cpp slot of the GGUF build's launcher (its llamacpp block)."""
    return int((config.get("llamacpp") or {}).get("context") or CONTEXT)


@dataclass(frozen=True)
class Read:
    """One question's read as the format carries it from `scores` through `merge` to `answer` (`Result.read`): its
    options' log-probabilities at T = 1, or, once two reads are merged, the mean of their probabilities at the type's
    temperature; whether the request holds images; its input tokens; the head's re-read features (gap at the top,
    total variation, disagreement, 1; zeros for one read); and the residual entering the tapped layers on the first
    read (empty without one)."""

    values: tuple[float, ...]
    image: bool
    tokens: int
    merged: bool = False
    reread: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)
    residual: tuple[float, ...] = ()

    @classmethod
    def of(cls, n: int, scores: Sequence[float]) -> Read:
        image, tokens, merged, *reread = scores[n : n + HEADER]
        values, residual = tuple(scores[:n]), tuple(scores[n + HEADER :])
        return cls(values, bool(image), int(tokens), bool(merged), tuple(reread), residual)

    def flat(self) -> tuple[float, ...]:
        return (*self.values, float(self.image), float(self.tokens), float(self.merged), *self.reread, *self.residual)


def state_text(state: Any) -> str:
    """The state as the server writes it: text as it is, anything else as compact JSON."""
    return state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, separators=(",", ":"))


def instructions(q: Question) -> str:
    """The instructions as the server writes them: text as it is, nothing as "", anything else as JSON."""
    value = q.instructions or ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def criterion(value: Any) -> str:
    """An option's description: text as it is, anything else as Python writes it."""
    return value if isinstance(value, str) else f"{value}"


def shown(q: Question) -> tuple[list[str], list[str]]:
    """The options' names and texts in prompt order (the server's `options_of`): a yes/no question with a "true"
    option, or a choice or score, its options in the caller's order, each its description or else its name; one with
    no criteria "true" and "false" with the server's texts. InvalidRequest for a yes/no question with only "false"."""
    if q.type == "noul" and "true" not in dict(q.criteria):
        if q.criteria:
            raise InvalidRequest(f"{q.id}: a yes/no question needs exactly two options")
        return ["true", "false"], list(NOUL_DEFAULTS)
    return [k for k, _ in q.criteria], [k if v is None or v == "" else criterion(v) for k, v in q.criteria]


def user_turn(state: str, said: str, texts: Sequence[str], labels: Sequence[str], ask: str) -> str:
    """The user's text as the server writes it (`user_turn`, trimmed)."""
    lines = [state.rstrip(), "", said.rstrip(), "", *(f"{labels[i]}. {d}" for i, d in enumerate(texts)), "", ask]
    return "\n".join(lines)


def bucketed(spec: Any, n: int) -> float:
    """The temperature for `n` options from a number or the server's buckets by option count ("N", "N-M", "N+",
    ">=N", "default"): a count's own key, else the narrowest range that holds it, else the default, else (a count of
    1) the lowest bucket's."""
    if not isinstance(spec, Mapping):
        return float(spec)
    buckets = []
    for key, t in spec.items():
        if key == "default":
            continue
        m = re.fullmatch(r"\s*(?:>=\s*(\d+)|(\d+)\s*(?:-\s*(\d+)|(\+))?)\s*", str(key))
        if m is None:
            raise UnsupportedModel(f"serve_config.json: temperature bucket {key!r}")
        lo = int(m.group(1) or m.group(2))
        buckets.append((lo, math.inf if m.group(1) or m.group(4) else int(m.group(3) or lo), float(t)))
    within = sorted((hi - lo, t) for lo, hi, t in buckets if lo <= n <= hi)
    return within[0][1] if within else float(spec["default"]) if "default" in spec else min(buckets)[2]


def letter_logprobs(logp: Sequence[float]) -> list[float]:
    """The labels' log-probabilities renormalised over them and floored at 1e-12, as the server reads vLLM's."""
    a = [math.exp(x) for x in logp]
    total = sum(a)
    return [math.log(max(x / total, FLOOR)) for x in a]


def tempered(logp: Sequence[float], t: float) -> list[float]:
    """softmax(logp / T), as the server's `probabilities`."""
    v = [x / max(t, 1e-3) for x in logp]
    m = max(v)
    e = [math.exp(x - m) for x in v]
    s = sum(e)
    return [x / s for x in e]


def commit(p: float, floor: float) -> float:
    """A yes/no probability under the floor either way moved to the floor on its side, a tie to yes (0: none)."""
    if not floor or max(p, 1.0 - p) >= floor:
        return p
    return floor if p >= 0.5 else 1.0 - floor


def idk_option(names: Sequence[str], texts: Sequence[str]) -> int | None:
    """The one option whose name or text says "I don't know" (lower case, end punctuation dropped), or None."""

    def plain(x: str) -> str:
        return " ".join(x.replace("\N{RIGHT SINGLE QUOTATION MARK}", "'").lower().split()).strip(" .!?\"'()[]")

    hits = [
        i for i, (n, d) in enumerate(zip(names, texts, strict=True)) if plain(d) in IDK_LABELS or plain(n) in IDK_LABELS
    ]
    return hits[0] if len(hits) == 1 else None


def is_again(request: Request) -> bool:
    """Whether a request is the one `again` asked for: every question asked under `rounds.again_id`."""
    return all(q.id.endswith(again_id("")) for q in request.questions)


@dataclass
class H2OCygnet(QwenImageFormat):
    tokenizer: Tokenizer
    output: Any  # the output matrix (tied to the input embedding), whose label rows score the options
    hidden_size: int
    system: str
    ask: str
    labels: tuple[str, ...]  # each option's label in its line ("A", "B", ...), 255
    label_ids: tuple[int, ...]  # each label's token where the answer is read
    temperatures: Mapping[str, Any]  # by question type: a number or buckets by option count
    mode: Mode
    controls: re.Pattern[str]  # the tokenizer's control spellings, quoted in the user turn
    head: Head | None = None
    images: QwenImages | None = None
    image_temperature: Any = 1.0  # a number or buckets by option count
    again_images: QwenImages | None = None  # the image re-read's, at its pixel ceiling; None for no image re-read
    image_reread_below: float = 0.0
    image_tokens: int = 0  # an image's tokens at most, as the server counts them against the state's cap
    window: int = CONTEXT - 1  # the server's context (`context_of`) less the one token it is asked for

    @classmethod
    def of(
        cls,
        tokenizer: Tokenizer,
        settings: Mapping[str, Any],
        config: Mapping[str, Any],
        mode: str,
        hidden_size: int = 0,
        **reading: Any,
    ) -> H2OCygnet:
        """The format as serve_config.json (`config`) and the tokenizer's settings give it, in server mode `mode`;
        `reading` the output matrix, head and image readers a loaded model adds."""
        wide, image = config["wide_labels"], config.get("image") or {}
        if any(len(ids) != 1 for _, ids in wide):
            raise UnsupportedModel("serve_config.json: a label read as several tokens")
        controls = sorted((t["content"] for t in settings["added_tokens_decoder"].values()), key=len, reverse=True)
        most = max(int(image.get("max_pixels") or 0), int(image.get("reread_budget") or 0))
        prompt = config["prompt"]
        return cls(
            tokenizer,
            reading.pop("output", None),
            hidden_size,
            str(prompt.get("system_override") or prompt["system"]),
            str(prompt["ask"]),
            tuple(str(label) for label, _ in wide),
            tuple(int(ids[0]) for _, ids in wide),
            config["temperature"],
            Mode.of(mode, config),
            re.compile("|".join(re.escape(c) for c in controls)),
            image_temperature=image.get("temperature", 1.0),
            image_reread_below=float(image.get("reread_below") or 0),
            image_tokens=-(-most // IMAGE_TOKEN_PIXELS) + 2,
            window=context_of(config) - 1,
            **reading,
        )

    def most_options(self, kind: QuestionType) -> int | None:
        return len(self.labels)

    def temperature(self, kind: str, n: int, image: bool) -> float:
        return bucketed(self.image_temperature if image else self.temperatures[kind], n)

    def quote(self, text: str) -> str:
        return self.controls.sub(lambda m: m.group(0).replace("<", "\\u003c").replace(">", "\\u003e"), text)

    def cap(self, images: int) -> int:
        """The state's tokens at most: the mode's cap, within the context (the window and the token it is asked for:
        the server's, or the caller's `window`) less the prompt's room and the images'."""
        room = self.window + 1 - HEADROOM - images * self.image_tokens
        if room < 1:
            raise InvalidRequest(f"a {self.window}-token window holds no state beside {images} images")
        return min(self.mode.state_tokens, room)

    def cut(self, text: str, most: int) -> tuple[str, Cut | None]:
        """The state cut to `most` tokens by its head and tail around a "\\n...\\n" line (the server's
        `truncate_state`), and what was cut."""
        if len(text.encode("utf-8", "ignore")) <= most:
            return text, None
        ids = self.tokenizer.encode(text)
        if len(ids) <= most:
            return text, None
        half = most // 2
        kept = self.tokenizer.decode(ids[:half]) + "\n...\n" + self.tokenizer.decode(ids[-half:])
        return kept, Cut("", "state", len(ids) - 2 * half, 2 * half)

    def render(self, request: Request) -> Rendering:
        again = is_again(request)
        images = self.again_images if again else self.images
        rows, pixels = images.rows(request.images) if request.images and images is not None else ([], {})
        state, cut = self.cut(state_text(request.state), self.cap(len(request.images)))
        prompts = []
        for q in request.questions:
            user = self.quote(user_turn(state, instructions(q), shown(q)[1], self.labels, self.ask).strip())
            if again and not request.images:  # the text re-read: the user turn written twice
                user = user + READ_AGAIN + user
            ids = self.expand_checked(self.tokenizer.encode(chat(self.system, user, len(rows))), rows)
            prompts.append(Prompt(tuple(ids), (Readout(q.id, len(ids) - 1),), ()))
        return Rendering(request, tuple(prompts), cuts=(cut,) if cut else (), pixels=pixels)

    def encode_media(self, renderings: Sequence[Rendering]) -> dict[int, mx.array]:
        """Every image's rows through the vision tower: a re-read's at the re-read's ceiling."""
        out: dict[int, mx.array] = {}
        for images, again in ((self.images, False), (self.again_images, True)):
            mine = [r for r in renderings if is_again(r.request) == again]
            if images is not None and mine:
                out |= images.encode(mine)
        return out

    def scores(self, rendering: Rendering, hidden: Hidden) -> dict[str, mx.array]:
        """Each question's `Read`: its labels' log-probabilities in fp32, the request's facts, and on a first read of
        up to 26 options the residual the head reads, as fp16 values."""
        request, h = rendering.request, self.hidden_size
        taps = self.head is not None and not is_again(request)
        facts = mx.array([float(bool(request.images)), float(self.input_tokens(rendering)), 0, 0, 0, 0, 0])
        out = {}
        for q in request.questions:
            n = len(shown(q)[0])
            row = hidden.rows(q.id)[-1:]
            logits = label_logits(row[:, :h], self.output, self.label_ids[:n])[0]
            parts = [logits - mx.logsumexp(logits), facts]
            if taps and n <= LETTERS:
                parts.append(row[0, h:].astype(mx.float16).astype(mx.float32))
            out[q.id] = mx.concatenate(parts)
        return out

    def formed(self, q: Question, r: Read) -> list[float]:
        """The answer's probabilities over the shown options as the server forms it at the type's temperature, the
        floor and the head not yet applied; two merged reads' as averaged."""
        if r.merged:
            return tempered([math.log(max(x, 1e-300)) for x in r.values], 1.0)
        return tempered(letter_logprobs(r.values), self.temperature(q.type, len(r.values), r.image))

    def top(self, q: Question, scores: Sequence[float]) -> float:
        """The formed answer's top probability (the server's `answer_top`): max(P, 1 - P) for a yes/no answer."""
        names = shown(q)[0]
        p = self.formed(q, Read.of(len(names), scores))
        if q.type == "noul":
            yes = p[names.index("true")]
            return max(yes, 1.0 - yes)
        return max(p) / sum(p)

    def again(self, rendering: Rendering, read: Mapping[str, Sequence[float]]) -> Request | None:
        """The unsure questions read again: in a request with images any answer under the image re-read's threshold;
        without, in a mode that reads text again and a request of 2,000 tokens or fewer, a choice or yes/no answer
        under its threshold."""
        request = rendering.request
        if is_again(request):
            return None
        if request.images:
            below, kinds = (self.image_reread_below if self.again_images is not None else 0.0), None
        elif self.input_tokens(rendering) <= REREAD_MOST:
            below, kinds = self.mode.reread_below, ("choice", "noul")
        else:
            below, kinds = 0.0, None
        unsure = tuple(
            replace(q, id=again_id(q.id))
            for q in request.questions
            if (kinds is None or q.type in kinds) and self.top(q, read[q.id]) < below
        )
        return replace(request, questions=unsure, unsure_below=None) if unsure else None

    def merge(self, question: Question, first: Sequence[float], second: Sequence[float]) -> Sequence[float]:
        """Two reads as one: each option's probability the mean of the two reads' at the type's temperature, and the
        head's re-read features from the two (each taken back to T = 1), as the server's re-reads give them."""
        names = shown(question)[0]
        n = len(names)
        a, b = Read.of(n, first), Read.of(n, second)
        t = self.temperature(question.type, n, a.image)
        pa, pb = tempered(letter_logprobs(a.values), t), tempered(letter_logprobs(b.values), t)
        mean = [(x + y) / 2.0 for x, y in zip(pa, pb, strict=True)]
        merged = Read(tuple(mean), a.image, a.tokens, True, residual=a.residual)
        p1 = to_t1(self.as_head_reads(question, self.formed(question, merged)), t)
        top = max(range(len(p1)), key=p1.__getitem__)
        first_t1, again_t1 = (to_t1(self.as_head_reads(question, p), t) for p in (pa, pb))
        return Read(merged.values, a.image, a.tokens, True, tuple(rereads(first_t1, again_t1, top)), a.residual).flat()

    def as_head_reads(self, q: Question, p: Sequence[float]) -> list[float]:
        """An answer's probabilities as the head reads them: a yes/no answer as [P(yes), 1 - P(yes)]."""
        if q.type != "noul":
            return list(p)
        yes = p[shown(q)[0].index("true")]
        return [yes, 1.0 - yes]

    def answer(self, question: Question, scores: Any) -> tuple[tuple[float, ...], dict[str, Any]]:
        names, texts = shown(question)
        r = Read.of(len(names), scores)
        p = self.formed(question, r)
        t = self.temperature(question.type, len(names), r.image)
        reads = self.as_head_reads(question, p) if question.type in ("choice", "noul") else []
        if self.head is not None and r.residual and len(reads) >= 2:  # as the server's: one option has no head
            p1 = to_t1(reads, t)
            x16 = features(p1, question.type == "noul" and not r.image, r.image, r.tokens, r.reread)
            calibrated = self.head.apply(p1, x16, np.asarray(r.residual, np.float32))
            p = calibrated if question.type == "choice" else self.as_shown(question, calibrated[0])
        idk = idk_option(names, texts) if question.type == "choice" and self.mode.idk_below and len(names) > 1 else None
        if idk is not None:
            p = self.abstained(p, idk)
        if question.type == "noul":
            yes = p[names.index("true")]
            probabilities: tuple[float, ...] = (yes, 1.0 - yes)
            shaped: dict[str, Any] = {"type": "noul", "noul": commit(yes, self.mode.noul_floor)}
        else:
            probabilities = tuple(p)
            legend = dict(zip(names, texts, strict=True)) if question.type == "score" else None
            shaped = systemone_answer(
                question, probabilities, choice_confidence=above_chance, score_confidence=above_chance, legend=legend
            )
        if r.merged:
            shaped["image_reread" if r.image else "reread"] = 2
        return probabilities, shaped

    def as_shown(self, q: Question, yes: float) -> list[float]:
        """A yes/no answer's P(yes) over its shown options."""
        names = shown(q)[0]
        return [yes if n == "true" else 1.0 - yes for n in names]

    def abstained(self, p: Sequence[float], idk: int) -> list[float]:
        """The "I don't know" rule: when the other options' top, renormalised over them, is under the cutoff, the
        answer is "I don't know" at the cutoff and each other option its share of the rest."""
        others = sum(x for i, x in enumerate(p) if i != idk)
        n = len(p) - 1
        share = [(x / others if others > 0 else 1.0 / n) for x in p]
        if max(s for i, s in enumerate(share) if i != idk) >= self.mode.idk_below:
            return list(p)
        below = self.mode.idk_below
        return [below if i == idk else (1.0 - below) * share[i] for i in range(len(p))]

    def input_tokens(self, rendering: Rendering) -> int:
        """Every question's prompt, their shared start counted once, as the server bills them."""
        prompts = [p.tokens for p in rendering.prompts]
        shared = 0
        if len(prompts) > 1:
            for column in zip(*prompts, strict=False):
                if any(t != column[0] for t in column[1:]):
                    break
                shared += 1
        return sum(len(t) for t in prompts) - shared * (len(prompts) - 1)
