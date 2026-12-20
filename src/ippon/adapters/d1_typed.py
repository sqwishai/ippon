"""Liquid's typed answers for d1 (adapters/d1.py), a reimplementation of the creator's pointer.py, json_spans.py and
calibration.py tables, checked against its code (references/d1/d1-2B-typed.json.gz):

- a read (text, number, date) scores its start and end slots against the state's own positions: each slot's final
  hidden state against each state token's, scaled by 1/sqrt(hidden), softmaxed over the state's tokens and the
  prompt's first token (position 0, "nothing"). It is found when P(start != 0) >= 0.5, at the likeliest start and end
  within the type's span cap; its text is the state's characters there, trimmed of space, and inside one string of a
  JSON state, that string's own characters with the string's JSON path;
- an estimate (a number with a range) reads one slot over its grid's values, `step` apart (128 values without one,
  or more than 128), as number tokens when each value is one, else as option codes or digits; it answers the median
  and the 10th and 90th percentiles, each read at the level its `estimate` table maps the share to;
- a box reads five slots, its presence (yes or no) then each edge's distribution over thousandths of the picture;
  an edge is its distribution's median, and two edges of an axis that cross become one bin about their middle. Its
  confidence is the share of 512 boxes drawn from the edges' distributions (a fixed 4-dimensional Halton sequence,
  each edge through its CDF) that overlap it by IoU 0.5 or more. `boxes` reads blocks of five, block k present when
  P(count >= k), kept from rising, is 0.5 or more; the boxes listed in reading order (left edge, then top);
- a typed probability (a read's P(found), each option's P(yes) of a choice of several, a box's presence and
  confidence) goes through its calibration.json table (`found:text`, `multiple`, `found:box`, `box`, ...), a monotone
  map, linear between knots, flat past the ends.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .d1_values import date, number, written_unit

SPAN_CAPS = {"text": 512, "number": 32, "date": 32}  # a read's longest span, in tokens
EDGES = ("top", "bottom", "left", "right")  # a box's edges, in the order its slots read them
EDGE_VALUES = 1000  # an edge's values: the thousandths 0 to 0.999
EDGE_STEP = 0.999 / (EDGE_VALUES - 1)
THOUSANDTHS = [i * EDGE_STEP for i in range(EDGE_VALUES - 1)] + [0.999]  # as Liquid's grid computes them
BLOCKS = 16  # the blocks a boxes question reads without `max`, and the most it may ask (prompt 1)
GRID_MOST = 128  # the values an estimate's grid holds at most
DRAWS = 512  # boxes drawn for a box's confidence


def through(value: float, knots: Sequence[Sequence[float]] | None) -> float:
    """`value` through increasing (raw, calibrated) knots, linear between them, flat past the ends."""
    if not knots:
        return value
    index = bisect_left([raw for raw, _ in knots], value)
    if index == 0:
        return float(knots[0][1])
    if index == len(knots):
        return float(knots[-1][1])
    (a, pa), (b, pb) = knots[index - 1], knots[index]
    return float(pa + (value - a) * (pb - pa) / (b - a))


@dataclass(frozen=True)
class StatePositions:
    """A prompt's positions up to its state's last token, each mapped to the characters of the state it renders (None:
    not the state's text), and the JSON strings of that text with their paths."""

    text: str
    offsets: tuple[tuple[int, int] | None, ...]
    paths: tuple[tuple[int, int, str], ...] = ()

    @property
    def keys(self) -> list[int]:
        """The positions a read's pointer scores: the first ("nothing") and the state's text."""
        return [i for i, span in enumerate(self.offsets) if i == 0 or span is not None]

    def read(self, first: int, last: int, cap: int) -> dict[str, Any]:
        """The state's characters from token `first` to token `last`, trimmed of space and clipped to the one JSON
        string they start or end in; (0, 0) is nothing."""
        if first == last == 0:
            return {"text": None, "span": None}
        a, b = self.offsets[first], self.offsets[last]
        if not 0 < first <= last or last - first >= cap or a is None or b is None:
            raise RuntimeError(f"a read's span left the state: tokens {first} to {last}")
        start, end = a[0], b[1]
        while start < end and self.text[start].isspace():
            start += 1
        while end > start and self.text[end - 1].isspace():
            end -= 1
        held = [(s, e, path) for s, e, path in self.paths if s < end and start < e]
        if len(held) == 1:
            s, e, path = held[0]
            start, end = max(start, s), min(end, e)
            return {"text": json_text(self.text[start:end]), "span": [start, end], "path": path}
        return {"text": self.text[start:end], "span": [start, end]}


def state_positions(
    text: str,
    boundaries: Sequence[int],
    prompt: str,
    offsets: Sequence[tuple[int, int]],
    start: int,
    json_state: bool,
) -> StatePositions:
    """The positions of `prompt` (tokens at character `offsets`) that read the state, whose escaped rendering starts at
    character `start`: `text` is the state as rendered, `boundaries` each escaped character's place in it. A token
    belongs to the state when its characters past the state's ends are space and it holds some of the state's text."""
    stop = start + bisect_right(boundaries, len(text)) - 1
    spans: list[tuple[int, int] | None] = []
    for a, b in offsets:
        span = None
        lo, hi = max(a, start), min(b, stop)
        if lo < hi and not prompt[a:lo].strip() and not prompt[hi:b].strip():
            left, right = boundaries[lo - start], boundaries[hi - start]
            if left < right <= len(text) and text[left:right].strip():
                span = (left, right)
        spans.append(span)
    if not spans or spans[0] is not None:
        raise RuntimeError("a read's prompt must start with a template token, its 'nothing'")
    last = max((i for i, s in enumerate(spans) if s is not None), default=0)
    return StatePositions(text, tuple(spans[: last + 1]), tuple(string_paths(text)) if json_state else ())


def span(logp: np.ndarray, width: int, at: Sequence[int], cap: int) -> tuple[int, int, float]:
    """The read's span from its log-probabilities `logp` [2, keys] over positions `at` (0 first) of a prompt whose
    state reaches position `width - 1`: P(found) = 1 - P(start at 0), and when it is 0.5 or more, the likeliest start
    and end no more than `cap` tokens apart; (0, 0) for nothing."""
    start = np.full(width, -np.inf)
    end = np.full(width, -np.inf)
    start[list(at)], end[list(at)] = logp[0], logp[1]
    found = float(-np.expm1(start[0]))
    if width == 1 or found < 0.5:
        return 0, 0, found
    cap = min(cap, width - 1)
    padded = np.concatenate([end[1:], np.full(cap - 1, -np.inf)])
    windows = np.lib.stride_tricks.sliding_window_view(padded, cap)  # [width - 1, cap]: each start's ends
    scores = start[1:] + windows.max(-1)
    first = int(scores.argmax())
    return first + 1, first + 1 + int(windows[first].argmax()), found


def read_answer(
    kind: str, read: Mapping[str, Any], unit: str | None, context: str, tables: Mapping[str, Any]
) -> dict[str, Any]:
    """A read's answer as Liquid's api.answer gives it: found after its table; when found, the span, its text and the
    value it writes in `context` (the state's text), a number's unit the question's or the one the text writes."""
    found = through(read["found"], tables.get(f"found:{kind}"))
    text = read["text"] if found >= 0.5 else None
    value: Any = text
    if text is not None and kind == "number":
        value, unit = number(text, context, unit), unit or written_unit(text)
    elif text is not None and kind == "date":
        value = date(text, context)
    out: dict[str, Any] = {
        "type": kind,
        kind: value,
        "span": read["span"] if text is not None else None,
        "found": found,
    }
    if kind != "text":
        out["text"] = text
    if text is not None and "path" in read:
        out["path"] = read["path"]
    if kind == "number":
        out["unit"] = unit
    return out


def multiple_answer(labels: Sequence[str], yes: Sequence[float], tables: Mapping[str, Any]) -> dict[str, Any]:
    """A choice of several options: each option's P(yes) after the `multiple` table, and those at 0.5 or more."""
    p = [through(x, tables.get("multiple")) for x in yes]
    return {
        "type": "choice",
        "choices": [label for label, x in zip(labels, p, strict=True) if x >= 0.5],
        "probabilities": dict(zip(labels, p, strict=True)),
    }


def string_paths(text: str) -> list[tuple[int, int, str]]:
    """The string values of rendered JSON `text`: where each sits, without its quotes, and its RFC 6901 path. One scan
    of the characters, the path a stack of the open containers' keys and indices."""
    found: list[tuple[int, int, str]] = []
    stack: list[list[Any]] = []  # each open container: [is an object, its current key or index, expecting a key]
    at = 0
    while at < len(text):
        c = text[at]
        if c == '"':
            end = at + 1
            while text[end] != '"':
                end += 2 if text[end] == "\\" else 1
            if stack and stack[-1][0] and stack[-1][2]:  # an object's key
                stack[-1][1], stack[-1][2] = json.loads(text[at : end + 1]), False
            else:
                path = "".join(f"/{str(part[1]).replace('~', '~0').replace('/', '~1')}" for part in stack)
                found.append((at + 1, end, path))
            at = end + 1
            continue
        if c in "{[":
            stack.append([c == "{", 0, c == "{"])
        elif c in "}]":
            stack.pop()
        elif c == "," and stack:
            if stack[-1][0]:
                stack[-1][2] = True
            else:
                stack[-1][1] += 1
        at += 1
    return found


def json_text(escaped: str) -> str:
    """A slice of a rendered JSON string as the characters it encodes (unchanged when it cuts an escape)."""
    try:
        decoded = json.loads(f'"{escaped}"')
    except ValueError:
        return escaped
    return decoded if isinstance(decoded, str) else escaped


def grid(low: float, high: float, step: float | None) -> list[float]:
    """An estimate's values: `step` apart from low to high, or 128 evenly spaced when no step is given or it would
    make more."""
    size = GRID_MOST if step is None else min(GRID_MOST, round((high - low) / step) + 1)
    spacing = (high - low) / (size - 1)
    return [low + i * spacing for i in range(size - 1)] + [high]


def quantile(values: Sequence[float], p: Sequence[float], level: float) -> float:
    """The first of `values` whose share of `p`'s mass, counted from the start, reaches `level`; the last when
    rounding leaves it short."""
    total, mass = math.fsum(p), 0.0
    for value, x in zip(values, p, strict=True):
        mass += x / total
        if mass >= level:
            return value
    return values[-1]


def estimate_answer(
    values: Sequence[float], p: Sequence[float], unit: str | None, tables: Mapping[str, Any]
) -> dict[str, Any]:
    """An estimate's answer: its median and 80% interval, each percentile read at the level the `estimate` table gives
    for its share (the table read from calibrated to raw)."""
    backwards = [[y, x] for x, y in tables.get("estimate") or ()]
    p10, median, p90 = (quantile(values, p, through(level, backwards)) for level in (0.1, 0.5, 0.9))
    return {"type": "number", "number": median, "interval": [p10, p90], "unit": unit}


def edges_box(edges: Sequence[float]) -> dict[str, float]:
    """A box from its four edges (`EDGES` order): an axis whose edges cross, one bin about their middle."""
    half = EDGE_STEP / 2
    out: dict[str, float] = {}
    for low, high, a, b in (("top", "bottom", edges[0], edges[1]), ("left", "right", edges[2], edges[3])):
        if not a < b:
            middle = min(1 - half, max(half, (a + b) / 2))
            a, b = middle - half, middle + half
        out[low], out[high] = a, b
    return {name: out[name] for name in EDGES}


def overlap(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    """Two boxes' intersection over their union."""
    tall = max(0.0, min(a["bottom"], b["bottom"]) - max(a["top"], b["top"]))
    wide = max(0.0, min(a["right"], b["right"]) - max(a["left"], b["left"]))
    both = tall * wide

    def size(box: Mapping[str, float]) -> float:
        return (box["bottom"] - box["top"]) * (box["right"] - box["left"])

    return both / (size(a) + size(b) - both)


def halton(n: int, bases: Sequence[int] = (2, 3, 5, 7)) -> list[list[float]]:
    """The first `n` points (from index 1) of the Halton sequence in these bases: each coordinate index i's digits in
    its base, mirrored about the point."""
    points = []
    for i in range(1, n + 1):
        point = []
        for base in bases:
            x, scale, k = 0.0, 1.0, i
            while k:
                k, digit = divmod(k, base)
                scale /= base
                x += digit * scale
            point.append(x)
        points.append(point)
    return points


DRAWN = halton(DRAWS)


def box_confidence(rows: Sequence[Sequence[float]], box: Mapping[str, float]) -> float:
    """The share of `DRAWS` boxes drawn from the edges' distributions (`rows`, each through its CDF at a Halton
    point's coordinate) that overlap `box` by IoU 0.5 or more."""
    cdfs = []
    for row in rows:
        total, mass, cdf = math.fsum(row), 0.0, []
        for x in row:
            mass += x / total
            cdf.append(mass)
        cdfs.append(cdf)
    last = len(rows[0]) - 1
    hits = 0
    for point in DRAWN:
        drawn = [THOUSANDTHS[min(last, bisect_left(cdf, u))] for cdf, u in zip(cdfs, point, strict=True)]
        hits += overlap(edges_box(drawn), box) >= 0.5
    return hits / DRAWS


def box_read(rows: Sequence[Sequence[float]]) -> dict[str, float]:
    """The box at its edges' medians (`rows`: the four edges' distributions over thousandths)."""
    return edges_box([quantile(THOUSANDTHS, row, 0.5) for row in rows])


def box_answer(rows: Sequence[Sequence[float]], tables: Mapping[str, Any]) -> dict[str, Any]:
    """A box's answer from its presence ([yes, no]) and four edges' distributions."""
    found = through(rows[0][0], tables.get("found:box"))
    if found < 0.5:
        return {"type": "box", "box": None, "found": found, "confidence": 0.0}
    box = box_read(rows[1:])
    return {
        "type": "box",
        "box": box,
        "found": found,
        "confidence": through(box_confidence(rows[1:], box), tables.get("box")),
    }


def boxes_answer(rows: Sequence[Sequence[float]], tables: Mapping[str, Any]) -> dict[str, Any]:
    """Every box (`rows`: blocks of a presence and four edges): block k listed while P(count >= k), each kept no
    higher than the block before's, is 0.5 or more; in reading order."""
    presence: list[float] = []
    for k in range(0, len(rows), 5):
        presence.append(min(presence[-1] if presence else 1.0, through(rows[k][0], tables.get("found:boxes"))))
    listed: list[dict[str, Any]] = []
    for k, found in enumerate(presence):
        if found < 0.5:
            break
        edges = rows[5 * k + 1 : 5 * k + 5]
        box = box_read(edges)
        listed.append(
            {"box": box, "found": found, "confidence": through(box_confidence(edges, box), tables.get("boxes"))}
        )
    listed.sort(key=lambda b: (b["box"]["left"], b["box"]["top"]))
    every = bool(listed) and len(listed) == len(presence)
    return {"type": "boxes", "boxes": listed, "count": len(listed), "at_least": every, "presence": presence}
