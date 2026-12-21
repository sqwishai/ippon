"""OpenAI structured outputs, answered by any model ippon runs: `POST /v1/chat/completions` with `response_format`
{"type": "json_schema", "json_schema": {"schema": ...}}, and `POST /v1/responses` with `text.format` {"type":
"json_schema", "schema": ...}, as the OpenAI SDK's `parse`, Instructor, pydantic-ai and LangChain send them.

Each property of the schema is one System One question about the conversation, its id the property's name and its
instructions the property's description (else its title, else its name):
- `boolean`: a yes/no question, answered true when its P(yes) is at least one half;
- `enum`, or `anyOf`/`oneOf` of `const` options (each with its own description): a choice among the values, answered
  with the value the model picks, as the schema writes it;
- `integer` with a `minimum` and a `maximum` (or their exclusive forms): a score over those levels, answered with the
  level its creator's code reads (rounded to a whole level), counted from the minimum.
A property that may also be null is read as the property alone, and a local `$ref` (`#/$defs/...`) is followed. Any
other property (free text, a number without a range, a list, an object) is refused, by name: a decision model picks an
answer, it never writes one.

The state is the conversation: one message's text, or the messages as a list of {"role", "content"} (a responses
request's `instructions` first, as a system message). Images come as `image_url` (or `input_image`) parts with data:
URIs and audio clips as `input_audio` parts; URLs are never fetched. The reply's content is the answers as JSON, in
the schema's order, and the model's own answers, with every probability, are beside it under `answers`. Nothing is
generated, so the usage counts input tokens only. `stream` and `n` above 1 are refused; other sampling settings are
ignored, as there is nothing to sample.
"""

from __future__ import annotations

import json
import math
import secrets
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .errors import InvalidRequest
from .schema import Result, carried

CHAT, RESPONSES = "/v1/chat/completions", "/v1/responses"
ROUTES = (CHAT, RESPONSES)
TEXT_PARTS = ("text", "input_text", "output_text")  # output_text: a response's own reply, sent back as a turn
MOST_LEVELS = 256  # an integer's levels, past which it is no score (a model takes fewer: it says how many)


@dataclass(frozen=True)
class Field:
    """One property of the schema, as the question it was asked as."""

    name: str
    kind: str  # "noul", "choice" or "score"
    values: tuple[Any, ...] = ()  # a choice's values as the schema writes them, in the order of its labels
    labels: tuple[str, ...] = ()  # a choice's labels, as the question gives them
    least: int = 0  # a score's lowest level

    def value(self, answer: Mapping[str, Any]) -> Any:
        """This property's value from the model's System One answer to its question."""
        if self.kind == "noul":
            return float(answer["noul"]) >= 0.5
        if self.kind == "choice":
            return self.values[self.labels.index(str(answer["choice"]))]
        return self.least + math.floor(float(answer["score"]) + 0.5)


def to_systemone(body: Any, route: str) -> tuple[dict[str, Any], list[Field]]:
    """A structured-output request to `route` (CHAT or RESPONSES) as a System One request, and the properties its
    answers fill. InvalidRequest for what ippon can't answer, naming it."""
    if not isinstance(body, Mapping):
        raise InvalidRequest("a request must be a JSON object")
    if body.get("stream"):
        raise InvalidRequest("stream: a decision is answered whole, send the request without stream")
    if (n := body.get("n")) is not None and (isinstance(n, bool) or n != 1):
        raise InvalidRequest("n: one answer for each request")
    if route == CHAT:
        schema = schema_of(body.get("response_format"), "response_format", "json_schema")
        messages = body.get("messages")
    else:
        text = body.get("text")
        schema = schema_of(text.get("format") if isinstance(text, Mapping) else None, "text.format", None)
        given = body.get("input")
        if not isinstance(given, (str, list)) or not given:
            raise InvalidRequest("input: the conversation the decisions are about, as text or a list of messages")
        messages = [{"role": "user", "content": given}] if isinstance(given, str) else given
        if body.get("instructions"):
            messages = [{"role": "system", "content": body["instructions"]}, *(messages or [])]
    state, images, audio = conversation(messages)
    fields, questions = [], {}
    for name, prop in schema["properties"].items():
        field, questions[name] = question(str(name), resolved(prop, schema, name), schema)
        fields.append(field)
    out: dict[str, Any] = {"state": state, "questions": questions}
    if body.get("model") is not None:
        out["model"] = body["model"]
    if images:
        out["images"] = images
    if audio:
        out["audio"] = audio
    return out, fields


def schema_of(given: Any, where: str, nested: str | None) -> Mapping[str, Any]:
    """The JSON schema of a `json_schema` format (under `nested` in a chat request's response_format)."""
    if not isinstance(given, Mapping) or given.get("type") != "json_schema":
        raise InvalidRequest(
            f"{where}: ippon answers structured outputs only, a {where} of type json_schema whose properties are "
            "the decisions"
        )
    holder = given.get(nested) if nested else given
    schema = holder.get("schema") if isinstance(holder, Mapping) else None
    if not isinstance(schema, Mapping) or schema.get("type", "object") != "object":
        raise InvalidRequest(f"{where}: its schema must be an object, one property for each decision")
    if not isinstance(schema.get("properties"), Mapping) or not schema["properties"]:
        raise InvalidRequest(f"{where}: its schema has no properties, one for each decision")
    return schema


def conversation(messages: Any) -> tuple[Any, list[Any], list[Any]]:
    """The state a conversation gives (one message's text, else every message's role and text), and its images
    and audio clips in order."""
    if not isinstance(messages, list) or not messages:
        raise InvalidRequest("messages: at least one message")
    images: list[Any] = []
    audio: list[Any] = []
    turns = []
    for i, message in enumerate(messages):
        if not isinstance(message, Mapping) or not isinstance(message.get("role"), str):
            raise InvalidRequest(f"messages[{i}]: a message has a role and content")
        turns.append({"role": message["role"], "content": content(message.get("content"), i, images, audio)})
    return (turns[0]["content"] if len(turns) == 1 else turns), images, audio


def content(given: Any, index: int, images: list[Any], audio: list[Any]) -> str:
    """A message's text, its image and audio parts added to `images` and `audio`."""
    if given is None or isinstance(given, str):
        return given or ""
    if not isinstance(given, list):
        raise InvalidRequest(f"messages[{index}]: content is text or a list of parts")
    texts = []
    for part in given:
        kind = part.get("type") if isinstance(part, Mapping) else None
        if kind in TEXT_PARTS:
            texts.append(str(part.get("text") or ""))
        elif kind in ("image_url", "input_image"):
            url = part.get("image_url")
            images.append(url.get("url") if isinstance(url, Mapping) else url)
        elif kind == "input_audio" and isinstance(part.get("input_audio"), Mapping):
            audio.append(part["input_audio"].get("data"))
        else:
            raise InvalidRequest(f"messages[{index}]: a {kind!r} part, ippon reads text, image and audio parts")
    return "\n".join(texts)


def resolved(
    prop: Any, schema: Mapping[str, Any], name: str, followed: frozenset[str] = frozenset()
) -> Mapping[str, Any]:
    """A property with its local `$ref`s followed (its own keys kept) and a null alternative dropped. A `$ref` met
    again on the way (`followed`) is a schema that never ends, refused."""
    if not isinstance(prop, Mapping):
        raise InvalidRequest(f"{name}: a property must be a JSON schema")
    while isinstance(ref := prop.get("$ref"), str):
        if ref in followed:
            raise InvalidRequest(f"{name}: {ref} refers back to itself, so it is no single decision")
        followed |= {ref}
        found: Any = schema
        for key in ref.removeprefix("#/").split("/") if ref.startswith("#/") else [None]:
            found = found.get(key) if isinstance(found, Mapping) and key is not None else None
        if not isinstance(found, Mapping):
            raise InvalidRequest(f"{name}: {ref} is not in the schema")
        prop = {**found, **{k: v for k, v in prop.items() if k != "$ref"}}
    for key in ("anyOf", "oneOf"):
        options = prop.get(key)
        if isinstance(options, list):
            given = [o for o in options if not (isinstance(o, Mapping) and o.get("type") == "null")]
            if len(given) == 1:  # X or null: X
                rest = {k: v for k, v in prop.items() if k != key}
                alone = {**given[0], **rest} if isinstance(given[0], Mapping) else given[0]
                return resolved(alone, schema, name, followed)
            prop = {**prop, key: given}
    out: dict[str, Any] = dict(prop)
    kind = out.get("type")
    if isinstance(kind, list) and len([t for t in kind if t != "null"]) == 1:
        out["type"] = next(t for t in kind if t != "null")
    return out


def question(name: str, prop: Mapping[str, Any], schema: Mapping[str, Any]) -> tuple[Field, dict[str, Any]]:
    """The System One question a property asks, and the field that reads its answer back."""
    instructions = prop.get("description") or prop.get("title") or name
    options = prop.get("anyOf") or prop.get("oneOf")
    if isinstance(prop.get("enum"), list):
        values = tuple(prop["enum"])
        described: tuple[Any, ...] = (None,) * len(values)
    elif (
        isinstance(options, list)
        and options
        and all(isinstance(o, Mapping) and "const" in o for o in (resolved(o, schema, name) for o in options))
    ):
        found = [resolved(o, schema, name) for o in options]
        values = tuple(o["const"] for o in found)
        described = tuple(o.get("description") or o.get("title") for o in found)
    elif prop.get("type") == "boolean":
        return Field(name, "noul"), {"type": "noul", "instructions": instructions}
    elif prop.get("type") == "integer":
        least, most = lowest(prop), highest(prop)
        if least is None or most is None:
            raise InvalidRequest(f"{name}: an integer is a score from its minimum to its maximum, and it lacks one")
        if not 2 <= most - least + 1 <= MOST_LEVELS:
            raise InvalidRequest(f"{name}: {most - least + 1} levels from its minimum to its maximum, not a score")
        levels = [str(level) for level in range(least, most + 1)]
        return Field(name, "score", least=least), {"type": "score", "instructions": instructions, "criteria": levels}
    else:
        raise InvalidRequest(
            f"{name}: not a boolean, an enum or an integer with a minimum and a maximum. A decision model picks an "
            "answer, it never writes one"
        )
    labels = tuple(v if isinstance(v, str) else json.dumps(v) for v in values)
    if len(set(labels)) != len(labels):
        raise InvalidRequest(f"{name}: its values repeat")
    criteria = dict(zip(labels, described, strict=True))
    return Field(name, "choice", values, labels), {"type": "choice", "instructions": instructions, "criteria": criteria}


def number(value: Any) -> int | float | None:
    """A bound as a number, None for one that is no finite number (an infinite bound bounds nothing)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if isinstance(value, int) or math.isfinite(value) else None


def lowest(prop: Mapping[str, Any]) -> int | None:
    """An integer property's lowest value: the higher of its minimum and the integer above its exclusiveMinimum (a
    draft-4 `"exclusiveMinimum": true` makes the minimum itself exclusive)."""
    exclusive = prop.get("exclusiveMinimum")
    bounds = []
    if (at := number(prop.get("minimum"))) is not None:
        bounds.append(math.floor(at) + 1 if exclusive is True else math.ceil(at))
    if (above := number(exclusive)) is not None:
        bounds.append(math.floor(above) + 1)
    return max(bounds, default=None)


def highest(prop: Mapping[str, Any]) -> int | None:
    """An integer property's highest value: the lower of its maximum and the integer below its exclusiveMaximum (a
    draft-4 `"exclusiveMaximum": true` makes the maximum itself exclusive)."""
    exclusive = prop.get("exclusiveMaximum")
    bounds = []
    if (at := number(prop.get("maximum"))) is not None:
        bounds.append(math.ceil(at) - 1 if exclusive is True else math.floor(at))
    if (below := number(exclusive)) is not None:
        bounds.append(math.ceil(below) - 1)
    return min(bounds, default=None)


def response(result: Result, fields: list[Field], route: str, model: str) -> dict[str, Any]:
    """The OpenAI response to the request `to_systemone` made: a chat completion or a response whose text is the
    answers as JSON, the model's own answers beside it."""
    answers = result.response.get("answers", {})
    text = json.dumps({f.name: f.value(answers[f.name]) for f in fields}, ensure_ascii=False)
    tokens = result.response.get("usage", {}).get("input_tokens", 0)
    now = int(time.time())
    if route == CHAT:
        message = {"role": "assistant", "content": text, "refusal": None}
        out: dict[str, Any] = {
            "id": "chatcmpl-" + secrets.token_hex(12),
            "object": "chat.completion",
            "created": now,
            "model": model,
            "choices": [{"index": 0, "message": message, "logprobs": None, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": tokens, "completion_tokens": 0, "total_tokens": tokens},
        }
    else:
        part = {"type": "output_text", "text": text, "annotations": []}
        message = {"type": "message", "id": "msg_" + secrets.token_hex(12), "status": "completed", "role": "assistant"}
        out = {
            "id": "resp_" + secrets.token_hex(12),
            "object": "response",
            "created_at": now,
            "model": model,
            "status": "completed",
            "output": [message | {"content": [part]}],
            "usage": {"input_tokens": tokens, "output_tokens": 0, "total_tokens": tokens},
        }
    return out | {"answers": answers} | carried(result.response)
