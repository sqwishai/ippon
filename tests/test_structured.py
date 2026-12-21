"""OpenAI structured outputs on ippon: a schema as pydantic writes it becomes System One questions on the
conversation, the answers come back as the schema's JSON in OpenAI's shapes, and what a decision model can't answer is
refused by name."""

from __future__ import annotations

import json
from typing import Any

import pytest

from ippon import structured
from ippon.errors import InvalidRequest
from ippon.schema import Result, parse_request

SCHEMA: dict[str, Any] = {  # pydantic 2's model_json_schema() of a Triage model
    "$defs": {"Team": {"enum": ["billing", "bugs"], "title": "Team", "type": "string"}},
    "properties": {
        "team": {"$ref": "#/$defs/Team", "description": "Which team should take it?"},
        "refund": {"description": "Should we refund?", "title": "Refund", "type": "boolean"},
        "urgency": {"maximum": 3, "minimum": 1, "title": "Urgency", "type": "integer"},
        "tone": {"anyOf": [{"const": "calm", "description": "No anger"}, {"const": "angry"}], "title": "Tone"},
        "vip": {"anyOf": [{"type": "boolean"}, {"type": "null"}], "default": None, "title": "Vip"},
    },
    "required": ["team", "refund", "urgency", "tone"],
    "title": "Triage",
    "type": "object",
}
MESSAGES = [
    {"role": "system", "content": "Triage the ticket."},
    {"role": "user", "content": [{"type": "text", "text": "Charged twice."}, {"type": "image_url", "image_url": {
        "url": "data:image/png;base64,AAAA"}}]},
]  # fmt: skip
ANSWERS = {
    "team": {"type": "choice", "choice": "bugs", "confidence": 0.8, "probabilities": {"billing": 0.2, "bugs": 0.8}},
    "refund": {"type": "noul", "noul": 0.7},
    "urgency": {"type": "score", "score": 1.4, "confidence": 0.5},
    "tone": {"type": "choice", "choice": "angry", "confidence": 0.6},
    "vip": {"type": "noul", "noul": 0.2},
}


def test_a_schema_is_asked_as_questions_and_answered_as_its_json() -> None:
    chat = {"model": "kettei-core", "messages": MESSAGES, "temperature": 0}
    chat["response_format"] = {"type": "json_schema", "json_schema": {"name": "Triage", "schema": SCHEMA}}
    body, fields = structured.to_systemone(chat, structured.CHAT)
    assert body == {
        "model": "kettei-core",
        "state": [{"role": "system", "content": "Triage the ticket."}, {"role": "user", "content": "Charged twice."}],
        "questions": {
            "team": {"type": "choice", "instructions": "Which team should take it?", "criteria": {"billing": None,
                     "bugs": None}},
            "refund": {"type": "noul", "instructions": "Should we refund?"},
            "urgency": {"type": "score", "instructions": "Urgency", "criteria": ["1", "2", "3"]},
            "tone": {"type": "choice", "instructions": "Tone", "criteria": {"calm": "No anger", "angry": None}},
            "vip": {"type": "noul", "instructions": "Vip"},
        },
        "images": ["data:image/png;base64,AAAA"],
    }  # fmt: skip
    parse_request({k: v for k, v in body.items() if k != "images"})  # a System One request every model takes
    result = Result({}, {"answers": ANSWERS, "usage": {"input_tokens": 42}})
    reply = structured.response(result, fields, structured.CHAT, "kettei-core")
    expected = {"team": "bugs", "refund": True, "urgency": 2, "tone": "angry", "vip": False}
    assert json.loads(reply["choices"][0]["message"]["content"]) == expected
    assert (reply["object"], reply["choices"][0]["finish_reason"]) == ("chat.completion", "stop")
    assert reply["usage"] == {"prompt_tokens": 42, "completion_tokens": 0, "total_tokens": 42}
    assert reply["answers"] == ANSWERS
    responses: dict[str, Any] = {
        "model": "kettei-core",
        "instructions": "Triage the ticket.",
        "input": "Charged twice.",
    }
    responses["text"] = {"format": {"type": "json_schema", "name": "Triage", "schema": SCHEMA, "strict": True}}
    again, same = structured.to_systemone(responses, structured.RESPONSES)
    assert again["state"] == body["state"]
    assert again["questions"] == body["questions"]
    reply = structured.response(result, same, structured.RESPONSES, "kettei-core")
    assert json.loads(reply["output"][0]["content"][0]["text"]) == expected
    assert reply["usage"] == {"input_tokens": 42, "output_tokens": 0, "total_tokens": 42}


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"response_format": None}, "structured outputs only"),
        ({"stream": True}, "answered whole"),
        ({"messages": []}, "at least one message"),
        ({"schema": {"type": "string"}}, "free: not a boolean, an enum or an integer"),
        ({"schema": {"type": "array", "items": {"type": "boolean"}}}, "free: not a boolean"),
        ({"schema": {"type": "integer", "minimum": 0}}, "free: an integer is a score from its minimum to its maximum"),
        ({"schema": {"type": "integer", "minimum": 0, "maximum": 999}}, "free: 1000 levels"),
    ],
)
def test_what_a_decision_model_cannot_answer_is_refused_by_name(change: dict[str, Any], match: str) -> None:
    schema = {"type": "object", "properties": {"free": change.pop("schema", {"type": "boolean"})}}
    chat: dict[str, Any] = {"messages": [{"role": "user", "content": "Charged twice."}]}
    chat["response_format"] = {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}
    with pytest.raises(InvalidRequest, match=match):
        structured.to_systemone(chat | change, structured.CHAT)
