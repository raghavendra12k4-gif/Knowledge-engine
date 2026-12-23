import json

import pytest

from app.prompts import (
    AnswerResponse,
    PromptNotFoundError,
    RewriteResponse,
    SchemaValidationError,
    build_answer_payload,
    get_prompt,
    parse_answer_response,
)
from app.prompts.rag.answer_v1 import ANSWER_V1, build_answer
from app.prompts.rag.rewrite_v1 import REWRITE_V1, build_rewrite
from app.prompts.registry import PROMPTS


def _answer_payload(**overrides):
    payload = {
        "answer_markdown": "Polymorphism is [S1].",
        "claims": [{"text": "Polymorphism is a concept", "source_ids": ["S1"]}],
        "missing_info": "",
        "confidence": 0.9,
    }
    payload.update(overrides)
    return payload


def test_registry_resolves_versions():
    assert get_prompt("rag.answer") is ANSWER_V1
    assert get_prompt("rag.answer@1") is ANSWER_V1
    assert get_prompt("rag.answer@latest") is ANSWER_V1
    assert get_prompt("rag.rewrite@1") is REWRITE_V1
    assert ANSWER_V1.ref == "rag.answer@1"
    assert REWRITE_V1.ref == "rag.rewrite@1"


def test_registry_unknown_prompt():
    with pytest.raises(PromptNotFoundError):
        get_prompt("rag.nope")
    with pytest.raises(PromptNotFoundError):
        get_prompt("rag.answer@2")


def test_prompt_builds_with_context_and_history():
    text = build_answer(
        context="[S1] Polymorphism means many forms.",
        question="What is polymorphism?",
        history="Q: prior? A: prior answer",
    )
    assert "[S1] Polymorphism means many forms." in text
    assert "What is polymorphism?" in text
    assert "prior answer" in text
    # without history
    assert "Conversation history" not in build_answer("src", "q")


def test_answer_schema_accepts_valid():
    response = parse_answer_response(json.dumps(_answer_payload()))
    assert isinstance(response, AnswerResponse)
    assert response.confidence == 0.9
    assert response.claims[0].source_ids == ["S1"]
    assert response.missing_info == ""


def test_answer_schema_rejects_invalid_json():
    with pytest.raises(SchemaValidationError):
        parse_answer_response("not json")


@pytest.mark.parametrize(
    "payload",
    [
        # confidence out of range
        _answer_payload(confidence=1.5),
        _answer_payload(confidence=-0.1),
        # missing required field
        {k: v for k, v in _answer_payload().items() if k != "missing_info"},
        # claims not a list
        _answer_payload(claims="nope"),
        # blank claim text
        _answer_payload(claims=[{"text": "   ", "source_ids": ["S1"]}]),
        # claim missing text
        _answer_payload(claims=[{"source_ids": ["S1"]}]),
        # extra unknown field (forbid)
        _answer_payload(extra_field="x"),
    ],
)
def test_answer_schema_rejects_malformed(payload):
    with pytest.raises(SchemaValidationError):
        parse_answer_response(json.dumps(payload))


def test_answer_schema_rejects_unknown_source_ids():
    raw = json.dumps(_answer_payload())
    # known ids accepted
    parse_answer_response(raw, valid_source_ids={"S1", "S2"})
    with pytest.raises(SchemaValidationError):
        parse_answer_response(raw, valid_source_ids={"S2"})  # S1 is unknown here


def test_answer_schema_allows_claim_with_multiple_sources_and_empty_sources():
    payload = _answer_payload(
        claims=[
            {"text": "supported by two", "source_ids": ["S1", "S2"]},
            {"text": "unsourced", "source_ids": []},
        ]
    )
    response = parse_answer_response(json.dumps(payload), valid_source_ids={"S1", "S2"})
    assert len(response.claims) == 2


def _resolve(schema, node):
    if "$ref" in node:
        return schema["$defs"][node["$ref"].rsplit("/", 1)[-1]]
    return node


def test_json_schema_matches_spec():
    schema = ANSWER_V1.json_schema
    assert schema is not None
    assert schema["title"] == "AnswerResponse"
    props = schema["properties"]
    assert {"answer_markdown", "claims", "missing_info", "confidence"} <= set(props)
    assert props["confidence"]["minimum"] == 0.0
    assert props["confidence"]["maximum"] == 1.0
    # claims items require text and expose source_ids
    claim_schema = _resolve(schema, props["claims"]["items"])
    assert "text" in claim_schema["required"]
    assert "source_ids" in claim_schema["properties"]


def test_build_answer_payload_records_prompt_version():
    response = parse_answer_response(json.dumps(_answer_payload()))
    payload = build_answer_payload(response, ANSWER_V1.ref)
    assert payload["prompt_ref"] == "rag.answer@1"
    assert payload["answer"]["answer_markdown"] == "Polymorphism is [S1]."


def test_rewrite_prompt_and_schema():
    text = build_rewrite("what about its complexity?", history="Q: quicksort? A: fast sort")
    assert "what about its complexity?" in text
    assert "fast sort" in text
    rw = RewriteResponse.model_validate({"query": "time complexity of quicksort"})
    assert rw.query == "time complexity of quicksort"
    with pytest.raises(Exception):
        RewriteResponse.model_validate({"query": "   "})
    with pytest.raises(Exception):
        RewriteResponse.model_validate({"other": "x"})
    schema = REWRITE_V1.json_schema
    assert schema is not None and schema["properties"]["query"]["minLength"] == 1


def test_registry_contains_prompts():
    assert set(PROMPTS) == {"rag.answer", "rag.rewrite"}
