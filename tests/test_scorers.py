"""Unit tests for deterministic scorers and fence stripping logic.
Tests equals, contains, regex, json_schema, and check result handling.
"""

from __future__ import annotations

import pytest

from promptverdict.config import CheckConfig
from promptverdict.scorers import CheckResult, score_check
from promptverdict.scorers.exact import ContainsScorer, EqualsScorer, RegexScorer
from promptverdict.scorers.json_schema import JsonSchemaScorer, _strip_fence


def test_equals_match():
    check = CheckConfig(type="equals", value="Hello")
    res = EqualsScorer().score("Hello", check)
    assert res.status == "pass"
    assert res.score == 1.0
    assert res.reason == "exact match"


def test_equals_surrounding_whitespace():
    check = CheckConfig(type="equals", value="Hello")
    res = EqualsScorer().score("  \n Hello \t  ", check)
    assert res.status == "pass"
    assert res.score == 1.0


def test_equals_case_sensitive_mismatch():
    check = CheckConfig(type="equals", value="Hello", case_sensitive=True)
    res = EqualsScorer().score("hello", check)
    assert res.status == "fail"
    assert res.score == 0.0
    assert "expected 'Hello'" in res.reason


def test_equals_case_insensitive_match():
    check = CheckConfig(type="equals", value="Hello", case_sensitive=False)
    res = EqualsScorer().score("hElLo", check)
    assert res.status == "pass"
    assert res.score == 1.0


def test_equals_unicode():
    check = CheckConfig(type="equals", value="café", case_sensitive=True)
    res = EqualsScorer().score("café", check)
    assert res.status == "pass"

    check_ci = CheckConfig(type="equals", value="CAFÉ", case_sensitive=False)
    res_ci = EqualsScorer().score("café", check_ci)
    assert res_ci.status == "pass"


def test_equals_empty_and_none():
    check = CheckConfig(type="equals", value="Hello")
    assert EqualsScorer().score("", check).reason == "empty response"
    assert EqualsScorer().score("   \n ", check).reason == "empty response"
    assert EqualsScorer().score(None, check).reason == "empty response"


def test_contains_match():
    check = CheckConfig(type="contains", value="Paris")
    res = ContainsScorer().score("The capital is Paris in France.", check)
    assert res.status == "pass"
    assert res.score == 1.0
    assert res.reason == "found 'Paris'"


def test_contains_case_sensitive_mismatch():
    check = CheckConfig(type="contains", value="PARIS", case_sensitive=True)
    res = ContainsScorer().score("The capital is Paris.", check)
    assert res.status == "fail"
    assert res.score == 0.0


def test_contains_case_insensitive_match():
    check = CheckConfig(type="contains", value="PARIS", case_sensitive=False)
    res = ContainsScorer().score("The capital is Paris.", check)
    assert res.status == "pass"
    assert res.score == 1.0


def test_contains_unicode():
    check = CheckConfig(type="contains", value="über", case_sensitive=False)
    res = ContainsScorer().score("Das ist Überraschung", check)
    assert res.status == "pass"


def test_contains_empty_and_none():
    check = CheckConfig(type="contains", value="Paris")
    assert ContainsScorer().score("", check).reason == "empty response"
    assert ContainsScorer().score(None, check).reason == "empty response"


def test_regex_search_match():
    check = CheckConfig(type="regex", value=r"\d{3}-\d{4}")
    res = RegexScorer().score("Call me at 555-1234 today", check)
    assert res.status == "pass"
    assert res.score == 1.0


def test_regex_case_sensitive_mismatch():
    check = CheckConfig(type="regex", value=r"abc", case_sensitive=True)
    res = RegexScorer().score("ABC", check)
    assert res.status == "fail"
    assert res.score == 0.0


def test_regex_case_insensitive_match():
    check = CheckConfig(type="regex", value=r"abc", case_sensitive=False)
    res = RegexScorer().score("ABC", check)
    assert res.status == "pass"
    assert res.score == 1.0


def test_regex_no_multiline():
    # Without MULTILINE flag, ^ matches only at beginning of entire string
    check = CheckConfig(type="regex", value=r"^world")
    res = RegexScorer().score("hello\nworld", check)
    assert res.status == "fail"


def test_regex_empty_and_none():
    check = CheckConfig(type="regex", value=r".*")
    assert RegexScorer().score("", check).reason == "empty response"
    assert RegexScorer().score(None, check).reason == "empty response"


def test_json_schema_valid_object():
    schema = {
        "type": "object",
        "required": ["name", "age"],
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    }
    check = CheckConfig(type="json_schema", schema=schema)
    res = JsonSchemaScorer().score('{"name": "Alice", "age": 30}', check)
    assert res.status == "pass"
    assert res.score == 1.0
    assert "valid JSON" in res.reason


def test_json_schema_valid_array():
    schema = {"type": "array", "items": {"type": "integer"}}
    check = CheckConfig(type="json_schema", schema=schema)
    res = JsonSchemaScorer().score("[1, 2, 3]", check)
    assert res.status == "pass"
    assert res.score == 1.0


def test_json_schema_single_fence_without_tag():
    schema = {"type": "object", "required": ["x"]}
    check = CheckConfig(type="json_schema", schema=schema)
    res = JsonSchemaScorer().score("```\n{\"x\": 1}\n```", check)
    assert res.status == "pass"


def test_json_schema_single_fence_with_tag():
    schema = {"type": "object", "required": ["x"]}
    check = CheckConfig(type="json_schema", schema=schema)
    res = JsonSchemaScorer().score("```json\n{\"x\": 1}\n```", check)
    assert res.status == "pass"


def test_json_schema_single_fence_uppercase_tag():
    schema = {"type": "object", "required": ["x"]}
    check = CheckConfig(type="json_schema", schema=schema)
    res = JsonSchemaScorer().score("```JSON\n{\"x\": 1}\n```", check)
    assert res.status == "pass"


def test_json_schema_single_fence_crlf():
    schema = {"type": "object", "required": ["x"]}
    check = CheckConfig(type="json_schema", schema=schema)
    res = JsonSchemaScorer().score("```json\r\n{\"x\": 1}\r\n```", check)
    assert res.status == "pass"


def test_json_schema_one_line_fence():
    schema = {"type": "object", "required": ["x"]}
    check = CheckConfig(type="json_schema", schema=schema)
    res = JsonSchemaScorer().score('```json {"x": 1}```', check)
    assert res.status == "pass"


def test_json_schema_two_fenced_blocks_unparseable():
    schema = {"type": "object"}
    check = CheckConfig(type="json_schema", schema=schema)
    text = "```json\n{\"x\": 1}\n```\n```json\n{\"y\": 2}\n```"
    res = JsonSchemaScorer().score(text, check)
    assert res.status == "fail"
    assert "parse error" in res.reason


def test_json_schema_surrounding_prose_unparseable():
    schema = {"type": "object"}
    check = CheckConfig(type="json_schema", schema=schema)
    text = "Here is your JSON:\n```json\n{\"x\": 1}\n```"
    res = JsonSchemaScorer().score(text, check)
    assert res.status == "fail"
    assert "parse error" in res.reason


def test_json_schema_invalid_json():
    schema = {"type": "object"}
    check = CheckConfig(type="json_schema", schema=schema)
    res = JsonSchemaScorer().score('{"x": 1,}', check)
    assert res.status == "fail"
    assert "parse error" in res.reason


def test_json_schema_schema_violation_with_path():
    schema = {
        "type": "object",
        "required": ["name", "age"],
        "properties": {"age": {"type": "integer", "minimum": 0}},
    }
    check = CheckConfig(type="json_schema", schema=schema)
    res = JsonSchemaScorer().score('{"name": "Bob", "age": -5}', check)
    assert res.status == "fail"
    assert "schema violation" in res.reason
    assert "/age" in res.reason


def test_json_schema_multiple_violations_max_three():
    schema = {
        "type": "object",
        "required": ["a", "b", "c", "d"],
    }
    check = CheckConfig(type="json_schema", schema=schema)
    res = JsonSchemaScorer().score("{}", check)
    assert res.status == "fail"
    assert "schema violation" in res.reason
    # Should list at most 3 violations joined with ;
    parts = res.reason.split(";")
    assert len(parts) <= 3


def test_json_schema_empty_and_none():
    schema = {"type": "object"}
    check = CheckConfig(type="json_schema", schema=schema)
    assert JsonSchemaScorer().score("", check).reason == "empty response"
    assert JsonSchemaScorer().score(None, check).reason == "empty response"


def test_check_result_supports_skipped_for_backward_compatibility():
    res = CheckResult(type="llm_judge", status="skipped", score=None, reason="legacy check skipped")
    assert res.status == "skipped"
    assert res.score is None
    dumped = res.model_dump()
    assert dumped["status"] == "skipped"
    reloaded = CheckResult.model_validate(dumped)
    assert reloaded.status == "skipped"


def test_score_check_llm_judge_without_caller_returns_error():
    check = CheckConfig(type="llm_judge", criteria="good tone", judge_model="model-a")
    res = score_check("anything", check)
    assert res.status == "error"
    assert res.score is None
    assert "no judge caller provided" in res.reason


def test_score_check_catches_scorer_exception():
    class BrokenScorer:
        def score(self, text, check):
            raise RuntimeError("scorer exploded")

    from promptverdict.scorers import _SCORERS
    _SCORERS["broken"] = BrokenScorer()
    try:
        check = CheckConfig.model_construct(type="broken")
        res = score_check("text", check)
        assert res.status == "error"
        assert res.score is None
        assert "check error: scorer exploded" in res.reason
    finally:
        del _SCORERS["broken"]
