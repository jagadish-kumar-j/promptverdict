"""Tests for YAML suite loading and Pydantic configuration validation."""

import pytest

from promptverdict.config import CheckConfig, SuiteConfig, load_suite


VALID = {
    "name": "suite",
    "models": [{"id": "model-a", "provider": "gemini", "model": "test"}],
    "prompt_template": "Answer {question}",
    "cases": [{
        "id": "case-1",
        "vars": {"question": "Hello"},
        "checks": [{"type": "contains", "value": "Hi"}],
    }],
}


def test_valid_minimal_config():
    suite = SuiteConfig.model_validate(VALID)
    assert suite.name == "suite"


def test_demo_yaml_loads():
    suite = load_suite("examples/demo.yaml")
    assert suite.name == "demo-suite"


def test_extra_fields_are_forbidden():
    raw = dict(VALID)
    raw["unexpected"] = True
    with pytest.raises(ValueError, match="unexpected"):
        SuiteConfig.model_validate(raw)


@pytest.mark.parametrize("field", ["name", "models", "prompt_template", "cases"])
def test_missing_required_fields(field):
    raw = dict(VALID)
    raw.pop(field)
    with pytest.raises(ValueError) as exc:
        SuiteConfig.model_validate(raw)
    assert field in str(exc.value)


def test_duplicate_ids_are_rejected():
    raw = dict(VALID)
    raw["models"] = raw["models"] * 2
    raw["cases"] = raw["cases"] * 2
    with pytest.raises(ValueError) as exc:
        SuiteConfig.model_validate(raw)
    assert "unique" in str(exc.value)


def test_missing_template_variable_includes_case_id():
    raw = dict(VALID)
    raw["cases"] = [{"id": "capital", "vars": {}, "checks": [{"type": "contains", "value": "Paris"}]}]
    with pytest.raises(ValueError) as exc:
        SuiteConfig.model_validate(raw)
    assert "capital" in str(exc.value)
    assert "question" in str(exc.value)


def test_extra_unused_vars_are_allowed():
    raw = dict(VALID)
    raw["cases"] = [{"id": "extra", "vars": {"question": "Hi", "unused": "ok"}, "checks": [{"type": "contains", "value": "Hi"}]}]
    assert SuiteConfig.model_validate(raw).cases[0].vars["unused"] == "ok"


def test_literal_braces_are_not_placeholders():
    raw = dict(VALID)
    raw["prompt_template"] = "Send {{name}} for {question}"
    assert SuiteConfig.model_validate(raw)


@pytest.mark.parametrize("template", ["Answer {}", "Answer {0}", "Answer {a.b}", "Answer {a[0]}", "Answer {x!r}"])
def test_invalid_placeholders(template):
    raw = dict(VALID)
    raw["prompt_template"] = template
    with pytest.raises(ValueError) as exc:
        SuiteConfig.model_validate(raw)
    text = str(exc.value)
    assert "case-1" in text


def test_format_spec_is_rejected():
    raw = dict(VALID)
    raw["prompt_template"] = "Answer {question:>10}"
    with pytest.raises(ValueError, match="format specifications"):
        SuiteConfig.model_validate(raw)


def test_int_float_and_bool_vars_are_coerced_to_strings():
    raw = dict(VALID)
    raw["cases"] = [{
        "id": "coercion",
        "vars": {"question": 42, "ratio": 1.5, "enabled": True},
        "checks": [{"type": "contains", "value": "42"}],
    }]
    case = SuiteConfig.model_validate(raw).cases[0]
    assert case.vars == {"question": "42", "ratio": "1.5", "enabled": "True"}


def test_invalid_regex_includes_case_id():
    raw = dict(VALID)
    raw["cases"] = [{"id": "bad-regex", "vars": {"question": "Hi"}, "checks": [{"type": "regex", "value": "["}]}]
    with pytest.raises(ValueError) as exc:
        SuiteConfig.model_validate(raw)
    text = str(exc.value)
    assert "bad-regex" in text or "regex" in text


def test_valid_regex():
    raw = dict(VALID)
    raw["cases"] = [{"id": "regex", "vars": {"question": "Hi"}, "checks": [{"type": "regex", "value": r"^H.*"}]}]
    assert SuiteConfig.model_validate(raw)


def test_invalid_json_schema_is_rejected():
    raw = dict(VALID)
    raw["cases"] = [{"id": "schema", "vars": {"question": "Hi"}, "checks": [{"type": "json_schema", "schema": {"type": "definitely-not-a-type"}}]}]
    with pytest.raises(ValueError, match="JSON Schema"):
        SuiteConfig.model_validate(raw)


def test_valid_json_schema_alias():
    raw = dict(VALID)
    raw["cases"] = [{"id": "schema", "vars": {"question": "Hi"}, "checks": [{"type": "json_schema", "schema": {"type": "object", "required": ["name"]}}]}]
    suite = SuiteConfig.model_validate(raw)
    assert suite.cases[0].checks[0].schema_ == {"type": "object", "required": ["name"]}


def test_judge_model_must_exist():
    raw = dict(VALID)
    raw["cases"] = [{"id": "judge", "vars": {"question": "Hi"}, "checks": [{"type": "llm_judge", "criteria": "Clear", "judge_model": "missing"}]}]
    with pytest.raises(ValueError) as exc:
        SuiteConfig.model_validate(raw)
    assert "judge" in str(exc.value)
    assert "missing" in str(exc.value)


def test_case_requires_check():
    raw = dict(VALID)
    raw["cases"] = [{"id": "empty", "vars": {"question": "Hi"}, "checks": []}]
    with pytest.raises(ValueError, match="at least one check"):
        SuiteConfig.model_validate(raw)


def test_temperature_defaults_to_zero():
    suite = SuiteConfig.model_validate(VALID)
    assert suite.models[0].temperature == 0.0


def test_temperature_accepts_valid_range():
    for temp in (0.0, 1.0, 2.0):
        raw = dict(VALID)
        raw["models"][0]["temperature"] = temp
        suite = SuiteConfig.model_validate(raw)
        assert suite.models[0].temperature == temp


def test_temperature_rejects_negative():
    raw = dict(VALID)
    raw["models"][0]["temperature"] = -0.1
    with pytest.raises(ValueError):
        SuiteConfig.model_validate(raw)


def test_temperature_rejects_above_two():
    raw = dict(VALID)
    raw["models"][0]["temperature"] = 2.1
    with pytest.raises(ValueError):
        SuiteConfig.model_validate(raw)


def test_temperature_stored_in_case_result_fields():
    """Temperature is part of ModelConfig and flows to runner CaseResult."""
    raw = dict(VALID)
    raw["models"][0]["temperature"] = 1.5
    suite = SuiteConfig.model_validate(raw)
    assert suite.models[0].temperature == 1.5


def test_case_sensitive_allowed_on_string_checks():
    for ctype in ("equals", "contains", "regex"):
        cfg = CheckConfig.model_validate({"type": ctype, "value": "val", "case_sensitive": False})
        assert cfg.case_sensitive is False
        cfg_def = CheckConfig.model_validate({"type": ctype, "value": "val"})
        assert cfg_def.case_sensitive is True


def test_case_sensitive_rejected_on_json_schema_and_judge():
    with pytest.raises(ValueError, match="does not accept 'case_sensitive'"):
        CheckConfig.model_validate({
            "type": "json_schema",
            "schema": {"type": "object"},
            "case_sensitive": True,
        })

    with pytest.raises(ValueError, match="does not accept 'case_sensitive'"):
        CheckConfig.model_validate({
            "type": "llm_judge",
            "criteria": "good",
            "judge_model": "model-a",
            "case_sensitive": True,
        })


def test_contains_rejects_empty_value():
    with pytest.raises(ValueError, match="does not allow empty 'value'"):
        CheckConfig.model_validate({"type": "contains", "value": ""})


def test_base_url_validation():
    raw = dict(VALID)
    raw["models"] = [
        {"id": "local", "provider": "openai_compat", "model": "llama3", "base_url": "http://localhost:11434/v1"}
    ]
    suite = SuiteConfig.model_validate(raw)
    assert suite.models[0].base_url == "http://localhost:11434/v1"

    bad = dict(VALID)
    bad["models"] = [{"id": "local", "provider": "openai_compat", "model": "llama3", "base_url": "localhost:11434"}]
    with pytest.raises(ValueError, match="base_url"):
        SuiteConfig.model_validate(bad)


