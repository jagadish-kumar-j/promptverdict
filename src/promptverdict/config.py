"""Load and validate promptverdict YAML suite configuration.
Validates models, cases, prompt templates, and checks using Pydantic.
"""

from __future__ import annotations

import re
from string import Formatter
from typing import Any, Literal

import yaml
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


MODEL_CONFIG = ConfigDict(extra="forbid", populate_by_name=True)
_SIMPLE_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class ModelConfig(BaseModel):
    model_config = MODEL_CONFIG

    id: str
    provider: Literal["gemini", "openai_compat"]
    model: str
    base_url: str | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        return cleaned


class CheckConfig(BaseModel):
    model_config = MODEL_CONFIG

    type: Literal["equals", "contains", "regex", "json_schema", "llm_judge"]
    value: str | None = None
    case_sensitive: bool = True
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")
    criteria: str | None = None
    judge_model: str | None = None

    @model_validator(mode="after")
    def validate_check_shape(self) -> "CheckConfig":
        if self.type in {"json_schema", "llm_judge"} and "case_sensitive" in self.model_fields_set:
            raise ValueError(f"check type '{self.type}' does not accept 'case_sensitive'")
        if self.type in {"equals", "contains", "regex"} and self.value is None:
            raise ValueError(f"check type '{self.type}' requires 'value'")
        if self.type == "contains" and self.value == "":
            raise ValueError("check type 'contains' does not allow empty 'value'")
        if self.type == "regex":
            try:
                re.compile(self.value or "")
            except re.error as exc:
                raise ValueError(f"invalid regex value: {exc}") from exc
        if self.type == "json_schema" and self.schema_ is None:
            raise ValueError("check type 'json_schema' requires 'schema'")
        if self.type == "json_schema":
            try:
                Draft202012Validator.check_schema(self.schema_)  # type: ignore[arg-type]
            except SchemaError as exc:
                raise ValueError(f"invalid JSON Schema: {exc.message}") from exc
        if self.type == "llm_judge":
            if self.criteria is None:
                raise ValueError("check type 'llm_judge' requires 'criteria'")
            if self.judge_model is None:
                raise ValueError("check type 'llm_judge' requires 'judge_model'")
        return self


class CaseConfig(BaseModel):
    model_config = MODEL_CONFIG

    id: str
    vars: dict[str, str]
    checks: list[CheckConfig]

    @model_validator(mode="before")
    @classmethod
    def coerce_vars(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        raw_vars = result.get("vars")
        if isinstance(raw_vars, dict):
            result["vars"] = {
                str(key): str(value) if isinstance(value, (int, float, bool)) else value
                for key, value in raw_vars.items()
            }
        return result

    @model_validator(mode="after")
    def validate_case(self) -> "CaseConfig":
        if not self.id:
            raise ValueError("case id must not be empty")
        if not self.checks:
            raise ValueError(f"case '{self.id}' must contain at least one check")
        return self


class SuiteConfig(BaseModel):
    model_config = MODEL_CONFIG

    name: str
    models: list[ModelConfig]
    prompt_template: str
    cases: list[CaseConfig]

    @model_validator(mode="after")
    def validate_suite(self) -> "SuiteConfig":
        if not self.name:
            raise ValueError("suite name must not be empty")
        if not self.models:
            raise ValueError("suite must contain at least one model")
        if not self.cases:
            raise ValueError("suite must contain at least one case")

        model_ids = [model.id for model in self.models]
        if any(not model_id for model_id in model_ids):
            raise ValueError("model id must not be empty")
        if len(model_ids) != len(set(model_ids)):
            raise ValueError("model ids must be unique")

        case_ids = [case.id for case in self.cases]
        if any(not case_id for case_id in case_ids):
            raise ValueError("case id must not be empty")
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("case ids must be unique")

        configured_ids = set(model_ids)
        for case in self.cases:
            for check in case.checks:
                if check.type == "llm_judge" and check.judge_model not in configured_ids:
                    raise ValueError(
                        f"case '{case.id}': judge_model '{check.judge_model}' does not reference a configured model"
                    )

            try:
                parsed = list(Formatter().parse(self.prompt_template))
            except ValueError as exc:
                raise ValueError(f"invalid prompt_template: {exc}") from exc

            placeholders: set[str] = set()
            for _, field_name, format_spec, conversion in parsed:
                if field_name is None:
                    continue
                if not field_name:
                    raise ValueError(
                        f"case '{case.id}': prompt_template uses {{}}; placeholders must be simple identifiers"
                    )
                if field_name.isdigit():
                    raise ValueError(
                        f"case '{case.id}': prompt_template uses positional placeholder '{{{field_name}}}'"
                    )
                if not _SIMPLE_IDENTIFIER.fullmatch(field_name):
                    raise ValueError(
                        f"case '{case.id}': invalid placeholder '{{{field_name}}}'; use a simple identifier"
                    )
                if conversion:
                    raise ValueError(
                        f"case '{case.id}': conversions are not allowed in placeholder '{{{field_name}!{conversion}}}'"
                    )
                if format_spec:
                    raise ValueError(
                        f"case '{case.id}': format specifications are not allowed in placeholder '{{{field_name}:{format_spec}}}'"
                    )
                placeholders.add(field_name)

            missing = placeholders - set(case.vars)
            if missing:
                names = ", ".join(sorted(missing))
                raise ValueError(f"case '{case.id}' is missing template vars: {names}")

        return self


def load_suite(path: str) -> SuiteConfig:
    """Load a YAML suite and return validated configuration."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
    except FileNotFoundError as exc:
        raise ValueError(f"file not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML: {exc}") from exc

    if raw is None:
        raise ValueError("empty file")
    if not isinstance(raw, dict):
        raise ValueError("YAML root must be a mapping")

    try:
        return SuiteConfig.model_validate(raw)
    except Exception as exc:
        if hasattr(exc, "errors"):
            messages = []
            for error in exc.errors():
                location = ".".join(str(part) for part in error["loc"])
                messages.append(f"{location}: {error['msg']}")
            raise ValueError("\n".join(messages)) from exc
        raise
