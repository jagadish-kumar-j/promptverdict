"""Tests for clean promptverdict validate command behavior."""

from typer.testing import CliRunner

from promptverdict.cli import app

runner = CliRunner()


def write_yaml(tmp_path, text):
    path = tmp_path / "suite.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_valid_file_exits_zero(tmp_path):
    path = write_yaml(tmp_path, """
name: suite
models:
  - id: model-a
    provider: gemini
    model: test
prompt_template: "Answer {question}"
cases:
  - id: one
    vars: {question: Hi}
    checks:
      - type: contains
        value: Hi
""")
    result = runner.invoke(app, ["validate", str(path)])
    assert result.exit_code == 0
    assert "Valid suite: suite" in result.stdout


def test_invalid_suite_exits_nonzero(tmp_path):
    path = write_yaml(tmp_path, "name: suite\n")
    result = runner.invoke(app, ["validate", str(path)])
    assert result.exit_code != 0
    assert "Error:" in result.output
    assert "Traceback" not in result.output


def test_file_not_found_is_clean():
    result = runner.invoke(app, ["validate", "missing.yaml"])
    assert result.exit_code != 0
    assert "file not found" in result.output
    assert "Traceback" not in result.output


def test_empty_file_is_clean(tmp_path):
    path = write_yaml(tmp_path, "")
    result = runner.invoke(app, ["validate", str(path)])
    assert result.exit_code != 0
    assert "empty file" in result.output
    assert "Traceback" not in result.output


def test_yaml_list_root_is_clean(tmp_path):
    path = write_yaml(tmp_path, "- one\n- two\n")
    result = runner.invoke(app, ["validate", str(path)])
    assert result.exit_code != 0
    assert "YAML root must be a mapping" in result.output
    assert "Traceback" not in result.output


def test_case_error_names_case_id(tmp_path):
    path = write_yaml(tmp_path, """
name: suite
models:
  - id: model-a
    provider: gemini
    model: test
prompt_template: "Answer {question}"
cases:
  - id: broken-case
    vars: {}
    checks:
      - type: contains
        value: Hi
""")
    result = runner.invoke(app, ["validate", str(path)])
    assert result.exit_code != 0
    assert "broken-case" in result.output


def test_malformed_yaml_is_clean(tmp_path):
    path = write_yaml(tmp_path, "name: [unterminated\n")
    result = runner.invoke(app, ["validate", str(path)])
    assert result.exit_code != 0
    assert "invalid YAML" in result.output
    assert "Traceback" not in result.output


def test_validation_prints_all_errors(tmp_path):
    path = write_yaml(tmp_path, """
models: []
cases: []
""")
    result = runner.invoke(app, ["validate", str(path)])
    assert result.exit_code != 0
    assert "name" in result.output
    assert "prompt_template" in result.output
