# promptverdict

Unit tests for prompts and models.

## M1 setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Validate a suite:

```powershell
.\.venv\Scripts\promptverdict.exe validate examples/demo.yaml
```

Run a suite (requires `GEMINI_API_KEY` for gemini models):

```powershell
$env:GEMINI_API_KEY="your-key"
.\.venv\Scripts\promptverdict.exe run examples/demo.yaml
```

The `run` command executes every case against every model, saves results to `runs/`, and exits non-zero if any call errors or check fails. Providers are configured in `src/promptverdict/providers/`.

View a saved run report:

```powershell
.\.venv\Scripts\promptverdict.exe show runs/<file>.json
```

The `show` command renders the terminal table and summary from a saved run JSON file. Unlike `run`, `show` exits with code 0 even if the saved run contains failures or errors.

## Scoring

`promptverdict` supports five check types:
- `equals`: Compares response text against expected `value` after stripping surrounding whitespace. Supports `case_sensitive` (default: true).
- `contains`: Checks if expected `value` substring is present in the response. Empty `value` is rejected. Supports `case_sensitive` (default: true).
- `regex`: Evaluates regular expressions using Python's `re.search` semantics (no `re.MULTILINE`; anchors `^` and `$` match start/end of the whole string). Supports `case_sensitive` (default: true; uses `re.IGNORECASE` when false).
- `json_schema`: Validates JSON against a Draft 2020-12 schema. Automatically strips single fenced code blocks (```` ``` ```` or ```` ```json ````) if the entire response is enclosed in one fence. Multiple fenced blocks or surrounding prose without code fences are treated as unparseable.
- `llm_judge`: Evaluates qualitative criteria using a designated judge model (`judge_model`) with untrusted text boundary tokens, strict JSON output, and automatic retries on malformed output.

## LLM-as-Judge Limits

When using an LLM to judge other models or prompts, be aware of known evaluation biases:
- **Self-preference bias**: Models frequently favor their own outputs and style when the judge model is the same as the model being tested. A warning is printed to stderr when a case uses the same model as its judge.
- **Verbosity bias**: Judge models tend to assign higher scores to longer, more elaborate responses regardless of substance.
- **Inconsistency across runs**: Non-deterministic evaluation can produce varying verdicts. `promptverdict` mitigates this by running the judge at temperature `0.0`.
- **Mitigation**: For important test suites, use a different or stronger judge model (such as a frontier model) than the model being evaluated.

