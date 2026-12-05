# promptverdict

> **Unit tests for your prompts and models.**

`promptverdict` is a developer-friendly CLI tool for testing prompts and LLM configurations against structured test suites, scoring outputs with deterministic and model-assisted evaluation, and producing detailed reports. It enables evidence-based prompt engineering and model selection so you can verify changes and catch regressions before shipping.

---

## Features

- **Multi-Model Evaluation**: Run test cases against one or more models across providers simultaneously.
- **5 Built-in Check Types**:
  - `equals`: Exact string equality (whitespace-stripped, optional case sensitivity).
  - `contains`: Substring containment (optional case sensitivity).
  - `regex`: Regular expression pattern matching with full-string anchoring support.
  - `json_schema`: Draft 2020-12 JSON Schema validation with automatic markdown code-fence stripping.
  - `llm_judge`: Qualitative criteria evaluation using an LLM judge with structured JSON rubrics, retry handling, and self-preference warnings.
- **Terminal Reporting**: Rich, formatted console tables displaying per-model outcomes, latencies, token consumption, and clear failure rationales.
- **Persistent Run Artifacts**: Atomic JSON outputs saved to `runs/<timestamp>.json` for historical tracking and analysis.
- **CI/CD Ready**: Deterministic non-zero exit codes when checks fail or API errors occur.

---

## Installation

### Prerequisites
- Python 3.10+

### Setup

Clone the repository and install in editable mode:

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

**macOS / Linux (Bash):**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

---

## Configuration

Set up environment variables for provider access by copying `.env.example`:

```bash
cp .env.example .env
```

Add your provider API keys in `.env`:
```ini
GEMINI_API_KEY=your_gemini_api_key_here
OPENAI_API_KEY=your_openai_api_key_here
```

> **Security Note:** `.env` is included in `.gitignore` by default. Never commit sensitive credentials or API keys to source control.
> **Providers:** Both `gemini` and `openai_compat` (OpenAI or any `/chat/completions` endpoint via `base_url`) are supported. When `openai_compat` specifies a custom `base_url` (for example, a local Ollama or vLLM server), `OPENAI_API_KEY` is optional.

---

## Quickstart

Run through the complete workflow in five commands:

### 1. Validate Suite Syntax
Verify your suite's YAML schema, case definitions, and check parameters without calling any model APIs:
```bash
promptverdict validate examples/demo.yaml
```

### 2. Execute the Suite
Run every test case against every configured model:
```bash
promptverdict run examples/demo.yaml
```
During execution, real-time progress is streamed to the terminal. Upon completion, a Rich summary table is displayed and results are saved to `runs/`.

### 3. Review Saved Runs
Re-render the terminal report from any saved run artifact:
```bash
promptverdict show runs/<run-file>.json
```

### 4. Generate an HTML Report
Export a self-contained HTML report (inline CSS, no external requests) from any saved run:
```bash
promptverdict report runs/<run-file>.json
# Or specify a custom output path:
promptverdict report runs/<run-file>.json --output report.html
```

### 5. Compare Two Runs
Compare a new run against a baseline run to catch regressions and inspect latency/token changes:
```bash
promptverdict compare runs/old.json runs/new.json
```

---

## Comparing runs

`promptverdict compare <old.json> <new.json>` compares every `(case_id, model_id)` pair between two saved runs, prints comparability warnings to `stderr`, groups changes (`Regressions`, `Improvements`, `Newly errored`, `Recovered`, `Changed`, `Added`, `Removed`, `Unchanged`, `Unknown`), summarizes per-model pass-rate, non-error average latency, and token deltas, and ends with a breakdown and one-line summary.

Example:
```bash
promptverdict compare runs/20261201T100000123456Z.json runs/20261202T100000654321Z.json
# Or report diffs without failing CI:
promptverdict compare runs/20261201T100000123456Z.json runs/20261202T100000654321Z.json --no-fail
```

### Exit Codes

#### `validate`, `run`, and `show`

| Command | Exit Code | Meaning |
|---|---|---|
| `validate` | `0` | Suite YAML is valid. |
| `validate` | `1` | File missing, invalid YAML, or schema validation error. |
| `run` | `0` | All checks passed (or `incomplete` with no failures or errors). |
| `run` | `1` | Invalid suite, missing required API key (`GEMINI_API_KEY` or default `OPENAI_API_KEY`), or at least one check failed or errored. |
| `show` | `0` | Saved run JSON is valid and rendered (even if it contains failures or errors). |
| `show` | `1` | Run file is missing or invalid/corrupt JSON. |
| `report` | `0` | Self-contained HTML report written successfully (even if run contains failures or errors). |
| `report` | `1` | Run file is missing or invalid/corrupt JSON. |

#### `compare`

| Exit Code | Meaning |
|---|---|
| `0` | Both files are valid and there are no regressions or newly errored cases (or `--no-fail` is passed). |
| `1` | At least one **regression** (`pass -> fail`) or **newly errored** (`non-error -> error`) case occurred. |
| `2` | A run file is missing, unreadable, corrupt, invalid, or contains duplicate `(case_id, model_id)` entries. |

### CI Pattern: `run` vs `compare`
- **`promptverdict run` gates on absolute quality**: it exits non-zero whenever any check fails or errors in the current suite.
- **`promptverdict compare` gates only on regressions and newly errored cases**: an added failing case (`added`), `pass -> incomplete`, or existing unchanged failures do not trip exit code `1`. Use `run` when enforcing full suite health, and `compare` when allowing known baseline failures while blocking regressions on prompt or model changes.

---

## Suite File Format (`.yaml`)

Suites are defined in human-readable YAML with Pydantic validation:

```yaml
name: demo-suite

models:
  - id: model-a
    provider: gemini
    model: gemini-3.5-flash-lite
    temperature: 0
  - id: model-b
    provider: openai_compat
    model: gpt-4o-mini
    # base_url: http://localhost:11434/v1  # optional for local/custom endpoints
    temperature: 0

prompt_template: "Answer briefly: {question}"

cases:
  - id: capital-france
    vars:
      question: "What is the capital of France?"
    checks:
      - type: contains
        value: "Paris"

  - id: json-output
    vars:
      question: "Return a JSON object with keys name and age for a fictional person."
    checks:
      - type: json_schema
        schema:
          type: object
          required: [name, age]

  - id: tone
    vars:
      question: "Explain recursion to a 10 year old."
    checks:
      - type: llm_judge
        criteria: "Uses simple words and at least one everyday example."
        judge_model: model-a
```

---

## How Scoring Works

- **Case pass rule:** A `(case, model)` entry passes (`status: pass`) only when **all** of its checks pass. Precedence is `error > fail > incomplete > pass`.
- **Deterministic checks (`equals`, `contains`, `regex`, `json_schema`):** Score `1.0` on pass or `0.0` on fail. Empty/whitespace-only responses automatically fail without crashing.
- **LLM-as-judge (`llm_judge`):** Sends the rendered prompt, model response (capped at 8,000 characters), and criteria inside randomized boundary delimiters to the designated `judge_model` at `temperature: 0.0`. Malformed judge JSON triggers one retry before marking the check as `error`.
- **Retries & rate limits:** Transient `429`, `5xx`, and network/timeout errors retry up to 3 attempts with exponential backoff (or `Retry-After` on `429`, capped at 60s).

## Scoring Reference

| Scorer | Description | Options |
|---|---|---|
| `equals` | Strips leading/trailing whitespace and checks for exact equality. | `value` (str, required), `case_sensitive` (bool, default: true) |
| `contains` | Checks if `value` substring exists in the response. | `value` (str, required), `case_sensitive` (bool, default: true) |
| `regex` | Searches response using Python `re.search` semantics. | `value` (str, required), `case_sensitive` (bool, default: true) |
| `json_schema` | Validates JSON response against Draft 2020-12 schema. Strips markdown fences if entire output is wrapped in code blocks. | `schema` (dict, required) |
| `llm_judge` | Asks designated judge model for `{"verdict": "pass" or "fail", "reason": "..."}` in strict JSON and records a binary score of `1.0` or `0.0`. Retries once on invalid JSON. | `criteria` (str, required), `judge_model` (str, required) |

---


## LLM-as-Judge Limits & Mitigations

When evaluating model outputs using an LLM judge, keep standard evaluation biases in mind:

1. **Self-Preference Bias**: Models systematically score their own outputs higher. `promptverdict` issues a warning when a case uses the evaluated model as its own judge.
2. **Verbosity Bias**: LLM judges frequently favor longer answers over concise ones. Mitigate this by explicitly stating length constraints in the criteria.
3. **Inconsistency**: Output variability across runs. `promptverdict` runs the judge at `temperature: 0` to ensure reproducibility.
4. **Best Practice**: Whenever possible, use an independent, higher-capability model (e.g., frontier model) as your designated judge.

---

## Development & Testing

Run the automated test suite with pytest:

```bash
pytest
```
