# promptverdict: Project Spec

> Read this file before every task. Work on ONE milestone at a time. Do not build features that are not listed here.

## 1. What it is

`promptverdict` is a small Python CLI that tests prompts and models against a dataset of test cases, scores every response, and produces a report. It also compares a run against a previous run to catch regressions.

One-line pitch: **"Unit tests for your prompts."**

## 2. Who it is for

Developers who change prompts or switch models and want to know, with evidence, whether the change made things better or worse.

## 3. Tech stack

- Python 3.10+
- `typer`: CLI
- `pydantic` v2: config and result validation
- `pyyaml`: read test files
- `rich`: terminal tables
- `jinja2`: HTML report template
- `httpx` or the official provider SDK: calling model APIs
- `pytest`: tests
- Packaging: `pyproject.toml`, installable with `pip install -e .`, CLI command is `promptverdict`

Do not add any other dependency without explaining why.

## 4. Folder structure

```
promptverdict/
├── pyproject.toml
├── README.md
├── SPEC.md
├── AGENTS.md
├── .env.example
├── .gitignore
├── src/promptverdict/
│   ├── __init__.py
│   ├── cli.py            # typer commands
│   ├── config.py         # pydantic models for the test file
│   ├── runner.py         # runs every case against every model
│   ├── providers/
│   │   ├── base.py       # Provider interface
│   │   ├── gemini.py
│   │   └── openai_compat.py
│   ├── scorers/
│   │   ├── base.py       # Scorer interface
│   │   ├── exact.py      # equals / contains / regex
│   │   ├── json_schema.py
│   │   └── llm_judge.py
│   ├── report/
│   │   ├── terminal.py
│   │   ├── html.py
│   │   └── template.html
│   └── compare.py        # diff two runs
├── tests/
├── examples/
│   └── demo.yaml
└── runs/                 # saved run results (gitignored)
```

## 5. Test file format (YAML)

```yaml
name: demo-suite
models:
  - id: model-a
    provider: gemini
    model: <model-name>
  - id: model-b
    provider: openai_compat
    model: <model-name>
    base_url: <optional>
prompt_template: "Answer briefly: {question}"
cases:
  - id: capital-france
    vars: { question: "What is the capital of France?" }
    checks:
      - type: contains
        value: "Paris"
  - id: json-output
    vars: { question: "Return a JSON object with keys name and age for a fictional person." }
    checks:
      - type: json_schema
        schema: { type: object, required: [name, age] }
  - id: tone
    vars: { question: "Explain recursion to a 10 year old." }
    checks:
      - type: llm_judge
        criteria: "Uses simple words and at least one everyday example."
        judge_model: model-a
```

Validate everything with pydantic. Bad files must give a clear error message that names the field and the case id.

## 6. Commands

| Command | What it does |
|---|---|
| `promptverdict run tests.yaml` | Run the suite, print a table, save results to `runs/<timestamp>.json` |
| `promptverdict report runs/<file>.json` | Generate a self-contained HTML report |
| `promptverdict compare runs/old.json runs/new.json` | Show regressions and improvements per case and per model |
| `promptverdict validate tests.yaml` | Check the file without calling any model |

Exit code is non-zero if any check fails (so it works in CI).

## 7. Result data (saved per run)

For every case and model: the rendered prompt, the response, latency in ms, input and output tokens (if the provider returns them), each check result (pass/fail, score 0 to 1, reason), and the overall pass/fail.

## 8. Scoring rules

- `equals`, `contains`, `regex`: deterministic, score is 0 or 1.
- `json_schema`: parse the response as JSON (strip code fences first), validate against the schema. Score is 0 or 1 with the error as the reason.
- `llm_judge`: send the response and the criteria to the judge model, ask for a score 0 to 1 and a one-sentence reason in strict JSON. Handle malformed judge output with one retry, then mark the check as `error`, not `fail`.
- A case passes only if all its checks pass.

Known weaknesses of LLM-as-judge (document these in the README): self-preference bias, position bias, verbosity bias, inconsistency across runs. Mitigation in v1: low temperature, strict rubric, and the option to use a different model as judge.

## 9. Milestones (build in this order)

Each milestone ends with passing tests and a short summary of what was built.

**M1: Project skeleton and config.** `pyproject.toml`, folder structure, `config.py` with pydantic models, `validate` command, tests for valid and invalid files.

**M2: Provider interface and runner.** Provider base class, one real provider (Gemini), a fake provider for tests, `runner.py` that runs all cases x models and saves the run JSON. Retries with backoff on rate-limit errors.

**M3: Deterministic scorers.** `equals`, `contains`, `regex`, `json_schema`, with unit tests for each, including edge cases (empty response, code-fenced JSON).

**M4: Terminal report.** `run` prints a rich table: case rows, model columns, pass/fail, latency, tokens. Summary line with pass rate per model.

**M5: LLM judge.** Implement the scorer with the retry and error handling above. Tests use the fake provider.

**M6: HTML report.** `report` command produces one self-contained HTML file (inline CSS, no external requests) with per-model summary, per-case details, and the full responses.

**M7: Compare runs.** `compare` shows cases that went pass to fail (regressions), fail to pass (improvements), and changes in latency and cost.

**M8: Second provider, CI, README.** `openai_compat` provider, GitHub Actions workflow running `pytest` on push, README with install steps, a demo GIF, a "how scoring works" section, and the limitations section.

## 10. Rules for the coding agent

1. Read this file first. Do only the milestone I ask for.
2. Plan first, then wait for my approval before writing code.
3. Write tests for every scorer and every parser. Run them before saying a task is done.
4. Keep files small and functions short. Add a 2-line docstring at the top of every file explaining what it is for.
5. Never hardcode API keys. Read them from environment variables via `.env`. `.env` must be in `.gitignore`.
6. Do not add dependencies without telling me why.
7. After each milestone, give me a plain-English summary of the design decisions so I can explain them in an interview.
8. Do not use git commands. I will handle version control myself.

## 11. Definition of done for v1

- All milestones complete, tests passing
- `examples/demo.yaml` runs end to end with one command
- README lets a stranger install and run the demo in under 5 minutes
- No secrets in the repo
