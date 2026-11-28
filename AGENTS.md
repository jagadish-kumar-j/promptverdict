# Agent instructions

## Workflow

1. Read `SPEC.md` before every task.
2. Work on one milestone at a time.
3. Plan first, then wait for approval before writing code.
4. Do not build features that are not listed in the active milestone.

## Testing and quality

- Write tests for every scorer and every parser.
- Run tests before marking a task done.
- Keep files small and functions short.
- Add a 2-line docstring at the top of every file explaining what it is for.

## Dependencies and secrets

- Never add dependencies without explaining why.
- Never hardcode API keys.
- Read API keys from environment variables via `.env`.
- Keep `.env` in `.gitignore`.
- Never read or print .env.
- Never read or print .env.

## Completion

- After each milestone, give a plain-English summary of the design decisions.
- Do not use git commands; version control is handled by the user.
