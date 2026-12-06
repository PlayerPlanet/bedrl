# CLAUDE.md

bedrl: reinforcement-learning environments for Bayesian experimental design, graded exactly
against the hidden truth. Being ported from the Junction 2026 repo; the plan and the order of
work are in `docs/ARCHITECTURE.md`. `_origin/` (git-ignored) holds the hackathon code being
ported: read it, never import it from `src/`.

## Rules

- The rules in CONTRIBUTING.md ("The rules every change keeps") are not negotiable: reward from
  truth and submission only; prior scores exactly 0; reference beats random with a paired CI
  excluding 0; salted hidden state; budget and single submission enforced in code.
- Golden files in `tests/golden/` pin every number. Port code so they match to 1e-12 with the
  same RNG streams; never regenerate them to make a test pass without saying why.
- Spec expressions are interpreted by the whitelisted AST walker; never `eval`/`exec` spec text.
- Core dependencies stay numpy, scipy, pyyaml. Anything else goes in an extra.

## Commands

```bash
uv venv && uv pip install -e ".[test]"
uv run pytest -q
uvx ruff check . && uvx ruff format --check .
```

Heavy sweeps (`bedrl check --full`) do not run on the laptop.
