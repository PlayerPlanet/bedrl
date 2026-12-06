# Contributing to bedrl

Thanks for your interest in bedrl. New specs, observation families, targets, fixes, tests and
documentation are all welcome. This guide covers the practical steps.

By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Development setup

You need Python 3.10 or newer. bedrl is pure Python (NumPy, SciPy, PyYAML).

```bash
git clone https://github.com/PlayerPlanet/bedrl.git
cd bedrl
uv venv
uv pip install -e ".[test]"
uv run pytest
```

## The rules every change keeps

bedrl is useful only if its rewards can be trusted. These hold for every environment, and the
tests check them:

1. The reward depends only on the hidden truth and the submission, never on an approximate
   posterior. Approximate posteriors are fine for the reference policy and for reporting, and
   the docs say when a reference is approximate.
2. Submitting the prior (doing nothing) scores exactly 0.
3. The reference policy beats random experiments, with a paired confidence interval that
   excludes 0. If random is as good, experiment choice does not matter in that environment.
4. Hidden state is drawn through the salted key, so it cannot be recomputed from public code and
   the seed.
5. Invalid actions are rejected without using budget; the budget and the single submission are
   enforced by the environment, not by instructions.

## Golden files

`tests/golden/` pins the numbers (θ*, designs, outcomes, every reward field) for fixed seeds.
A change that moves any of them must update the golden file in the same pull request and say
why in the description. A silent change to a reward is the worst bug this project can have.

## Code style

Formatted and linted with [ruff](https://docs.astral.sh/ruff/); the configuration is in
`pyproject.toml`.

```bash
ruff check --fix .
ruff format .
```

or with [pre-commit](https://pre-commit.com/): `pre-commit install`, then
`pre-commit run --all-files`.

## Proposing changes

1. **Open an issue first for larger changes**, such as spec syntax, a new observation family,
   a new target or an API change, so we can agree on the approach before you invest time.
   Small fixes and documentation can go straight to a pull request.
2. Fork the repository and create a branch from `main`.
3. Make your change, with tests. Keep pull requests focused on one topic.
4. Add an entry under `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md) for user-visible changes.
5. Make sure `pytest` passes and the code is formatted, then open a pull request against `main`.

### Adding a spec

Put it in `src/bedrl/specs/<name>.yaml` (or `examples/` if it needs data or extra
dependencies), run `bedrl check` on it, and paste the output in the pull request.

### Adding an observation family or a target

These carry the scoring math. A pull request needs: the closed-form expected log score (or the
utility) with a derivation in the docstring, a test that the prior scores 0 and the truth scores
1, a test that reporting the exact posterior beats a perturbed report on average, and a
Monte Carlo check of every closed form.

## Reporting bugs

Use the bug report form at <https://github.com/PlayerPlanet/bedrl/issues/new/choose> with the
bedrl version, a minimal example with fixed seeds, and the full traceback. A way to score above
the reference without the information is a bug too. Do not report vulnerabilities in public
issues; see [SECURITY.md](SECURITY.md).
