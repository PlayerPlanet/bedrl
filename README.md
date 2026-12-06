# bedrl

[![CI](https://github.com/PlayerPlanet/bedrl/actions/workflows/ci.yml/badge.svg)](https://github.com/PlayerPlanet/bedrl/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

> **Status: pre-alpha.** This repository is being ported from the Junction 2026 entry
> [3-Sigma](https://github.com/PlayerPlanet/3-sigma-junction26). The plan is in
> [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md); nothing below is installable yet.

bedrl turns a Bayesian experimental design problem into an environment for agents. The agent
runs a few experiments on a hidden system, then submits a distribution: over future outcomes,
over named explanations, or a decision. The reward is a proper score computed **exactly under
the hidden truth**:

- doing nothing (submitting the prior) scores exactly 0;
- reporting the exact posterior is optimal in expectation, so the reward cannot be gamed by
  over- or under-confidence;
- the score splits into what the experiments were worth and what the agent did with them;
- a posterior predictive check flags agents that know more than their data allow.

You describe your problem; bedrl supplies the grader, a Bayesian reference policy, the
baselines, a check that the environment leaves room for good experiment choice, and adapters
for Gymnasium, LLM text prompts, MCP and Harbor.

## Map your problem to a spec

| Your question | Spec field |
|---|---|
| What is unknown? Numbers, or one of a few named explanations? | `params`, `hypotheses` |
| What can you choose per experiment, within what limits? | `design`, `constraints` |
| What do you see back? Yes/no, a count, a noisy reading, one of k classes? | `observation.family` |
| How does that depend on the unknowns and your choice? | `observation.mean` / `p` / `rate` |
| What limits experimenting? Runs, money, stock? | `protocol` |
| What counts as success? Predicting outcomes, naming the cause, a decision? | `target` |

```yaml
bedspec: 2
name: dose_response
params:
  ec50:  {prior: loguniform, low: 0.1, high: 100}
  slope: {prior: normal, mean: 3.0, sd: 1.0, min: 1.0}
design:
  dose: {low: 0.01, high: 1000, scale: log}
observation:
  family: bernoulli
  p: "0.02 + 0.96 / (1 + (ec50 / dose) ** slope)"
protocol: {budget: 10}
target: {kind: predict, n_eval: 30}
text:
  story: "Each patient receives a {dose} (in mg) of the compound and either responds or not."
  outcome: "The outcome is 1 if the patient responds, else 0."
```

When the outcome has no formula (a stochastic simulator, stock that runs out), the spec names a
Python model class instead, and everything else stays the same.

## Development

```bash
git clone https://github.com/PlayerPlanet/bedrl.git
cd bedrl
uv venv && uv pip install -e ".[test]"
uv run pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Citing

Please cite with the metadata in [CITATION.cff](CITATION.cff). The method is described in the
3-Sigma white paper, *Exact Bayesian Rewards for Agent Environments: Scoring, Benchmarking and
Training* (Kiirikki, Juhava, Li, Laakso, 2026).

## License

MIT. See [LICENSE](LICENSE).
