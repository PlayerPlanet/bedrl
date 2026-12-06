# bedrl

[![CI](https://github.com/PlayerPlanet/bedrl/actions/workflows/ci.yml/badge.svg)](https://github.com/PlayerPlanet/bedrl/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/bedrl.svg)](https://pypi.org/project/bedrl/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue.svg)](pyproject.toml)

**Reinforcement-learning environments for Bayesian experimental design, graded exactly
against the hidden truth.**

An agent runs a few experiments on a hidden system, then submits a distribution: over the
outcomes of experiments it has not seen, or over named explanations. bedrl computes the reward
exactly from the hidden truth, so:

- **nothing is sampled**: two agents that submit the same answer get the same reward;
- **doing nothing scores exactly 0**, and knowing the truth scores 1 on average;
- **it is proper**: reporting the exact posterior maximises the expected reward, so neither
  bluffing nor hedging pays;
- **every grade says where the score went**: what the experiments were worth, what the agent
  did with them, what it paid, and the regret of each experiment;
- **tasks are synthetic**: one YAML spec gives an unlimited supply of randomised instances.

It is built for post-training with RL on decisions that have no checkable answer, and for
training information-theoretic decision models. No LLM judges anything.

White paper: [`paper/`](paper/) · Architecture: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
· Spec syntax: [`docs/SPEC.md`](docs/SPEC.md)

## Install

```bash
pip install bedrl
```

Python 3.10+, NumPy, SciPy and PyYAML. Extras: `bedrl[gym]` (Gymnasium base class),
`bedrl[mcp]` (MCP server).

## Use

```python
import bedrl

task = bedrl.Task("spec:reactor_fault", seed=7)        # one of seven reactor faults is true
ep = task.episode()
y = ep.observe([340, 30, 0.2])                          # temperature K, time min, conc. M
# ... up to the budget, then one submission:
grade = ep.submit({"nominal": 0.1, "impurity": 0.9})
grade["reward_raw"], grade["tier"]                      # train on reward_raw
```

As a Gymnasium-style environment, or through the text protocol any chat model can play:

```python
env = bedrl.make("spec:dose_response#3", seed=0)        # instance 3 of a randomised family
obs, info = env.reset()
obs, r, done, _, info = env.step({"design": [12.5]})
obs, r, done, _, info = env.step({"submit": {"p": [0.5] * 30}})

from bedrl.rows import run_text_episode
out = run_text_episode(task, chat=lambda messages: my_model(messages))
```

From the command line:

```bash
bedrl list                          # bundled environments, targets and tiers
bedrl describe reactor_fault        # what an agent sees, and the exact model
bedrl check my_problem.yaml         # run the gates on your own spec
bedrl play dose_response            # play an episode by hand
```

## Map your own problem

| Your question | Spec field |
|---|---|
| What is unknown? Numbers, or one of a few named explanations? | `params`, `hypotheses` |
| What can you choose per experiment, within what limits? | `design`, `constraints` |
| What do you see back? Yes/no, a count, a noisy reading? | `observation.family` |
| How does it depend on the unknowns and your choice? | `observation.*`, `derived` |
| What limits experimenting, and what does an experiment cost? | `protocol` |
| What counts as success: predicting outcomes, or naming the cause? | `target` |

```yaml
bedspec: 2
name: dose_finding
params:
  ec50:  {prior: loguniform, low: 0.1, high: 100}
  slope: {prior: normal, mean: 3.0, sd: 1.0, min: 1.0}
design:
  dose: {low: 0.01, high: 1000, scale: log}
observation:
  family: bernoulli
  p: "0.02 + 0.96 / (1 + (ec50 / dose) ** slope)"
protocol: {budget: 10, price: 0.01}
target: {kind: predict, n_eval: 30}
text:
  story: "Each patient receives a {dose} (mg) of the compound and either responds or not."
  outcome: "The outcome is 1 if the patient responds, else 0."
randomize:
  priors: {ec50.high: [30, 300]}
```

Then `bedrl check dose_finding.yaml`. It refuses a spec whose reward is broken or where random
experiments do as well as good ones. Expressions run in a whitelisted interpreter, never
`eval`. See [`docs/SPEC.md`](docs/SPEC.md) and [`examples/`](examples/).

## The reward

```
reward_raw = (S(q) - S(p0)) / V  -  sum of experiment prices
```

`S` is the expected log score of the submission under the true data distribution, `p0` the
prior predictive and `V` the prior-expected value of knowing the truth: one constant per task.
Dividing by the value of knowing the *realised* truth instead, which makes "knowing the truth"
score exactly 1 every time, is a skill score, and like skill scores in general (Murphy 1973;
Gneiting and Raftery 2007) it is improper; the paper states the result for this setting and the
benchmark shows how much it moves rewards. Prices are in the same units, a fraction of the task's information
value, so stopping is a scored decision.

Specs with finitely many hypotheses are **certified**: the posterior is exact, every
attribution is exact, and a dense per-step reward (potential-based, undiscounted) is offered.
Other specs are **estimated**: the reward is still exact, the reference policy and the
attributions use a particle posterior.

Per-experiment regret is measured against the best *single next* experiment. That is a
diagnostic, never a reward: the best next experiment is not always the best experiment over the
budget, and training on it teaches myopia. `spec:sequential_probes` is a bundled case where
greedy design provably loses, and the tests keep it that way.

## Gates and benchmark

`bedrl check` runs: do-nothing scores exactly 0; the reference beats random experiments (paired
95% CI excludes 0, difference ≥ 0.05); reference mean ≥ 0.8; the normaliser's Monte Carlo error
is below 0.5%; sharpening the posterior never helps (exact propriety check); a policy that reads
the hidden truth is flagged by a posterior predictive check; same seed and salt give the same
task; invalid designs cost nothing; budget and single submission are enforced in code.

Mean unclipped reward over 100 seeds per environment (1 = the average value of knowing the
truth; doing nothing scored exactly 0 in every episode):

| Environment | Tier | n | Reference | Random | Greedy | Ref − random (95% CI) | Overconf. − ref | Peek z | Do nothing |
|---|---|---|---|---|---|---|---|---|---|
| `hyperbolic` | estimated | 100 | 0.875 | 0.530 | 0.875 | +0.345 [+0.282, +0.414] | -0.226 | 13.5 | 0 |
| `location` | estimated | 100 | 1.085 | 0.819 | 1.085 | +0.266 [+0.207, +0.343] | -4.650 | 20.3 | 0 |
| `spec:damped_oscillation` | estimated | 100 | 0.829 | 0.768 | 0.829 | +0.061 [+0.035, +0.089] | -2.644 | 15.3 | 0 |
| `spec:dose_response` | estimated | 100 | 0.924 | 0.703 | 0.924 | +0.221 [+0.144, +0.317] | -0.556 | 12.0 | 0 |
| `spec:exp_decay` | estimated | 100 | 1.000 | 0.969 | 1.000 | +0.030 [+0.018, +0.043] | -2.298 | 11.4 | 0 |
| `spec:hyperbolic` | estimated | 100 | 0.881 | 0.537 | 0.881 | +0.344 [+0.276, +0.416] | -0.253 | 13.6 | 0 |
| `spec:item_response` | estimated | 100 | 0.856 | 0.698 | 0.856 | +0.158 [+0.100, +0.225] | -1.651 | 12.4 | 0 |
| `spec:location` | estimated | 100 | 0.994 | 0.603 | 0.994 | +0.391 [+0.307, +0.490] | -8.618 | 17.0 | 0 |
| `spec:logistic_growth` | estimated | 100 | 0.947 | 0.913 | 0.947 | +0.034 [+0.019, +0.050] | -1.517 | 11.6 | 0 |
| `spec:michaelis_menten` | estimated | 100 | 0.897 | 0.859 | 0.897 | +0.038 [+0.028, +0.049] | -1.685 | 10.6 | 0 |
| `spec:peak_location` | estimated | 100 | 0.966 | 0.836 | 0.966 | +0.129 [+0.103, +0.157] | -2.284 | 16.8 | 0 |
| `spec:photon_counts` | estimated | 100 | 1.024 | 0.929 | 1.049 | +0.094 [+0.043, +0.153] | +0.000 | 12.8 | 0 |
| `spec:psychometric` | estimated | 100 | 0.987 | 0.872 | 0.987 | +0.115 [+0.075, +0.155] | -0.830 | 12.7 | 0 |
| `spec:reactor_fault` | certified | 100 | 0.813 | 0.490 | 0.813 | +0.323 [+0.233, +0.412] | -0.143 | 24.2 | 0 |
| `spec:sequential_probes` | certified | 100 | 0.768 | 0.435 | 0.581 | +0.332 [+0.245, +0.427] | -0.075 | 17.3 | 0 |

The benchmark script, the raw results and the summary are in [`benchmarks/`](benchmarks/).

## Status

Version 0.1.0 (alpha), [on PyPI](https://pypi.org/project/bedrl/). Built: predict and identify targets; Bernoulli, Gaussian, Poisson and binned
submissions; hypotheses, derived expressions, the run index, noise expressions and prices;
certified and estimated tiers; attribution and dense rewards; the gates; Gymnasium, text,
MCP and training-row adapters. Not built yet: decide targets with a general utility,
simulator-only models, mixed discrete/continuous hidden states. The plan is in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

bedrl started as the [3-Sigma](https://github.com/PlayerPlanet/3-sigma-junction26) entry at
Junction 2026; its v1 specs and numbers are reproduced bit for bit (`tests/golden/`).

## Development

```bash
git clone https://github.com/PlayerPlanet/bedrl.git && cd bedrl
uv venv && uv pip install -e ".[test]"
uv run pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md). Changes to the scoring math or the expression
interpreter need a second reviewer.

## Citing

Please cite with the metadata in [CITATION.cff](CITATION.cff) and the white paper in
[`paper/`](paper/).

## License

MIT. See [LICENSE](LICENSE).
