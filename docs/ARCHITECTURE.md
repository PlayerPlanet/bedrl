# Architecture

**Status (0.1.0): partly built.** Built: sections 2 and 3 for predict and identify targets,
the formula route of section 4 (version 1 and 2 specs, without `model.python`), the gates of
section 6, the adapters of section 7 and the golden files of section 8. Not built: decide
targets, the simulator route (`model.python`, simulation-based posteriors and Monte Carlo
predict targets) and mixed discrete/continuous hidden states. The design was ported from the
Junction 2026 repository
[3-sigma-junction26](https://github.com/PlayerPlanet/3-sigma-junction26). Paths such as
`bayesenv/spec.py` refer to that repository; a copy is in the git-ignored `_origin/`.

## 1. Purpose and the rule

bedrl is for labs that post-train models with reinforcement learning and for anyone training
information-theoretic decision models. A problem is mapped once onto a spec; bedrl turns it into
an unlimited supply of tasks (randomised instances, so they can be synthetic) whose reward lets
us show which of a model's decisions were sub-optimal and by how much.

**The rule:** the reward is indifferent to the problem's domain and wording, to the quality of
any approximate posterior, and to outcome luck. It depends only on the hidden truth and on what
the agent did and submitted, never on how the agent reasoned. Every design choice below is
checked against this sentence.

## 2. The scoring math

One scoring rule serves every task. A spec author chooses a target; nobody writes a scoring
rule.

**Score.** The agent submits a distribution `q` over the quantity the target names. The score
is its log score, expected under the true data distribution:

- predict: `S(q) = mean_x E_{y ~ p(y | x, θ*)} log q(y | x)` over held-out designs;
- identify: `S(q) = log q̃(h*)`, with `q̃ = (1 − ε) q + ε p₀`, `ε = 10⁻³`;
- decide: `S(a) = E[U(a, θ*)]` for the chosen action, in the problem's currency.

The expectation is exact where the observation family has a closed form. For a simulator
without a likelihood it is the mean of `log q(y_s)` over a fixed, salted sample `y_s` drawn from
the true simulator at the held-out designs; every agent on the task is scored on the same
sample, so Monte Carlo error never favours one agent's luck over another's.

**Normalisation.** The reward is

```
reward = (S(q) − S(p₀)) / V − κ · spend
V      = E_{θ ~ prior} [ S(p(· | θ)) − S(p₀) ]
```

`p₀` is the prior predictive, so doing nothing scores exactly 0. `V`, the prior-expected value
of knowing the truth, is one constant per task instance, computed once to high precision and
pinned with the instance; knowing the truth scores 1 on average. The denominator must not depend
on θ*: with a θ*-dependent denominator the expected reward is maximised by the posterior
reweighted by `1 / V(θ)` rather than by the posterior, and the reward is no longer proper. (The
hackathon graders divide by `S(p(·|θ*)) − S(p₀)`; that value is still reported, as a comparison
field.) Because `V` is known in advance, `κ` is a price the agent knows.

**Proper.** For any data, reporting the exact posterior predictive maximises the expected
reward. The trainable reward is therefore the unclipped value; the clip to [0, 1] is applied
only for leaderboards and for Harbor's `reward.txt`, because clipping is not proper.

**Costs in information units.** An experiment costs `κ` (optionally an expression of the
design), a fraction of the task's information value `V`, so the same `κ` means the same thing on
every task in a training mixture. An experiment is worth running when its expected information
about the target exceeds its price, so stopping is a scored decision. Decide targets keep their
utility and spend in currency and normalise between the no-information and the full-information
decision values.

**Attribution.** Every grade splits the loss:

- `design = log p(h*|D) − log p₀(h*)` and `inference = log q(h*) − log p(h*|D)`, which sum to the
  unnormalised score;
- **myopic regret** per experiment: the target-aware information gain of the best single next
  experiment (or of stopping) minus that of the agent's choice, under the posterior at that step.
  Target-aware means expected predictive information gain for predict, information about `h` for
  identify, and expected value of information for decide, so regret lines up with what the
  reward pays for.

Myopic regret is a diagnostic. It is reported in every grade and never used as a reward,
because the best single next experiment is not always best over the budget: an experiment that
gains little now can set up larger gains later, and an optimal policy can show positive myopic
regret.

**Two tiers.**

| Tier | Which specs | Posterior | What the attributions are |
|---|---|---|---|
| certified | finite hypothesis set, closed-form likelihood | exact, by enumeration | proofs |
| estimated | continuous parameters, or simulator only | particle or simulation-based approximation | estimates with Monte Carlo error bars |

The reward is exact in both tiers (it uses the truth, not the posterior); only the attributions
and the reference policy are approximate in the estimated tier.

**Dense reward.** On certified specs only, adapters offer a per-step channel with potential
`log p(h*|D)`: step `i` pays `log p(h*|D_i) − log p(h*|D_{i−1})`. Undiscounted, it sums to the
`design` term, so it leaves the optimal policy unchanged. The adapters refuse a discount below 1
for this channel, because discounting pays more for information gained early, which is myopic.

**Integrity.** Hidden state is drawn through a salted key; the budget, prices and the single
submission are enforced by the environment, never by instructions; invalid actions cost
nothing; the posterior predictive check flags agents that know more than their data allow.

## 3. Layers

```
              your problem
                   │  mapped once
                   ▼
  ┌──────── spec (YAML)  ──or──  Model subclass (Python) ─────────┐
  │  Model     prior │ hypotheses │ design space │ family          │
  │            likelihood (optional) │ simulator (required)        │
  │  Target    predict │ identify │ decide          ← section 2    │
  │  Protocol  budget │ κ prices │ stock │ stop │ salt │ one submit │
  └────────────────────────────────────────────────────────────────┘
                   │ compiled into
                   ▼
  Inference (reference, attribution): enumeration │ particle SMC │ simulation SMC │ neural SBI (extra)
  Policies:  reference, random, do-nothing, stop-early, attacks
  Adapters:  Gymnasium │ text protocol │ MCP server │ Harbor │ training rows
  Gates:     bedrl check
```

A user writes the first box only. The rest is selected from what the model provides:

| The model provides | Reference posterior | Targets | Tier |
|---|---|---|---|
| finite hypotheses + `loglik` | enumeration; information gains by quadrature | predict, identify, decide | certified |
| continuous θ + `loglik` | particle SMC with rejuvenation | predict, identify, decide | estimated |
| `simulate` only | simulation-based SMC (synthetic likelihood); neural SBI as an optional extra | predict (Monte Carlo), identify, decide | estimated |

**Model.** Prior over θ, optional named hypotheses (θ may depend on `h`), a design space (box,
integer, categorical, list-valued, with constraints), an observation family, `simulate`, and
optionally `loglik`. Every call receives `run`, the experiment index, because some systems
change between runs (the chemistry lab's catalyst decay). Arrays are vectorised as designs
`(m, d)` × parameters `(n, k)` → `(n, m)`.

**Families** carry the closed forms: log density, sampling, expected log score, the submission
schema and its clip range. Bernoulli, Gaussian, Poisson, binomial, categorical, and **binned**:
the spec declares bin edges for a continuous outcome, the agent submits a probability per bin,
and the score is the categorical log score. Binned is available for any continuous outcome; with
a likelihood the bin probabilities come from the CDF exactly, with a simulator from the Monte
Carlo sample. It exists so that "knowing the truth scores 1" stays meaningful when the true
outcome distribution is not Gaussian: the best binned submission is the bin probabilities
themselves, in closed form.

## 4. The spec

Version 1 (`docs/TASK_SPEC.md` in the hackathon repository) loads unchanged as `bedspec: 1`.
Its environment names `spec:NAME@HASH#K`, hashes and instance draws reproduce bit for bit, so
rows generated during the hackathon still resolve and regrade. Version 2 adds the rest:

```yaml
bedspec: 2
name: reactor_fault
hypotheses:                       # optional: named discrete hidden states
  nominal:         {prior: 0.25}
  catalyst_mild:   {prior: 0.125, set: {decay: 0.95}}
  temp_high:       {prior: 0.125, set: {dT: 3}}
  impurity:        {prior: 0.125, set: {delta: 0.03}}
params:                           # continuous θ; `set` overrides per hypothesis
  dT: {fixed: 0}
  decay: {fixed: 1}
  delta: {fixed: 0}
derived:                          # named sub-expressions, evaluated in order
  k: "5e6 * exp(-50000 / (8.314 * (T + dT))) * maximum(c - delta, 0) * decay ** run"
design:
  T: {low: 300, high: 380}
  t: {low: 1, high: 120}
  c: {low: 0.05, high: 1}
observation:
  family: gaussian                # bernoulli | gaussian | poisson | binomial | categorical | binned
  mean: "1 - exp(-k * t)"
  sd: 0.06                        # a number or an expression of design and θ
protocol:
  budget: 10                      # maximum experiments
  price: 0.02                     # κ per experiment, or an expression of the design
target:
  kind: identify                  # predict | identify | decide
text: {story: ..., outcome: ..., names: ..., units: ...}
randomize: {priors: ..., surface: [names, units]}
```

`run` is reserved for the experiment index. Expressions are run by the whitelisted AST
interpreter of v1; spec text is never passed to `eval` or `exec`.

**Simulators.** When the outcome has no formula, the spec names a Python model instead of an
`observation` formula:

```yaml
model: {python: "mypkg.reactor:GillespieReactor"}   # a bedrl.Model subclass
```

The spec still owns the design space, protocol, target, text and randomisation, so grading,
gates and adapters are identical. Third-party models register under the entry-point group
`bedrl.models`.

**Formats are versioned separately:** `bedspec` (spec schema), `protocol` (submission JSON and
the text protocol), `rows` (training rows) and `grade` (grade fields). Every training row and
grade records the versions it was made with; after a breaking change the old version still
parses for one minor release.

## 5. Mapping a problem

| Question | Spec field |
|---|---|
| What is unknown? Numbers, or one of a few named explanations? | `params`, `hypotheses` |
| What can be chosen per experiment, within what limits? | `design`, `constraints` |
| What comes back? Yes/no, a count, a noisy reading, one of k classes? | `observation.family` |
| How does it depend on the unknowns and the choice? | `observation.*` or `model.python` |
| What limits experimenting, and what does an experiment cost? | `protocol` |
| What counts as success: predicting outcomes, naming the cause, a decision? | `target` |

## 6. Gates: `bedrl check`

| Gate | Pass condition |
|---|---|
| schema and expressions | loads; nothing outside the whitelist |
| numerics | finite, probabilities in [0, 1], outcome scale inside the family's clip, at prior draws and design-box corners, for both extremes of every randomised range |
| zero | do-nothing scores exactly 0 on every seed |
| headroom | reference − random: paired 95% CI excludes 0 and the difference is at least 0.05; reference mean at least 0.8 |
| Monte Carlo error | for Monte Carlo-scored predict targets, the reward's standard error is below 0.005 |
| reference accuracy | estimated tier: reference within 0.02 of an independent run ten times larger |
| determinism | same (spec hash, instance, seed, salt) gives the same θ*, designs and outcomes; another salt changes them |
| integrity | invalid actions keep the budget; a second submission is refused; attack policies do not beat the reference; the posterior predictive check flags the peeking attack |

`--quick` (48 seeds) runs in CI; `--full` (200 seeds) writes `benchmarks/<spec>.json`.

The test suite also carries a certified **regression spec** where greedy experiment choice is
provably beaten over the budget (exact dynamic programming on a short budget): the terminal
reward must rank the non-myopic policy above greedy. It guards against any myopic signal
entering the reward.

## 7. Adapters

- Gymnasium-style environment: `reset`, `step({"design": ...} | {"stop": true} | {"submit": ...})`;
  terminal reward from section 2, the dense channel on certified specs.
- Text protocol: `<observe>[...]</observe>` turns, the system prompt with or without the exact
  model card, and the submission parser.
- MCP server: `get_rules`, `run_experiment`, `stop`, `submit`, and the token-protected `/grade`
  endpoint; one server for every spec.
- Harbor renderer: tasks from one template for any spec and seed range.
- Training rows: whole trajectories scored by the terminal reward, and prediction rows. The
  hackathon's per-choice design rows (rewarded by `eig / max(eig)`) exist only as an opt-in
  dataset labelled **myopic warm-start**, for supervised warm-starting, never as an RL reward.

## 8. Golden files

`tests/golden/` holds, for each v1 spec, `hyperbolic`, `location`, the chemistry lab and the wet
lab, fixed seeds × {reference, random, do-nothing}: θ*, designs, outcomes, `S(q)`, `S(p₀)`,
`S(p(·|θ*))` and the hackathon's normalised reward as a comparison field, produced by the
hackathon code. The port reproduces them to 1e-12 with the same RNG streams (the wet lab's
reference posterior to a tolerance). A change to any golden number is a reviewed change to the
file.

## 9. What this is not

- **Not an LLM judge.** Rewards are computed, never judged by a model; a judge does not scale
  and cannot be proved right.
- **Not built from lab reports.** Every task has a generative model the grader can run; noisy
  records of real experiments are not a task.
- **Not a toolkit of scoring rules.** One rule, three targets. A problem that needs its own rule
  is out of scope.
- **Not a reward on reasoning.** Process signals may be logged; they never enter the reward.
- **Not greedy.** Myopic regret explains losses; it never trains.
- **Not a generator of model families (yet).** Synthetic means randomised instances of written
  families; generating new families is a later version.

## 10. Review

Pull requests that change the scoring math (targets, families, normalisers, golden files) or the
expression interpreter need a second human reviewer: the first is the product, the second is a
security boundary, because spec files come from users.

## 11. Repository and order of work

The repository follows [atomvine](https://github.com/PlayerPlanet/atomvine): `src/` layout,
core dependencies numpy, scipy and pyyaml (`gym`, `mcp`, `sbi`, `train` as extras), ruff,
pre-commit, CI on three operating systems, PyPI trusted publishing from a GitHub release, and the
usual project files. The demo, results, paper, Harbor tasks and the credit desk stay in the
hackathon repository.

| Step | Content | Done when |
|---|---|---|
| 0 | Repository files; `_origin/` with the hackathon code | CI green on an empty package (done locally) |
| 1 | Golden files generated from the hackathon code | committed |
| 2 | Families, targets with the constant normaliser, protocol, particle SMC, spec v1 | v1 golden tests pass |
| 3 | Spec v2: hypotheses, `derived`, `run`, new families including binned, prices and stop | the reactor spec reproduces the chemistry lab's golden scores |
| 4 | Attribution, certified tier, dense channel, the greedy-loses regression spec | regression test passes |
| 5 | Python models, entry points, simulation SMC, Monte Carlo predict; the wet lab | wet lab golden test passes |
| 6 | `bedrl check`, CLI, adapters | rendered Harbor tasks pass with the oracle agent |
| 7 | README, docs, three examples, benchmarks, 0.1.0 on PyPI | `pip install bedrl && bedrl check` works on a clean machine |
