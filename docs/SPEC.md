# Spec reference

A spec is one YAML file. `bedrl describe <file>` prints what an agent sees and
`bedrl check <file>` runs the gates. Put your own specs in a folder listed in the environment
variable `BEDRL_SPEC_PATH` (separated by `;` on Windows, `:` elsewhere) to load them by name,
or pass the file path to the CLI.

## Version 2

```yaml
bedspec: 2
name: my_problem              # [a-z0-9_]+, must equal the file name

params:                       # continuous unknowns, each with a prior (or fixed)
  ec50:  {prior: loguniform, low: 0.1, high: 100}
  slope: {prior: normal, mean: 3.0, sd: 1.0, min: 1.0}
  floor: {prior: fixed, value: 0.02}

hypotheses:                   # OR: named discrete hidden states (then every param is fixed)
  nominal: {prior: 0.5}
  faulty:  {prior: 0.5, set: {floor: 0.2}, description: "Sensor reads high."}

derived:                      # named sub-expressions, evaluated in order
  z: "(log(dose) - log(ec50)) * slope"

design:                       # what the agent chooses per experiment
  dose: {low: 0.01, high: 1000, scale: log}     # scale: linear | log; integer: true
constraints: ["dose < 500"]   # optional comparisons between design expressions

observation:
  family: bernoulli           # bernoulli (p) | gaussian (mean, sd) | poisson (rate)
  p: "floor + (1 - 2 * floor) * sigmoid(z)"
  # gaussian: mean: "...", sd: 0.5 or an expression of params, design and run

protocol:
  budget: 10                  # maximum experiments
  price: 0.01                 # optional: cost per experiment, or an expression of the design

target:
  kind: predict               # predict | identify (identify needs hypotheses)
  n_eval: 30                  # predict: number of hidden evaluation designs
  # submit: binned            # predict, gaussian/poisson outcomes: probabilities per bin
  # edges: [0, 1, 2, 5]

text:
  story: "Each patient receives a {dose} (in {dose.unit}) of the compound ..."
  outcome: "The outcome is 1 if the patient responds, else 0."
  names: {dose: [dose, amount]}          # alternative display names (randomised)
  units: {dose: {mg: 1, ug: 1000}}       # display value = internal value x factor

randomize:                    # per-instance variation (spec:NAME#K)
  priors: {ec50.high: [30, 300]}         # <param>.<prior field>: [low, high]
  surface: [names, units]
```

| Element | Options |
|---|---|
| prior | `normal {mean, sd, [min], [max]}`, `lognormal {mu, sigma}`, `uniform {low, high}`, `loguniform {low, high}`, `halfnormal {sd}`, `fixed {value}` |
| expression | `+ - * / **`, unary minus, `< <= > >=` (inside `where`), numbers, the names in scope, `pi`, `exp log sqrt sin cos tanh abs minimum maximum where Phi sigmoid` |
| names in scope | parameters, design variables, `run` (the experiment index 0, 1, ...), earlier `derived` names |
| family | `bernoulli` with `p`; `gaussian` with `mean` and `sd`; `poisson` with `rate` |
| target | `predict` (outcomes at hidden designs), `identify` (which hypothesis) |

**Safety.** Expressions are parsed with `ast` and run by a whitelisted tree-walker; spec text
is never passed to `eval` or `exec`. Attribute access, subscripts, calls outside the list,
strings, lambdas, conditionals, chained comparisons and `==` are rejected at load time.

**Validation at load time.** Structure and types; then the model is evaluated at prior draws
(or every hypothesis) and at random designs plus the corners of the design box, for the first
and last run index and for both extremes of every randomised range. It must be finite,
probabilities must stay in [0, 1], rates in [0, 1e4], noise sds positive, and for Gaussian
submissions the outcome scale must fit the grader's sd clip [0.05, 50].

**Tiers.** A spec with `hypotheses` is *certified*: the posterior is exact by enumeration, so
attributions and the dense reward are exact. Every other spec is *estimated*: the reward is
still exact, but the reference policy and attributions use a particle posterior.

## Instances and names

| Name | Meaning |
|---|---|
| `spec:NAME` | base instance: file values, canonical names, first unit |
| `spec:NAME#K` | randomised instance K |
| `spec:NAME@HASH#K` | the same, but fails if the file's content hash is no longer `HASH` |

`HASH` is the first 12 hex digits of the SHA-256 of the parsed file, so comments and formatting
do not change it. θ*, the evaluation designs and the outcome noise come from the task seed and
the optional salt: `Task("spec:NAME#K", seed, salt=...)`.

## Version 1

The 3-Sigma hackathon syntax loads unchanged (no `bedspec` key): `family`, `params`, `design`,
`constraints`, `model: {p: ...}` or `model: {mean: ...}`, `noise: {sd: ...}`, `budget`,
`n_eval`, `text`, `randomize`. Names, hashes and instance draws are identical to the hackathon
code (pinned by `tests/golden/`).

## Mapping a problem

| Question | Field |
|---|---|
| What is unknown? Numbers, or one of a few named explanations? | `params`, `hypotheses` |
| What can be chosen per experiment, within what limits? | `design`, `constraints` |
| What comes back? Yes/no, a count, a noisy reading? | `observation.family` |
| How does it depend on the unknowns and the choice? | `observation.*`, `derived` |
| What limits experimenting, and what does an experiment cost? | `protocol` |
| What counts as success: predicting outcomes, or naming the cause? | `target` |

Then run `bedrl check my_problem.yaml`. The usual fixes for a failing gate are in the spec:
if random experiments do as well as the reference, lower the budget, widen the design range or
sharpen the response; if the reference scores low, raise the budget.

## Not supported yet

Decide targets (a utility over actions), mixed discrete and continuous hidden states,
simulator-only models (`model: {python: ...}`) and Monte Carlo-scored predict targets,
hierarchical priors and vector parameters. See docs/ARCHITECTURE.md for the plan.
