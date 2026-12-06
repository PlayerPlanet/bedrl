# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Format versions (`bedspec`, `protocol`, `rows`, `grade`) are versioned separately and recorded
in every row and grade.

## [Unreleased]

### Added

- `exp_decay_v2`, `logistic_growth_v2`, `michaelis_menten_v2`: version-2 variants of the
  three hackathon specs that fail the headroom gate (random experiments nearly match the
  reference). Five measurements instead of ten and wider priors; the v1 files are unchanged so
  hackathon rows still regrade.

### Fixed

- The Monte Carlo estimate of the normaliser V now draws up to 2,000,000 prior samples
  (was 200,000) before giving up on its 0.4% relative-error target. On one of 48 checked
  instances of `spec:hyperbolic` (seed 6, small and heavy-tailed V) the old cap left a 0.83%
  error and failed the `normaliser` gate. Other tasks are unchanged: they reach the target
  earlier.

## [0.1.0] - 2026-12-06

First public release (alpha).

### Added

- Reward: expected log score under the hidden truth, exact for Bernoulli, Gaussian, Poisson
  and binned submissions; zero for the prior; divided by one constant per task (the
  prior-expected value of knowing the truth), which keeps it proper; experiment prices in the
  same units. `reward_raw` (unclipped) trains; `reward` (clipped to [0, 1]) is for reports.
- Specs: version 1 (the 3-Sigma hackathon syntax, reproduced bit for bit) and version 2 with
  named hypotheses, fixed parameters, derived expressions, the experiment index `run`, Poisson
  outcomes, noise-sd expressions, prices, predict and identify targets and binned submissions.
  Whitelisted expression interpreter; load-time numerical checks.
- Certified tier (finite hypotheses: exact posterior, exact information gains) and estimated
  tier (particle posterior with rejuvenation).
- Policies: reference (greedy information gain; exact dynamic programming where tractable;
  price-aware stopping), greedy, planner, random, do-nothing, stop-early, overconfident, peek.
- Attribution: design/inference split, per-experiment and per-stop myopic regret with
  target-aware information gain, and an exact potential-based dense reward on certified specs.
- Gates (`bedrl check`): zero, headroom, reference, normaliser, proper, leak, determinism,
  integrity.
- Adapters: Gymnasium-style environment (refuses a discounted dense channel), text protocol and
  episode loop for chat models, MCP server with a token-protected grader, training rows
  (episode, demo, predict, and opt-in myopic `design_warmstart`).
- Bundled environments: `hyperbolic`, `location`, ten hackathon specs, `reactor_fault`,
  `sequential_probes` (greedy provably loses), `photon_counts`.
- CLI: `bedrl list | describe | check | play | sweep`.
- Benchmark on Modal (`benchmarks/`), white paper (`paper/`).

[Unreleased]: https://github.com/PlayerPlanet/bedrl/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/PlayerPlanet/bedrl/releases/tag/v0.1.0
