# bedrl: X launch thread (draft, not posted)

Counting rule: X weighting, every URL counted as 23 characters (this includes the URL inside
`git+https://...`, so that line counts as `git+` plus 23). Counts were measured on the text
inside each code block, newlines included.

Before posting:
- **Demo URL.** https://kiirikki.fi/lab/bedrl/ is not built yet (no page in the site source).
  The default post 1, Opener A and standalone post below carry no demo link. Use the
  "with demo" variants only after checking the page by its content: the site returns HTTP 200
  with an empty body for any path, so a 200 proves nothing.
- **Install line.** bedrl 0.1.0 is on PyPI (published 2026-12-06); the install reply uses
  `pip install bedrl`.
- **Paper link.** The white paper is a preprint in the repo, not on arXiv. Post 8 links
  https://github.com/PlayerPlanet/bedrl/tree/main/paper and says "preprint in the repo".
- **demo.png** does not exist yet (launch/media holds headroom.png and normaliser.png). Until
  it does, post 1 and the standalone post use `media/headroom.png` with its verified alt text
  (post 7). The demo.png alt text below stays TO CHECK against the screenshot.
- No hashtags, no emoji. If you want hashtags, add at most two to the last post and recount.
- Teammates' X handles are not filled in. Post 8 names them in plain text; replace names with
  handles only if they want to be tagged, and recount.

---

## Main thread

### 1/

```
1/ My team and I released bedrl, an open-source Python library for RL rewards on decisions without a checkable answer.

An agent runs experiments on a hidden system, then submits a belief. The reward is exact under the hidden truth. No LLM judges.

Code: https://github.com/PlayerPlanet/bedrl
```

chars: 278

Media: `media/headroom.png` (alt text as in post 7) until demo.png exists.

Variant with demo (only once the page is verified by content):

```
1/ My team and I released bedrl, an open-source Python library for RL rewards on decisions without a checkable answer.

An agent runs experiments on a hidden system, then submits a belief. The reward is exact under the hidden truth. No LLM judges.

Demo: https://kiirikki.fi/lab/bedrl/
```

chars: 278

Media: `media/demo.png`
Alt text (TO CHECK against the screenshot): The bedrl demo in a browser. An episode of a bundled environment: the experiments the agent chose so far and the readings it got back, the remaining budget, the current posterior as a chart, and the grade after submission, split into what the experiments were worth, what the agent did with them and what it paid.

### 2/

```
2/ The reward is the submission's expected log score under the truth, minus the prior's, divided by one constant per task, minus experiment prices.

Doing nothing scored exactly 0 in all 1,500 do-nothing episodes. The exact posterior maximises the expected reward.
```

chars: 264

Media: none (keep the definition text-only).

### 3/

```
3/ A finding: the common normaliser, dividing by the value of knowing the realised truth, makes the reward improper. The exact posterior is then no longer the best report.

On the same reference submissions, the two normalisations differ by a median of 0.27. Proof in the paper.
```

chars: 278

Media: `media/normaliser.png`
Alt text: Scatter plot of the same reference submissions scored two ways, one dot per episode, on the estimated environments. Horizontal axis: the per-task normaliser used in the hackathon version (improper). Vertical axis: the constant normaliser bedrl uses (proper). A grey diagonal marks equal scores. Most dots pile up near the right edge, where the per-task score is close to its maximum, while their proper scores spread much more widely, from near zero to well above the diagonal.

### 4/

```
4/ Every grade says where the score went: what the experiments were worth, what the agent did with them, what it paid, and the regret of each experiment.

That regret is measured against the best single next experiment. It is a diagnostic only and never enters the reward.
```

chars: 272

Media: none.

### 5/

```
5/ Why never: a myopic reward trains myopic agents. In the bundled spec sequential_probes, greedy design picks the probe with the most immediate information (0.443 vs 0.391 nats), but planning gets 0.914 vs 0.774 nats over the budget.

Mean reward: planner 0.77, greedy 0.58.
```

chars: 275

Media: none.

### 6/

```
6/ A problem is one short YAML spec: what is unknown, what you can choose per experiment, what you observe, the budget and prices, and the target. One spec gives an unlimited supply of randomised synthetic tasks.

bedrl check refuses a spec whose reward is broken.
```

chars: 264

Media: none.

### 7/

```
7/ Benchmark: 15 environments, 100 seeds each, 9,000 graded episodes. The reference beat random experiments (paired 95% CI excluding 0) on 15 of 15.

The gates flagged 3, exp_decay, logistic_growth and michaelis_menten, where random experiments learn almost as much.
```

chars: 266

Media: `media/headroom.png`
Alt text: Dot plot of mean reward per environment for four policies: reference, greedy, random and do nothing, 15 environments, one row each. Do nothing sits at exactly 0 in every row. Reference and greedy overlap on every row except photon_counts, where greedy is slightly higher, and sequential_probes, where the reference (0.77) is clearly ahead of greedy (0.58). Random is lowest of the three in every row, with small gaps on exp_decay, logistic_growth and michaelis_menten and large ones on both hyperbolic rows, both location rows, reactor_fault and sequential_probes. An asterisk marks a hand-written environment.

### 8/

```
8/ Not built yet: decide targets, simulator-only models and mixed hidden states. bedrl started as Team 3-Sigma's Junction 2026 entry, with Nikolas Juhava, Qilun Li and Atte Laakso.

Code (MIT): https://github.com/PlayerPlanet/bedrl
Paper, preprint in the repo: https://github.com/PlayerPlanet/bedrl/tree/main/paper
```

chars: 270

Media: none (the repo link card will show).

Install line for a reply under post 8 (not part of the 8 posts):

```
pip install bedrl
```

chars: 17

---

## Standalone single post

```
bedrl: RL rewards for experimental design, exact under the hidden truth and proper. Doing nothing scores exactly 0. One YAML spec gives unlimited synthetic tasks. Not built yet: decide targets, simulator-only models.

Code: https://github.com/PlayerPlanet/bedrl
```

chars: 247

Media: `media/headroom.png` (alt text as in post 7) until demo.png exists.

Variant with demo (only once the page is verified by content): add the line
`Demo: https://kiirikki.fi/lab/bedrl/` under the Code line.

chars: 277

Media: `media/demo.png` (same alt text as post 1, TO CHECK against the screenshot).

---

## Alternative openers for post 1

### Opener A (leads with the propriety finding)

```
1/ If your RL reward divides by the value of knowing the realised truth, it is improper: the exact posterior is no longer the best report.

My team and I built bedrl, an open-source library whose reward is exact under the hidden truth and proper.

Code: https://github.com/PlayerPlanet/bedrl
```

chars: 277

Variant with demo (only once the page is verified by content): replace the Code line with
`Demo: https://kiirikki.fi/lab/bedrl/`.

chars: 277

### Opener B (leads with the myopia result)

```
1/ Rewarding an agent for the best next experiment teaches it myopia. On one of our bundled specs, greedy design averages 0.58 and a planner 0.77.

bedrl, by my team and me: open-source RL environments for experimental design, graded exactly under the hidden truth. Thread.
```

chars: 273

---

## Source of every number

Every number is copied from `paper/generated/results.tex` (macro named) or
`benchmarks/results/summary.md`.

| Number in the posts | Where | Source |
|---|---|---|
| 0 (doing nothing scores exactly 0) | 2/, 7/ (CI excluding 0), standalone; headroom.png alt | summary.md "Do nothing" column, 0 in every row |
| 1,500 do-nothing episodes | 2/ | `\NEpisodesNothing` |
| median 0.27 between the two normalisers | 3/ | `\MedianNormGap` |
| 0.443 vs 0.391 nats (immediate information gain, greedy's probe vs planner's) | 5/ | `\TrapEigGreedy`, `\TrapEigPlan` |
| 0.914 vs 0.774 nats over the budget | 5/ | `\TrapPlanNats`, `\TrapGreedyNats` |
| planner 0.77, greedy 0.58 | 5/, opener B, headroom.png alt | `\TrapRef`, `\TrapGreedy` |
| 15 environments, 15 of 15 | 7/, headroom.png alt | `\NEnvs`, `\NRefBeatsRandom` |
| 100 seeds | 7/ | `\NSeeds` |
| 9,000 graded episodes | 7/ | `\NEpisodes` |
| 95% CI | 7/ | summary.md column header "Ref − random (95% CI)" |
| 3 flagged: exp_decay, logistic_growth, michaelis_menten | 7/ | `\NHeadroomLow`, `\HeadroomLowList` |
| photon_counts greedy slightly above reference | headroom.png alt (no number) | `\PhotonGreedy` 1.05 vs `\PhotonRef` 1.02 |

Version label 0.1.0, "Junction 2026" and post numbers are names, not claims.

Facts ready for replies (all from the paper or README, no new numbers):
- The reward depends only on the hidden truth and what the agent did and submitted, never on
  how it reasoned or on the quality of an approximate posterior.
- Certified specs (finitely many hypotheses) have an exact posterior, exact attributions and an
  exact potential-based dense reward. Estimated specs still have an exact reward; the reference
  policy and attributions use a particle posterior.
- On the priced photon_counts, greedy (1.05) scores slightly above the reference (1.02): the
  reference's stopping rule (stop when the next experiment is not worth its price) is itself
  myopic. Same lesson as sequential_probes.
- A peeking attack that reads the hidden truth gains up to 0.23 over the reference and is
  flagged with a combined z of at least 10.6 on every environment (`\PeekGainMax`,
  `\PeekZMin`).
- Overconfident submissions scored below the reference on 14 of the 14 environments where
  sharpening changes the submission (`\NOverconfLower`, `\NOverconfApplicable`).
- Not built: decide targets with a general utility, simulator-only models, mixed
  discrete/continuous hidden states. Not an LLM judge, not a reward on reasoning.
- The port reproduces the hackathon code's hidden truths, designs, outcomes and scores to within floating-point tolerance (golden files in tests/golden/).
