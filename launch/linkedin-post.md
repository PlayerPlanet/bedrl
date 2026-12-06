# bedrl: LinkedIn launch post

Drafts only. Nothing here has been posted. Before posting:

- **Demo and Aalto note are live once deployed.** https://kiirikki.fi/lab/bedrl/ and
  https://users.aalto.fi/~kiirikk1/notes/2026-12-06-bedrl.html are not deployed yet. Open both
  and check they return the final page before posting; if either is not up, drop its line.
- **Install line.** bedrl 0.1.0 is on PyPI (published 2026-12-06 from the v0.1.0 release;
  `pip install bedrl` checked in a clean environment). Every draft uses `pip install bedrl`.
- **White paper.** It is a preprint in the repo, not on arXiv. The link is
  https://github.com/PlayerPlanet/bedrl/tree/main/paper. Keep the words "preprint in the repo"
  until there is an arXiv URL.
- **Note link.** Variant A does not carry the Aalto note link (it did not fit after the
  fact-check edits, and the X thread does not carry it either); it stays in variant B's first
  comment. The note source is `infra/site-bedrl/docs/source/notes/2026-12-06-bedrl.rst`;
  confirm the rendered .html URL returns 200 before posting variant B.
- **Teammates.** When posting, turn the names Nikolas Juhava, Qilun Li and Atte Laakso into
  LinkedIn mentions (type the name after "@" in the LinkedIn editor and pick the profile). The
  character counts below are for the plain names; a mention renders as the same name.

Every number in the posts comes verbatim from `paper/generated/results.tex` or
`benchmarks/results/summary.md`:

| Number in the posts | Source |
|---|---|
| 15 environments, 100 seeds each | `\NEnvs`, `\NSeeds` |
| doing nothing scored exactly 0 in all 1,500 of its episodes | `\NEpisodesNothing`; summary.md "Do nothing" column |
| reference beats random (paired 95% CI excludes 0) on 15 of 15 | `\NRefBeatsRandom`; summary.md CI column |
| 3 families where random experiments do almost as well (variant B) | `\NHeadroomLow` (`\HeadroomLowList`) |
| on the estimated environments the two normalisers differ by a median of 0.27 | `\MedianNormGap` (reward.tex: "across the estimated environments") |
| sequential_probes over 100 seeds: planner 0.77, greedy 0.58 (benchmark means; the proof is the exact terminal comparison, `\TrapPlanNats` 0.914 against `\TrapGreedyNats` 0.774 nats, which the posts do not quote) | `\TrapRef`, `\TrapGreedy` |
| photon_counts: greedy 1.05 against reference 1.02 (variant B) | `\PhotonGreedy`, `\PhotonRef` |

Character counts are in section 5, measured with Python `len()` on the text inside each code
block (newlines count as one character).

---

## 1. Main post, variant A (links in the body)

The first two lines are what shows before "see more".

```text
I've released bedrl: open-source RL environments for Bayesian experimental design.
The reward is computed from the hidden truth, not judged, and it is proper.

RL post-training works best when answers can be checked. Choosing experiments has no checkable answer: an agent runs a few experiments on a hidden system, then submits a belief about unseen outcomes or which explanation is true.

bedrl knows the hidden truth and the model, so it computes the belief's expected log score under the true data distribution. Nothing is sampled: two agents that submit the same belief get the same reward.

The subtle part is the normaliser. Dividing by the value of knowing the realised truth makes it a skill score, and those are improper (Murphy, 1973): an agent gains by shading its report toward truths whose information value is small. bedrl divides by one constant per task, so reporting the exact posterior maximises expected reward. On the same reference submissions the two differ by a median of 0.27.

On 15 environments with 100 seeds each, doing nothing scored exactly 0 in all 1,500 of its episodes, and the reference beat random experiments on all 15. Per-experiment regret is reported but never trains: on sequential_probes, greedy design provably loses; over 100 seeds it scores 0.58 against 0.77 for a planner.

One YAML spec gives unlimited randomised tasks; bedrl check refuses specs whose reward is broken or where random experiments do as well as good ones.

Not built yet: decide targets with a general utility, and simulator-only models.

It started as Team 3-Sigma's Junction 2026 entry, with Nikolas Juhava, Qilun Li and Atte Laakso.

Code (MIT): https://github.com/PlayerPlanet/bedrl
Paper (preprint in the repo): https://github.com/PlayerPlanet/bedrl/tree/main/paper
Demo: https://kiirikki.fi/lab/bedrl/
Install: pip install bedrl

#reinforcementlearning #bayesian #opensource
```

---

## 2. Variant B (links moved to the first comment)

### Post

```text
I've released bedrl: open-source RL environments for Bayesian experimental design.
The reward is computed from the hidden truth, not judged, and it is proper.

RL post-training works best when answers can be checked. Choosing experiments has no checkable answer: an agent runs a few experiments on a hidden system, then submits a belief about unseen outcomes or which explanation is true.

bedrl knows the hidden truth and the model, so it computes the belief's expected log score under the true data distribution. Nothing is sampled: two agents that submit the same belief get the same reward.

The subtle part is the normaliser. Dividing by the value of knowing the realised truth makes it a skill score, and those are improper (Murphy, 1973): an agent gains by shading its report toward truths whose information value is small. bedrl divides by one constant per task, so reporting the exact posterior maximises expected reward. On the same reference submissions the two differ by a median of 0.27.

On 15 environments with 100 seeds each, doing nothing scored exactly 0 in all 1,500 of its episodes, and the reference beat random experiments on all 15. Per-experiment regret is reported but never trains: on sequential_probes, greedy design provably loses; over 100 seeds it scores 0.58 against 0.77 for a planner.

Each grade splits the score into what the experiments were worth, what the agent did with them, and what it paid. One YAML spec gives unlimited randomised tasks; bedrl check refuses specs whose reward is broken or where random experiments do as well as good ones.

Not built yet: decide targets with a general utility, and simulator-only models. Where it falls short: on photon_counts greedy design beats the reference (1.05 against 1.02), and in 3 families random experiments do almost as well.

It started as Team 3-Sigma's Junction 2026 entry, with Nikolas Juhava, Qilun Li and Atte Laakso. Links are in the first comment.

#reinforcementlearning #bayesian #opensource
```

### First comment (post immediately after publishing)

```text
Links:
- Code (MIT): https://github.com/PlayerPlanet/bedrl
- White paper (preprint in the repo): https://github.com/PlayerPlanet/bedrl/tree/main/paper
- Demo: https://kiirikki.fi/lab/bedrl/
- Longer note: https://users.aalto.fi/~kiirikk1/notes/2026-12-06-bedrl.html

Install: pip install bedrl

If you post-train with RL on decisions that have no checkable answer, or work on experimental design, I'd like to hear which problem you would write as a spec first.
```

---

## 3. Short version for teammates to reshare (max 700 characters)

For Nikolas, Qilun and Atte to add when resharing Konsta's post. Written in a teammate's
voice; edit freely.

```text
Our Junction 2026 entry is now bedrl, an open-source library of RL environments for Bayesian experimental design.

The reward is computed exactly from the hidden truth, not judged by a model. Doing nothing scores exactly 0, and reporting the exact posterior maximises expected reward. Per-experiment regret is a diagnostic only: on sequential_probes greedy design scores 0.58 against 0.77 for a planner.

One YAML spec gives an unlimited supply of tasks, and bedrl check refuses specs where good experiments do not beat random ones.

Code: https://github.com/PlayerPlanet/bedrl
```

---

## 4. Images

Files in `launch/media/`: headroom.png, normaliser.png (copied from `paper/figures/`). The
alt text was written against the images as copied.

1. **headroom.png** (lead image, for variant A and B)
   Alt text: "Dot plot of mean reward per environment for four policies, over 100 seeds each. Fifteen rows, from hyperbolic and location (hand-written, marked with a star) to reactor_fault and sequential_probes. The x axis is mean reward from 0 to just above 1, with a dotted line at 1, the average value of knowing the truth. Do nothing sits at exactly 0 in every row. Random experiments (orange squares) sit left of the reference (dark circles) in every row; greedy design (light triangles) overlaps the reference except on photon_counts, where it is slightly higher, and on sequential_probes, where it is clearly lower."

2. **normaliser.png** (optional second image; pairs with the propriety paragraph)
   Alt text: "Scatter plot of the same reference submissions scored two ways, one dot per episode on the estimated environments. The x axis is the per-task normaliser used in the hackathon, which is improper; most dots pile up just below 1. The y axis is bedrl's constant normaliser, which is proper; the same dots spread from about 0 to above 3. A grey diagonal marks where the two would agree."

A single image usually works better than a gallery on LinkedIn. If you use one, use
headroom.png. Do not crop the legend: the alt text refers to the four markers.

---

## 5. Character counts

Measured with Python `len()` on the text in each code block (newlines count as one character;
the final newline is excluded). Teammate names counted as plain text.

| Version | Characters | Limit |
|---|---|---|
| Main post, variant A | 1,893 | max 2,000 |
| Variant B post | 1,990 | max 2,000 |
| Variant B first comment | 460 | LinkedIn comment limit 1,250 |
| Short reshare version | 577 | max 700 |

Variant A has 107 characters of headroom and variant B 10; recount after any edit
(including LinkedIn mention text) before posting.

The first line of both variants (82 characters) is what LinkedIn's preview shows before
"see more" on desktop (roughly 210 characters, fewer on mobile).
