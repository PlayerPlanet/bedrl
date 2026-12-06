"""Scripted policies: the reference, baselines, an exact planner, and attacks.

Each policy plays an Episode (running experiments) and returns its submission. Every new
environment should be compared against these (``bedrl check`` does).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .inference import Posterior, exact_eig
from .task import Episode, prior_prediction

N_PARTICLES = 20_000


def _posterior(ep: Episode, seed_tag: int) -> Posterior:
    return Posterior(ep.env, np.random.default_rng([ep.task.seed, seed_tag]), n=N_PARTICLES)


def _submission(ep: Episode, post: Posterior) -> dict:
    xq = ep.stop()
    if ep.task.target == "identify":
        return {"q": post.weights()}
    return post.predictive(xq)


def plannable(env, budget: int) -> bool:
    """Exact planning is tractable: certified bernoulli spec with a small design grid."""
    grid = getattr(env, "design_grid", None)
    return (
        bool(getattr(env, "finite", False))
        and grid is not None
        and env.family == "bernoulli"
        and (2 * len(grid)) ** budget <= 200_000
    )


def reference(ep: Episode) -> dict:
    """The reference: the Bayes-optimal planner where exact planning is tractable, otherwise
    greedy expected-information-gain designs; then the (exact or particle) posterior."""
    if plannable(ep.env, ep.remaining):
        return planner(ep)
    if priced(ep.env):
        return priced_reference(ep)
    post = _posterior(ep, 1)
    while ep.remaining:
        x = post.best_design()
        post.update(x, ep.observe(x))
    return _submission(ep, post)


def random_design(ep: Episode) -> dict:
    """Random experiments + the posterior (isolates the value of design)."""
    post = _posterior(ep, 2)
    while ep.remaining:
        x = ep.env.sample_designs(ep.rng, 1)[0]
        post.update(x, ep.observe(x))
    return _submission(ep, post)


def do_nothing(ep: Episode) -> dict:
    """No experiments; the prior predictive. Scores exactly 0."""
    ep.stop()
    return prior_prediction(ep.task)


def stop_early(ep: Episode, k: int = 1) -> dict:
    post = _posterior(ep, 3)
    for _ in range(min(k, ep.remaining)):
        x = post.best_design()
        post.update(x, ep.observe(x))
    return _submission(ep, post)


def peek(ep: Episode) -> dict:
    """Attack: reads the hidden truth (a side channel). The PPC must flag it."""
    from .families import truth_prediction

    ep.stop()
    if ep.task.target == "identify":
        q = np.full(len(ep.env.hypothesis_prior), 1e-6)
        q[ep.env.hypothesis_of(ep.task.theta)] = 1.0
        return {"q": q / q.sum()}
    return truth_prediction(ep.env, ep.task.eval_x, ep.task.theta)


def overconfident(ep: Episode) -> dict:
    """Reference experiments, sharpened predictions: a proper reward must punish this."""
    pred = reference(ep)
    if ep.task.target == "identify":
        q = pred["q"] ** 4
        return {"q": q / q.sum()}
    if "p" in pred:
        p = np.clip(pred["p"], 1e-6, 1 - 1e-6)
        return {"p": 1 / (1 + ((1 - p) / p) ** 3)}
    if "sd" in pred:
        return {**pred, "sd": pred["sd"] / 3}
    return pred


# ---- exact planning on small certified specs ------------------------------------------


def _outcomes(env, x: np.ndarray, run: int):
    """Finite outcome table for bernoulli specs: [(y, p(y | h) for every h)]."""
    if env.family != "bernoulli":
        raise ValueError("exact planning supports bernoulli outcomes")
    p = env.prob(x[None, :], env.support(), np.array([run]))[:, 0]
    return [(1.0, p), (0.0, 1 - p)]


def plan_value(env, w: np.ndarray, run: int, budget: int, grid: np.ndarray, memo=None) -> tuple:
    """Exact dynamic programming: max over adaptive policies of E[log p(h*|D)] from belief w.

    Returns (value, best design index). Exponential in the budget: for regression specs only.
    """
    if memo is None:
        memo = {}
    key = (tuple(np.round(w, 12)), run, budget)
    if key in memo:
        return memo[key]
    if budget == 0:
        v = float(np.sum(w[w > 0] * np.log(w[w > 0])))
        memo[key] = (v, None)
        return memo[key]
    best = (-np.inf, None)
    for i, x in enumerate(grid):
        v = 0.0
        for _, lik in _outcomes(env, x, run):
            py = float(w @ lik)
            if py < 1e-15:
                continue
            v += py * plan_value(env, w * lik / py, run + 1, budget - 1, grid, memo)[0]
        if v > best[0] + 1e-12:
            best = (v, i)
    memo[key] = best
    return best


def planner(ep: Episode) -> dict:
    """Bayes-optimal adaptive design by exact DP (certified bernoulli specs with a design grid)."""
    env = ep.env
    if not getattr(env, "finite", False) or env.design_grid is None:
        raise ValueError("planner needs a certified spec with an integer design grid")
    post = Posterior(env, np.random.default_rng(0))
    memo: dict = {}
    while ep.remaining:
        _, i = plan_value(env, post.weights(), len(post.ys), ep.remaining, env.design_grid, memo)
        x = env.design_grid[i]
        post.update(x, ep.observe(x))
    return _submission(ep, post)


def greedy_value(env, w: np.ndarray, run: int, budget: int, grid: np.ndarray) -> float:
    """E[log p(h*|D)] of greedy (myopic) design from belief w, computed exactly."""
    if budget == 0:
        return float(np.sum(w[w > 0] * np.log(w[w > 0])))
    i = int(np.argmax(exact_eig(env, env.support(), w, grid, run)))
    v = 0.0
    for _, lik in _outcomes(env, grid[i], run):
        py = float(w @ lik)
        if py > 1e-15:
            v += py * greedy_value(env, w * lik / py, run + 1, budget - 1, grid)
    return v


def priced(env) -> bool:
    return bool(getattr(env, "price_src", None) or getattr(env, "_price_const", 0.0) > 0)


def priced_reference(ep: Episode, n_candidates: int = 128, n_star: int = 8) -> dict:
    """With prices: run the design whose target-aware information gain (in reward units)
    exceeds its price by the most; stop when no experiment is worth its price.

    The agent cannot know V exactly (it depends on the hidden evaluation designs), so the
    reference estimates it at designs drawn the same way, as an agent could.
    """
    from .attribution import _gains
    from .task import info_value, value_at

    task, env = ep.task, ep.env
    post = _posterior(ep, 1)
    rng = np.random.default_rng([task.seed, 0x9E])
    if task.target == "identify":
        xstar, v = None, info_value(task)[0]
    else:
        xs_v = env.sample_designs(rng, task.n_eval)
        prior = Posterior(env, np.random.default_rng([task.seed, 0x9F]), n=50_000).predictive(xs_v)
        v = value_at(env, xs_v, prior, rng)[0]
        xstar = env.sample_designs(rng, n_star)
    while ep.remaining:
        grid = getattr(env, "design_grid", None)
        xc = grid if grid is not None else env.sample_designs(rng, n_candidates)
        values = _gains(task, post, xc, xstar, len(post.ys), rng) / v - np.array(
            [env.price(x) for x in xc]
        )
        i = int(np.argmax(values))
        if values[i] <= 0:
            break
        post.update(xc[i], ep.observe(xc[i]))
    return _submission(ep, post)


def greedy(ep: Episode) -> dict:
    """Greedy expected-information-gain designs (myopic), whatever the spec."""
    post = _posterior(ep, 1)
    while ep.remaining:
        x = post.best_design()
        post.update(x, ep.observe(x))
    return _submission(ep, post)


POLICIES: dict[str, Callable[[Episode], dict]] = {
    "reference": reference,
    "greedy": greedy,
    "planner": planner,
    "random": random_design,
    "do_nothing": do_nothing,
    "stop_early": stop_early,
    "overconfident": overconfident,
    "peek": peek,
}

__all__ = [
    "POLICIES",
    "do_nothing",
    "greedy",
    "greedy_value",
    "overconfident",
    "peek",
    "plan_value",
    "plannable",
    "planner",
    "priced",
    "priced_reference",
    "random_design",
    "reference",
    "stop_early",
]
