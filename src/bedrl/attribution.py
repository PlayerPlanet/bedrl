"""Where an agent's score went: per-experiment myopic regret, the design/inference split and,
on certified specs, the dense per-step reward.

Nothing in this module enters the reward. Myopic regret compares each experiment with the best
*single next* experiment: an experiment that gains little now can set up larger gains later, so
an optimal policy can show positive myopic regret (``spec:sequential_probes`` is an example).
Use it to explain losses, never to train.

Information is measured for the quantity the target scores ("target-aware"): information
about the true hypothesis for identify targets, and expected predictive information gain about
outcomes at designs drawn like the hidden evaluation designs for predict targets. Values are in
units of the normalised reward (nats divided by V), so they compare directly with prices.
On certified specs (finite hypotheses) every number is exact up to quadrature; elsewhere they
are estimates from a particle posterior.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from . import families
from .inference import Posterior, exact_eig
from .task import EPS, Episode, Task, expected_logscore, info_value, prior_prediction, scores


def epig(env, theta: np.ndarray, w: np.ndarray, xc: np.ndarray, xstar: np.ndarray, run: int,
         rng: np.random.Generator, n_mc: int = 128) -> np.ndarray:  # fmt: skip
    """Expected predictive information gain of each candidate in xc about outcomes at xstar,
    averaged over xstar. theta/w: a weighted particle set (or the full finite support)."""
    runc = np.full(len(xc), run)
    runs = np.full(len(xstar), run + 1)
    if env.family == "bernoulli":
        p = np.clip(env.prob(xc, theta, runc), 1e-12, 1 - 1e-12)  # (K, C)
        ps = np.clip(env.prob(xstar, theta, runs), 1e-12, 1 - 1e-12)  # (K, M)
        mi = np.zeros((len(xc), len(xstar)))
        py = {1: w @ p, 0: w @ (1 - p)}
        pys = {1: w @ ps, 0: w @ (1 - ps)}
        for a, pa in ((1, p), (0, 1 - p)):
            for b, pb in ((1, ps), (0, 1 - ps)):
                j = np.einsum("k,kc,km->cm", w, pa, pb)
                mi += j * (np.log(j) - np.log(py[a])[:, None] - np.log(pys[b])[None, :])
        return mi.mean(1)
    idx = rng.choice(len(w), n_mc, p=w)
    logw = np.log(np.maximum(w, 1e-300))

    def draw_and_lik(x, r):
        th = theta[idx]
        if env.family == "gaussian":
            mu_all = env.mean(x, theta, r)  # (K, X)
            sd_all = np.broadcast_to(families.noise_sd(env, x, theta, r), mu_all.shape)
            y = mu_all[idx] + rng.standard_normal((n_mc, len(x))) * sd_all[idx]  # (S, X)
            ll = -0.5 * ((y.T[:, :, None] - mu_all.T[:, None, :]) / sd_all.T[:, None, :]) ** 2
            ll = ll - np.log(sd_all.T[:, None, :])  # (X, S, K)
        else:
            lam_all = np.maximum(env.rate(x, theta, r), 1e-300)
            y = rng.poisson(env.rate(x, th, r))  # (S, X)
            ll = y.T[:, :, None] * np.log(lam_all.T[:, None, :]) - lam_all.T[:, None, :]
        return ll

    a = draw_and_lik(xc, runc)  # (C, S, K)
    b = draw_and_lik(xstar, runs)  # (M, S, K)
    log_py = logsumexp(a + logw, axis=2)  # (C, S)
    log_pys = logsumexp(b + logw, axis=2)  # (M, S)
    joint = logsumexp(a[:, None] + b[None] + logw, axis=3)  # (C, M, S)
    mi = (joint - log_py[:, None, :] - log_pys[None, :, :]).mean(2)
    return np.maximum(mi, 0.0).mean(1)


def _gains(task: Task, post: Posterior, xc: np.ndarray, xstar: np.ndarray, run: int,
           rng: np.random.Generator) -> np.ndarray:  # fmt: skip
    env = task.env
    if task.target == "identify":
        return exact_eig(env, post.theta, post.weights(), xc, run)
    if post.exact:
        th, w = post.theta, post.weights()
    else:
        th = post.sample(128)
        w = np.full(len(th), 1.0 / len(th))
    return epig(env, th, w, xc, xstar, run, rng)


def _potential(task: Task, post: Posterior) -> float:
    """Expected score of the posterior's own submission under the truth (unnormalised)."""
    env = task.env
    if task.target == "identify":
        h = env.hypothesis_of(task.theta)
        q = post.weights()
        return float(np.log((1 - EPS) * q[h] + EPS * env.hypothesis_prior[h]))
    pred = post.predictive(task.eval_x)
    return float(expected_logscore(env, task.eval_x, task.theta, pred)[0].mean())


def attribute(task: Task, episode: Episode, pred: dict, *, n_candidates: int = 64,
              n_particles: int = 4000, n_star: int = 8) -> dict:  # fmt: skip
    """Per-experiment myopic regret, the design/inference split and (certified) dense rewards."""
    env = task.env
    xs, ys = episode.data()
    v, _ = info_value(task)
    rng = np.random.default_rng(task._key(0xA77))
    post = Posterior(env, np.random.default_rng(task._key(0xA78)), n=n_particles)
    grid = getattr(env, "design_grid", None)
    xstar = env.sample_designs(rng, n_star) if task.target == "predict" else None
    potentials = [_potential(task, post)]
    steps = []
    n_steps = len(ys) + (1 if episode.stopped_early else 0)
    for i in range(n_steps):
        cands = grid if grid is not None else env.sample_designs(rng, n_candidates)
        is_exp = i < len(ys)
        xc = np.vstack([cands, xs[i][None]]) if is_exp else cands
        price = np.array([env.price(x) if hasattr(env, "price") else 0.0 for x in xc])
        values = _gains(task, post, xc, xstar, i, rng) / v - price
        best = max(float(values.max()), 0.0)  # stopping gains nothing and costs nothing
        if is_exp:
            steps.append({
                "run": i, "action": "experiment", "value": float(values[-1]),
                "best_value": best, "myopic_regret": best - float(values[-1]),
            })  # fmt: skip
            post.update(xs[i], ys[i])
            potentials.append(_potential(task, post))
        else:
            steps.append({
                "run": i, "action": "stop", "value": 0.0, "best_value": best,
                "myopic_regret": best,
            })  # fmt: skip
    sc = scores(task, pred)
    s_post = potentials[-1]
    out = {
        "tier": "certified" if task.certified else "estimated",
        "steps": steps,
        "myopic_regret_total": float(sum(s["myopic_regret"] for s in steps)),
        "design": (s_post - sc["s_prior"]) / v,
        "inference": (sc["s_agent"] - s_post) / v,
        "spend": float(sum(episode.prices)),
        "note": "myopic regret is a diagnostic: it is not a proof that a step was sub-optimal "
        "over the whole budget, and it must never be used as a reward",
    }
    if task.certified:
        out["dense_rewards"] = dense_rewards(task, episode, pred, potentials=potentials)
    return out


def dense_rewards(task: Task, episode: Episode, pred: dict, *, potentials=None) -> list[float]:
    """Potential-based per-step rewards (certified specs only).

    Step i pays (Phi_i - Phi_{i-1}) / V - price_i with Phi = the expected score of the exact
    posterior under the truth; the submission step pays (S(q) - Phi_n) / V. Undiscounted, the
    steps sum exactly to reward_raw, so the optimal policy is unchanged. A discount below 1
    pays more for early information, which is myopic: use gamma = 1.
    """
    if not task.certified:
        raise ValueError("dense rewards need an exact posterior (a certified spec)")
    if potentials is None:
        xs, ys = episode.data()
        post = Posterior(task.env, np.random.default_rng(0))
        potentials = [_potential(task, post)]
        for x, y in zip(xs, ys):
            post.update(x, y)
            potentials.append(_potential(task, post))
    v, _ = info_value(task)
    s_prior = scores(task, prior_prediction(task))["s_agent"]
    phi = list(potentials)
    phi[0] = s_prior  # the prior's own score: exactly the reward's zero
    steps = [(phi[i + 1] - phi[i]) / v - episode.prices[i] for i in range(len(phi) - 1)]
    steps.append((scores(task, pred)["s_agent"] - phi[-1]) / v)
    return [float(s) for s in steps]


__all__ = ["attribute", "dense_rewards", "epig"]
