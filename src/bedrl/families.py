"""Observation families and their closed-form expected log scores.

A family fixes what an agent submits for one evaluation design and how that submission is
scored against the true data distribution:

  * ``bernoulli``: ``{"p": [...]}``, a probability of outcome 1;
  * ``gaussian``:  ``{"mean": [...], "sd": [...]}``;
  * ``poisson``:   ``{"rate": [...]}``, a Poisson rate;
  * ``binned``:    ``{"probs": [[...], ...]}``, one probability per bin of a continuous or count
    outcome (bin edges come from the spec's target).

Every score here is an exact expectation over the outcome given the true parameters; nothing is
sampled. Changes to this module change rewards and need a second reviewer.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln, ndtr
from scipy.stats import poisson as _poisson

LOG2PI = float(np.log(2 * np.pi))
P_CLIP = (1e-3, 1 - 1e-3)
SD_CLIP = (0.05, 50.0)
RATE_CLIP = (1e-3, 1e4)
BIN_FLOOR = 1e-4
POISSON_TAIL = 1e-12


def noise_sd(env, x: np.ndarray, theta: np.ndarray, run=None):
    """Observation noise sd: the environment's scalar ``sigma`` or its per-(theta, x) function."""
    fn = getattr(env, "noise_sd", None)
    if fn is not None:
        return fn(x, theta, run)
    return env.sigma


def clean(env, pred: dict) -> dict:
    """Validate and clip a submission to the family's admissible range."""
    fam = getattr(env, "submit_family", env.family)
    if fam == "bernoulli":
        return {"p": np.clip(np.asarray(pred["p"], float), *P_CLIP)}
    if fam == "gaussian":
        return {
            "mean": np.asarray(pred["mean"], float),
            "sd": np.clip(np.asarray(pred["sd"], float), *SD_CLIP),
        }
    if fam == "poisson":
        return {"rate": np.clip(np.asarray(pred["rate"], float), *RATE_CLIP)}
    if fam == "binned":
        q = np.clip(np.asarray(pred["probs"], float), 0.0, None)
        q = q / np.maximum(q.sum(-1, keepdims=True), 1e-300)
        k = q.shape[-1]
        return {"probs": (1 - k * BIN_FLOOR) * q + BIN_FLOOR}
    raise KeyError(fam)


def bin_probs(env, x: np.ndarray, theta: np.ndarray, run=None) -> np.ndarray:
    """P(outcome in bin b | x, theta) for each bin: (n, m, B)."""
    edges = np.asarray(env.bin_edges, float)
    if env.family == "gaussian":
        mu = env.mean(x, theta, run)
        sd = np.broadcast_to(noise_sd(env, x, theta, run), mu.shape)
        cdf = ndtr((edges[None, None, :] - mu[..., None]) / sd[..., None])
    elif env.family == "poisson":
        lam = env.rate(x, theta, run)
        cdf = _poisson.cdf(np.floor(edges[None, None, :] - 1e-9), lam[..., None])
    else:
        raise ValueError("binned submissions need a gaussian or poisson outcome")
    cdf = np.concatenate([np.zeros(cdf.shape[:-1] + (1,)), cdf, np.ones(cdf.shape[:-1] + (1,))], -1)
    return np.diff(cdf, axis=-1)


def _poisson_support(lam_max: float) -> np.ndarray:
    hi = int(_poisson.ppf(1 - POISSON_TAIL, max(lam_max, 1e-9))) + 1
    return np.arange(hi + 1, dtype=float)


def expected_logscore(
    env, x: np.ndarray, theta: np.ndarray, pred: dict, run=None, *, with_constant: bool = True
) -> np.ndarray:
    """E_{y ~ p(y | x, theta)} log q(y), per design: (n, m). Exact, no sampling.

    ``with_constant=False`` drops terms that do not depend on the submission (the Poisson
    E[log y!]); differences between submissions are unchanged.
    """
    pred = clean(env, pred)
    th = np.atleast_2d(theta)
    fam = getattr(env, "submit_family", env.family)
    if fam == "binned":
        p = bin_probs(env, x, th, run)  # (n, m, B)
        return (p * np.log(pred["probs"])[None]).sum(-1)
    if env.family == "bernoulli":
        p = env.prob(x, th, run)  # (n, m)
        q = pred["p"][None, :]
        return p * np.log(q) + (1 - p) * np.log1p(-q)
    if env.family == "gaussian":
        mu = env.mean(x, th, run)
        m, s = pred["mean"][None, :], pred["sd"][None, :]
        sig = noise_sd(env, x, th, run)
        return -np.log(s) - 0.5 * np.log(2 * np.pi) - (sig**2 + (mu - m) ** 2) / (2 * s**2)
    if env.family == "poisson":
        lam = env.rate(x, th, run)  # (n, m)
        q = pred["rate"][None, :]
        # E log Pois(y | q) = E[y] log q - q - E[log y!]
        if not with_constant:
            return lam * np.log(q) - q
        ys = _poisson_support(float(lam.max()))
        elogfact = (
            _poisson.pmf(ys[:, None, None], lam[None]) * gammaln(ys + 1)[:, None, None]
        ).sum(0)
        return lam * np.log(q) - q - elogfact
    raise KeyError(env.family)


def truth_prediction(env, x: np.ndarray, theta: np.ndarray, run=None) -> dict:
    """The best submission in the family when theta is known."""
    th = theta[None, :]
    fam = getattr(env, "submit_family", env.family)
    if fam == "binned":
        return {"probs": bin_probs(env, x, th, run)[0]}
    if env.family == "bernoulli":
        return {"p": env.prob(x, th, run)[0]}
    if env.family == "gaussian":
        sd = np.broadcast_to(noise_sd(env, x, th, run), (1, len(x)))[0]
        return {"mean": env.mean(x, th, run)[0], "sd": np.array(sd, float)}
    if env.family == "poisson":
        return {"rate": env.rate(x, th, run)[0]}
    raise KeyError(env.family)


def mixture_prediction(env, x: np.ndarray, theta: np.ndarray, w: np.ndarray, run=None) -> dict:
    """The posterior predictive of a weighted particle set, in the submission family."""
    fam = getattr(env, "submit_family", env.family)
    if fam == "binned":
        return {"probs": np.einsum("n,nmb->mb", w, bin_probs(env, x, theta, run))}
    if env.family == "bernoulli":
        return {"p": w @ env.prob(x, theta, run)}
    if env.family == "gaussian":
        mu = env.mean(x, theta, run)
        m = w @ mu
        sig = noise_sd(env, x, theta, run)
        if np.ndim(sig) == 0:
            var = w @ (mu**2) - m**2 + sig**2
        else:
            var = w @ (mu**2 + np.broadcast_to(sig, mu.shape) ** 2) - m**2
        return {"mean": m, "sd": np.sqrt(np.maximum(var, 1e-12))}
    if env.family == "poisson":
        # The Poisson submission closest (in expected log score) to a Poisson mixture has the
        # mixture's mean as its rate.
        return {"rate": w @ env.rate(x, theta, run)}
    raise KeyError(env.family)


def loglik(env, y: np.ndarray, x: np.ndarray, theta: np.ndarray, run=None) -> np.ndarray:
    """log p(y | x, theta) for formula-defined families: (n, m)."""
    if env.family == "bernoulli":
        p = np.clip(env.prob(x, theta, run), 1e-9, 1 - 1e-9)
        return np.where(y[None, :] > 0.5, np.log(p), np.log1p(-p))
    if env.family == "gaussian":
        sig = noise_sd(env, x, theta, run)
        r = (y[None, :] - env.mean(x, theta, run)) / sig
        return -0.5 * r**2 - np.log(sig) - 0.5 * LOG2PI
    if env.family == "poisson":
        lam = np.maximum(env.rate(x, theta, run), 1e-300)
        return y[None, :] * np.log(lam) - lam - gammaln(y + 1)[None, :]
    raise KeyError(env.family)


__all__ = [
    "BIN_FLOOR",
    "P_CLIP",
    "RATE_CLIP",
    "SD_CLIP",
    "bin_probs",
    "clean",
    "expected_logscore",
    "loglik",
    "mixture_prediction",
    "noise_sd",
    "truth_prediction",
]
