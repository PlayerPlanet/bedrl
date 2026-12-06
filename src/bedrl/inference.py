"""Posteriors for the reference policy and for attribution (never for the reward).

Two modes, chosen from the environment:

  * **exact** (``env.finite``): the hidden state is one of finitely many hypotheses, so the
    posterior is computed by enumeration and information gains by quadrature. Attributions on
    such environments are proofs; this is the *certified* tier.
  * **particles**: a weighted particle set drawn from the prior, reweighted by the likelihood
    and rejuvenated with random-walk Metropolis moves when the effective sample size collapses.
    This is the *estimated* tier.

The particle code reproduces the 3-Sigma hackathon implementation stream for stream (pinned by
tests/golden).
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln, logsumexp

from . import families

# Gauss-Hermite (probabilists') nodes for E_{z ~ N(0,1)} f(z)
_GH_Z, _GH_W = np.polynomial.hermite_e.hermegauss(16)
_GH_W = _GH_W / _GH_W.sum()


def log_prior(env, theta: np.ndarray) -> np.ndarray:
    return env.log_prior(theta)


class Posterior:
    """Posterior over the environment's parameters given experiments in run order."""

    def __init__(self, env, rng: np.random.Generator, n: int = 20_000):
        self.env, self.rng = env, rng
        self.exact = bool(getattr(env, "finite", False))
        if self.exact:
            self.theta = env.support()
            self.logw = env.log_prior(self.theta)
        else:
            self.theta = env.sample_prior(rng, n)
            self.logw = np.zeros(n)
        self.xs = np.zeros((0, env.design_dim))
        self.ys = np.zeros(0)

    @property
    def runs(self) -> np.ndarray:
        return np.arange(len(self.ys))

    # ---- updating --------------------------------------------------------------

    def update(self, x: np.ndarray, y: np.ndarray) -> Posterior:
        x, y = np.atleast_2d(x).astype(float), np.atleast_1d(y).astype(float)
        run = np.arange(len(self.ys), len(self.ys) + len(y))
        self.xs, self.ys = np.vstack([self.xs, x]), np.concatenate([self.ys, y])
        self.logw = self.logw + self.env.loglik(y, x, self.theta, run=run).sum(1)
        if not self.exact and self.ess() < 0.2 * len(self.logw):
            self._rejuvenate()
        return self

    def _log_target(self, theta: np.ndarray) -> np.ndarray:
        lp = log_prior(self.env, theta)
        if len(self.ys):
            ok = np.isfinite(lp)
            ll = np.full(len(theta), -np.inf)
            ll[ok] = self.env.loglik(self.ys, self.xs, theta[ok], run=self.runs).sum(1)
            lp = lp + ll
        return lp

    def _rejuvenate(self, steps: int = 8) -> None:
        n = len(self.logw)
        idx = self.rng.choice(n, n, p=self.weights())
        theta = self.theta[idx]
        cov = np.cov(theta.T) + 1e-9 * np.eye(theta.shape[1])
        chol = np.linalg.cholesky(cov * (2.38**2 / theta.shape[1]) * 0.5)
        cur = self._log_target(theta)
        for _ in range(steps):
            prop = theta + self.rng.standard_normal(theta.shape) @ chol.T
            new = self._log_target(prop)
            accept = np.log(self.rng.random(n)) < new - cur
            theta[accept], cur[accept] = prop[accept], new[accept]
        self.theta, self.logw = theta, np.zeros(n)

    # ---- summaries -------------------------------------------------------------

    def weights(self) -> np.ndarray:
        w = np.exp(self.logw - self.logw.max())
        return w / w.sum()

    def log_weights(self) -> np.ndarray:
        return self.logw - logsumexp(self.logw)

    def ess(self) -> float:
        w = self.weights()
        return 1.0 / np.sum(w**2)

    def sample(self, k: int) -> np.ndarray:
        return self.theta[self.rng.choice(len(self.logw), k, p=self.weights())]

    def predictive(self, xq: np.ndarray) -> dict:
        """Posterior predictive at designs xq, in the environment's submission family."""
        run = np.full(len(np.atleast_2d(xq)), len(self.ys))
        if getattr(self.env, "uses_run", False):
            return families.mixture_prediction(self.env, xq, self.theta, self.weights(), run)
        return families.mixture_prediction(self.env, xq, self.theta, self.weights())

    # ---- design ----------------------------------------------------------------

    def eig(self, xc: np.ndarray, k: int = 256) -> np.ndarray:
        """Expected information gain about theta of each candidate design run next."""
        if self.exact:
            return exact_eig(self.env, self.theta, self.weights(), xc, len(self.ys))
        th = self.sample(k)
        run = np.full(len(xc), len(self.ys))
        if self.env.family == "bernoulli":
            p = np.clip(self.env.prob(xc, th, run), 1e-12, 1 - 1e-12)  # (k, C)
            h = lambda q: -(q * np.log(q) + (1 - q) * np.log1p(-q))  # noqa: E731
            return h(p.mean(0)) - h(p).mean(0)
        if self.env.family == "poisson":
            lam = self.env.rate(xc, th, run)  # (k, C)
            ys = np.arange(int(lam.max() * 3 + 30), dtype=float)
            lp = ys[:, None, None] * np.log(np.maximum(lam, 1e-300))[None] - lam[None]
            lp = lp - gammaln(ys + 1)[:, None, None]  # (Y, k, C)
            p = np.exp(lp)
            mix = p.mean(1)  # (Y, C)
            ent = lambda q: -(q * np.log(np.maximum(q, 1e-300))).sum(0)  # noqa: E731
            return ent(mix) - ent(p).mean(0)
        sig = families.noise_sd(self.env, xc, th, run)
        mu = self.env.mean(xc, th, run)  # (k, C)
        if np.ndim(sig) == 0:  # the hackathon computation, kept exactly
            y = mu + self.rng.normal(0, sig, mu.shape)
            r = (y.T[:, :, None] - mu.T[:, None, :]) / sig
            ll = -0.5 * r**2
            own = np.diagonal(ll, axis1=1, axis2=2)
            return (own - (logsumexp(ll, axis=2) - np.log(k))).mean(1)
        y = mu + self.rng.normal(0, 1, mu.shape) * sig  # one outcome per inner theta
        sig_b = np.broadcast_to(sig, mu.shape)
        # log p(y_s | theta_j) for all s, j and each design: (C, k_s, k_j)
        r = (y.T[:, :, None] - mu.T[:, None, :]) / sig_b.T[:, None, :]
        ll = -0.5 * r**2 - np.log(sig_b.T[:, None, :])
        own = np.diagonal(ll, axis1=1, axis2=2)  # log p(y_s | theta_s)
        return (own - (logsumexp(ll, axis=2) - np.log(k))).mean(1)

    def best_design(self, n_candidates: int = 256) -> np.ndarray:
        if self.exact and getattr(self.env, "design_grid", None) is not None:
            xc = self.env.design_grid
        elif self.exact:  # exact EIG is cheap: search more widely
            xc = self.env.sample_designs(self.rng, 4 * n_candidates)
        else:
            xc = self.env.sample_designs(self.rng, n_candidates)
        return xc[int(np.argmax(self.eig(xc)))]


def exact_eig(env, theta: np.ndarray, w: np.ndarray, xc: np.ndarray, run_index: int) -> np.ndarray:
    """Mutual information between theta (finite support, weights w) and the outcome of each
    candidate design. Exact for bernoulli and poisson, 16-point Gauss-Hermite for gaussian."""
    keep = w > 0
    theta, w = theta[keep], w[keep]
    run = np.full(len(xc), run_index)
    if env.family == "bernoulli":
        p = np.clip(env.prob(xc, theta, run), 1e-15, 1 - 1e-15)  # (K, C)
        h = lambda q: -(q * np.log(q) + (1 - q) * np.log1p(-q))  # noqa: E731
        return h(w @ p) - w @ h(p)
    if env.family == "poisson":
        lam = np.maximum(env.rate(xc, theta, run), 1e-300)
        ys = families._poisson_support(float(lam.max()))
        lp = ys[:, None, None] * np.log(lam)[None] - lam[None] - gammaln(ys + 1)[:, None, None]
        p = np.exp(lp)  # (Y, K, C)
        mix = np.einsum("k,ykc->yc", w, p)
        ent = lambda q, ax: -(q * np.log(np.maximum(q, 1e-300))).sum(ax)  # noqa: E731
        return ent(mix, 0) - w @ ent(p, 0)
    mu = env.mean(xc, theta, run)  # (K, C)
    sig = np.broadcast_to(families.noise_sd(env, xc, theta, run), mu.shape)
    y = mu[:, :, None] + sig[:, :, None] * _GH_Z[None, None, :]  # (K, C, Q)
    ll = -0.5 * ((y[None] - mu[:, None, :, None]) / sig[:, None, :, None]) ** 2 - np.log(
        sig[:, None, :, None]
    )  # (K', K, C, Q)
    log_marg = logsumexp(ll + np.log(w)[:, None, None, None], axis=0)  # (K, C, Q)
    own = -0.5 * _GH_Z**2 - np.log(sig)[:, :, None]
    mi = ((own - log_marg) * _GH_W).sum(-1)  # (K, C)
    return w @ mi


__all__ = ["Posterior", "exact_eig", "log_prior"]
