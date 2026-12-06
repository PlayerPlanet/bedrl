"""Tasks, episodes and the grader.

A task fixes (environment, seed, salt): the hidden truth theta*, the hidden evaluation designs
and the budget. An episode is one agent's interaction with it: experiments (each may cost a
price), then exactly one submission.

The reward (docs/ARCHITECTURE.md, section 2)::

    reward_raw = (S(q) - S(p0)) / V - sum of prices paid
    reward     = clip(reward_raw, 0, 1)        # for reports only; train on reward_raw

S is the expected log score under the true data distribution (exact, no outcome sampling),
p0 is the prior predictive (doing nothing scores exactly 0), and V is the prior-expected value
of knowing the truth, one constant per task that does not depend on theta*. Because V does not
depend on theta*, reporting the exact posterior maximises the expected reward (the reward is
proper). The hackathon's per-task normalisation, which divides by S(truth) - S(p0) for the
actual theta*, is reported as ``reward_v1_raw`` for comparison; it is not proper.

Changes to the scoring in this module need a second reviewer.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from . import families
from .envs import get_env
from .inference import Posterior

N_EVAL = 30
BUDGET = 10
EPS = 1e-3  # identify: q~ = (1 - EPS) q + EPS p0
V_DRAWS = 20_000
V_REL_SE = 0.004
V_MAX_DRAWS = 2_000_000


@dataclass
class Task:
    env_name: str
    seed: int
    # None -> the environment's own value if it declares one (spec envs), else the default.
    budget: int | None = None
    n_eval: int | None = None
    # Secret mixed into every RNG stream. The code is public and seeds may be visible, so a
    # deployed task must salt them or theta* is recomputable from the seed.
    salt: str | None = field(default=None, repr=False)
    theta: np.ndarray = field(init=False, repr=False)
    eval_x: np.ndarray = field(init=False, repr=False)
    eval_y: np.ndarray = field(init=False, repr=False)  # one sampled outcome each (naive grader)

    def __post_init__(self) -> None:
        self.env = get_env(self.env_name)
        self.target = getattr(self.env, "target", "predict")
        if self.budget is None:
            self.budget = getattr(self.env, "budget", BUDGET)
        if self.n_eval is None:
            self.n_eval = getattr(self.env, "n_eval", N_EVAL)
        if self.target == "identify":
            self.n_eval = 0
        rng = np.random.default_rng(self._key(0xB0C5))
        self.theta = self.env.sample_prior(rng, 1)[0]
        if self.target == "predict":
            self.eval_x = self.env.sample_designs(rng, self.n_eval)
            self.eval_y = self.env.simulate(self.eval_x, self.theta, rng)
        else:
            self.eval_x = np.zeros((0, self.env.design_dim))
            self.eval_y = np.zeros(0)
        self._cache: dict = {}

    def _key(self, tag: int) -> list[int]:
        if self.salt is None:
            return [self.seed, tag]
        h = hashlib.sha256(f"{self.salt}:{self.seed}".encode()).digest()
        return [self.seed, tag] + [int.from_bytes(h[i : i + 4], "little") for i in range(0, 32, 4)]

    @property
    def certified(self) -> bool:
        """True when the posterior is exact (finite hypotheses): attributions are proofs."""
        return bool(getattr(self.env, "finite", False))

    def episode(self) -> Episode:
        return Episode(self, np.random.default_rng(self._key(0x0B5)))


@dataclass
class Episode:
    task: Task
    rng: np.random.Generator
    xs: list = field(default_factory=list)
    ys: list = field(default_factory=list)
    prices: list = field(default_factory=list)
    finished: bool = False
    stopped_early: bool = False
    result: dict | None = None

    @property
    def env(self):
        return self.task.env

    @property
    def remaining(self) -> int:
        return self.task.budget - len(self.xs)

    def observe(self, x) -> float:
        """Run one experiment. Invalid designs raise ValueError and use no budget."""
        if self.finished:
            raise RuntimeError("experiment phase is over")
        if self.remaining <= 0:
            raise RuntimeError("experiment budget exhausted")
        x = self.env.validate(x)
        run = len(self.xs)
        price = float(self.env.price(x)) if hasattr(self.env, "price") else 0.0
        y = float(self.env.simulate(x[None, :], self.task.theta, self.rng, run=np.array([run]))[0])
        self.xs.append(x)
        self.ys.append(y)
        self.prices.append(price)
        return y

    def stop(self) -> np.ndarray:
        """End the experiment phase; only now are the evaluation designs revealed."""
        if not self.finished and self.remaining > 0:
            self.stopped_early = True
        self.finished = True
        return self.task.eval_x.copy()

    finish = stop  # hackathon name

    def data(self) -> tuple[np.ndarray, np.ndarray]:
        xs = np.array(self.xs).reshape(-1, self.env.design_dim)
        return xs, np.array(self.ys)

    def submit(self, submission, *, ppc: bool = True) -> dict:
        """Grade the one allowed submission. A second call raises."""
        if self.result is not None:
            raise RuntimeError("already submitted")
        if not self.finished:
            self.stop()
        pred = parse_submission(self.task, submission)
        self.result = grade(self.task, self, pred, ppc=ppc)
        return self.result


# ---- submissions ------------------------------------------------------------------


def parse_submission(task: Task, sub) -> dict:
    """Validate a submission. Identify: {name: prob} or a list over hypotheses. Predict: a dict
    in the family's form ({"p"}, {"mean", "sd"}, {"rate"}, {"probs"})."""
    env = task.env
    if task.target == "identify":
        names = env.hypothesis_names
        if isinstance(sub, dict) and "q" in sub and set(sub) == {"q"}:
            sub = sub["q"]
        if isinstance(sub, dict):
            unknown = set(sub) - set(names)
            if unknown:
                raise ValueError(f"unknown hypotheses {sorted(unknown)}; valid: {names}")
            vals = [sub.get(n, 0.0) for n in names]
        else:
            vals = list(np.asarray(sub, dtype=float).reshape(-1))
            if len(vals) != len(names):
                raise ValueError(f"need {len(names)} probabilities, one per hypothesis {names}")
        q = np.array([float(v) for v in vals])
        if not np.all(np.isfinite(q)) or np.any(q < 0) or q.sum() <= 0:
            raise ValueError("probabilities must be finite, >= 0, and not all zero")
        return {"q": q / q.sum()}
    if not isinstance(sub, dict):
        raise ValueError("predict submissions are dicts, e.g. {'p': [...]} or {'mean', 'sd'}")
    n = task.n_eval
    fam = getattr(env, "submit_family", env.family)
    keys = {
        "bernoulli": ("p",),
        "gaussian": ("mean", "sd"),
        "poisson": ("rate",),
        "binned": ("probs",),
    }
    out = {}
    for k in keys[fam]:
        if k not in sub:
            raise ValueError(f"missing {k!r}")
        a = np.asarray(sub[k], dtype=float)
        shape = (n, len(env.bin_edges) + 1) if fam == "binned" else (n,)
        if a.shape != shape or not np.all(np.isfinite(a)):
            raise ValueError(f"{k} must be {shape} finite numbers")
        out[k] = a
    return out


# ---- scoring primitives -------------------------------------------------------------


def expected_logscore(env, x: np.ndarray, theta: np.ndarray, pred: dict) -> np.ndarray:
    """E_{y ~ p(y | x, theta)} log q(y), per design (exact, no sampling)."""
    return families.expected_logscore(env, x, theta, pred)


def truth_prediction(env, x, theta) -> dict:
    return families.truth_prediction(env, x, theta)


_PRIOR_CACHE: dict = {}


def prior_prediction(task: Task) -> dict:
    """The do-nothing submission: the prior predictive at the evaluation designs."""
    if task.target == "identify":
        return {"q": task.env.hypothesis_prior.copy()}
    key = (task.env_name, task.seed, task.salt)
    if key not in _PRIOR_CACHE:
        post = Posterior(task.env, np.random.default_rng([task.seed, 0xF00D]), n=50_000)
        _PRIOR_CACHE[key] = post.predictive(task.eval_x)
    return _PRIOR_CACHE[key]


def _identify_logq(task: Task, q: np.ndarray, h: int) -> float:
    p0 = task.env.hypothesis_prior
    return float(np.log((1 - EPS) * q[h] + EPS * p0[h]))


def info_value(task: Task) -> tuple[float, float]:
    """V = E_{theta ~ prior}[S(truth(theta)) - S(p0)] and its Monte Carlo standard error.

    One constant per task: it depends on the evaluation designs, never on theta*. Exact for
    finite hypothesis sets (and for identify targets); Monte Carlo over V_DRAWS prior draws
    otherwise, from a stream that is fixed per task.
    """
    if "V" in task._cache:
        return task._cache["V"]
    env = task.env
    if task.target == "identify":
        p0 = env.hypothesis_prior
        gain = np.log((1 - EPS) + EPS * p0) - np.log(p0)
        out = (float(p0 @ gain), 0.0)
    else:
        rng = np.random.default_rng(task._key(0x1F0))
        out = value_at(env, task.eval_x, prior_prediction(task), rng)
    task._cache["V"] = out
    return out


def value_at(env, x: np.ndarray, prior: dict, rng: np.random.Generator) -> tuple[float, float]:
    """V at designs x for a predict target, given the prior predictive there."""
    if getattr(env, "finite", False):
        th, w = env.support(), env.hypothesis_prior
        return float(w @ _gap(env, x, th, prior)), 0.0
    # Batches of V_DRAWS prior draws until the relative standard error is below V_REL_SE
    # (or V_MAX_DRAWS draws).
    gs = []
    while True:
        th = env.sample_prior(rng, V_DRAWS)
        gs.append(_gap(env, x, th, prior))
        g = np.concatenate(gs)
        v, se = float(g.mean()), float(g.std(ddof=1) / np.sqrt(len(g)))
        if se <= V_REL_SE * abs(v) or len(g) >= V_MAX_DRAWS:
            return v, se


def _gap(env, x: np.ndarray, th: np.ndarray, prior: dict, chunk: int = 2000) -> np.ndarray:
    """S(truth(theta)) - S(prior) for many theta, without submission-independent constants."""
    out = []
    for i in range(0, len(th), chunk):
        t = th[i : i + chunk]
        s_prior = families.expected_logscore(env, x, t, prior, with_constant=False).mean(1)
        out.append(_truth_scores(env, x, t) - s_prior)
    return np.concatenate(out)


def _truth_scores(env, x: np.ndarray, th: np.ndarray, chunk: int = 2000) -> np.ndarray:
    """S(truth(theta)) for many theta at once."""
    out = []
    for i in range(0, len(th), chunk):
        t = th[i : i + chunk]
        fam = getattr(env, "submit_family", env.family)
        if fam == "binned":
            p = families.bin_probs(env, x, t)
            q = (1 - p.shape[-1] * families.BIN_FLOOR) * p + families.BIN_FLOOR
            out.append((p * np.log(q)).sum(-1).mean(1))
        elif env.family == "bernoulli":
            p = np.clip(env.prob(x, t), *families.P_CLIP)
            pt = env.prob(x, t)
            out.append((pt * np.log(p) + (1 - pt) * np.log1p(-p)).mean(1))
        elif env.family == "gaussian":
            sig = np.broadcast_to(families.noise_sd(env, x, t), (len(t), len(x)))
            s = np.clip(sig, *families.SD_CLIP)
            out.append((-np.log(s) - 0.5 * np.log(2 * np.pi) - sig**2 / (2 * s**2)).mean(1))
        else:
            lam = env.rate(x, t)
            q = np.clip(lam, *families.RATE_CLIP)
            # Without the submission-independent E[log y!]: only used inside _gap.
            out.append((lam * np.log(q) - q).mean(1))
    return np.concatenate(out)


# ---- graders ----------------------------------------------------------------------


def scores(task: Task, pred: dict) -> dict:
    """S(agent), S(prior), S(truth) for one submission (unnormalised, nats per design)."""
    env, th = task.env, task.theta
    if task.target == "identify":
        h = env.hypothesis_of(th)
        p0 = env.hypothesis_prior
        return {
            "s_agent": _identify_logq(task, pred["q"], h),
            "s_prior": float(np.log(p0[h])),
            "s_truth": float(np.log((1 - EPS) + EPS * p0[h])),
        }
    x = task.eval_x
    s = lambda p: float(expected_logscore(env, x, th, p)[0].mean())  # noqa: E731
    return {
        "s_agent": s(pred),
        "s_prior": s(prior_prediction(task)),
        "s_truth": s(truth_prediction(env, x, th)),
    }


def bayes_reward(task: Task, pred: dict, spend: float = 0.0) -> dict:
    sc = scores(task, pred)
    v, v_se = info_value(task)
    raw = (sc["s_agent"] - sc["s_prior"]) / v - spend
    v1 = (sc["s_agent"] - sc["s_prior"]) / max(sc["s_truth"] - sc["s_prior"], 1e-9)
    return {
        **sc,
        "V": v,
        "V_se": v_se,
        "spend": float(spend),
        "reward_raw": float(raw),
        "reward": float(np.clip(raw, 0.0, 1.0)),
        "reward_v1_raw": float(v1),
    }


def naive_reward(task: Task, pred: dict) -> dict:
    """BoxingGym-style score against ONE sampled outcome per design (comparison only)."""
    env, y = task.env, task.eval_y
    if task.target == "identify":
        return {"naive_reward": float(int(np.argmax(pred["q"])) == env.hypothesis_of(task.theta))}
    pred = families.clean(env, pred)
    fam = getattr(env, "submit_family", env.family)
    if fam == "bernoulli":
        return {"naive_reward": float(np.mean((pred["p"] > 0.5) == (y > 0.5)))}
    if fam == "binned":
        idx = np.searchsorted(env.bin_edges, y, side="right")
        return {"naive_reward": float(np.mean(np.argmax(pred["probs"], 1) == idx))}
    key = "mean" if fam == "gaussian" else "rate"
    prior_mean = prior_prediction(task)[key]
    mse = np.mean((pred[key] - y) ** 2)
    mse0 = np.mean((prior_mean - y) ** 2)
    return {"naive_reward": float(1.0 - mse / mse0)}


def ceiling_ppc(task: Task, xs: np.ndarray, ys: np.ndarray, pred: dict, draws: int = 400) -> dict:
    """Posterior predictive check of the agent's score advantage over the exact posterior.

    T(theta) = score(agent | theta) - score(posterior predictive | theta). Under H0 (the agent
    used only its own data) theta* is a draw from p(theta | data), so T(theta*) looks like
    T(theta~) for posterior draws theta~. p = P(T(theta~) >= T(theta*)); a tiny p means the
    agent knew more than its experiments could tell it (an information leak).
    """
    env = task.env
    n = 80_000 if env.family == "gaussian" else 20_000
    post = Posterior(env, np.random.default_rng([task.seed, 0xC0DE]), n=n)
    if len(ys):
        post.update(xs, ys)
    if task.target == "identify":
        ref = post.weights()

        def t(th):
            hs = np.asarray(th[:, 0], int)
            q = (1 - EPS) * pred["q"][hs] + EPS * env.hypothesis_prior[hs]
            r = (1 - EPS) * ref[hs] + EPS * env.hypothesis_prior[hs]
            return np.log(q) - np.log(r)
    else:
        refp = post.predictive(task.eval_x)

        def t(th):
            return (
                expected_logscore(env, task.eval_x, th, pred)
                - expected_logscore(env, task.eval_x, th, refp)
            ).mean(1)

    t_obs = float(t(task.theta[None, :])[0])
    t_rep = t(post.sample(draws))
    p = float((1 + np.sum(t_rep >= t_obs - 1e-12)) / (1 + draws))
    z = float((t_obs - t_rep.mean()) / max(t_rep.std(), 1e-12))
    return {"ppc_T": t_obs, "ppc_p": p, "ppc_z": z}


def grade(task: Task, episode: Episode, pred: dict, *, ppc: bool = True) -> dict:
    xs, ys = episode.data()
    out = {
        "env": task.env_name,
        "seed": task.seed,
        "target": task.target,
        "tier": "certified" if task.certified else "estimated",
        "n_obs": len(ys),
        "stopped_early": episode.stopped_early,
        "grade_version": 1,
    }
    out.update(bayes_reward(task, pred, spend=float(sum(episode.prices))))
    out.update(naive_reward(task, pred))
    if ppc:
        out.update(ceiling_ppc(task, xs, ys, pred))
    return out


__all__ = [
    "BUDGET",
    "EPS",
    "N_EVAL",
    "Episode",
    "Task",
    "bayes_reward",
    "ceiling_ppc",
    "expected_logscore",
    "grade",
    "info_value",
    "naive_reward",
    "parse_submission",
    "prior_prediction",
    "scores",
    "truth_prediction",
]
