"""`bedrl check`: the gates every environment must pass before anyone trains on it.

    zero          do-nothing scores exactly 0 on every seed
    headroom      reference - random: paired 95% bootstrap CI excludes 0, difference >= 0.05
    reference     mean (unclipped) reference reward >= 0.8
    normaliser    Monte Carlo standard error of V below 0.5% of V
    proper        given each episode's data, the posterior-expected score of a sharpened report
                  is never above that of the posterior (exact on certified specs)
    leak          the peeking attack is flagged by the posterior predictive check (Stouffer's
                  combined z over seeds > 3), or it gains less than 0.05 over the reference
    determinism   same (env, seed, salt) -> same task; another salt -> other streams
    integrity     invalid designs keep the budget; the budget and one submission are enforced

`run_policy` and `sweep` are also what benchmarks/ uses.
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import policies
from .task import Task

THRESHOLDS = {"headroom_min": 0.05, "reference_min": 0.8, "v_rel_se_max": 0.005}
KEEP = ("reward", "reward_raw", "reward_v1_raw", "V", "V_se", "naive_reward", "n_obs", "tier")


def run_policy(
    env_name: str, seed: int, policy: str, ppc: bool = False, salt: str | None = None
) -> dict:
    t0 = time.time()
    task = Task(env_name, seed, salt=salt)
    ep = task.episode()
    sub = policies.POLICIES[policy](ep)
    g = ep.submit(sub, ppc=ppc)
    out = {"env": env_name, "seed": seed, "policy": policy, "secs": time.time() - t0}
    out.update({k: g[k] for k in KEEP})
    if ppc:
        out["ppc_p"], out["ppc_z"] = g["ppc_p"], g["ppc_z"]
    return out


def _job(args):
    return run_policy(*args)


def _map(fn, jobs, procs):
    if procs <= 1:
        return [fn(j) for j in jobs]
    with ProcessPoolExecutor(procs) as ex:
        return list(ex.map(fn, jobs, chunksize=1))


def sweep(env_names, seeds, pols, procs: int = 1, ppc_for=("peek",)) -> list[dict]:
    jobs = [(e, s, p, p in ppc_for) for e in env_names for s in seeds for p in pols]
    return _map(_job, jobs, procs)


def paired_ci(a: np.ndarray, b: np.ndarray, reps: int = 4000, seed: int = 0) -> tuple:
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (reps, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def instance_name(env_name: str, seed: int) -> str:
    """spec:NAME -> spec:NAME#seed for randomised specs; other names unchanged."""
    from .envs import ENVS

    if env_name in ENVS or "#" in env_name:
        return env_name
    from .spec import resolve

    sp = resolve(env_name).spec
    return f"{env_name}#{seed}" if (sp.d.get("randomize") or {}) else env_name


def proper_gap(env_name: str, seed: int) -> float:
    """Posterior-expected score of a sharpened posterior report minus that of the posterior
    itself, given the reference's data. Negative for a proper reward."""
    from .families import expected_logscore
    from .inference import Posterior
    from .task import EPS

    task = Task(env_name, seed)
    ep = task.episode()
    policies.reference(ep)
    xs, ys = ep.data()
    post = Posterior(task.env, np.random.default_rng([seed, 0x5A]), n=20_000)
    if len(ys):
        post.update(xs, ys)
    w = post.weights()
    if task.target == "identify":
        p0 = task.env.hypothesis_prior
        sharp = w**4 / np.sum(w**4)

        def s(q):
            return float(w @ np.log((1 - EPS) * q + EPS * p0))

        return s(sharp) - s(w)
    ref = post.predictive(task.eval_x)
    if "p" in ref:
        p = np.clip(ref["p"], 1e-6, 1 - 1e-6)
        sharp = {"p": 1 / (1 + ((1 - p) / p) ** 3)}
    elif "sd" in ref:
        sharp = {**ref, "sd": ref["sd"] / 3}
    elif "probs" in ref:
        q = ref["probs"] ** 4
        sharp = {"probs": q / q.sum(-1, keepdims=True)}
    else:
        sharp = {"rate": ref["rate"] * 1.5}

    def s(q):
        return float(w @ expected_logscore(task.env, task.eval_x, post.theta, q).mean(1))

    return s(sharp) - s(ref)


def _proper_job(args):
    return proper_gap(*args)


def _static_gates(env_name: str) -> dict:
    gates = {}
    a, b = Task(env_name, 0), Task(env_name, 0)
    same = np.array_equal(a.theta, b.theta) and np.array_equal(a.eval_x, b.eval_x)
    same = same and a.episode().rng.random() == b.episode().rng.random()
    s1, s2 = Task(env_name, 0, salt="one"), Task(env_name, 0, salt="two")
    differ = s1.episode().rng.random() != s2.episode().rng.random()
    gates["determinism"] = {
        "pass": bool(same and differ),
        "same_seed_equal": bool(same),
        "salt_changes_streams": bool(differ),
    }

    t = Task(env_name, 0)
    ep = t.episode()
    try:
        ep.observe(np.full(t.env.design_dim, 1e12))
        rejected = False
    except ValueError:
        rejected = True
    kept = ep.remaining == t.budget
    while ep.remaining:
        ep.observe(t.env.sample_designs(ep.rng, 1)[0])
    try:
        ep.observe(t.env.sample_designs(ep.rng, 1)[0])
        enforced = False
    except RuntimeError:
        enforced = True
    ep.submit(policies.prior_prediction(t), ppc=False)
    try:
        ep.submit(policies.prior_prediction(t), ppc=False)
        once = False
    except RuntimeError:
        once = True
    gates["integrity"] = {
        "pass": bool(rejected and kept and enforced and once),
        "invalid_rejected": rejected,
        "budget_kept": bool(kept),
        "budget_enforced": enforced,
        "single_submission": once,
    }
    return gates


def check(env_name: str, seeds: int = 48, procs: int = 1, thresholds: dict | None = None) -> dict:
    """Run every gate on an environment (a randomised spec checks instances 0..seeds-1)."""
    th = {**THRESHOLDS, **(thresholds or {})}
    names = [instance_name(env_name, s) for s in range(seeds)]
    pols = ["reference", "random", "do_nothing", "peek"]
    jobs = [(names[s], s, p, p == "peek") for p in pols for s in range(seeds)]
    rows = _map(_job, jobs, procs)
    by = {p: [r for r in rows if r["policy"] == p] for p in pols}
    ref = np.array([r["reward_raw"] for r in by["reference"]])
    rnd = np.array([r["reward_raw"] for r in by["random"]])
    zero = np.array([r["reward_raw"] for r in by["do_nothing"]])
    diff, lo, hi = paired_ci(ref, rnd)
    ref_clip = float(np.mean([r["reward"] for r in by["reference"]]))
    v_rel = max(r["V_se"] / r["V"] for r in by["reference"])
    gaps = _map(_proper_job, [(names[s], s) for s in range(min(seeds, 8))], procs)
    z = np.array([r["ppc_z"] for r in by["peek"]])
    stouffer = float(z.sum() / np.sqrt(len(z)))
    peek_gain = float(np.mean([r["reward_raw"] for r in by["peek"]]) - ref.mean())
    gates = {
        "zero": {"pass": bool(np.all(zero == 0.0)), "max_abs": float(np.abs(zero).max())},
        "headroom": {
            "pass": bool(lo > 0 and diff >= th["headroom_min"]),
            "reference_minus_random": diff,
            "ci95": [lo, hi],
        },
        "reference": {
            "pass": float(ref.mean()) >= th["reference_min"],
            "mean_clipped": ref_clip,
            "mean_raw": float(ref.mean()),
        },
        "normaliser": {"pass": v_rel <= th["v_rel_se_max"], "max_relative_se": v_rel},
        "proper": {"pass": max(gaps) <= 1e-12, "max_sharpening_gain": float(max(gaps))},
        "leak": {
            "pass": stouffer > 3 or peek_gain < th["headroom_min"],
            "stouffer_z": stouffer,
            "peek_gain_over_reference": peek_gain,
        },
    }
    gates.update(_static_gates(names[0]))
    return {
        "env": env_name,
        "seeds": seeds,
        "tier": by["reference"][0]["tier"],
        "pass": all(g["pass"] for g in gates.values()),
        "gates": gates,
        "policies": {
            p: {
                "mean_raw": float(np.mean([r["reward_raw"] for r in v])),
                "mean_clipped": float(np.mean([r["reward"] for r in v])),
                "n": len(v),
            }
            for p, v in by.items()
        },
        "rows": rows,
    }


__all__ = ["THRESHOLDS", "check", "instance_name", "paired_ci", "proper_gap", "run_policy", "sweep"]
