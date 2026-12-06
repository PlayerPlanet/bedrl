"""Record golden numbers from the hackathon code (3-sigma-junction26) for the port to reproduce.

Run against a checkout of the hackathon repository (or `_origin/`), never against bedrl:

    uv run --no-project --with numpy --with scipy --with pyyaml python scripts/make_golden.py \
        --origin _origin --out tests/golden

For each environment and seed it plays three policies with a small particle posterior
(n = 2000, 64 candidates) so the port's tests stay fast, and records theta*, the evaluation
designs, the experiments, the outcomes and every score. The chemistry lab is recorded through
its own exact posterior.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

N_PART, N_CAND, SEEDS = 2000, 64, (0, 1, 2)


def tolist(a):
    return np.asarray(a, float).tolist()


def play(task_mod, bayes_mod, env_name, seed, policy):
    task = task_mod.Task(env_name, seed)
    ep = task.episode()
    if policy == "nothing":
        ep.finish()
        pred = task_mod.prior_prediction(task)
    else:
        post = bayes_mod.Posterior(
            task.env, np.random.default_rng([seed, 1 if policy == "reference" else 2]), n=N_PART
        )
        while ep.remaining:
            if policy == "reference":
                x = post.best_design(N_CAND)
            else:
                x = task.env.sample_designs(ep.rng, 1)[0]
            post.update(x, ep.observe(x))
        pred = post.predictive(ep.finish())
    env, x, th = task.env, task.eval_x, task.theta

    def s(p):
        return float(task_mod.expected_logscore(env, x, th, p)[0].mean())

    xs, ys = ep.data()
    return {
        "env": env_name,
        "seed": seed,
        "policy": policy,
        "budget": task.budget,
        "n_eval": task.n_eval,
        "theta": tolist(task.theta),
        "eval_x": tolist(task.eval_x),
        "eval_y": tolist(task.eval_y),
        "xs": tolist(xs),
        "ys": tolist(ys),
        "pred": {k: tolist(v) for k, v in pred.items()},
        "s_agent": s(pred),
        "s_prior": s(task_mod.prior_prediction(task)),
        "s_truth": s(task_mod.truth_prediction(env, x, th)),
        **task_mod.bayes_reward(task, pred),
        **task_mod.naive_reward(task, pred),
    }


def chem_rows(chem, chem_reward):
    rows = []
    for seed in SEEDS:
        for policy in ("reference", "random", "prior"):
            lab = chem.run_policy(policy, seed)
            rows.append(
                {
                    "seed": seed,
                    "policy": policy,
                    "hidden": lab.hidden,
                    "xs": [[r["temperature"], r["time"], r["concentration"]] for r in lab.history],
                    "ys": [r["yield"] for r in lab.history],
                    "posteriors": [p.tolist() for p in lab.posteriors],
                    "reward": lab.result["reward"],
                    "design": lab.result["design"],
                    "inference": lab.result["inference"],
                    "eig_first": chem.eig(chem.PRIOR, chem.GRID[:20], 0).tolist(),
                }
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--origin", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    origin = Path(a.origin).resolve()
    sys.path.insert(0, str(origin))
    import os

    os.environ["BAYESENV_SPEC_DIR"] = str(origin / "specs")
    from bayesenv import bayes, chem_lab, chem_reward, spec, task  # noqa: E402

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    envs = ["hyperbolic", "location"] + [f"spec:{n}" for n in spec.spec_names()]
    for env_name in envs:
        rows = []
        for seed in SEEDS:
            name = env_name if not env_name.startswith("spec:") else f"{env_name}#{seed}"
            for policy in ("reference", "random", "nothing"):
                rows.append(play(task, bayes, name, seed, policy))
                print(name, policy, round(rows[-1]["bayes_raw"], 4), flush=True)
        if env_name.startswith("spec:"):
            sp = spec.resolve(f"{env_name}#0").spec
            meta = {
                "spec_hash": sp.hash,
                "describe": spec.resolve(f"{env_name}#0").describe(),
                "model_card": spec.resolve(f"{env_name}#0").model_card(),
            }
        else:
            meta = {}
        fname = env_name.replace("spec:", "spec_") + ".json"
        (out / fname).write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
    (out / "chem_lab.json").write_text(
        json.dumps({"rows": chem_rows(chem_lab, chem_reward)}, indent=1)
    )


if __name__ == "__main__":
    main()
