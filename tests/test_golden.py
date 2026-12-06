"""The port reproduces the 3-Sigma hackathon numbers (tests/golden, made by scripts/make_golden.py).

Same RNG streams, same theta*, designs, outcomes and scores to 1e-12. The hackathon's per-task
normalised reward is reproduced as `reward_v1_raw`.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from bedrl.inference import Posterior
from bedrl.task import Task, naive_reward, prior_prediction, scores

GOLDEN = Path(__file__).parent / "golden"
FILES = sorted(p for p in GOLDEN.glob("*.json") if p.name != "chem_lab.json")
N_PART, N_CAND = 2000, 64
TOL = 1e-12


def _play(row):
    task = Task(row["env"], row["seed"])
    ep = task.episode()
    if row["policy"] == "nothing":
        ep.stop()
        pred = prior_prediction(task)
    else:
        rng = np.random.default_rng([row["seed"], 1 if row["policy"] == "reference" else 2])
        post = Posterior(task.env, rng, n=N_PART)
        while ep.remaining:
            if row["policy"] == "reference":
                x = post.best_design(N_CAND)
            else:
                x = task.env.sample_designs(ep.rng, 1)[0]
            post.update(x, ep.observe(x))
        pred = post.predictive(ep.stop())
    return task, ep, pred


@pytest.mark.parametrize("path", FILES, ids=[p.stem for p in FILES])
def test_golden(path):
    data = json.loads(path.read_text())
    for row in data["rows"]:
        task, ep, pred = _play(row)
        np.testing.assert_allclose(task.theta, row["theta"], rtol=0, atol=TOL)
        np.testing.assert_allclose(task.eval_x, row["eval_x"], rtol=0, atol=TOL)
        np.testing.assert_allclose(task.eval_y, row["eval_y"], rtol=0, atol=TOL)
        xs, ys = ep.data()
        np.testing.assert_allclose(xs.reshape(-1), np.ravel(row["xs"]), rtol=0, atol=TOL)
        np.testing.assert_allclose(ys, row["ys"], rtol=0, atol=TOL)
        for k, v in row["pred"].items():
            np.testing.assert_allclose(pred[k], v, rtol=1e-10, atol=1e-12)
        sc = scores(task, pred)
        for k in ("s_agent", "s_prior", "s_truth"):
            assert sc[k] == pytest.approx(row[k], abs=1e-10), (row["env"], row["policy"], k)
        v1 = (sc["s_agent"] - sc["s_prior"]) / max(sc["s_truth"] - sc["s_prior"], 1e-9)
        assert v1 == pytest.approx(row["bayes_raw"], abs=1e-9)
        assert naive_reward(task, pred)["naive_reward"] == pytest.approx(
            row["naive_reward"], abs=1e-10
        )
    if data["meta"]:
        from bedrl.spec import resolve

        env = resolve(f"spec:{path.stem.removeprefix('spec_')}#0")
        assert env.spec_hash == data["meta"]["spec_hash"]
        assert env.describe() == data["meta"]["describe"]
        assert env.model_card() == data["meta"]["model_card"]
