"""spec:reactor_fault reproduces the hackathon chemistry lab (an exact, certified posterior)."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from bedrl.inference import Posterior
from bedrl.spec import resolve

ROWS = json.loads((Path(__file__).parent / "golden" / "chem_lab.json").read_text())["rows"]


@pytest.mark.parametrize("row", ROWS, ids=[f"{r['policy']}-{r['seed']}" for r in ROWS])
def test_reactor_posteriors_match_the_chemistry_lab(row):
    env = resolve("spec:reactor_fault")
    post = Posterior(env, np.random.default_rng(0))
    np.testing.assert_allclose(post.weights(), row["posteriors"][0], atol=1e-12)
    for i, (x, y) in enumerate(zip(row["xs"], row["ys"])):
        post.update(np.array(x), np.array([y]))
        np.testing.assert_allclose(post.weights(), row["posteriors"][i + 1], rtol=1e-8, atol=1e-12)
    h = env.hypothesis_names.index(row["hidden"])
    q = np.array(row["posteriors"][-1])
    reward = math.log(0.999 * q[h] + 0.001 * env.hypothesis_prior[h]) - math.log(
        env.hypothesis_prior[h]
    )
    assert reward == pytest.approx(row["reward"], abs=1e-9)


def test_reactor_eig_matches_the_chemistry_lab():
    from bedrl.inference import exact_eig

    env = resolve("spec:reactor_fault")
    grid = np.stack(
        np.meshgrid(
            np.linspace(300, 380, 6),
            np.geomspace(1, 120, 7),
            np.geomspace(0.05, 1, 6),
            indexing="ij",
        ),
        -1,
    ).reshape(-1, 3)[:20]
    eig = exact_eig(env, env.support(), env.hypothesis_prior, grid, 0)
    np.testing.assert_allclose(eig, ROWS[0]["eig_first"], atol=2e-4)
