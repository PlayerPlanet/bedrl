"""The reward's invariants: zero for the prior, proper, exact identities, salted streams."""

import numpy as np
import pytest

from bedrl import policies
from bedrl.attribution import attribute, dense_rewards
from bedrl.check import proper_gap
from bedrl.families import expected_logscore
from bedrl.task import Task, info_value, prior_prediction

FAST = [
    "hyperbolic",
    "spec:dose_response#1",
    "spec:reactor_fault",
    "spec:sequential_probes",
    "spec:photon_counts#0",
]


@pytest.mark.parametrize("env", FAST + ["location", "spec:exp_decay#2"])
def test_do_nothing_scores_exactly_zero(env):
    for seed in range(3):
        task = Task(env, seed)
        ep = task.episode()
        g = ep.submit(policies.do_nothing(ep), ppc=False)
        assert g["reward_raw"] == 0.0 and g["reward"] == 0.0


@pytest.mark.parametrize("env", FAST)
def test_reporting_the_posterior_is_optimal(env):
    # Given the data, sharpening the exact (or particle) posterior never helps in expectation.
    for seed in range(2):
        assert proper_gap(env, seed) <= 1e-12


def test_normaliser_does_not_depend_on_theta_star():
    # V is a property of the task's design stream, not of the hidden truth: the same seed with
    # the same evaluation designs gives the same V whatever theta* is.
    a = Task("spec:dose_response#1", 0)
    b = Task("spec:dose_response#1", 0)
    b.theta = b.env.sample_prior(np.random.default_rng(99), 1)[0]
    assert info_value(a) == info_value(b)


def test_certified_identify_normaliser_is_exact():
    task = Task("spec:sequential_probes", 0)
    p0 = task.env.hypothesis_prior
    v, se = info_value(task)
    assert se == 0.0
    assert v == pytest.approx(float(p0 @ (np.log(0.999 + 0.001 * p0) - np.log(p0))))


def test_salt_changes_hidden_state_streams():
    a, b = Task("spec:dose_response#1", 0, salt="x"), Task("spec:dose_response#1", 0, salt="y")
    assert not np.array_equal(a.theta, b.theta)
    c = Task("spec:dose_response#1", 0, salt="x")
    assert np.array_equal(a.theta, c.theta) and np.array_equal(a.eval_x, c.eval_x)


@pytest.mark.parametrize("env", ["spec:reactor_fault", "spec:sequential_probes"])
def test_dense_rewards_sum_to_terminal_reward(env):
    for seed in range(3):
        task = Task(env, seed)
        ep = task.episode()
        pred = policies.random_design(ep)
        g = ep.submit(pred, ppc=False)
        d = dense_rewards(task, ep, pred)
        assert len(d) == g["n_obs"] + 1
        assert sum(d) == pytest.approx(g["reward_raw"], abs=1e-10)


def test_dense_rewards_refused_on_estimated_specs():
    task = Task("spec:dose_response#1", 0)
    ep = task.episode()
    pred = policies.do_nothing(ep)
    with pytest.raises(ValueError):
        dense_rewards(task, ep, pred)


def test_attribution_split_adds_up():
    task = Task("spec:reactor_fault", 4)
    ep = task.episode()
    pred = policies.reference(ep)
    g = ep.submit(pred, ppc=False)
    a = attribute(task, ep, pred)
    assert a["tier"] == "certified"
    assert a["design"] + a["inference"] - a["spend"] == pytest.approx(g["reward_raw"], abs=1e-10)
    assert all(s["myopic_regret"] >= -1e-12 for s in a["steps"])


def test_stopping_early_is_attributed():
    task = Task("spec:sequential_probes", 0)
    ep = task.episode()
    pred = policies.stop_early(ep, k=1)
    ep.submit(pred, ppc=False)
    a = attribute(task, ep, pred)
    assert a["steps"][-1]["action"] == "stop" and a["steps"][-1]["myopic_regret"] > 0


def test_prices_are_charged():
    task = Task("spec:photon_counts#0", 1)
    ep = task.episode()
    ep.observe([1.5, 2.0])
    ep.observe([0.5, 0.1])
    g = ep.submit(prior_prediction(task), ppc=False)
    assert g["spend"] == pytest.approx(0.005 * 2.0 + 0.005 * 0.1)
    assert g["reward_raw"] == pytest.approx(-g["spend"])


@pytest.mark.parametrize("env", ["location", "spec:photon_counts#0"])
def test_closed_form_scores_match_monte_carlo(env):
    task = Task(env, 0)
    rng = np.random.default_rng(1)
    x, th = task.eval_x[:5], task.theta
    pred = prior_prediction(task)
    pred = {k: v[:5] for k, v in pred.items()}
    exact = expected_logscore(task.env, x, th, pred)[0]
    ys = np.stack([task.env.simulate(x, th, rng) for _ in range(40_000)])
    if "rate" in pred:
        from scipy.stats import poisson

        mc = poisson.logpmf(ys, np.clip(pred["rate"], 1e-3, None)).mean(0)
    else:
        from scipy.stats import norm

        mc = norm.logpdf(ys, pred["mean"], np.clip(pred["sd"], 0.05, 50)).mean(0)
    np.testing.assert_allclose(exact, mc, atol=0.03)


def test_ppc_flags_peeking_on_predict_targets():
    zs = []
    for seed in range(12):
        task = Task("hyperbolic", seed)
        ep = task.episode()
        zs.append(ep.submit(policies.peek(ep))["ppc_z"])
    assert sum(zs) / np.sqrt(len(zs)) > 3  # Stouffer's combined z
