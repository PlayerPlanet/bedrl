"""The regression spec where greedy (myopic) design is provably beaten over the budget.

If any myopic signal entered the reward, the greedy policy would be favoured; the terminal
reward must rank the exact planner above it.
"""

import numpy as np

from bedrl.inference import exact_eig
from bedrl.policies import greedy_value, plan_value
from bedrl.spec import resolve
from bedrl.task import EPS


def _expected_reward(env, choose, budget):
    """Exact E[log q~(h*) - log p0(h*)] of an adaptive policy reporting the exact posterior."""
    p0 = env.hypothesis_prior
    grid = env.design_grid

    def rec(w, run, b):
        if b == 0:
            return float(np.sum(w * (np.log((1 - EPS) * w + EPS * p0) - np.log(p0))))
        x = grid[choose(w, run, b)]
        p = env.prob(x[None], env.support(), np.array([run]))[:, 0]
        v = 0.0
        for lik in (p, 1 - p):
            py = float(w @ lik)
            if py > 1e-15:
                v += py * rec(w * lik / py, run + 1, b - 1)
        return v

    return rec(p0.copy(), 0, budget)


def test_planner_beats_greedy_exactly():
    env = resolve("spec:sequential_probes")
    w0 = env.hypothesis_prior
    opt, _ = plan_value(env, w0, 0, env.budget, env.design_grid)
    greedy = greedy_value(env, w0, 0, env.budget, env.design_grid)
    assert opt - greedy > 0.13  # nats of expected information

    def greedy_choice(w, run, b):
        return int(np.argmax(exact_eig(env, env.support(), w, env.design_grid, run)))

    def planner_choice(w, run, b):
        return plan_value(env, w, run, b, env.design_grid)[1]

    r_greedy = _expected_reward(env, greedy_choice, env.budget)
    r_plan = _expected_reward(env, planner_choice, env.budget)
    assert r_plan > r_greedy + 0.13


def test_greedy_first_probe_has_the_highest_immediate_gain():
    # The trap: the planner's first probe gains less now than greedy's.
    env = resolve("spec:sequential_probes")
    w0 = env.hypothesis_prior
    eig = exact_eig(env, env.support(), w0, env.design_grid, 0)
    _, first = plan_value(env, w0, 0, env.budget, env.design_grid)
    assert eig[first] < eig.max() - 0.05
    assert np.sort(eig)[-1] - np.sort(eig)[-2] > 0.05  # greedy's choice is not a tie
