"""Gym adapter, text protocol, training rows, CLI."""

import numpy as np
import pytest

from bedrl import make, text
from bedrl.cli import main
from bedrl.inference import Posterior
from bedrl.rows import (
    design_warmstart_reward,
    design_warmstart_row,
    episode_row,
    predict_reward,
    predict_row,
    run_text_episode,
    validate_row,
)
from bedrl.task import Task


def test_gym_refuses_discounted_dense_channel():
    with pytest.raises(ValueError, match="gamma"):
        make("spec:reactor_fault", dense=True, gamma=0.99)


def test_gym_terminal_and_dense_totals_agree():
    for dense in (False, True):
        env = make("spec:sequential_probes", seed=3, dense=dense)
        obs, info = env.reset()
        assert info["tier"] == "certified"
        total = 0.0
        for probe in (0, 2):
            obs, r, term, trunc, _ = env.step({"design": [probe]})
            total += r
        obs, r, term, trunc, info = env.step({"submit": {"q": [0.25, 0.25, 0.25, 0.25]}})
        total += r
        assert term
        assert total == pytest.approx(info["grade"]["reward_raw"], abs=1e-10)


def test_gym_invalid_design_uses_no_budget():
    env = make("spec:dose_response#1")
    env.reset()
    _, r, term, _, info = env.step({"design": [-5.0]})
    assert "error" in info and env.ep.remaining == env.task.budget


def test_text_protocol_round_trip():
    task = Task("spec:dose_response#1", 0)

    def chat(msgs):
        if msgs[-1]["content"].startswith("The experiment phase is over"):
            return "[" + ", ".join(["0.5"] * task.n_eval) + "]"
        return "I will test a mid dose. <observe>[10]</observe>"

    out = run_text_episode(task, chat)
    assert out["grade"]["n_obs"] == task.budget
    assert "unparseable" not in out["grade"]


def test_text_identify_submission_parses():
    task = Task("spec:reactor_fault", 0)
    sub = text.parse_submission(task, 'thinking... {"nominal": 0.7, "impurity": 0.3}')
    assert sub == {"nominal": 0.7, "impurity": 0.3}
    assert text.parse_action("<think>x</think> <done/>") == "done"


def test_rows_validate_and_rewards():
    task = Task("spec:dose_response#1", 0)
    validate_row(episode_row(task))
    row = predict_row(task, np.array([[10.0]]), np.array([1.0]))
    validate_row(row)
    assert predict_reward(row, "nonsense") == 0.0  # graded as the prior
    assert np.isfinite(predict_reward(row, "[" + ", ".join(["0.6"] * task.n_eval) + "]"))
    post = Posterior(task.env, np.random.default_rng(0), n=2000)
    w = design_warmstart_row(task, post, np.random.default_rng(1), (np.zeros((0, 1)), np.zeros(0)))
    validate_row(w)
    assert w["myopic"] is True
    best = int(np.argmax(w["eig"]))
    tag = "<observe>" + str(w["candidates"][best]) + "</observe>"
    assert design_warmstart_reward(w, tag) == pytest.approx(1.0)


def test_cli_list_and_describe(capsys):
    assert main(["list"]) == 0
    assert "reactor_fault" in capsys.readouterr().out
    assert main(["describe", "reactor_fault"]) == 0
    assert "Exact generative model" in capsys.readouterr().out
