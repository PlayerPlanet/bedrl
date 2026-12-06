"""Training data (format version ``rows: 1``) and the text-protocol episode loop.

Row kinds:

  ``episode``   the opening prompt of a task. RL trainers roll it out with ``run_text_episode``
                and train on the terminal ``reward_raw``: design decisions are credited only
                through the whole trajectory, so nothing rewards greedy experiments.
  ``demo``      the reference policy's whole conversation (supervised warm-start).
  ``predict``   a history of experiments and the request for the final answer; reward =
                ``predict_reward`` (exact, from the task).
  ``design_warmstart``  OPT-IN, labelled myopic: one design choice among candidates, rewarded by
                ``eig / max(eig)``. This rewards the best single next experiment, which is not
                the best experiment over the budget; use it only for supervised warm-starting,
                never as an RL reward.

Every row carries ``env`` and ``seed``: ``Task(row["env"], row["seed"])`` rebuilds the task.
theta* is never written to a row. Seeds are visible, so anything deployed against an adversary
must salt its tasks.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import numpy as np

from . import text
from .inference import Posterior
from .task import Task

ROWS_VERSION = 1
KINDS = ("episode", "demo", "predict", "design_warmstart")


def _common(task: Task, kind: str) -> dict:
    env = task.env
    return {
        "rows_version": ROWS_VERSION, "protocol_version": text.PROTOCOL_VERSION,
        "kind": kind, "env": getattr(env, "name", task.env_name), "seed": task.seed,
        "target": task.target, "tier": "certified" if task.certified else "estimated",
    }  # fmt: skip


def run_text_episode(task: Task, chat: Callable[[list[dict]], str], model_card: bool = True,
                     max_turns: int | None = None) -> dict:  # fmt: skip
    """Play one episode through the text protocol. ``chat(messages) -> reply`` is any model.

    Returns the conversation and the grade. A reply without a valid tag or with an invalid
    design gets an error message and uses no budget; after ``max_turns`` replies the
    experiment phase ends.
    """
    ep = task.episode()
    msgs = [
        {"role": "system", "content": text.system_prompt(task, model_card)},
        {"role": "user", "content": "Begin. Run your first experiment."},
    ]
    turns = 0
    limit = max_turns or 3 * task.budget
    while ep.remaining and turns < limit:
        reply = chat(msgs)
        turns += 1
        msgs.append({"role": "assistant", "content": reply})
        act = text.parse_action(reply)
        if act == "done":
            break
        if act is None:
            msgs.append(
                {
                    "role": "user",
                    "content": "Reply with exactly one <observe>[...]</observe> tag or <done/>.",
                }
            )
            continue
        try:
            y = ep.observe(act)
        except (ValueError, RuntimeError) as e:
            msgs.append({"role": "user", "content": f"Invalid design: {e}. No budget was used."})
            continue
        msgs.append({"role": "user", "content": text.result_message(task, y, ep.remaining)})
    xq = ep.stop()
    msgs.append({"role": "user", "content": text.submit_message(task, xq)})
    reply = chat(msgs)
    msgs.append({"role": "assistant", "content": reply})
    sub = text.parse_submission(task, reply)
    if sub is None:
        from .task import prior_prediction

        grade = ep.submit(prior_prediction(task), ppc=False)
        grade = {**grade, "unparseable": True}
    else:
        grade = ep.submit(sub, ppc=False)
    return {"messages": msgs, "grade": grade}


def episode_row(task: Task, model_card: bool = True) -> dict:
    return {
        **_common(task, "episode"),
        "prompt": [
            {"role": "system", "content": text.system_prompt(task, model_card)},
            {"role": "user", "content": "Begin. Run your first experiment."},
        ],
    }


def _reference_chat(task: Task) -> Callable[[list[dict]], str]:
    post = Posterior(task.env, np.random.default_rng([task.seed, 1]), n=20_000)
    state = {"last": None}

    def chat(msgs):
        last = msgs[-1]["content"]
        if last.startswith("Result: ") and state["last"] is not None:
            post.update(state["last"], float(last.split()[1].rstrip(".")))
        if last.startswith("The experiment phase is over"):
            if task.target == "identify":
                return text.format_submission(task, {"q": post.weights()})
            return text.format_submission(task, post.predictive(task.eval_x))
        x = post.best_design()
        state["last"] = x
        return f"<observe>{json.dumps(text.fmt_design(x))}</observe>"

    return chat


def demo_row(task: Task, model_card: bool = True) -> dict:
    """The reference's conversation, for supervised warm-starting."""
    out = run_text_episode(task, _reference_chat(task), model_card)
    return {
        **_common(task, "demo"),
        "messages": out["messages"],
        "reward_raw": out["grade"]["reward_raw"],
    }


def predict_row(task: Task, xs: np.ndarray, ys: np.ndarray, model_card: bool = True) -> dict:
    msgs = [
        {"role": "system", "content": text.system_prompt(task, model_card)},
        {"role": "user", "content": "Begin. Run your first experiment."},
    ]
    for i, (x, y) in enumerate(zip(xs, ys)):
        msgs.append(
            {"role": "assistant", "content": f"<observe>{json.dumps(text.fmt_design(x))}</observe>"}
        )
        msgs.append({"role": "user", "content": text.result_message(task, y, task.budget - i - 1)})
    msgs.append({"role": "user", "content": text.submit_message(task, task.eval_x)})
    return {
        **_common(task, "predict"),
        "prompt": msgs,
        "xs": np.asarray(xs).tolist(),
        "ys": np.asarray(ys).tolist(),
    }


def predict_reward(row: dict, completion: str) -> float:
    """Exact, unclipped reward of a final answer given the row's history.

    An unparseable answer is graded as submitting the prior predictive (reward = minus the
    prices paid). A constant penalty would be gameable: an agent whose real answers score
    below the penalty would learn to emit garbage. The prior is an answer any agent can
    already give, so this adds no option.
    """
    task = Task(row["env"], row["seed"])
    ep = task.episode()
    ep.xs, ep.ys = [np.asarray(x, float) for x in row["xs"]], list(row["ys"])
    ep.prices = [
        task.env.price(np.asarray(x, float)) if hasattr(task.env, "price") else 0.0
        for x in row["xs"]
    ]
    from .task import prior_prediction

    sub = text.parse_submission(task, completion)
    try:
        return float(
            ep.submit(sub if sub is not None else prior_prediction(task), ppc=False)["reward_raw"]
        )
    except ValueError:
        return float(-sum(ep.prices))


def design_warmstart_row(task: Task, post: Posterior, rng: np.random.Generator, history,
                         n_candidates: int = 6, pool: int = 64) -> dict:  # fmt: skip
    """OPT-IN myopic warm-start row: choose one of a few candidate designs."""
    xs, ys = history
    pool_x = task.env.sample_designs(rng, pool)
    best = pool_x[int(np.argmax(post.eig(pool_x)))]
    cands = np.vstack([task.env.sample_designs(rng, n_candidates - 1), best[None]])
    cands = cands[rng.permutation(len(cands))]
    eig = post.eig(cands, k=1024)
    row = predict_row(task, xs, ys)
    row["prompt"][-1] = {
        "role": "user",
        "content": "Choose your next experiment from these candidates:\n"
        + "\n".join(f"{i + 1}: {json.dumps(text.fmt_design(c))}" for i, c in enumerate(cands))
        + "\nReply with exactly one <observe>[design]</observe> tag.",
    }
    return {
        **_common(task, "design_warmstart"), "myopic": True, "prompt": row["prompt"],
        "candidates": cands.tolist(), "eig": eig.tolist(),
        "xs": row["xs"], "ys": row["ys"],
    }  # fmt: skip


def design_warmstart_reward(row: dict, completion: str) -> float:
    """eig / max(eig) of the chosen candidate. MYOPIC: for supervised warm-starting only."""
    act = text.parse_action(completion)
    if not isinstance(act, list):
        return 0.0
    c = np.asarray(row["candidates"], float)
    a = np.asarray(act, float).reshape(-1)
    if a.shape != c.shape[1:]:
        return 0.0
    hit = np.where(np.all(np.isclose(c, a[None], rtol=1e-5, atol=1e-9), axis=1))[0]
    if not len(hit):
        return 0.0
    eig = np.maximum(np.asarray(row["eig"], float), 0.0)
    return float(eig[hit[0]] / max(eig.max(), 1e-12))


def validate_row(row: dict) -> None:
    for k in ("rows_version", "kind", "env", "seed", "target", "tier"):
        if k not in row:
            raise ValueError(f"row is missing {k!r}")
    if row["kind"] not in KINDS:
        raise ValueError(f"unknown kind {row['kind']!r}")
    if row["kind"] == "design_warmstart" and row.get("myopic") is not True:
        raise ValueError("design_warmstart rows must be labelled myopic")
    if "theta" in row:
        raise ValueError("rows must not contain theta")


__all__ = [
    "KINDS",
    "ROWS_VERSION",
    "demo_row",
    "design_warmstart_reward",
    "design_warmstart_row",
    "episode_row",
    "predict_reward",
    "predict_row",
    "run_text_episode",
    "validate_row",
]
