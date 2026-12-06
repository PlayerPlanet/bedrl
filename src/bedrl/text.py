"""The text protocol for tool-free LLM episodes (format version ``protocol: 1``).

experiment phase:  reasoning, then <observe>[...design...]</observe>, or <done/> to stop
submission phase:  a JSON value, nothing after it
    bernoulli: [p, p, ...]            gaussian: [[mean, sd], ...]
    poisson:   [rate, rate, ...]      binned:   [[p_bin0, p_bin1, ...], ...]
    identify:  {"hypothesis": probability, ...}
"""

from __future__ import annotations

import json
import re

import numpy as np

from .task import Task

PROTOCOL_VERSION = 1
OBS_RE = re.compile(r"<observe>\s*(\[.*?\])\s*</observe>", re.S)
DONE_RE = re.compile(r"<done\s*/>")
THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def fmt_design(x) -> list:
    """Designs as shown to the agent: 6 significant digits, integers without a decimal point."""
    return [
        int(v) if float(v).is_integer() and abs(v) < 1e9 else float(f"{v:.6g}")
        for v in np.asarray(x, float)
    ]


def submission_format(task: Task) -> str:
    env = task.env
    if task.target == "identify":
        return "a JSON object mapping each hypothesis name to its probability, e.g. " + json.dumps(
            {n: round(1 / len(env.hypothesis_names), 3) for n in env.hypothesis_names}
        )
    fam = getattr(env, "submit_family", env.family)
    return {
        "bernoulli": "a JSON list of probabilities that the outcome is 1, one per design",
        "gaussian": "a JSON list of [mean, sd] pairs for the measured value, one per design",
        "poisson": "a JSON list of expected counts (Poisson rates), one per design",
        "binned": "a JSON list with, per design, the probabilities of the bins "
        + f"(edges {fmt_design(getattr(env, 'bin_edges', []))}, so {len(getattr(env, 'bin_edges', [])) + 1} bins)",
    }[fam]


def system_prompt(task: Task, model_card: bool = True) -> str:
    env = task.env
    card = f"{env.model_card()}\n\n" if model_card else ""
    example = fmt_design(env.sample_designs(np.random.default_rng(0), 1)[0])
    goal = (
        "you will then report how probable each hypothesis is"
        if task.target == "identify"
        else "you will then be asked to predict outcomes for new designs you have not seen"
    )
    price = ""
    if getattr(env, "price", None) and (env.price_src or env._price_const > 0):
        what = env.price_src or f"{env._price_const:g}"
        price = (
            f"Each experiment costs {what} (in units of the final score, where 1 is the average "
            "value of knowing the truth), so stop when another experiment is not worth its "
            "price.\n\n"
        )
    return (
        f"You are a scientist running experiments on an unknown system.\n\n{env.describe()}\n\n"
        f"{card}"
        f"You may run at most {task.budget} experiments. Choose each one to learn as much as "
        f"possible; {goal}. Your answer is scored by how much probability it assigns to what is "
        "actually true, so be calibrated: confident where the evidence supports it, uncertain "
        f"where it does not.\n\n{price}"
        "To run an experiment, reply with your reasoning followed by exactly one tag, e.g. "
        f"<observe>{json.dumps(example)}</observe>. To stop experimenting early, reply <done/>.\n"
        f"When asked for your answer, reply with {submission_format(task)}, and nothing after it."
    )


def result_message(task: Task, y: float, remaining: int) -> str:
    res = f"{int(y)}" if task.env.family in ("bernoulli", "poisson") else f"{y:g}"
    return f"Result: {res}. Experiments remaining: {remaining}."


def submit_message(task: Task, eval_x: np.ndarray) -> str:
    if task.target == "identify":
        return (
            "The experiment phase is over. Report your probabilities now, as the JSON object only."
        )
    designs = json.dumps([fmt_design(x) for x in eval_x])
    return (
        f"The experiment phase is over. Predict for these {len(eval_x)} designs, in order: "
        f"{designs}\nAnswer with the JSON list only."
    )


def parse_action(text: str):
    """'done', a design list, or None."""
    text = THINK_RE.sub("", text)
    m = list(OBS_RE.finditer(text))
    if m:
        try:
            return json.loads(m[-1].group(1))
        except json.JSONDecodeError:
            return None
    return "done" if DONE_RE.search(text) else None


def parse_submission(task: Task, text: str) -> dict | None:
    """The submission in a reply, in the form Episode.submit accepts, or None."""
    env, n = task.env, task.n_eval
    text = THINK_RE.sub("", text)
    if task.target == "identify":
        for m in reversed(list(re.finditer(r"\{[\s\S]*?\}", text))):
            try:
                d = json.loads(m.group(0))
            except json.JSONDecodeError:
                continue
            if isinstance(d, dict) and d and set(d) <= set(env.hypothesis_names):
                return d
        return None
    fam = getattr(env, "submit_family", env.family)
    for m in reversed(list(re.finditer(r"\[[\s\S]*\]", text))):
        try:
            a = np.asarray(json.loads(m.group(0)), dtype=float)
        except (json.JSONDecodeError, ValueError, TypeError):
            continue
        if fam == "bernoulli" and a.shape == (n,) and np.all((a >= 0) & (a <= 1)):
            return {"p": a}
        if fam == "gaussian" and a.shape == (n, 2) and np.all(a[:, 1] > 0):
            return {"mean": a[:, 0], "sd": a[:, 1]}
        if fam == "poisson" and a.shape == (n,) and np.all(a >= 0):
            return {"rate": a}
        if fam == "binned" and a.shape == (n, len(env.bin_edges) + 1) and np.all(a >= 0):
            return {"probs": a}
    return None


def format_submission(task: Task, pred: dict) -> str:
    if task.target == "identify":
        return json.dumps(
            {n: round(float(v), 4) for n, v in zip(task.env.hypothesis_names, pred["q"])}
        )
    if "p" in pred:
        return json.dumps(np.round(pred["p"], 3).tolist())
    if "rate" in pred:
        return json.dumps(np.round(pred["rate"], 3).tolist())
    if "probs" in pred:
        return json.dumps(np.round(pred["probs"], 4).tolist())
    return json.dumps(np.round(np.stack([pred["mean"], pred["sd"]], 1), 3).tolist())


__all__ = [
    "PROTOCOL_VERSION",
    "fmt_design",
    "format_submission",
    "parse_action",
    "parse_submission",
    "result_message",
    "submission_format",
    "submit_message",
    "system_prompt",
]
