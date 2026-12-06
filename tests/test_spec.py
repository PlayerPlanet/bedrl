"""Spec loading: validation, the safe interpreter, version 2 features."""

import numpy as np
import pytest
import yaml

from bedrl.expr import SpecError, compile_expr, parse_expr
from bedrl.spec import Spec, load_spec, resolve, spec_names

BASE_V2 = {
    "bedspec": 2,
    "name": "toy",
    "params": {"a": {"prior": "normal", "mean": 0.0, "sd": 1.0}},
    "design": {"x": {"low": -2, "high": 2}},
    "observation": {"family": "gaussian", "mean": "a * x", "sd": 0.5},
    "text": {"story": "A toy with {x}.", "outcome": "A reading."},
}


def v2(**over):
    d = {**BASE_V2, **over}
    return Spec(d)


@pytest.mark.parametrize(
    "src",
    [
        "__import__('os')",
        "a.real",
        "a[0]",
        "lambda: 1",
        "open('x')",
        "a if a else a",
        "1 < a < 2",
        "a == 1",
        "'s'",
        "True",
        "(a for a in x)",
    ],
)
def test_unsafe_expressions_are_rejected(src):
    with pytest.raises(SpecError):
        parse_expr(src, ["a", "x"])


def test_big_powers_are_float_not_bigint():
    assert np.isinf(compile_expr("9 ** 9 ** 9", [])({}))


def test_every_bundled_spec_loads():
    for n in spec_names():
        env = resolve(f"spec:{n}")
        assert env.describe() and env.model_card()


def test_v1_hashes_are_stable():
    # Pinned by the hackathon: rows generated then must still resolve.
    assert resolve("spec:dose_response").spec_hash == resolve("spec:dose_response#3").spec_hash
    with pytest.raises(KeyError):
        resolve("spec:dose_response@000000000000#1")


def test_v2_minimal_and_errors():
    env = v2().instance(None)
    assert env.target == "predict" and env.dim == 1
    with pytest.raises(SpecError, match="unknown top-level"):
        v2(bogus=1)
    with pytest.raises(SpecError, match="observation"):
        v2(observation={"family": "gaussian", "mean": "a * x"})
    with pytest.raises(SpecError, match="identify targets need hypotheses"):
        v2(target={"kind": "identify"})
    with pytest.raises(SpecError):
        v2(observation={"family": "bernoulli", "p": "a * x"})  # leaves [0, 1]


def test_v2_noise_expression_and_run_index():
    env = v2(
        derived={"m": "a * x * 0.9 ** run"},
        observation={"family": "gaussian", "mean": "m", "sd": "0.3 + 0.1 * abs(x)"},
    ).instance(None)
    assert env.uses_run
    th = np.array([[1.0]])
    x = np.array([[2.0]])
    assert env.mean(x, th, np.array([0]))[0, 0] == pytest.approx(2.0)
    assert env.mean(x, th, np.array([2]))[0, 0] == pytest.approx(2.0 * 0.81)
    assert env.noise_sd(x, th)[0, 0] == pytest.approx(0.5)


def test_v2_binned_submission_scores():
    from bedrl import policies
    from bedrl.task import Task

    spec = v2(target={"kind": "predict", "n_eval": 10, "submit": "binned", "edges": [-1, 0, 1]})
    env = spec.instance(None)
    assert env.submit_family == "binned"
    # Register it so Task can resolve it by name.
    from bedrl import spec as specmod

    specmod.resolve.cache_clear()
    specmod._load_named.cache_clear()
    old = specmod._load_named
    specmod._load_named = lambda name: spec if name == "toy" else old(name)
    try:
        task = Task("spec:toy", 0)
        ep = task.episode()
        g = ep.submit(policies.reference(ep), ppc=False)
        assert 0 < g["reward_raw"] < 2
        ep2 = Task("spec:toy", 0).episode()
        assert ep2.submit(policies.do_nothing(ep2), ppc=False)["reward_raw"] == 0.0
    finally:
        specmod._load_named = old
        specmod.resolve.cache_clear()


def test_hypothesis_priors_must_sum_to_one():
    d = yaml.safe_load(
        open(
            resolve("spec:sequential_probes").spec_name
            and __file__.replace("test_spec.py", "../src/bedrl/specs/sequential_probes.yaml")
        )
    )
    d["hypotheses"]["fault_a"]["prior"] = 0.3
    with pytest.raises(SpecError, match="sum to 1"):
        Spec(d)


def test_load_spec_checks_file_stem(tmp_path):
    p = tmp_path / "other.yaml"
    p.write_text(yaml.safe_dump(BASE_V2))
    with pytest.raises(SpecError, match="file stem"):
        load_spec(p)
