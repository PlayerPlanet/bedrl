"""Declarative task specs: a YAML file -> an environment.

Version 1 (the 3-Sigma hackathon syntax) names parameters with priors, design variables with
ranges and one model expression (`p` for bernoulli, `mean` for gaussian). Version 2
(`bedspec: 2`) adds named hypotheses, fixed parameters, derived sub-expressions, the experiment
index `run`, Poisson outcomes, a noise sd that may be an expression, a price per experiment, a
target (`predict` or `identify`) and binned submissions. See docs/SPEC.md.

Environment names understood by `resolve`:

    spec:NAME            the base instance (no randomisation, canonical names and units)
    spec:NAME#K          randomised instance K (prior hyper-parameters and surface form)
    spec:NAME@HASH#K     same, but fails loudly if the spec file no longer has that hash

(spec name, spec content hash, instance number) fully determines the instance. Version 1 files
keep their hashes and instance draws from the hackathon code bit for bit.

Internally a continuous parameter is stored as z, with the natural value v = exp(z) for
`loguniform` and `lognormal` priors and v = z otherwise. In a hypothesis spec the internal
parameter is the hypothesis index.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from functools import cache, lru_cache
from pathlib import Path

import numpy as np

from . import families
from .expr import RESERVED, SpecError, compile_expr, parse_expr, render_expr

LOG2PI = float(np.log(2 * np.pi))
_BUNDLED = Path(__file__).resolve().parent / "specs"
SPEC_PATH = [Path(p) for p in os.environ.get("BEDRL_SPEC_PATH", "").split(os.pathsep) if p] + [
    _BUNDLED
]

PRIORS = {  # prior: (required keys, optional keys)
    "normal": ({"mean", "sd"}, {"min", "max"}),
    "lognormal": ({"mu", "sigma"}, set()),
    "uniform": ({"low", "high"}, set()),
    "loguniform": ({"low", "high"}, set()),
    "halfnormal": ({"sd"}, set()),
}
LOG_PRIORS = {"lognormal", "loguniform"}
TOP_KEYS = {
    "name", "family", "params", "design", "constraints", "model", "noise", "budget", "n_eval",
    "text", "randomize",
}  # fmt: skip
TOP_KEYS_V2 = {
    "bedspec", "name", "params", "hypotheses", "derived", "design", "constraints", "observation",
    "protocol", "target", "text", "randomize",
}  # fmt: skip
FAMILY_KEY = {"bernoulli": "p", "gaussian": "mean", "poisson": "rate"}
IDENT = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
NAME_RE = re.compile(r"^spec:([a-z0-9_]+)(?:@([0-9a-f]{12}))?(?:#(\d+))?$")
SD_CLIP = families.SD_CLIP  # the grader clips submitted gaussian sds to this range
RESERVED_V2 = RESERVED | {"run"}
_RUN = re.compile(r"(?<![A-Za-z0-9_])run(?![A-Za-z0-9_])")


def _num(v, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
        raise SpecError(f"{where}: expected a finite number, got {v!r}")
    return float(v)


def _check_prior(pname: str, p: dict) -> None:
    if isinstance(p, dict) and p.get("prior") == "fixed":
        if set(p) != {"prior", "value"}:
            raise SpecError(f"params.{pname}: fixed needs exactly 'value'")
        _num(p["value"], f"params.{pname}.value")
        return
    if not isinstance(p, dict) or p.get("prior") not in PRIORS:
        raise SpecError(f"params.{pname}: 'prior' must be one of {sorted(PRIORS)}")
    req, opt = PRIORS[p["prior"]]
    keys = set(p) - {"prior"}
    if not req <= keys or keys - req - opt:
        raise SpecError(
            f"params.{pname}: {p['prior']} needs {sorted(req)}"
            f"{' and optionally ' + str(sorted(opt)) if opt else ''}, got {sorted(keys)}"
        )
    v = {k: _num(p[k], f"params.{pname}.{k}") for k in keys}
    kind = p["prior"]
    if kind in ("normal", "halfnormal") and v["sd"] <= 0:
        raise SpecError(f"params.{pname}: sd must be > 0")
    if kind == "lognormal" and v["sigma"] <= 0:
        raise SpecError(f"params.{pname}: sigma must be > 0")
    if kind in ("uniform", "loguniform") and not v["low"] < v["high"]:
        raise SpecError(f"params.{pname}: need low < high")
    if kind == "loguniform" and v["low"] <= 0:
        raise SpecError(f"params.{pname}: loguniform needs low > 0")
    if kind == "normal":
        lo, hi = v.get("min", -np.inf), v.get("max", np.inf)
        if not lo < hi:
            raise SpecError(f"params.{pname}: need min < max")
        if (lo - v["mean"]) / v["sd"] > 3 or (v["mean"] - hi) / v["sd"] > 3:
            raise SpecError(f"params.{pname}: truncation leaves < 0.2% of the normal's mass")


def _range(v, where: str) -> tuple[float, float]:
    if not isinstance(v, list) or len(v) != 2:
        raise SpecError(f"{where}: expected [low, high]")
    lo, hi = _num(v[0], where), _num(v[1], where)
    if not lo <= hi:
        raise SpecError(f"{where}: need low <= high")
    return lo, hi


def _check_names(names: list, reserved: set) -> None:
    for n in names:
        if not IDENT.match(str(n)) or n in reserved:
            raise SpecError(
                f"{n!r} is not a usable variable name (identifier, not one of {sorted(reserved)})"
            )
    if len(set(names)) != len(names):
        raise SpecError("parameter, derived and design names must be distinct")


def _check_design(d: dict) -> None:
    for xname, x in d["design"].items():
        if (
            not isinstance(x, dict)
            or set(x) - {"low", "high", "scale", "integer"}
            or not {"low", "high"} <= set(x)
        ):
            raise SpecError(f"design.{xname}: needs low, high and optionally scale, integer")
        lo, hi = _num(x["low"], f"design.{xname}.low"), _num(x["high"], f"design.{xname}.high")
        if not lo < hi:
            raise SpecError(f"design.{xname}: need low < high")
        if x.get("scale", "linear") not in ("linear", "log"):
            raise SpecError(f"design.{xname}: scale must be linear or log")
        if x.get("scale") == "log" and lo <= 0:
            raise SpecError(f"design.{xname}: log scale needs low > 0")
        if x.get("integer") and (lo != int(lo) or hi != int(hi) or x.get("scale") == "log"):
            raise SpecError(f"design.{xname}: integer designs need integer bounds and linear scale")


def _check_text(d: dict, names: list, family: str) -> None:
    t = d["text"]
    if (
        not isinstance(t, dict)
        or set(t) - {"story", "outcome", "names", "units"}
        or not {"story", "outcome"} <= set(t)
    ):
        raise SpecError("text needs story and outcome, and optionally names, units")
    for var, alts in (t.get("names") or {}).items():
        if var not in names:
            raise SpecError(f"text.names.{var}: not a parameter or design variable")
        if (
            not isinstance(alts, list)
            or not alts
            or any(not IDENT.match(str(a)) or a in RESERVED for a in alts)
        ):
            raise SpecError(f"text.names.{var}: must be a list of identifiers")
    for var, units in (t.get("units") or {}).items():
        if var != "y" and var not in d["design"]:
            raise SpecError(
                f"text.units.{var}: units apply to design variables and to the outcome 'y'"
            )
        if var == "y" and family != "gaussian":
            raise SpecError("text.units.y: only gaussian outcomes have units")
        if (
            not isinstance(units, dict)
            or not units
            or any(_num(f, f"text.units.{var}") <= 0 for f in units.values())
        ):
            raise SpecError(f"text.units.{var}: must map unit name -> positive factor")
        if var != "y" and d["design"][var].get("integer") and any(f != 1 for f in units.values()):
            raise SpecError(f"text.units.{var}: integer designs cannot be rescaled")
    for m in re.finditer(r"\{(\w+)(\.unit)?\}", t["story"] + " " + t["outcome"]):
        var, unit = m.group(1), m.group(2)
        if unit and var not in (t.get("units") or {}):
            raise SpecError(f"text: {{{var}.unit}} used but text.units.{var} is not defined")
        if not unit and var not in names:
            raise SpecError(f"text: placeholder {{{var}}} is not a parameter or design variable")


def _check_randomize(d: dict, family: str, noise_numeric: bool) -> None:
    r = d.get("randomize") or {}
    if set(r) - {"priors", "noise", "surface"}:
        raise SpecError("randomize supports: priors, noise, surface")
    for path, rng_ in (r.get("priors") or {}).items():
        pname, _, field = str(path).partition(".")
        if pname not in d["params"] or field not in d["params"][pname] or field == "prior":
            raise SpecError(f"randomize.priors.{path}: must be <param>.<existing prior field>")
        _range(rng_, f"randomize.priors.{path}")
    if "noise" in r:
        if family != "gaussian" or set(r["noise"]) != {"sd"} or not noise_numeric:
            raise SpecError(
                "randomize.noise supports only {sd: [low, high]} on gaussian specs with a numeric sd"
            )
        _range(r["noise"]["sd"], "randomize.noise.sd")
    if set(r.get("surface") or []) - {"names", "units"}:
        raise SpecError("randomize.surface entries must be 'names' and/or 'units'")


def _check_v1(d: dict) -> None:
    if not isinstance(d, dict):
        raise SpecError("spec must be a mapping")
    if set(d) - TOP_KEYS:
        raise SpecError(f"unknown top-level keys: {sorted(set(d) - TOP_KEYS)}")
    for k in ("name", "family", "params", "design", "model", "text"):
        if k not in d:
            raise SpecError(f"missing required key {k!r}")
    if not re.fullmatch(r"[a-z0-9_]+", str(d["name"])):
        raise SpecError("name must match [a-z0-9_]+")
    if d["family"] not in ("bernoulli", "gaussian"):
        raise SpecError("family must be 'bernoulli' or 'gaussian'")
    if not isinstance(d["params"], dict) or not d["params"]:
        raise SpecError("params must be a non-empty mapping")
    if not isinstance(d["design"], dict) or not d["design"]:
        raise SpecError("design must be a non-empty mapping")
    names = list(d["params"]) + list(d["design"])
    _check_names(names, RESERVED)
    for pname, p in d["params"].items():
        if isinstance(p, dict) and p.get("prior") == "fixed":
            raise SpecError(f"params.{pname}: fixed parameters need bedspec: 2")
        _check_prior(pname, p)
    _check_design(d)
    key = FAMILY_KEY[d["family"]]
    if not isinstance(d["model"], dict) or set(d["model"]) != {key}:
        raise SpecError(f"model must have exactly the key {key!r} for family {d['family']}")
    parse_expr(d["model"][key], names)
    for c in d.get("constraints", []) or []:
        tree = parse_expr(c, list(d["design"]))
        if type(tree).__name__ != "Compare":
            raise SpecError(f"constraint {c!r} must be a comparison between design expressions")
    if d["family"] == "gaussian":
        if (
            not isinstance(d.get("noise"), dict)
            or set(d["noise"]) != {"sd"}
            or _num(d["noise"]["sd"], "noise.sd") <= 0
        ):
            raise SpecError("gaussian specs need noise: {sd: <positive number>}")
    elif "noise" in d:
        raise SpecError("noise is only meaningful for the gaussian family")
    for k in ("budget", "n_eval"):
        if k in d and (isinstance(d[k], bool) or not isinstance(d[k], int) or not 1 <= d[k] <= 200):
            raise SpecError(f"{k} must be an integer in 1..200")
    _check_text(d, names, d["family"])
    _check_randomize(d, d["family"], True)


def _v2_to_internal(d: dict) -> dict:
    """Validate a bedspec 2 mapping and return the internal form shared with version 1."""
    if not isinstance(d, dict):
        raise SpecError("spec must be a mapping")
    if set(d) - TOP_KEYS_V2:
        raise SpecError(f"unknown top-level keys: {sorted(set(d) - TOP_KEYS_V2)}")
    for k in ("name", "design", "observation", "text"):
        if k not in d:
            raise SpecError(f"missing required key {k!r}")
    if not re.fullmatch(r"[a-z0-9_]+", str(d["name"])):
        raise SpecError("name must match [a-z0-9_]+")
    params = d.get("params") or {}
    if not isinstance(params, dict):
        raise SpecError("params must be a mapping")
    for pname, p in params.items():
        _check_prior(pname, p)
    hyps = d.get("hypotheses")
    if hyps is not None:
        if not isinstance(hyps, dict) or len(hyps) < 2:
            raise SpecError("hypotheses must map at least two names to {prior, set, description}")
        for hname, h in hyps.items():
            if not IDENT.match(str(hname)):
                raise SpecError(f"hypotheses.{hname}: names must be identifiers")
            if (
                not isinstance(h, dict)
                or set(h) - {"prior", "set", "description"}
                or "prior" not in h
            ):
                raise SpecError(f"hypotheses.{hname}: needs prior and optionally set, description")
            if _num(h["prior"], f"hypotheses.{hname}.prior") <= 0:
                raise SpecError(f"hypotheses.{hname}.prior must be > 0")
            for pname, v in (h.get("set") or {}).items():
                if pname not in params:
                    raise SpecError(f"hypotheses.{hname}.set.{pname}: not a parameter")
                _num(v, f"hypotheses.{hname}.set.{pname}")
        total = sum(float(h["prior"]) for h in hyps.values())
        if abs(total - 1) > 1e-9:
            raise SpecError(f"hypothesis priors must sum to 1 (got {total:.12g})")
        free = [p for p, v in params.items() if v.get("prior") != "fixed"]
        if free:
            raise SpecError(
                f"hypothesis specs need every parameter fixed (set per hypothesis); "
                f"{free} have priors. Mixed discrete and continuous states are not supported yet."
            )
    elif not any(v.get("prior") != "fixed" for v in params.values()):
        raise SpecError("a spec needs hypotheses or at least one parameter with a prior")
    if not isinstance(d["design"], dict) or not d["design"]:
        raise SpecError("design must be a non-empty mapping")
    derived = d.get("derived") or {}
    if not isinstance(derived, dict):
        raise SpecError("derived must map names to expressions")
    names = list(params) + list(derived) + list(d["design"])
    _check_names(names, RESERVED_V2)
    _check_design(d)
    seen = list(params) + list(d["design"]) + ["run"]
    for dname, src in derived.items():
        parse_expr(src, seen)
        seen.append(dname)
    obs = d["observation"]
    if not isinstance(obs, dict) or obs.get("family") not in FAMILY_KEY:
        raise SpecError(f"observation.family must be one of {sorted(FAMILY_KEY)}")
    fam = obs["family"]
    key = FAMILY_KEY[fam]
    allowed = {"family", key} | ({"sd"} if fam == "gaussian" else set())
    if set(obs) != allowed:
        raise SpecError(f"observation for {fam} needs exactly {sorted(allowed)}")
    parse_expr(obs[key], seen)
    sd_numeric = True
    if fam == "gaussian":
        if isinstance(obs["sd"], str):
            parse_expr(obs["sd"], seen)
            sd_numeric = False
        elif _num(obs["sd"], "observation.sd") <= 0:
            raise SpecError("observation.sd must be > 0")
    for c in d.get("constraints", []) or []:
        tree = parse_expr(c, list(d["design"]))
        if type(tree).__name__ != "Compare":
            raise SpecError(f"constraint {c!r} must be a comparison between design expressions")
    prot = d.get("protocol") or {}
    if set(prot) - {"budget", "price"}:
        raise SpecError("protocol supports: budget, price")
    budget = prot.get("budget", 10)
    if isinstance(budget, bool) or not isinstance(budget, int) or not 1 <= budget <= 200:
        raise SpecError("protocol.budget must be an integer in 1..200")
    price = prot.get("price", 0.0)
    if isinstance(price, str):
        parse_expr(price, list(d["design"]))
    elif _num(price, "protocol.price") < 0:
        raise SpecError("protocol.price must be >= 0")
    tgt = d.get("target") or {"kind": "identify" if hyps else "predict"}
    if not isinstance(tgt, dict) or tgt.get("kind") not in ("predict", "identify"):
        raise SpecError("target.kind must be predict or identify (decide is not built yet)")
    if tgt["kind"] == "identify":
        if hyps is None:
            raise SpecError("identify targets need hypotheses")
        if set(tgt) - {"kind"}:
            raise SpecError("identify targets take no other keys")
    else:
        if set(tgt) - {"kind", "n_eval", "submit", "edges"}:
            raise SpecError("predict targets support: n_eval, submit, edges")
        n_eval = tgt.get("n_eval", 30)
        if isinstance(n_eval, bool) or not isinstance(n_eval, int) or not 1 <= n_eval <= 200:
            raise SpecError("target.n_eval must be an integer in 1..200")
        if tgt.get("submit", fam) not in (fam, "binned"):
            raise SpecError(f"target.submit must be {fam!r} or 'binned'")
        if tgt.get("submit") == "binned":
            if fam == "bernoulli":
                raise SpecError("binned submissions need a gaussian or poisson outcome")
            e = tgt.get("edges")
            if not isinstance(e, list) or len(e) < 1:
                raise SpecError("binned submissions need edges: [e1, e2, ...] (increasing)")
            ev = [_num(v, "target.edges") for v in e]
            if any(b <= a for a, b in zip(ev, ev[1:])):
                raise SpecError("target.edges must be strictly increasing")
        elif "edges" in tgt:
            raise SpecError("target.edges only applies to submit: binned")
    _check_text(d, names, fam)
    _check_randomize(d, fam, sd_numeric)
    model = {key: obs[key]}
    out = {
        "name": d["name"], "family": fam, "params": params, "design": d["design"],
        "constraints": d.get("constraints") or [], "model": model, "text": d["text"],
        "randomize": d.get("randomize") or {}, "budget": budget,
        "n_eval": tgt.get("n_eval", 30) if tgt["kind"] == "predict" else 0,
        "derived": derived, "hypotheses": hyps, "price": price, "target": tgt,
    }  # fmt: skip
    if fam == "gaussian":
        out["noise"] = {"sd": obs["sd"]}
    return out


class Spec:
    """A validated spec file. `instance(k)` builds the environment for instance k."""

    def __init__(self, d: dict):
        self.version = d.get("bedspec", 1) if isinstance(d, dict) else 1
        if self.version == 2:
            self.d = _v2_to_internal(d)
        elif self.version == 1:
            if isinstance(d, dict) and "bedspec" in d:
                raise SpecError("version 1 specs have no bedspec key; use bedspec: 2")
            _check_v1(d)
            self.d = d
        else:
            raise SpecError(f"unknown bedspec version {self.version!r}")
        self.raw = d
        self.name = d["name"]
        self.hash = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]
        # Check the extremes of every randomised range, not just the base instance.
        self.instance(None)
        for corner in ("low", "high"):
            SpecEnv(self, None, _corner=corner)

    def instance(self, k: int | None) -> SpecEnv:
        return SpecEnv(self, k)

    def env_name(self, k: int | None) -> str:
        return f"spec:{self.name}@{self.hash}" + ("" if k is None else f"#{k}")


def load_spec(path) -> Spec:
    import yaml

    path = Path(path)
    try:
        d = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise SpecError(f"{path}: invalid YAML: {e}") from None
    try:
        spec = Spec(d)
    except SpecError as e:
        raise SpecError(f"{path}: {e}") from None
    if spec.name != path.stem:
        raise SpecError(f"{path}: name {spec.name!r} must equal the file stem")
    return spec


def _find(name: str) -> Path:
    for d in SPEC_PATH:
        p = d / f"{name}.yaml"
        if p.exists():
            return p
    raise KeyError(f"no spec file {name}.yaml in {[str(d) for d in SPEC_PATH]}")


@cache
def _load_named(name: str) -> Spec:
    return load_spec(_find(name))


@lru_cache(maxsize=4096)
def resolve(env_name: str) -> SpecEnv:
    """'spec:NAME[@HASH][#K]' -> environment (cached)."""
    m = NAME_RE.match(env_name)
    if not m:
        raise KeyError(f"bad spec environment name {env_name!r} (want spec:NAME[@HASH][#K])")
    spec = _load_named(m.group(1))
    if m.group(2) and m.group(2) != spec.hash:
        raise KeyError(
            f"{env_name}: spec file now has hash {spec.hash}; the instance is not reproducible"
        )
    return spec.instance(None if m.group(3) is None else int(m.group(3)))


def spec_names() -> list[str]:
    seen: dict[str, None] = {}
    for d in SPEC_PATH:
        for p in sorted(d.glob("*.yaml")):
            seen.setdefault(p.stem, None)
    return sorted(seen)


# ---- the environment ----------------------------------------------------------------


def _g(v: float) -> str:
    s = f"{v:.4g}"
    if "e" in s:  # plain decimals in text shown to agents: 12000, not 1.2e+04
        s = f"{float(s):.12f}".rstrip("0").rstrip(".")
    return s


def _sig(a: np.ndarray, digits: int = 4) -> np.ndarray:
    """Round to significant digits, so the text shown to an agent is exactly the design used."""
    a = np.asarray(a, dtype=float)
    out = np.zeros_like(a)
    nz = a != 0
    mag = np.floor(np.log10(np.abs(a[nz])))
    f = 10.0 ** (digits - 1 - mag)
    out[nz] = np.round(a[nz] * f) / f
    return out


class SpecEnv:
    """One instance of a spec."""

    def __init__(self, spec: Spec, instance: int | None, _corner: str | None = None):
        d = copy.deepcopy(spec.d)
        self.spec, self.instance = spec, instance
        self.spec_name, self.spec_hash = spec.name, spec.hash
        self.version = spec.version
        self.name = spec.env_name(instance)
        self.family = d["family"]
        self.budget, self.n_eval = d.get("budget", 10), d.get("n_eval", 30)
        tgt = d.get("target") or {"kind": "predict"}
        self.target = tgt["kind"]
        if tgt.get("submit") == "binned":
            self.submit_family = "binned"
            self.bin_edges = np.array([float(e) for e in tgt["edges"]])
        r = d.get("randomize") or {}
        surface = set(r.get("surface") or [])
        t = d["text"]
        rng = None
        if instance is not None:
            seed = hashlib.sha256(f"{spec.name}:{spec.hash}:{instance}".encode()).digest()
            rng = np.random.default_rng(
                [int.from_bytes(seed[i : i + 4], "little") for i in range(0, 16, 4)]
            )

        def draw(lo_hi, where):
            lo, hi = _range(lo_hi, where)
            if _corner:
                return lo if _corner == "low" else hi
            return float(_sig(rng.uniform(lo, hi)))

        # 1. hyper-parameters (drawn in sorted-key order so the instance is well defined)
        if rng is not None or _corner:
            for path in sorted(r.get("priors") or {}):
                pname, _, field = path.partition(".")
                d["params"][pname][field] = draw(r["priors"][path], path)
            if "noise" in r:
                d["noise"]["sd"] = draw(r["noise"]["sd"], "noise.sd")
        for pname, p in d["params"].items():
            try:
                _check_prior(pname, p)
            except SpecError as e:
                where = "corner " + _corner if _corner else instance
                raise SpecError(f"after randomisation ({where}): {e}") from None

        # 2. surface form: display names and units
        derived = d.get("derived") or {}
        variables = list(d["params"]) + list(d["design"])
        self.display = {v: v for v in variables}
        self.unit = {
            v: (next(iter(u)), float(next(iter(u.values()))))
            for v, u in (t.get("units") or {}).items()
        }
        if rng is not None:
            if "names" in surface:
                for v in sorted(t.get("names") or {}):
                    alts = t["names"][v]
                    self.display[v] = str(alts[int(rng.integers(len(alts)))])
            if "units" in surface:
                for v in sorted(t.get("units") or {}):
                    names = list(t["units"][v])
                    u = names[int(rng.integers(len(names)))]
                    self.unit[v] = (u, float(t["units"][v][u]))
        if _corner and "units" in surface:
            pick = min if _corner == "low" else max
            for v, u in (t.get("units") or {}).items():
                name = pick(u, key=lambda k, u=u: u[k])
                self.unit[v] = (name, float(u[name]))
        if len(set(self.display.values())) != len(variables):
            raise SpecError(f"instance {instance}: display names collide: {self.display}")
        for dn in derived:
            self.display[dn] = dn

        # 3. parameters
        allp = d["params"]
        self.fixed = {n: float(p["value"]) for n, p in allp.items() if p.get("prior") == "fixed"}
        self.param_names = [n for n in allp if n not in self.fixed]
        self.priors = [dict(allp[n]) for n in self.param_names]
        hyps = d.get("hypotheses")
        self.finite = hyps is not None
        if self.finite:
            self.hypothesis_names = list(hyps)
            self.hypothesis_prior = np.array([float(h["prior"]) for h in hyps.values()])
            self.hypothesis_text = [h.get("description", "") for h in hyps.values()]
            self._table = {
                n: np.array([float((h.get("set") or {}).get(n, v)) for h in hyps.values()])
                for n, v in self.fixed.items()
            }
            self.dim = 1
        else:
            self.dim = len(self.param_names)

        # 4. designs (bounds in DISPLAY units; internal value = display / factor)
        self.design_names = list(d["design"])
        self.design_dim = len(self.design_names)
        self.xfactor = np.array([self.unit.get(v, ("", 1.0))[1] for v in self.design_names])
        self.xlog = np.array([x.get("scale", "linear") == "log" for x in d["design"].values()])
        self.xint = np.array([bool(x.get("integer")) for x in d["design"].values()])
        self.xlow = np.array([float(x["low"]) for x in d["design"].values()]) * self.xfactor
        self.xhigh = np.array([float(x["high"]) for x in d["design"].values()]) * self.xfactor
        self.constraint_src = list(d.get("constraints") or [])
        self._constraints = [compile_expr(c, self.design_names) for c in self.constraint_src]
        self.design_grid = self._integer_grid()

        # 5. model
        self.expr_key = FAMILY_KEY[self.family]
        self.expr_src = d["model"][self.expr_key]
        base = list(d["params"]) + list(d["design"]) + (["run"] if self.version == 2 else [])
        self.derived_src = dict(derived)
        self._derived = []
        names = list(base)
        for dn, src in derived.items():
            self._derived.append((dn, compile_expr(src, names)))
            names.append(dn)
        self._fn = compile_expr(self.expr_src, names)
        self.uses_run = self.version == 2 and any(
            _RUN.search(src) for src in [self.expr_src, *derived.values()]
        )
        self.yfactor = self.unit.get("y", ("", 1.0))[1]
        if self.family == "gaussian":
            sd = d["noise"]["sd"]
            if isinstance(sd, str):
                self.sd_src = sd
                self._sd_fn = compile_expr(sd, names)
                self.uses_run = self.uses_run or bool(_RUN.search(sd))
                self.noise_sd = self._noise_sd
                self.sigma = None
            else:
                self.sigma = float(sd) * self.yfactor
        price = d.get("price", 0.0)
        self.price_src = price if isinstance(price, str) else None
        self._price_fn = compile_expr(price, self.design_names) if isinstance(price, str) else None
        self._price_const = 0.0 if isinstance(price, str) else float(price)
        self._story, self._outcome = t["story"], t["outcome"]
        self._selfcheck()

    # ---- priors ----------------------------------------------------------------

    def sample_prior(self, rng: np.random.Generator, n: int) -> np.ndarray:
        if self.finite:
            return rng.choice(len(self.hypothesis_prior), n, p=self.hypothesis_prior)[
                :, None
            ].astype(float)
        cols = []
        for p in self.priors:
            k = p["prior"]
            if k == "normal":
                lo, hi = p.get("min", -np.inf), p.get("max", np.inf)
                z = rng.normal(p["mean"], p["sd"], n)
                bad = (z < lo) | (z > hi)
                while bad.any():
                    z[bad] = rng.normal(p["mean"], p["sd"], int(bad.sum()))
                    bad = (z < lo) | (z > hi)
            elif k == "lognormal":
                z = rng.normal(p["mu"], p["sigma"], n)
            elif k == "uniform":
                z = rng.uniform(p["low"], p["high"], n)
            elif k == "loguniform":
                z = rng.uniform(np.log(p["low"]), np.log(p["high"]), n)
            else:  # halfnormal
                z = np.abs(rng.normal(0.0, p["sd"], n))
            cols.append(z)
        return np.stack(cols, axis=1)

    def support(self) -> np.ndarray:
        """All hypotheses (finite specs only), as internal parameter rows."""
        return np.arange(len(self.hypothesis_prior), dtype=float)[:, None]

    def log_prior(self, theta: np.ndarray) -> np.ndarray:
        """Log prior density of the internal coordinates (unnormalised for continuous ones)."""
        if self.finite:
            return np.log(self.hypothesis_prior[np.asarray(theta[:, 0], int)])
        lp = np.zeros(len(theta))
        for j, p in enumerate(self.priors):
            z, k = theta[:, j], p["prior"]
            if k == "normal":
                ok = (z >= p.get("min", -np.inf)) & (z <= p.get("max", np.inf))
                lp += np.where(ok, -0.5 * ((z - p["mean"]) / p["sd"]) ** 2, -np.inf)
            elif k == "lognormal":
                lp += -0.5 * ((z - p["mu"]) / p["sigma"]) ** 2
            elif k == "uniform":
                lp += np.where((z >= p["low"]) & (z <= p["high"]), 0.0, -np.inf)
            elif k == "loguniform":
                lp += np.where((z >= np.log(p["low"])) & (z <= np.log(p["high"])), 0.0, -np.inf)
            else:
                lp += np.where(z > 0, -0.5 * (z / p["sd"]) ** 2, -np.inf)
        return lp

    def natural(self, theta: np.ndarray) -> dict:
        """Internal coordinates -> {parameter name: natural value}."""
        theta = np.atleast_2d(theta)
        if self.finite:
            idx = np.asarray(theta[:, 0], int)
            return {n: col[idx] for n, col in self._table.items()}
        out = {
            n: (np.exp(theta[:, j]) if p["prior"] in LOG_PRIORS else theta[:, j])
            for j, (n, p) in enumerate(zip(self.param_names, self.priors))
        }
        for n, v in self.fixed.items():
            out[n] = np.full(len(theta), v)
        return out

    def hypothesis_of(self, theta: np.ndarray) -> int:
        return int(np.asarray(theta).reshape(-1)[0])

    # ---- designs ---------------------------------------------------------------

    def _integer_grid(self) -> np.ndarray | None:
        if not self.xint.all():
            return None
        sizes = (self.xhigh - self.xlow + 1).astype(int)
        if np.prod(sizes) > 4096:
            return None
        axes = [
            np.arange(int(lo), int(hi) + 1, dtype=float) for lo, hi in zip(self.xlow, self.xhigh)
        ]
        g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, self.design_dim)
        return g[self._constraints_ok(g)]

    def _constraints_ok(self, x: np.ndarray) -> np.ndarray:
        ok = np.ones(len(x), dtype=bool)
        if self._constraints:
            ns = {n: x[:, i] / self.xfactor[i] for i, n in enumerate(self.design_names)}
            for c in self._constraints:
                ok &= np.broadcast_to(np.asarray(c(ns), dtype=bool), ok.shape)
        return ok

    def _raw_designs(self, rng: np.random.Generator, n: int) -> np.ndarray:
        cols = []
        for i in range(self.design_dim):
            lo, hi = self.xlow[i], self.xhigh[i]
            if self.xint[i]:
                cols.append(rng.integers(int(lo), int(hi) + 1, n).astype(float))
            elif self.xlog[i]:
                cols.append(np.exp(rng.uniform(np.log(lo), np.log(hi), n)))
            else:
                cols.append(rng.uniform(lo, hi, n))
        return np.clip(_sig(np.stack(cols, axis=1)), self.xlow, self.xhigh)

    def sample_designs(self, rng: np.random.Generator, n: int) -> np.ndarray:
        x = self._raw_designs(rng, n)
        for _ in range(200):
            bad = ~self._constraints_ok(x)
            if not bad.any():
                return x
            x[bad] = self._raw_designs(rng, int(bad.sum()))
        raise SpecError(f"{self.name}: constraints reject almost every design")

    def validate(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape != (self.design_dim,) or not np.all(np.isfinite(x)):
            raise ValueError(f"design must be {self._design_list()}")
        x = np.where(self.xint, np.round(x), x)
        if np.any(x < self.xlow * (1 - 1e-9) - 1e-12) or np.any(
            x > self.xhigh * (1 + 1e-9) + 1e-12
        ):
            raise ValueError(f"need {self._ranges()}")
        if not self._constraints_ok(x[None, :])[0]:
            raise ValueError(f"need {' and '.join(self._display_constraints())}")
        return x

    def price(self, x: np.ndarray) -> float:
        """Price of one experiment at design x, in units of the normalised reward (kappa)."""
        if self._price_fn is None:
            return self._price_const
        ns = {n: np.float64(x[i] / self.xfactor[i]) for i, n in enumerate(self.design_names)}
        v = float(self._price_fn(ns))
        if not np.isfinite(v) or v < 0:
            raise ValueError(f"price expression gave {v} at design {x.tolist()}")
        return v

    # ---- likelihood ------------------------------------------------------------

    def _ns(self, x: np.ndarray, theta: np.ndarray, run) -> dict:
        x, theta = np.atleast_2d(x), np.atleast_2d(theta)
        ns = {n: v[:, None] for n, v in self.natural(theta).items()}
        for i, n in enumerate(self.design_names):
            ns[n] = (x[:, i] / self.xfactor[i])[None, :]
        if self.version == 2:
            r = (
                np.zeros(len(x))
                if run is None
                else np.broadcast_to(np.asarray(run, float), (len(x),))
            )
            ns["run"] = r[None, :]
            for dn, fn in self._derived:
                ns[dn] = fn(ns)
        return ns

    def _eval(self, x: np.ndarray, theta: np.ndarray, run=None) -> np.ndarray:
        x, theta = np.atleast_2d(x), np.atleast_2d(theta)
        ns = self._ns(x, theta, run)
        out = np.asarray(self._fn(ns), dtype=float)
        return np.broadcast_to(out, (len(theta), len(x)))

    def prob(self, x: np.ndarray, theta: np.ndarray, run=None) -> np.ndarray:
        """P(y=1 | x, theta) for designs x (m, d) and thetas (n, k) -> (n, m)."""
        if self.family != "bernoulli":
            raise AttributeError("prob is only defined for bernoulli specs")
        return np.clip(self._eval(x, theta, run), 1e-9, 1 - 1e-9)

    def mean(self, x: np.ndarray, theta: np.ndarray, run=None) -> np.ndarray:
        if self.family != "gaussian":
            raise AttributeError("mean is only defined for gaussian specs")
        return self._eval(x, theta, run) * self.yfactor

    def rate(self, x: np.ndarray, theta: np.ndarray, run=None) -> np.ndarray:
        if self.family != "poisson":
            raise AttributeError("rate is only defined for poisson specs")
        return np.maximum(self._eval(x, theta, run), 0.0)

    def _noise_sd(self, x: np.ndarray, theta: np.ndarray, run=None) -> np.ndarray:
        x, theta = np.atleast_2d(x), np.atleast_2d(theta)
        out = np.asarray(self._sd_fn(self._ns(x, theta, run)), dtype=float)
        return np.broadcast_to(out, (len(theta), len(x))) * self.yfactor

    def loglik(self, y: np.ndarray, x: np.ndarray, theta: np.ndarray, run=None) -> np.ndarray:
        return families.loglik(self, y, x, theta, run)

    def simulate(
        self, x: np.ndarray, theta: np.ndarray, rng: np.random.Generator, run=None
    ) -> np.ndarray:
        if self.family == "bernoulli":
            return (rng.random(len(x)) < self.prob(x, theta[None, :], run)[0]).astype(float)
        if self.family == "poisson":
            return rng.poisson(self.rate(x, theta[None, :], run)[0]).astype(float)
        mu = self.mean(x, theta[None, :], run)[0]
        if self.sigma is not None:
            return mu + rng.normal(0.0, self.sigma, len(x))
        return mu + rng.normal(0.0, 1.0, len(x)) * self._noise_sd(x, theta[None, :], run)[0]

    # ---- text ------------------------------------------------------------------

    def _fill(self, text: str) -> str:
        def sub(m):
            var = m.group(1)
            return self.unit[var][0] if m.group(2) else self.display[var]

        return re.sub(r"\{(\w+)(\.unit)?\}", sub, text)

    def _design_list(self) -> str:
        return "[" + ", ".join(self.display[n] for n in self.design_names) + "]"

    def _ranges(self) -> str:
        parts = []
        for i, n in enumerate(self.design_names):
            unit = f" {self.unit[n][0]}" if n in self.unit else ""
            kind = "integer " if self.xint[i] else ""
            parts.append(
                f"{kind}{_g(self.xlow[i])} <= {self.display[n]} <= {_g(self.xhigh[i])}{unit}"
            )
        return ", ".join(parts)

    def _unit_map(self) -> dict:
        m = dict(self.display)
        for i, n in enumerate(self.design_names):
            if self.xfactor[i] != 1.0:
                m[n] = f"({self.display[n]} / {_g(self.xfactor[i])})"
        return m

    def _display_constraints(self) -> list[str]:
        return [render_expr(c, self.design_names, self._unit_map()) for c in self.constraint_src]

    def describe(self) -> str:
        cons = self._display_constraints()
        if self.target == "identify":
            what = "how probable each of the listed hypotheses is"
        elif getattr(self, "submit_family", None) == "binned":
            what = "the probability that the measured outcome falls in each bin"
        else:
            what = {
                "bernoulli": "the probability that the outcome is 1",
                "gaussian": "the mean and standard deviation of the measured outcome",
                "poisson": "the expected count (a Poisson rate)",
            }[self.family]
        text = (
            f"{self._fill(self._story)} Design an experiment by choosing {self._design_list()} "
            f"with {self._ranges()}{' and ' + ' and '.join(cons) if cons else ''}. "
            f"{self._fill(self._outcome)} "
        )
        if self.target == "identify":
            hyps = "; ".join(
                f"{n} (prior {_g(p)})" + (f": {d.rstrip('.')}" if d else "")
                for n, p, d in zip(
                    self.hypothesis_names, self.hypothesis_prior, self.hypothesis_text
                )
            )
            return text + f"Exactly one hypothesis is true: {hyps}. Report, at the end, {what}."
        return text + f"Predict, for new designs, {what}."

    def _prior_text(self, name: str, p: dict) -> str:
        k, n = p["prior"], self.display[name]
        if k == "normal":
            s = f"{n} ~ Normal(mean {_g(p['mean'])}, sd {_g(p['sd'])})"
            if "min" in p or "max" in p:
                s += f" truncated to [{_g(p.get('min', -np.inf))}, {_g(p.get('max', np.inf))}]"
            return s
        if k == "lognormal":
            return f"log({n}) ~ Normal(mean {_g(p['mu'])}, sd {_g(p['sigma'])})"
        if k == "uniform":
            return f"{n} ~ Uniform({_g(p['low'])}, {_g(p['high'])})"
        if k == "loguniform":
            return f"{n} ~ LogUniform({_g(p['low'])}, {_g(p['high'])}) (log({n}) is uniform)"
        return f"{n} ~ HalfNormal(sd {_g(p['sd'])})"

    def model_card(self) -> str:
        if self.version == 1:
            return self._model_card_v1()
        names = list(self.spec.d["params"]) + self.design_names + ["run"]
        um = {**self._unit_map(), "run": "run"}
        parts = []
        if self.finite:
            rows = []
            for i, h in enumerate(self.hypothesis_names):
                vals = ", ".join(f"{n} = {_g(self._table[n][i])}" for n in self._table)
                rows.append(f"{h} (prior {_g(self.hypothesis_prior[i])}): {vals}")
            parts.append("Hypotheses: " + "; ".join(rows))
        else:
            pri = "; ".join(self._prior_text(n, p) for n, p in zip(self.param_names, self.priors))
            parts.append(pri)
            if self.fixed:
                parts.append(
                    "constants: " + ", ".join(f"{n} = {_g(v)}" for n, v in self.fixed.items())
                )
        for dn, src in self.derived_src.items():
            parts.append(f"{dn} = {render_expr(src, names, um)}")
            names.append(dn)
            um[dn] = dn
        expr = render_expr(self.expr_src, names, um)
        if self.family == "bernoulli":
            parts.append(f"P(outcome = 1 | {self._design_list()}) = {expr}")
        elif self.family == "poisson":
            parts.append(f"outcome ~ Poisson(rate = {expr})")
        else:
            sd = _g(self.sigma) if self.sigma is not None else render_expr(self.sd_src, names, um)
            scale = f"{_g(self.yfactor)} * ({expr})" if self.yfactor != 1.0 else expr
            parts.append(f"outcome = {scale} + Normal(0, sd {sd}) noise")
        if self.uses_run:
            parts.append("run = 0, 1, ... is the number of the experiment, in the order run")
        return "Exact generative model: " + ". ".join(parts) + "."

    def _model_card_v1(self) -> str:
        priors = "; ".join(self._prior_text(n, p) for n, p in zip(self.param_names, self.priors))
        expr = render_expr(self.expr_src, self.param_names + self.design_names, self._unit_map())
        if self.family == "bernoulli":
            lik = f"P(outcome = 1 | {self._design_list()}) = {expr}"
        else:
            scale = f"{_g(self.yfactor)} * ({expr})" if self.yfactor != 1.0 else expr
            lik = f"outcome = {scale} + Normal(0, sd {_g(self.sigma)}) noise"
        notes = "".join(
            f", where {note}"
            for f, note in (
                ("Phi", "Phi is the standard normal CDF"),
                ("sigmoid", "sigmoid(z) = 1 / (1 + exp(-z))"),
            )
            if f + "(" in expr
        )
        return f"Exact generative model: {priors}. {lik}{notes}."

    # ---- load-time numerical check ---------------------------------------------

    def _selfcheck(self) -> None:
        rng = np.random.default_rng(0)
        th = self.support() if self.finite else self.sample_prior(rng, 256)
        x = self.sample_designs(rng, 64)
        # Corners of the design box too: that is where expressions usually blow up.
        box = (
            np.array(np.meshgrid(*[[lo, hi] for lo, hi in zip(self.xlow, self.xhigh)]))
            .reshape(self.design_dim, -1)
            .T
        )
        x = np.vstack([x, box[self._constraints_ok(box)]])
        runs = [0, self.budget - 1] if self.version == 2 else [None]
        for run in runs:
            out = self._eval(x, th, run)
            if not np.all(np.isfinite(out)):
                raise SpecError(
                    f"model.{self.expr_key} is not finite for some prior draw and design in range"
                )
            if self.family == "bernoulli":
                if out.min() < -1e-9 or out.max() > 1 + 1e-9:
                    raise SpecError(
                        f"model.p leaves [0, 1] (range seen: {out.min():.3g} .. {out.max():.3g})"
                    )
            elif self.family == "poisson":
                if out.min() < 0 or out.max() > 1e4:
                    raise SpecError(
                        f"rate leaves [0, 1e4] (range seen: {out.min():.3g} .. {out.max():.3g})"
                    )
            else:
                sig = self.sigma if self.sigma is not None else self._noise_sd(x, th, run)
                if self.sigma is None and (not np.all(np.isfinite(sig)) or sig.min() <= 0):
                    raise SpecError("observation.sd must be finite and > 0 everywhere")
                smin = float(np.min(sig))
                spread = float((out * self.yfactor).std(0).max())
                tot = float(np.hypot(spread, np.max(sig)))
                gauss_submit = self.target == "predict" and not hasattr(self, "submit_family")
                if gauss_submit and (smin < 2 * SD_CLIP[0] or tot > 0.5 * SD_CLIP[1]):
                    raise SpecError(
                        f"outcome scale does not fit the grader's sd clip {SD_CLIP}: noise sd "
                        f"{smin:.3g}, prior predictive sd up to {tot:.3g} (need >= 0.1 and <= 25)"
                    )
            if self._price_fn is not None:
                for xi in x:
                    self.price(xi)


__all__ = [
    "SPEC_PATH",
    "Spec",
    "SpecEnv",
    "SpecError",
    "load_spec",
    "resolve",
    "spec_names",
]
