"""Run the benchmark sweep on Modal CPU containers.

    PYTHONIOENCODING=utf-8 uv run --no-project --with modal modal run benchmarks/modal_bench.py --seeds 100

Every bundled environment x seeds 0..N-1 x policies {reference, random, do_nothing, peek
(with the posterior predictive check), greedy, overconfident}, plus the propriety gap on 8 seeds
per environment. Writes benchmarks/results/bench.jsonl; summarise with benchmarks/report.py.
The sweep is deterministic: the same seeds give the same numbers on any machine.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy>=1.23", "scipy>=1.10", "pyyaml>=6")
    .add_local_dir(ROOT / "src" / "bedrl", "/root/bedrl")
)
app = modal.App("bedrl-bench", image=image)
POLICIES = ["reference", "random", "do_nothing", "peek", "greedy", "overconfident"]


@app.function(cpu=1.0, memory=4096, timeout=3600, retries=1)
def job(spec: tuple) -> dict:
    import sys

    sys.path.insert(0, "/root")
    from bedrl.check import proper_gap, run_policy

    kind, env, seed, policy = spec
    if kind == "proper":
        t0 = time.time()
        return {
            "kind": "proper",
            "env": env,
            "seed": seed,
            "gap": proper_gap(env, seed),
            "secs": time.time() - t0,
        }
    out = run_policy(env, seed, policy, ppc=policy == "peek")
    out["kind"] = "episode"
    return out


@app.function(timeout=600)
def plan(seeds: int) -> list:
    import sys

    sys.path.insert(0, "/root")
    from bedrl.check import instance_name
    from bedrl.envs import ENVS
    from bedrl.spec import spec_names

    envs = sorted(ENVS) + [f"spec:{n}" for n in spec_names()]
    jobs = []
    for e in envs:
        for s in range(seeds):
            name = instance_name(e, s)
            jobs += [("episode", name, s, p) for p in POLICIES]
            if s < 8:
                jobs.append(("proper", name, s, ""))
    return jobs


@app.local_entrypoint()
def main(seeds: int = 100, out: str = "benchmarks/results/bench.jsonl"):
    jobs = plan.remote(seeds)
    print(f"{len(jobs)} jobs")
    t0 = time.time()
    path = ROOT / out
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as f:
        for r in job.map(jobs, order_outputs=False, return_exceptions=True):
            if isinstance(r, Exception):
                print("error:", repr(r)[:300])
                continue
            f.write(json.dumps(r) + "\n")
            n += 1
            if n % 500 == 0:
                print(f"{n}/{len(jobs)} done, {time.time() - t0:.0f} s", flush=True)
    secs = time.time() - t0
    (path.parent / "bench_meta.json").write_text(
        json.dumps({"jobs": len(jobs), "rows": n, "secs": secs, "seeds": seeds})
    )
    print(f"wrote {n} rows to {path} in {secs:.0f} s")
