"""Command line: ``bedrl list | describe | check | play | sweep``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__


def _resolve_arg(name: str) -> str:
    """Accept spec:NAME, a bare spec name, a hand-written env name, or a path to a YAML file."""
    p = Path(name)
    if p.suffix in (".yaml", ".yml") and p.exists():
        from . import spec

        spec.SPEC_PATH.insert(0, p.resolve().parent)
        spec._load_named.cache_clear()
        spec.resolve.cache_clear()
        return f"spec:{p.stem}"
    from .envs import ENVS

    if name in ENVS or name.startswith("spec:"):
        return name
    return f"spec:{name}"


def cmd_list(a) -> int:
    from .envs import ENVS
    from .spec import resolve, spec_names

    for n in sorted(ENVS):
        print(f"{n:26s} predict   {ENVS[n].family:9s} estimated (hand-written)")
    for n in spec_names():
        e = resolve(f"spec:{n}")
        tier = "certified" if e.finite else "estimated"
        print(f"spec:{n:21s} {e.target:9s} {e.family:9s} {tier}")
    return 0


def cmd_describe(a) -> int:
    from .envs import get_env

    e = get_env(_resolve_arg(a.env))
    print(e.describe())
    print()
    print(e.model_card())
    return 0


def cmd_check(a) -> int:
    from .check import check

    res = check(_resolve_arg(a.env), seeds=a.seeds, procs=a.procs)
    if a.json:
        out = res if a.rows else {k: v for k, v in res.items() if k != "rows"}
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=1))
    print(f"{res['env']}  tier={res['tier']}  seeds={res['seeds']}")
    for p, s in res["policies"].items():
        print(
            f"  {p:14s} mean reward_raw {s['mean_raw']:+.3f}   clipped {s['mean_clipped']:.3f}"
            f"   (n={s['n']})"
        )
    for g, v in res["gates"].items():
        detail = {
            k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items() if k != "pass"
        }
        print(f"  [{'PASS' if v['pass'] else 'FAIL'}] {g:12s} {detail}")
    print("PASS" if res["pass"] else "FAIL")
    return 0 if res["pass"] else 1


def cmd_play(a) -> int:
    """Play an episode by hand in the terminal through the text protocol."""
    from .rows import run_text_episode
    from .task import Task

    task = Task(_resolve_arg(a.env), a.seed)

    def chat(msgs):
        print("\n" + msgs[-1]["content"], end="\n> ")
        return sys.stdin.readline()

    print(task.env.describe())
    out = run_text_episode(task, chat, model_card=True)
    g = out["grade"]
    print(f"\nreward {g['reward']:.3f} (raw {g['reward_raw']:+.3f}), {g['n_obs']} experiments")
    return 0


def cmd_sweep(a) -> int:
    from concurrent.futures import ProcessPoolExecutor

    from .check import _job, instance_name

    pols = a.policies.split(",")
    jobs = [
        (instance_name(_resolve_arg(e), s), s, p, False)
        for e in a.envs
        for s in range(a.seed0, a.seed0 + a.seeds)
        for p in pols
    ]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        if a.procs > 1:
            with ProcessPoolExecutor(a.procs) as ex:
                for r in ex.map(_job, jobs, chunksize=1):
                    f.write(json.dumps(r) + "\n")
                    f.flush()
        else:
            for j in jobs:
                f.write(json.dumps(_job(j)) + "\n")
                f.flush()
    print(f"wrote {len(jobs)} rows to {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bedrl", description=__doc__)
    ap.add_argument("--version", action="version", version=f"bedrl {__version__}")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("list", help="list the bundled environments")
    d = sub.add_parser("describe", help="print what an agent sees")
    d.add_argument("env")
    c = sub.add_parser("check", help="run the gates on an environment or a spec file")
    c.add_argument("env")
    c.add_argument("--seeds", type=int, default=48)
    c.add_argument("--procs", type=int, default=1)
    c.add_argument("--json", help="write the result to this file")
    c.add_argument("--rows", action="store_true", help="include per-episode rows in --json")
    p = sub.add_parser("play", help="play an episode by hand")
    p.add_argument("env")
    p.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("sweep", help="run policies over seeds (benchmarks)")
    s.add_argument("envs", nargs="+")
    s.add_argument("--seeds", type=int, default=48)
    s.add_argument("--seed0", type=int, default=0)
    s.add_argument("--policies", default="reference,random,do_nothing")
    s.add_argument("--procs", type=int, default=1)
    s.add_argument("--out", default="benchmarks/out/sweep.jsonl")
    a = ap.parse_args(argv)
    cmds = {
        "list": cmd_list,
        "describe": cmd_describe,
        "check": cmd_check,
        "play": cmd_play,
        "sweep": cmd_sweep,
    }
    if a.cmd is None:
        ap.print_help()
        return 0
    return cmds[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
