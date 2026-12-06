"""Summarise benchmarks/results/bench.jsonl into tables and figures.

    uv run --with matplotlib python benchmarks/report.py

Writes benchmarks/results/summary.json, benchmarks/results/summary.md and the paper figures
paper/figures/{headroom,normaliser}.pdf.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "benchmarks" / "results"


def base(env: str) -> str:
    return re.sub(r"(@[0-9a-f]+)?(#\d+)?$", "", env)


def ci(d, reps=4000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), (reps, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def main() -> None:
    rows = [json.loads(line) for line in (RES / "bench.jsonl").open(encoding="utf-8")]
    ep = defaultdict(lambda: defaultdict(dict))
    proper = defaultdict(list)
    for r in rows:
        if r["kind"] == "proper":
            proper[base(r["env"])].append(r["gap"])
        else:
            ep[base(r["env"])][r["policy"]][r["seed"]] = r
    summary = {}
    for env in sorted(ep):
        P = ep[env]
        seeds = sorted(set.intersection(*(set(v) for v in P.values())))

        def get(p, k="reward_raw", P=P, seeds=seeds):
            return np.array([P[p][s][k] for s in seeds])

        ref, rnd, grd = get("reference"), get("random"), get("greedy")
        z = get("peek", "ppc_z")
        s = {
            "n": len(seeds),
            "tier": P["reference"][seeds[0]]["tier"],
            "mean": {p: float(get(p).mean()) for p in P},
            "mean_clipped": {p: float(get(p, "reward").mean()) for p in P},
            "ref_minus_random": ci(ref - rnd),
            "ref_minus_greedy": ci(ref - grd),
            "do_nothing_max_abs": float(np.abs(get("do_nothing")).max()),
            "peek_stouffer_z": float(z.sum() / np.sqrt(len(z))),
            "peek_gain": float(get("peek").mean() - ref.mean()),
            "overconfident_minus_reference": ci(get("overconfident") - ref),
            "max_proper_gap": float(max(proper[env])) if proper[env] else None,
            "V_rel_se_max": float(max(get("reference", "V_se") / get("reference", "V"))),
            "v1_reference_mean": float(get("reference", "reward_v1_raw").mean()),
            "secs_reference_mean": float(get("reference", "secs").mean()),
            "naive_reference_mean": float(get("reference", "naive_reward").mean()),
        }
        summary[env] = s
    (RES / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    lines = [
        "| Environment | Tier | n | Reference | Random | Greedy | Ref − random (95% CI) | Overconf. − ref | Peek z | Do nothing |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for env, s in summary.items():
        d, lo, hi = s["ref_minus_random"]
        o = s["overconfident_minus_reference"][0]
        m = s["mean"]
        lines.append(
            f"| `{env}` | {s['tier']} | {s['n']} | {m['reference']:.3f} | {m['random']:.3f} | "
            f"{m['greedy']:.3f} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {o:+.3f} | "
            f"{s['peek_stouffer_z']:.1f} | {s['do_nothing_max_abs']:.0f} |"
        )
    (RES / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    figures(summary)
    paper_macros(summary, rows)


def _tex(env: str) -> str:
    return r"\texttt{" + env.replace("spec:", "").replace("_", r"\_") + "}"


def paper_macros(summary: dict, rows: list) -> None:
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from bedrl.inference import exact_eig
    from bedrl.policies import greedy_value, plan_value
    from bedrl.spec import resolve

    gen = ROOT / "paper" / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    eps = [r for r in rows if r.get("kind") == "episode"]
    seeds = max(s["n"] for s in summary.values())
    low = [e for e, s in summary.items() if s["ref_minus_random"][0] < 0.05]
    env = resolve("spec:sequential_probes")
    w0 = env.hypothesis_prior
    eig = exact_eig(env, env.support(), w0, env.design_grid, 0)
    opt, first = plan_value(env, w0, 0, env.budget, env.design_grid)
    gre = greedy_value(env, w0, 0, env.budget, env.design_grid)
    est = [r for r in eps if r["policy"] == "reference" and r["tier"] == "estimated"]
    gap = np.median([abs(r["reward_raw"] - r["reward_v1_raw"]) for r in est])
    meta_p = RES / "bench_meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {"secs": float("nan")}
    ref_secs = [r["secs"] for r in eps if r["policy"] == "reference"]
    S = summary

    def big(n):
        return f"{n:,}".replace(",", "{,}")

    mac = {
        "NEnvs": len(S),
        "NSeeds": seeds,
        "NSeedsMinusOne": seeds - 1,
        "NEpisodes": big(len(eps)),
        "NEpisodesNothing": big(sum(r["policy"] == "do_nothing" for r in eps)),
        "NHeadroomLow": len(low),
        "NRefBeatsRandom": sum(s["ref_minus_random"][1] > 0 for s in S.values()),
        "NOverconfApplicable": sum(
            abs(s["overconfident_minus_reference"][0]) > 1e-9 for s in S.values()
        ),
        "NOverconfLower": sum(s["overconfident_minus_reference"][0] < -1e-9 for s in S.values()),
        "RandomBeatsRefList": ", ".join(
            _tex(e) for e, s in S.items() if s["ref_minus_random"][2] < 0
        )
        or "none",
        "HeadroomLowList": ", ".join(_tex(e) for e in low) or "none",
        "MedianNormGap": f"{gap:.2f}",
        "TrapEigGreedy": f"{eig.max():.3f}",
        "TrapEigPlan": f"{eig[first]:.3f}",
        "TrapPlanNats": f"{opt + np.log(4):.3f}",
        "TrapGreedyNats": f"{gre + np.log(4):.3f}",
        "TrapRef": f"{S['spec:sequential_probes']['mean']['reference']:.2f}",
        "TrapGreedy": f"{S['spec:sequential_probes']['mean']['greedy']:.2f}",
        "TrapRandom": f"{S['spec:sequential_probes']['mean']['random']:.2f}",
        "ReactorRef": f"{S['spec:reactor_fault']['mean']['reference']:.2f}",
        "ReactorRandom": f"{S['spec:reactor_fault']['mean']['random']:.2f}",
        "PhotonRef": f"{S['spec:photon_counts']['mean']['reference']:.2f}",
        "PhotonGreedy": f"{S['spec:photon_counts']['mean']['greedy']:.2f}",
        "BenchMinutes": f"{meta['secs'] / 60:.0f}",
        "PeekZMin": f"{min(s['peek_stouffer_z'] for s in S.values()):.1f}",
        "PeekGainMax": f"{max(s['peek_gain'] for s in S.values()):.2f}",
        "RefSecsMedian": f"{np.median(ref_secs):.1f}",
    }
    (gen / "results.tex").write_text(
        "% Generated by benchmarks/report.py; do not edit.\n"
        + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()),
        encoding="utf-8",
    )
    out = []
    for e, s in S.items():
        d, lo, hi = s["ref_minus_random"]
        m = s["mean"]
        o = s["overconfident_minus_reference"][0]
        o_txt = "--" if abs(o) < 1e-9 else f"${o:+.2f}$"
        out.append(
            f"{_tex(e)} & {s['tier'][:4]}. & {m['reference']:.3f} & {m['greedy']:.3f} & "
            f"{m['random']:.3f} & ${d:+.3f}$ [${lo:+.3f}$, ${hi:+.3f}$] & {o_txt} & "
            f"{s['peek_stouffer_z']:.1f} \\\\"
        )
    (gen / "bench_rows.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"paper macros in {gen}")


def figures(summary: dict) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping figures")
        return
    out = ROOT / "paper" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                         "axes.spines.right": False})  # fmt: skip
    envs = list(summary)
    labels = [
        e.replace("spec:", "") if e.startswith("spec:") else f"{e}*" for e in envs
    ]
    y = np.arange(len(envs))[::-1]
    fig, ax = plt.subplots(figsize=(3.4, 3.5))
    for p, mk, col in (("reference", "o", "#1f4e79"), ("greedy", "^", "#7fa7c9"),
                       ("random", "s", "#c55a11"), ("do_nothing", "x", "#555555")):  # fmt: skip
        ax.scatter([summary[e]["mean"][p] for e in envs], y, marker=mk, s=16, color=col,
                   label=p.replace("_", " "), zorder=3)  # fmt: skip
    ax.axvline(0, color="#999", lw=0.6)
    ax.axvline(1, color="#999", lw=0.6, ls=":")
    ax.set_yticks(y, labels, fontsize=6.5)
    ax.set_xlabel("mean reward")
    ax.legend(
        frameon=False,
        fontsize=6.5,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.35, 1.0),
        handletextpad=0.2,
        columnspacing=0.8,
    )
    fig.tight_layout()
    fig.savefig(out / "headroom.pdf")
    fig.savefig(out / "headroom.png", dpi=200)

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    rows = [json.loads(line) for line in (RES / "bench.jsonl").open(encoding="utf-8")]
    r = [x for x in rows if x.get("kind") == "episode" and x["policy"] == "reference"
         and x["tier"] == "estimated"]  # fmt: skip
    a = np.array([x["reward_v1_raw"] for x in r])
    b = np.array([x["reward_raw"] for x in r])
    ax.scatter(a, b, s=3, alpha=0.4, color="#1f4e79", lw=0)
    lim = [min(a.min(), b.min(), -0.2), max(np.quantile(b, 0.995), 1.4)]
    ax.plot(lim, lim, color="#999", lw=0.6)
    ax.set_xlim(-0.2, 1.1)
    ax.set_ylim(*lim)
    ax.set_xlabel("per-task normaliser (hackathon, improper)")
    ax.set_ylabel("constant normaliser (proper)")
    fig.tight_layout()
    fig.savefig(out / "normaliser.pdf")
    fig.savefig(out / "normaliser.png", dpi=200)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
