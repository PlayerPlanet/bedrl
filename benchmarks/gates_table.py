"""Write paper/generated/gates_rows.tex from benchmarks/results/checks.json (bedrl check)."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GATES = [
    "zero",
    "headroom",
    "reference",
    "normaliser",
    "proper",
    "leak",
    "determinism",
    "integrity",
]


def main() -> None:
    d = json.loads((ROOT / "benchmarks/results/checks.json").read_text(encoding="utf-8"))
    rows = []
    for env, r in sorted((k, v) for k, v in d.items() if not k.startswith("_")):
        name = env.replace("spec:", "").replace("_", r"\_")
        cells = [r"$\checkmark$" if r["gates"][g]["pass"] else r"\textbf{fail}" for g in GATES]
        hr = r["gates"]["headroom"]["reference_minus_random"]
        ref = r["gates"]["reference"]["mean_raw"]
        rows.append(
            rf"\texttt{{{name}}} & {r['tier'][:4]}. & "
            + " & ".join(cells)
            + rf" & {hr:+.3f} & {ref:.2f} \\"
        )
    out = ROOT / "paper/generated/gates_rows.tex"
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    n_pass = sum(v["pass"] for k, v in d.items() if not k.startswith("_"))
    n = sum(1 for k in d if not k.startswith("_"))
    (ROOT / "paper/generated/gates.tex").write_text(
        rf"\newcommand{{\NGatesPass}}{{{n_pass}}}"
        + "\n"
        + rf"\newcommand{{\NGatesEnvs}}{{{n}}}"
        + "\n",
        encoding="utf-8",
    )
    print(f"{n_pass}/{n} pass")


if __name__ == "__main__":
    main()
