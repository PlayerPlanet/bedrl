# Your own problem as a spec

1. Write the spec (`dose_finding.yaml` here): unknowns, design, observation, protocol, target,
   text. See [docs/SPEC.md](../../docs/SPEC.md).
2. Read what an agent will see: `bedrl describe examples/own_spec/dose_finding.yaml`.
3. Run the gates: `bedrl check examples/own_spec/dose_finding.yaml --seeds 48 --procs 8`.
   If random experiments do as well as the reference, lower the budget or widen the design
   range; if the reference scores low, raise the budget.
4. Use it: `bedrl.Task("spec:dose_finding#K", seed)` after adding this folder to
   `BEDRL_SPEC_PATH`, or play it with `bedrl play examples/own_spec/dose_finding.yaml`.
