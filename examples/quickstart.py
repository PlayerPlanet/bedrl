"""Play three policies on the same task and compare their grades."""

import bedrl
from bedrl import policies

for name in ("reference", "random", "do_nothing"):
    task = bedrl.Task("spec:reactor_fault", seed=7)
    ep = task.episode()
    grade = ep.submit(policies.POLICIES[name](ep))
    print(
        f"{name:11s} reward_raw {grade['reward_raw']:+.3f}  experiments {grade['n_obs']}  "
        f"tier {grade['tier']}  ppc p {grade['ppc_p']:.2f}"
    )
