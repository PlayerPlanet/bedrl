"""Where the score went: design, inference, spend, and myopic regret per experiment."""

import bedrl
from bedrl import policies

task = bedrl.Task("spec:sequential_probes", seed=3)
ep = task.episode()
answer = policies.greedy(ep)  # greedy design: provably not optimal on this spec
grade = ep.submit(answer)
a = bedrl.attribute(task, ep, answer)
print(
    f"reward {grade['reward_raw']:+.3f} = design {a['design']:+.3f} "
    f"+ inference {a['inference']:+.3f} - spend {a['spend']:.3f}  ({a['tier']})"
)
for s in a["steps"]:
    print(
        f"  run {s['run']}: {s['action']:10s} value {s['value']:.3f}  "
        f"best single next {s['best_value']:.3f}  myopic regret {s['myopic_regret']:.3f}"
    )
print("dense rewards (sum to the reward):", [round(r, 3) for r in a["dense_rewards"]])
print(a["note"])
