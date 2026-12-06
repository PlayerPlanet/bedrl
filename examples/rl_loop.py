"""A Gymnasium-style loop on a certified spec, with the exact dense reward.

The dense channel is potential-based: undiscounted, the per-step rewards sum to the terminal
reward. The environment refuses gamma < 1 for it, because discounting makes it myopic.
"""

import numpy as np

import bedrl

env = bedrl.make("spec:reactor_fault", seed=0, dense=True)
rng = np.random.default_rng(0)
for episode in range(3):
    obs, info = env.reset()
    total = 0.0
    while obs["remaining"]:
        design = [rng.uniform(300, 380), rng.uniform(1, 120), rng.uniform(0.05, 1)]
        obs, r, done, _, _ = env.step({"design": design})
        total += r
    names = env.task.env.hypothesis_names
    obs, r, done, _, info = env.step({"submit": {n: 1 / len(names) for n in names}})
    total += r
    print(
        f"episode {episode}: return {total:+.3f} = terminal reward {info['grade']['reward_raw']:+.3f}"
    )
