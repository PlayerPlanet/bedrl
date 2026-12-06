"""A Gymnasium-style environment.

    env = bedrl.make("spec:dose_response#3", seed=0, salt="...")
    obs, info = env.reset()
    obs, r, terminated, truncated, info = env.step({"design": [12.5]})
    obs, r, terminated, truncated, info = env.step({"stop": True})
    obs, r, terminated, truncated, info = env.step({"submit": {"p": [...]}})

Observations are dicts (history, remaining budget, evaluation designs once revealed).
Rewards are terminal by default: 0 for every experiment step and ``reward_raw`` (unclipped,
which is what training should use) on submission. With ``dense=True`` on a certified spec, each
step pays its potential-based share and the steps sum to the same total; the discount must then
be 1, because discounting makes the dense channel myopic. If ``gymnasium`` is installed the class
is a ``gymnasium.Env``; it does not depend on it.
"""

from __future__ import annotations

from .task import Task

try:  # pragma: no cover - optional
    import gymnasium as _gym

    _Base = _gym.Env
except ImportError:  # pragma: no cover
    _Base = object


class BedEnv(_Base):
    metadata = {"render_modes": []}

    def __init__(self, env_name: str, seed: int = 0, salt: str | None = None, *,
                 dense: bool = False, gamma: float = 1.0, ppc: bool = False):  # fmt: skip
        if dense and gamma != 1.0:
            raise ValueError(
                "the dense channel is potential-based shaping with potential log p(h*|D): it "
                "leaves the optimal policy unchanged only undiscounted. With gamma < 1 it pays "
                "more for early information, which trains myopic design. Use gamma = 1."
            )
        self.env_name, self.base_seed, self.salt = env_name, seed, salt
        self.dense, self.ppc = dense, ppc
        self.episode_index = 0
        self.task: Task | None = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        s = self.base_seed + self.episode_index if seed is None else seed
        self.episode_index += 1
        self.task = Task(self.env_name, s, salt=self.salt)
        if self.dense and not self.task.certified:
            raise ValueError("dense rewards need a certified spec (finite hypotheses)")
        self.ep = self.task.episode()
        self._paid_dense = 0.0
        return self._obs(), {"tier": "certified" if self.task.certified else "estimated"}

    def _obs(self) -> dict:
        xs, ys = self.ep.data()
        return {
            "designs": xs.tolist(), "outcomes": ys.tolist(), "remaining": self.ep.remaining,
            "eval_designs": self.task.eval_x.tolist() if self.ep.finished else None,
            "target": self.task.target,
        }  # fmt: skip

    def step(self, action: dict):
        if not isinstance(action, dict) or len(action) != 1:
            raise ValueError("action must be {'design': [...]}, {'stop': True} or {'submit': ...}")
        ((kind, val),) = action.items()
        if kind == "design":
            try:
                self.ep.observe(val)
            except (ValueError, RuntimeError) as e:
                return self._obs(), 0.0, False, False, {"error": str(e)}
            r = self._dense_step() if self.dense else 0.0
            return self._obs(), r, False, False, {}
        if kind == "stop":
            self.ep.stop()
            return self._obs(), 0.0, False, False, {}
        if kind == "submit":
            g = self.ep.submit(val, ppc=self.ppc)
            r = g["reward_raw"] - self._paid_dense if self.dense else g["reward_raw"]
            return self._obs(), float(r), True, False, {"grade": g}
        raise ValueError(f"unknown action {kind!r}")

    def _dense_step(self) -> float:
        from .attribution import dense_rewards
        from .task import prior_prediction

        d = dense_rewards(self.task, self.ep, prior_prediction(self.task))
        r = float(sum(d[:-1])) - self._paid_dense
        self._paid_dense += r
        return r


def make(env_name: str, **kw) -> BedEnv:
    return BedEnv(env_name, **kw)


__all__ = ["BedEnv", "make"]
