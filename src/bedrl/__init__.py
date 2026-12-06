"""bedrl: reinforcement-learning environments for Bayesian experimental design.

An agent runs experiments on a hidden system, then submits a distribution: over outcomes at
held-out designs (``predict``) or over named hypotheses (``identify``). The reward is a proper
log score computed exactly under the hidden truth: the prior scores exactly 0, and reporting
the exact posterior maximises the expected reward. See docs/ARCHITECTURE.md.

    import bedrl
    task = bedrl.Task("spec:dose_response#3", seed=0)
    ep = task.episode()
    y = ep.observe([12.5])
    grade = ep.submit(bedrl.policies.reference(bedrl.Task("spec:dose_response#3", 0).episode()))
"""

__version__ = "0.1.0"

from . import policies  # noqa: E402
from .attribution import attribute, dense_rewards  # noqa: E402
from .check import check  # noqa: E402
from .envs import get_env  # noqa: E402
from .expr import SpecError  # noqa: E402
from .gym import BedEnv, make  # noqa: E402
from .inference import Posterior  # noqa: E402
from .spec import Spec, load_spec, resolve, spec_names  # noqa: E402
from .task import Episode, Task, grade  # noqa: E402

__all__ = [
    "BedEnv",
    "Episode",
    "Posterior",
    "Spec",
    "SpecError",
    "Task",
    "__version__",
    "attribute",
    "check",
    "dense_rewards",
    "get_env",
    "grade",
    "load_spec",
    "make",
    "policies",
    "resolve",
    "spec_names",
]
