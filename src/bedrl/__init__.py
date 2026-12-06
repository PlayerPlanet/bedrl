"""bedrl: reinforcement-learning environments for Bayesian experimental design.

An agent runs a few experiments on a hidden system, then submits a distribution (over future
outcomes, over named hypotheses, or a decision). The reward is a proper score computed exactly
under the hidden truth: submitting the prior scores 0, and reporting the exact posterior is
optimal in expectation. See docs/ARCHITECTURE.md.
"""

__version__ = "0.0.1.dev0"

__all__ = ["__version__"]
