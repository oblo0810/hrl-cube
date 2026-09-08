"""Heuristics over piece-mask subgoals.

Everything here implements ``MaskedHeuristic``, so any of them can be handed to
any agent in ``hrl_cube.agents``::

    from hrl_cube.agents import WorkerAgent
    from hrl_cube.heuristics import LearnedHeuristic

    agent = WorkerAgent(env=env, heuristic=LearnedHeuristic(model, env))
"""

from .base import CompositeHeuristic, MaskedHeuristic, ZeroHeuristic
from .learned import LearnedHeuristic

__all__ = [
    "MaskedHeuristic",
    "ZeroHeuristic",
    "CompositeHeuristic",
    "LearnedHeuristic",
]
