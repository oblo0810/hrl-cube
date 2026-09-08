"""Agents that search for piece-mask subgoals in a puzzle environment.

Every agent subclasses ``SearchAgent`` and returns a ``SearchResult`` from
``search``, so they are interchangeable at the call site. Both live in
``agents.base`` -- import them from there inside this package to keep new agent
modules free of circular imports; external code can use this package directly::

    from hrl_cube.agents import SearchResult, WorkerAgent

Guidance is supplied separately, as a ``MaskedHeuristic`` from
``hrl_cube.heuristics``, so search strategy and heuristic vary independently.
"""

from .base import SearchAgent, SearchResult
from .heuristic import HeuristicAgent
from .worker import WorkerAgent

__all__ = [
    "SearchAgent",
    "SearchResult",
    "HeuristicAgent",
    "WorkerAgent",
]
