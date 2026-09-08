"""HeuristicAgent -- standard A* search with a hand-written heuristic."""

from __future__ import annotations

from hrl_cube.agents.base import SearchAgent
from hrl_cube.environments.environment import Environment
from hrl_cube.heuristics.base import MaskedHeuristic


class HeuristicAgent(SearchAgent):
    """Standard A* (``weight = 1``) towards a piece-mask subgoal.

    Unlike ``WorkerAgent`` this one carries no network: it takes whatever
    ``MaskedHeuristic`` you hand it, which is where a hand-written bound or a
    pattern database goes. The default is ``ZeroHeuristic``, so an agent built
    without one is a plain Dijkstra search -- the same behaviour as before, but
    now a replaceable default rather than a hardcoded zero.

    With an admissible heuristic and ``batch_size = 1`` the solutions are
    optimal; larger batches trade that guarantee for GPU throughput, since a
    batch may pop nodes whose ``f`` exceeds the optimal cost.

    Args:
        env: Environment used for move expansion and goal checking.
        heuristic: Heuristic to guide the search. Defaults to ``ZeroHeuristic``.
        max_expansions: Budget per search before declaring failure.
        batch_size: Number of open-list nodes to expand per iteration.
    """

    def __init__(
        self,
        env: Environment,
        *,
        heuristic: MaskedHeuristic | None = None,
        max_expansions: int = 1_000,
        batch_size: int = 100,
    ) -> None:
        super().__init__(
            env,
            heuristic=heuristic,
            max_expansions=max_expansions,
            weight=1.0,
            batch_size=batch_size,
        )
