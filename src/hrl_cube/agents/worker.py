"""WorkerAgent -- BWAS guided by a learned value network."""

from __future__ import annotations

from hrl_cube.agents.base import SearchAgent
from hrl_cube.environments.environment import Environment
from hrl_cube.heuristics.base import MaskedHeuristic
from hrl_cube.heuristics.learned import LearnedHeuristic
from hrl_cube.models.model import ResNetModel


class WorkerAgent(SearchAgent):
    """Batch Weighted A* Search (BWAS) guided by the trained worker network.

    The search itself lives in ``SearchAgent``; this class only says which
    heuristic to search with. Passing ``heuristic_model`` wraps it in a
    ``LearnedHeuristic``, which is the historical behaviour; passing
    ``heuristic`` instead lets any other ``MaskedHeuristic`` -- a pattern
    database, a composite -- drive the same search.

    Args:
        heuristic_model: Trained value network (``ResNetModel``).
        env: Environment used for move permutations and goal checking.
        heuristic: Alternative to ``heuristic_model``; exactly one is required.
        max_expansions: Budget per search before declaring failure.
        weight: Heuristic weight (``w >= 1``). ``w = 1`` is standard A*.
        batch_size: Number of open-list nodes to expand per iteration of BWAS.
    """

    def __init__(
        self,
        heuristic_model: ResNetModel | None = None,
        env: Environment | None = None,
        *,
        heuristic: MaskedHeuristic | None = None,
        max_expansions: int = 1_000,
        weight: float = 1.0,
        batch_size: int = 100,
    ) -> None:
        if env is None:
            raise ValueError("WorkerAgent requires an env")
        if (heuristic_model is None) == (heuristic is None):
            raise ValueError(
                "pass exactly one of heuristic_model or heuristic to WorkerAgent"
            )
        if heuristic is None:
            heuristic = LearnedHeuristic(heuristic_model, env)

        super().__init__(
            env,
            heuristic=heuristic,
            max_expansions=max_expansions,
            weight=weight,
            batch_size=batch_size,
        )

    @property
    def model(self) -> ResNetModel | None:
        """The wrapped value network, or ``None`` for a non-learned heuristic."""
        return getattr(self.heuristic, "model", None)
