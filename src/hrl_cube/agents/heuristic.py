"""HeuristicAgent -- standard A* search with a hand-written heuristic."""

from __future__ import annotations

import heapq
import itertools

import torch

from hrl_cube.agents.base import SearchAgent, SearchResult
from hrl_cube.environments.environment import Environment


class HeuristicAgent(SearchAgent):
    """
    Perform standard A* search towards a piece-mask subgoal
    """

    def __init__(
        self,
        env: Environment,
        *,
        max_expansions: int = 1_000,
        batch_size: int = 100,
    ) -> None:
        super().__init__(env, max_expansions=max_expansions, batch_size=batch_size)

    def search(
        self,
        state: torch.Tensor,
        piece_mask: torch.Tensor,
        *,
        track_path: bool = False,
    ):
        """Run A* for a single state towards a piece mask subgoal"""
        state = state.to(device=self.device)
        piece_mask = piece_mask.to(self.device)

        # Check if already solved
        if self.env.check_if_solved(state.unsqueeze(0), piece_mask).item():
            return SearchResult(
                solved=True,
                num_moves=0,
                num_expansions=0,
                solved_state=state.clone(),
                move_path=[],
            )

        counter = itertools.count()
        open_list: list[tuple[float, int, int, tuple[int, ...], torch.Tensor]] = []
        closed: set[tuple[int, ...]] = set()

        h0 = 0  # TODO: keep the heuristic to 0 for now, so A* degenerates to dijkstra, which should be fine on the small puzzle
        state_key = tuple(state.tolist())
        heapq.heappush(open_list, (h0, next(counter), 0, state_key, state))

        expansions = 0

        # Parent pointers for path reconstruction: child_key -> (parent_key, action_id)
        came_from: dict[tuple[int, ...], tuple[tuple[int, ...], int]] | None = (
            {} if track_path else None
        )
