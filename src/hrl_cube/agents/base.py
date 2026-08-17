from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch

from hrl_cube.environments.environment import Environment


@dataclass
class SearchResult:
    """Result of a single search towards a piece-mask subgoal."""

    solved: bool
    num_moves: int  # -1 when unsolved
    num_expansions: int
    solved_state: torch.Tensor | None = None
    move_path: list[int] | None = None  # action indices into env.move_names


class SearchAgent(ABC):
    """Base class for agents that search for a piece-mask subgoal.

    Holds the state shared by every search agent (environment, device, search
    budget) and provides the environment-agnostic helpers -- batched solving and
    path reconstruction -- so subclasses only have to implement ``search``.

    Args:
        env: Environment used for move expansion and goal checking.
        max_expansions: Budget per search before declaring failure.
        batch_size: Number of open-list nodes to expand per search iteration.
    """

    def __init__(
        self,
        env: Environment,
        *,
        max_expansions: int = 1_000,
        batch_size: int = 100,
    ) -> None:
        self.env = env
        self.device = env.device
        self.max_expansions = max_expansions
        self.batch_size = batch_size
        self.num_actions = env.num_actions

    # -- public API ---------------------------------------------------------

    @abstractmethod
    def search(
        self,
        state: torch.Tensor,
        piece_mask: torch.Tensor,
        *,
        track_path: bool = False,
    ) -> SearchResult:
        """Search for a solution to ``piece_mask`` starting from ``state``.

        Args:
            state: ``[state_dim]`` integer tensor -- the scrambled state.
            piece_mask: ``[mask_dim]`` bool/int tensor -- which pieces must be solved.
            track_path: If ``True``, reconstruct and return the move sequence.

        Returns:
            A ``SearchResult`` with solved flag, move count, expansions,
            and optionally the solved state and move path.
        """

    def solve_batch(
        self,
        states: torch.Tensor,
        piece_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run independent searches for a batch of states.

        Args:
            states: ``[N, state_dim]`` integer tensor of scrambled states.
            piece_masks: ``[N, mask_dim]`` tensor of piece-mask subgoals.

        Returns:
            move_counts: ``[N]`` int tensor (``-1`` = failure).
            solved_flags: ``[N]`` bool tensor.
            solved_states: ``[N, state_dim]`` tensor with the updated state for successful searches (original state for failures).
        """
        n = states.shape[0]
        move_counts = torch.full((n,), -1, dtype=torch.long, device=self.device)
        solved_flags = torch.zeros(n, dtype=torch.bool, device=self.device)
        solved_states = states.clone()

        for i in range(n):
            result = self.search(states[i], piece_masks[i])
            move_counts[i] = result.num_moves
            solved_flags[i] = result.solved
            if result.solved and result.solved_state is not None:
                solved_states[i] = result.solved_state

        return move_counts, solved_flags, solved_states

    # -- internals ----------------------------------------------------------

    def _expand(self, states: torch.Tensor) -> torch.Tensor:
        """Apply all valid actions to each state. Returns ``[B, num_actions, state_dim]``."""
        return self.env.expand(states)

    @staticmethod
    def _reconstruct_path(
        came_from: dict[tuple[int, ...], tuple[tuple[int, ...], int]],
        goal_parent_key: tuple[int, ...],
        goal_action: int,
    ) -> list[int]:
        """Trace parent pointers back to the start and return the action sequence."""
        path = [goal_action]
        current = goal_parent_key
        while current in came_from:
            parent_key, action = came_from[current]
            path.append(action)
            current = parent_key
        path.reverse()
        return path
