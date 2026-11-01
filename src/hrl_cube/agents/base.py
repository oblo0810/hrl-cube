from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass

import torch

from hrl_cube.environments.environment import Environment
from hrl_cube.heuristics.base import MaskedHeuristic, ZeroHeuristic


@dataclass
class SearchResult:
    """Result of a single search towards a piece-mask subgoal."""

    solved: bool
    num_moves: int  # -1 when unsolved
    num_expansions: int
    solved_state: torch.Tensor | None = None
    move_path: list[int] | None = None  # action indices into env.move_names


class SearchAgent:
    """Batch Weighted A* Search (BWAS, from DeepCubeA) towards a piece mask.

    The agent owns the search; the ``MaskedHeuristic`` owns the guidance. That
    split is the whole point of this class: a learned value network, a pattern
    database and a hand-written bound all plug into the same loop, so agents
    differ only in which heuristic they carry and how they weight it. All
    puzzle mechanics (move expansion, goal checking) stay in the environment,
    so nothing here is cube-specific.

    Args:
        env: Environment used for move expansion and goal checking.
        heuristic: Guidance for the search. Defaults to ``ZeroHeuristic``,
            which degenerates the search to Dijkstra.
        max_expansions: Budget per search before declaring failure.
        weight: Heuristic weight (``w >= 1``). ``w = 1`` is standard A*, and is
            optimal when the heuristic is admissible.
        batch_size: Number of open-list nodes to expand per search iteration.
            ``1`` gives textbook (unbatched) A*.
    """

    def __init__(
        self,
        env: Environment,
        *,
        heuristic: MaskedHeuristic | None = None,
        max_expansions: int = 1_000,
        weight: float = 1.0,
        batch_size: int = 100,
    ) -> None:
        self.env = env
        self.device = env.device
        self.heuristic = heuristic if heuristic is not None else ZeroHeuristic()
        self.max_expansions = max_expansions
        self.weight = weight
        self.batch_size = batch_size
        self.num_actions = env.num_actions

    # -- public API ---------------------------------------------------------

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
        state = state.to(self.device)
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

        # Open list: (f, tiebreaker, g, state_tuple, state_tensor)
        counter = itertools.count()
        open_list: list[tuple[float, int, int, tuple[int, ...], torch.Tensor]] = []
        closed: set[tuple[int, ...]] = set()

        h0 = self._heuristic(state.unsqueeze(0), piece_mask).item()
        state_key = tuple(state.tolist())
        heapq.heappush(
            open_list, (h0 * self.weight, next(counter), 0, state_key, state)
        )

        expansions = 0

        # Parent pointers for path reconstruction: child_key -> (parent_key, action_id)
        came_from: dict[tuple[int, ...], tuple[tuple[int, ...], int]] | None = (
            {} if track_path else None
        )

        while open_list and expansions < self.max_expansions:
            # --- Pop a batch of nodes from the open list ---
            batch_nodes: list[
                tuple[float, int, int, tuple[int, ...], torch.Tensor]
            ] = []
            while open_list and len(batch_nodes) < self.batch_size:
                node = heapq.heappop(open_list)
                if node[3] in closed:
                    continue
                batch_nodes.append(node)

            if not batch_nodes:
                break

            # Mark as closed
            for node in batch_nodes:
                closed.add(node[3])
            expansions += len(batch_nodes)

            # --- Expand all nodes in parallel ---
            parent_states = torch.stack([n[4] for n in batch_nodes])  # [B, state_dim]
            parent_gs = [n[2] for n in batch_nodes]
            children = self._expand(parent_states)  # [B, num_actions, state_dim]

            # --- Goal check (batched) ---
            flat_children = children.reshape(
                -1, self.env.state_dim
            )  # [B*num_actions, state_dim]
            solved_flat = self.env.check_if_solved(flat_children, piece_mask)
            solved_matrix = solved_flat.view(len(batch_nodes), self.num_actions)

            for i, node in enumerate(batch_nodes):
                if solved_matrix[i].any().item():
                    solved_action = solved_matrix[i].nonzero(as_tuple=True)[0][0].item()
                    goal_state = children[i, solved_action]
                    path = (
                        self._reconstruct_path(
                            came_from, batch_nodes[i][3], solved_action
                        )
                        if track_path
                        else None
                    )
                    return SearchResult(
                        solved=True,
                        num_moves=parent_gs[i] + 1,
                        num_expansions=expansions,
                        solved_state=goal_state,
                        move_path=path,
                    )

            # --- Filter unseen children and compute heuristics ---
            new_children: list[torch.Tensor] = []
            new_meta: list[tuple[int, tuple[int, ...]]] = []  # (parent_g, key)

            for i in range(len(batch_nodes)):
                g = parent_gs[i] + 1
                for a in range(self.num_actions):
                    child = children[i, a]
                    key = tuple(child.tolist())
                    if key not in closed:
                        new_children.append(child)
                        new_meta.append((g, key))
                        if came_from is not None and key not in came_from:
                            came_from[key] = (batch_nodes[i][3], a)

            if not new_children:
                continue

            child_states = torch.stack(new_children)  # [N, state_dim]
            h_values = self._heuristic(child_states, piece_mask)  # [N]

            for idx, (g, key) in enumerate(new_meta):
                f = g + self.weight * h_values[idx].item()
                heapq.heappush(
                    open_list,
                    (f, next(counter), g, key, new_children[idx]),
                )

        return SearchResult(solved=False, num_moves=-1, num_expansions=expansions)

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

    @torch.no_grad()
    def greedy_solve_batch(
        self,
        states: torch.Tensor,
        piece_masks: torch.Tensor,
        max_steps: int = 15,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs a fully vectorized, purely greedy search on the GPU.

        This entirely bypasses A* search and the Python GIL. It evaluates all
        actions for all B states in parallel, picks the best one according to
        the heuristic, and updates the state.
        """
        b = states.shape[0]
        current_states = states.clone()
        move_counts = torch.zeros(b, dtype=torch.long, device=self.device)

        # Initial check
        solved_flags = self.env.check_if_solved(current_states, piece_masks)

        active_mask = ~solved_flags

        for step in range(max_steps):
            if not active_mask.any():
                break

            active_indices = active_mask.nonzero(as_tuple=True)[0]
            active_states = current_states[active_indices]
            active_piece_masks = piece_masks[active_indices]

            # Expand all actions for active states -> [active_B, num_actions, state_dim]
            children = self._expand(active_states)
            flat_children = children.reshape(-1, self.env.state_dim)

            # Evaluate heuristic for all children
            expanded_masks = (
                active_piece_masks.unsqueeze(1)
                .expand(-1, self.num_actions, -1)
                .reshape(-1, self.env.mask_dim)
            )
            costs = self._heuristic(flat_children, expanded_masks).view(
                len(active_indices), self.num_actions
            )

            # Rule out no-op children. Environments with position-dependent move
            # legality (the 15-puzzle, where the blank cannot leave the board) pad
            # their expansion with children identical to the parent so the action
            # dimension stays fixed. Since this argmin is deterministic, selecting
            # one re-derives the same state and the same costs on the next
            # iteration, trapping the episode for every remaining step. The cube
            # and pancake moves all change the state, so this masks nothing there.
            is_noop = (children == active_states.unsqueeze(1)).all(dim=-1)
            costs = costs.masked_fill(is_noop, float("inf"))

            # Pick best move (lowest cost)
            _, best_actions = torch.min(costs, dim=1)

            # Transition to best state
            next_states = children[torch.arange(len(active_indices)), best_actions]

            current_states[active_indices] = next_states
            move_counts[active_indices] += 1

            # Check if solved
            newly_solved = self.env.check_if_solved(next_states, active_piece_masks)

            # Update tracking tensors
            solved_flags[active_indices[newly_solved]] = True
            active_mask[active_indices[newly_solved]] = False

        # Mark failures
        move_counts[active_mask] = -1

        # Return states (it will return the partially solved states for failed ones too, which is fine)
        return move_counts, solved_flags, current_states

    # -- internals ----------------------------------------------------------

    def _heuristic(
        self,
        states: torch.Tensor,
        piece_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate the heuristic on ``[N, state_dim]`` states. Returns ``[N]``.

        ``piece_mask`` is either ``[mask_dim]`` (shared by the batch) or
        ``[N, mask_dim]``; both forms are what the environments' masking
        helpers accept.
        """
        return self.heuristic(states, piece_mask)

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
