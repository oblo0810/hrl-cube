from __future__ import annotations

import heapq
import itertools
import json
import os
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from hrl_cube.environments.cube2 import (
    Cube2x2Batch,
    apply_sticker_mask,
    get_sticker_mask_from_piece_mask,
)


@dataclass
class ModelConfig:
    state_dim: int = 24  # Redundant goal state dropped
    one_hot_depth: int = 6
    h1_dim: int = 1024
    resnet_dim: int = 256
    num_resnet_blocks: int = 2
    out_dim: int = 1
    batch_norm: bool = True

    def save(self, save_dir: str):
        config_path = os.path.join(save_dir, "model_config.json")

        with open(config_path, "w") as f:
            json.dump(asdict(self), f, indent=4)


class ResNetBlock(nn.Module):
    """A standard fully-connected ResNet block."""

    def __init__(self, dim: int, batch_norm: bool):
        super().__init__()

        layers: list[nn.Module] = [nn.Linear(dim, dim)]
        if batch_norm:
            layers.append(nn.BatchNorm1d(dim))

        layers.append(nn.ReLU())
        layers.append(nn.Linear(dim, dim))

        if batch_norm:
            layers.append(nn.BatchNorm1d(dim))

        # Group the block operations into a Sequential container
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The residual connection
        return F.relu(self.block(x) + x)


class ResNetModel(nn.Module):
    def __init__(
        self,
        state_dim: int,
        one_hot_depth: int,
        h1_dim: int,
        resnet_dim: int,
        num_resnet_blocks: int,
        out_dim: int,
        batch_norm: bool,
    ):
        super().__init__()
        self.one_hot_depth = one_hot_depth
        self.state_dim = state_dim

        # 1. Input dimension calculation
        in_features = (
            self.state_dim * self.one_hot_depth
            if self.one_hot_depth > 0
            else self.state_dim
        )

        # 2. Build initial layers using nn.Sequential
        initial_layers: list[nn.Module] = [nn.Linear(in_features, h1_dim)]
        if batch_norm:
            initial_layers.append(nn.BatchNorm1d(h1_dim))
        initial_layers.append(nn.ReLU())

        initial_layers.append(nn.Linear(h1_dim, resnet_dim))
        if batch_norm:
            initial_layers.append(nn.BatchNorm1d(resnet_dim))
        initial_layers.append(nn.ReLU())

        self.input_net = nn.Sequential(*initial_layers)

        # 3. Build ResNet blocks
        # Using nn.Sequential avoids the need to iterate through a ModuleList in the forward pass
        self.blocks = nn.Sequential(
            *[ResNetBlock(resnet_dim, batch_norm) for _ in range(num_resnet_blocks)]
        )

        # 4. Output layer
        self.fc_out = nn.Linear(resnet_dim, out_dim)

    def forward(self, states_nnet: torch.Tensor) -> torch.Tensor:
        x = states_nnet

        # --- Dynamic Preprocessing ---

        if x.dim() == 3:
            # SCENARIO A: Data is already one-hot encoded (from Curriculum Dataset)
            # Shape is [Batch, 48, 6] -> We just need to cast to float and flatten
            x = x.float()
            x = torch.flatten(x, start_dim=1)

        elif self.one_hot_depth > 0:
            # SCENARIO B: Data is raw integers (from standard inference later)
            # Shape is [Batch, 48] -> We need to one-hot encode, then flatten
            x = F.one_hot(x.long(), self.one_hot_depth).float()
            x = torch.flatten(x, start_dim=1)

        else:
            # SCENARIO C: Continuous state inputs (no one-hot needed)
            x = x.float()

        # --- Forward Pass ---

        x = self.input_net(x)
        x = self.blocks(x)
        x = self.fc_out(x)

        return x


# ---------------------------------------------------------------------------
# WorkerAgent – Batch Weighted A* Search (BWAS) from DeepCubeA
# ---------------------------------------------------------------------------


@dataclass
class SearchResult:
    """Result of a single A* search."""

    solved: bool
    num_moves: int  # -1 when unsolved
    num_expansions: int
    solved_state: torch.Tensor | None = None
    move_path: list[int] | None = None  # action indices into env.move_names


class WorkerAgent:
    """Performs Batch Weighted A* Search (BWAS) towards a piece-mask subgoal.

    Uses a trained value network as the heuristic and delegates all cube
    mechanics (move expansion, goal checking) to a ``Cube2x2Batch`` instance.

    Args:
        heuristic_model: Trained value network (``ResNetModel``).
        env: ``Cube2x2Batch`` used for move permutations and goal checking.
        max_expansions: Budget per search before declaring failure.
        weight: Heuristic weight (``w >= 1``). ``w = 1`` is standard A*.
        batch_size: Number of open-list nodes to expand per iteration of BWAS.
    """

    def __init__(
        self,
        heuristic_model: ResNetModel,
        env: Cube2x2Batch,
        *,
        max_expansions: int = 1_000,
        weight: float = 1.0,
        batch_size: int = 100,
    ) -> None:
        self.model = heuristic_model
        self.env = env
        self.device = env.device
        self.max_expansions = max_expansions
        self.weight = weight
        self.batch_size = batch_size
        self.num_actions = env.move_perm.shape[0]  # 12

    # -- public API ---------------------------------------------------------

    def search(
        self,
        state: torch.Tensor,
        piece_mask: torch.Tensor,
        *,
        track_path: bool = False,
    ) -> SearchResult:
        """Run BWAS for a single state towards a piece-mask subgoal.

        Args:
            state: ``[24]`` integer tensor – the scrambled cube state.
            piece_mask: ``[8]`` bool/int tensor – which pieces must be solved.
            track_path: If ``True``, reconstruct and return the move sequence.

        Returns:
            A ``SearchResult`` with solved flag, move count, expansions,
            and optionally the solved state and move path.
        """
        state = state.to(self.device)
        piece_mask = piece_mask.to(self.device)

        # Check if already solved
        sticker_mask = get_sticker_mask_from_piece_mask(
            state.unsqueeze(0),
            piece_mask,
        )
        if self.env.check_if_solved(state.unsqueeze(0), sticker_mask).item():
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
            parent_states = torch.stack([n[4] for n in batch_nodes])  # [B, 24]
            parent_gs = [n[2] for n in batch_nodes]
            children = self._expand(parent_states)  # [B, 12, 24]

            # --- Goal check (batched) ---
            flat_children = children.view(-1, self.env.state_dim)  # [B*12, 24]
            flat_masks = get_sticker_mask_from_piece_mask(flat_children, piece_mask)
            solved_flat = self.env.check_if_solved(flat_children, flat_masks)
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

            child_states = torch.stack(new_children)  # [N, 24]
            h_values = self._heuristic(child_states, piece_mask)  # [N]

            for idx, (g, key) in enumerate(new_meta):
                f = g + self.weight * h_values[idx].item()
                heapq.heappush(
                    open_list,
                    (f, next(counter), g, key, new_children[idx]),
                )

        return SearchResult(solved=False, num_moves=-1, num_expansions=expansions)

    def _reconstruct_path(
        self,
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

    def solve_batch(
        self,
        states: torch.Tensor,
        piece_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run independent searches for a batch of states.

        Args:
            states: ``[N, 24]`` integer tensor of scrambled states.
            piece_masks: ``[N, 8]`` tensor of piece-mask subgoals.

        Returns:
            move_counts: ``[N]`` int tensor (``-1`` = failure).
            solved_flags: ``[N]`` bool tensor.
            solved_states: ``[N, 24]`` tensor with the updated state for successful searches (original state for failures).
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

        This entirely bypasses A* search and the Python GIL. It evaluates all 12 moves
        for all B cubes in parallel, picks the best one according to the heuristic,
        and updates the state.
        """
        b = states.shape[0]
        current_states = states.clone()
        move_counts = torch.zeros(b, dtype=torch.long, device=self.device)

        # Initial check
        sticker_masks = get_sticker_mask_from_piece_mask(current_states, piece_masks)
        solved_flags = self.env.check_if_solved(current_states, sticker_masks)

        active_mask = ~solved_flags

        for step in range(max_steps):
            if not active_mask.any():
                break

            active_indices = active_mask.nonzero(as_tuple=True)[0]
            active_states = current_states[active_indices]
            active_piece_masks = piece_masks[active_indices]

            # Expand all 12 moves for active states -> [active_B, 12, 24]
            # Expand all actions for active states -> [num_active, num_actions, state_dim]
            children = self._expand(active_states)
            flat_children = children.view(-1, self.env.state_dim)

            # Evaluate heuristic for all B*num_actions children
            expanded_masks = (
                active_piece_masks.unsqueeze(1).expand(-1, self.num_actions, -1).reshape(-1, self.env.num_pieces)
            )
            costs = self._heuristic(flat_children, expanded_masks).view(
                num_active, self.num_actions
            )

            # Pick best move (lowest cost)
            _, best_actions = torch.min(costs, dim=1)

            # Transition to best state
            next_states = children[torch.arange(len(active_indices)), best_actions]

            current_states[active_indices] = next_states
            move_counts[active_indices] += 1

            # Check if solved
            next_sticker_masks = get_sticker_mask_from_piece_mask(
                next_states, active_piece_masks
            )
            newly_solved = self.env.check_if_solved(next_states, next_sticker_masks)

            # Update tracking tensors
            solved_flags[active_indices[newly_solved]] = True
            active_mask[active_indices[newly_solved]] = False

        # Mark failures
        move_counts[active_mask] = -1

        # Return states (it will return the partially solved states for failed ones too, which is fine)
        return move_counts, solved_flags, current_states

    # -- internals ----------------------------------------------------------

    def _expand(self, states: torch.Tensor) -> torch.Tensor:
        """Apply all 12 moves to each state. Returns ``[B, 12, 24]``."""
        perm = self.env.move_perm.unsqueeze(0).expand(states.shape[0], -1, -1)
        states_exp = states.unsqueeze(1).expand(-1, self.num_actions, -1)
        return torch.gather(states_exp, 2, perm)

    @torch.no_grad()
    def _heuristic(
        self,
        states: torch.Tensor,
        piece_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate the value network on masked states. Returns ``[N]``."""
        sticker_masks = get_sticker_mask_from_piece_mask(states, piece_mask)
        one_hot = F.one_hot(states.long(), num_classes=6).float()
        masked = apply_sticker_mask(one_hot, sticker_masks)
        self.model.eval()
        return self.model(masked).squeeze(-1)
