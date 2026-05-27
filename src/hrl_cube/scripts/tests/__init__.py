"""
Shared utilities for model testing scripts.
"""

import torch
import torch.nn.functional as F
from typing import Optional
from pathlib import Path
import sys

from hrl_cube.environments.cube2 import Cube2x2Batch, apply_sticker_mask
from hrl_cube.models.model import ResNetModel


def load_model(model_path: str, device: torch.device) -> ResNetModel:
    """Load a saved model from disk, auto-detecting state_dim."""
    for state_dim in [48, 24]:
        try:
            model = ResNetModel(
                state_dim=state_dim,
                one_hot_depth=6,
                h1_dim=1024,
                resnet_dim=256,
                num_resnet_blocks=2,
                out_dim=1,
                batch_norm=True,
            ).to(device)
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.eval()
            print(f"Loaded model with state_dim={state_dim}\n")
            return model
        except RuntimeError:
            continue

    raise RuntimeError(f"Could not load model from {model_path}")


def get_scramble_sequence(
    action_ids: Optional[torch.Tensor],
    lengths: torch.Tensor,
    move_names: tuple,
    batch_idx: int = 0,
) -> list[str]:
    """Extract human-readable scramble sequence from action IDs."""
    if action_ids is None:
        return []

    num_moves = int(lengths[batch_idx].item()) if isinstance(lengths, torch.Tensor) else int(lengths[batch_idx])
    if num_moves == 0:
        return []

    # action_ids shape: [max_len, batch_size]
    seq = action_ids[:num_moves, batch_idx].tolist()
    return [move_names[int(a)] for a in seq]


def print_model_costs(model: ResNetModel, env: Cube2x2Batch, move_names: tuple):
    """Print model output and per-action costs for current state."""
    # Prepare current state for model
    state_one_hot = F.one_hot(env.state, num_classes=6).float()
    masked_state = apply_sticker_mask(state_one_hot, env.mask)

    # Get current state value
    with torch.no_grad():
        model_output = model(masked_state)

    # Get next states and their costs
    next_states, next_masks = env.get_next_states_and_masks()
    with torch.no_grad():
        next_state_costs = model(
            apply_sticker_mask(
                F.one_hot(next_states.view(-1, 24).long(), num_classes=6).float(),
                next_masks.view(-1, 24),
            )
        ).view(1, 12)

    print("=" * 60)
    print("MODEL OUTPUT")
    print("=" * 60)
    print(f"Current state value: {model_output.item():.4f}\n")

    print("Cost for each action:")
    for i, name in enumerate(move_names):
        cost = next_state_costs[0, i].item()
        print(f"  {i:2d}. {name:3s} -> cost: {cost:7.4f}")

    min_cost_action = next_state_costs.argmin(dim=1)[0].item()
    min_cost = next_state_costs.min().item()
    print(f"\nBest action: {move_names[min_cost_action]} (cost: {min_cost:.4f})")
    print("=" * 60)


def print_cube_state(env: Cube2x2Batch):
    """Print cube state and mask information."""
    print("=" * 60)
    print("CURRENT STATE")
    print("=" * 60)
    print(f"State tensor: {env.state}")
    print(f"State shape: {env.state.shape}")
    print(f"Mask (visible=True): {env.mask}")
    print()

