"""
Simple test: scramble a cube n times and print model output.
"""

import torch
import torch.nn.functional as F
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hrl_cube.environments import make_env
from hrl_cube.models.model import ResNetModel
from hrl_cube.scripts.utils import load_model


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Test model output on scrambled cube")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to saved model checkpoint",
    )
    parser.add_argument(
        "--scramble",
        type=int,
        default=5,
        help="Number of random moves to scramble the cube",
    )
    parser.add_argument(
        "--env",
        type=str,
        default="Cube2x2Batch",
        help="Environment to use",
    )

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # Load model
    print(f"Loading model from {args.model}...")
    model = load_model(args.model, device)

    # Create environment and scramble
    env = make_env(args.env, batch_size=1, device=device)
    k_values = torch.tensor([env.mask_dim], device=device)  # All pieces visible
    scramble_res = env.scramble(
        args.scramble, k_values=k_values, return_action_ids=True
    )

    # scramble_res may be just lengths (backwards compatible) or (lengths, action_ids)
    if isinstance(scramble_res, tuple):
        lengths, action_ids = scramble_res
    else:
        lengths = scramble_res
        action_ids = None

    num_moves_for_cube = (
        int(lengths[0].item()) if isinstance(lengths, torch.Tensor) else int(lengths[0])
    )

    # Build human-readable scramble sequence
    scramble_moves = []
    if action_ids is not None and num_moves_for_cube > 0:
        # action_ids shape: [max_len, batch_size]
        seq = action_ids[:num_moves_for_cube, 0].tolist()
        for a in seq:
            scramble_moves.append(env.move_names[int(a)])

    print(
        f"Environment: {args.env} scrambled with {args.scramble} random moves (applied {num_moves_for_cube} moves)\n"
    )
    if scramble_moves:
        print("Scramble sequence:", " ".join(scramble_moves))
    else:
        print("Scramble sequence: <none>")

    # Prepare state for model
    masked_state = env.get_masked_states(env.state, env.mask)

    # Get model output
    with torch.no_grad():
        model_output = model(masked_state)

    print("=" * 60)
    print("CURRENT STATE")
    print("=" * 60)
    print(f"State tensor: {env.state}")
    print(f"State shape: {env.state.shape}")
    print(f"Mask: {env.mask}")
    print()

    # Get next states and their costs
    next_states, next_masks = env.get_next_states_and_masks()
    num_actions = next_states.shape[1]
    
    with torch.no_grad():
        flat_next_states = next_states.view(-1, env.state_dim)
        flat_next_masks = next_masks.view(-1, env.mask_dim)
        masked_next_states = env.get_masked_states(flat_next_states, flat_next_masks)
        next_state_costs = model(masked_next_states).view(1, num_actions)

    print("=" * 60)
    print("MODEL OUTPUT")
    print("=" * 60)
    print(f"Current state value: {model_output.item():.4f}\n")

    print("Cost for each action:")
    for i in range(num_actions):
        cost = next_state_costs[0, i].item()
        name = env.move_names[i]
        print(f"  {i:2d}. {name:3s} -> cost: {cost:7.4f}")

    min_cost_action = next_state_costs.argmin(dim=1)[0].item()
    min_cost = next_state_costs.min().item()
    print(f"\nBest action: {env.move_names[min_cost_action]} (cost: {min_cost:.4f})")
    print("=" * 60)


if __name__ == "__main__":
    main()
