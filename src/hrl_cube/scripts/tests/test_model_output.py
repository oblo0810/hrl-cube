"""
Simple test: scramble a cube n times and print model output.
"""

import torch
import torch.nn.functional as F
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hrl_cube.environments.cube2 import Cube2x2Batch, apply_sticker_mask
from hrl_cube.models.model import ResNetModel


def load_model(model_path: str, device: torch.device) -> ResNetModel:
    """Load a saved model from disk."""
    # Try loading with state_dim=48 first (default), fall back to 24 if needed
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

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # Load model
    print(f"Loading model from {args.model}...")
    model = load_model(args.model, device)

    # Create environment and scramble
    env = Cube2x2Batch(batch_size=1, device=device)
    k_values = torch.tensor([4], device=device)  # All stickers visible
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

    # Build human-readable scramble sequence for the first cube
    scramble_moves = []
    if action_ids is not None and num_moves_for_cube > 0:
        # action_ids shape: [max_len, batch_size]
        seq = action_ids[:num_moves_for_cube, 0].tolist()
        for a in seq:
            scramble_moves.append(env.move_names[int(a)])

    print(
        f"Cube scrambled with {args.scramble} random moves (applied {num_moves_for_cube} moves)\n"
    )
    if scramble_moves:
        print("Scramble sequence:", " ".join(scramble_moves))
    else:
        print("Scramble sequence: <none>")

    # Prepare cube state for model
    state_one_hot = F.one_hot(env.state, num_classes=6).float()
    masked_state = apply_sticker_mask(state_one_hot, env.mask)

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
    move_names = ("U", "U'", "D", "D'", "F", "F'", "B", "B'", "L", "L'", "R", "R'")
    for i, name in enumerate(move_names):
        cost = next_state_costs[0, i].item()
        print(f"  {i:2d}. {name:3s} -> cost: {cost:7.4f}")

    min_cost_action = next_state_costs.argmin(dim=1)[0].item()
    min_cost = next_state_costs.min().item()
    print(f"\nBest action: {move_names[min_cost_action]} (cost: {min_cost:.4f})")
    print("=" * 60)


if __name__ == "__main__":
    main()
