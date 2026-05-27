"""
Test script: scramble cube with optional custom mask and print model output.
Supports setting exact mask or generating random mask with k visible positions.
"""

import torch
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hrl_cube.environments.cube2 import Cube2x2Batch, sample_visible_stickers
from hrl_cube.scripts.tests import load_model, get_scramble_sequence, print_model_costs, print_cube_state


def parse_mask_string(mask_str: str) -> torch.Tensor:
    """Parse a mask from string format '1,0,1,1,...' into a tensor."""
    values = [int(x.strip()) for x in mask_str.split(",")]
    if len(values) != 24:
        raise ValueError(f"Mask must have exactly 24 values, got {len(values)}")
    return torch.tensor([values], dtype=torch.bool)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Test model output with scrambled and masked cube")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to saved model checkpoint",
    )
    parser.add_argument(
        "--scramble",
        type=int,
        default=3,
        help="Number of random moves to scramble the cube",
    )
    parser.add_argument(
        "--mask-k",
        type=int,
        default=None,
        help="Number of visible corner positions (k) out of 8. Lower k = more pieces masked. If not set, mask is fully visible.",
    )
    parser.add_argument(
        "--mask",
        type=str,
        default=None,
        help="Exact mask as comma-separated 24 values (1=visible, 0=masked), e.g. '1,0,1,1,1,0,...'",
    )

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # Load model
    print(f"Loading model from {args.model}...")
    model = load_model(args.model, device)

    # Create environment and scramble
    env = Cube2x2Batch(batch_size=1, device=device)
    env.reset()

    # Apply scramble
    if args.scramble > 0:
        k_values_scramble = torch.tensor([8], device=device)  # All visible for scramble
        scramble_res = env.scramble(args.scramble, k_values=k_values_scramble, return_action_ids=True)

        if isinstance(scramble_res, tuple):
            lengths, action_ids = scramble_res
        else:
            lengths = scramble_res
            action_ids = None

        scramble_moves = get_scramble_sequence(action_ids, lengths, env.move_names)
        print(f"Scramble: {' '.join(scramble_moves) if scramble_moves else '<none>'}")
        print(f"Applied {len(scramble_moves)} moves\n")
    else:
        scramble_moves = []
        print("No scramble applied\n")

    # Apply mask
    if args.mask is not None:
        # Use exact mask
        mask_tensor = parse_mask_string(args.mask)
        env.set_mask(mask_tensor)
        num_visible = int(mask_tensor.sum().item())
        print(f"Mask: custom mask with {num_visible} visible stickers")
    elif args.mask_k is not None:
        # Use k-based random mask
        k_values = torch.tensor([args.mask_k], device=device)
        mask = sample_visible_stickers(k_values, device)
        env.set_mask(mask)
        num_visible = int(mask.sum().item())
        print(f"Mask: k={args.mask_k} → {num_visible} visible stickers out of 24")
    else:
        # All visible
        num_visible = 24
        print("Mask: all stickers visible")

    print()

    # Print cube state and model output
    print_cube_state(env)
    print_model_costs(model, env, env.move_names)


if __name__ == "__main__":
    main()

