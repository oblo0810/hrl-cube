"""
Test script: scramble a cube and print model output.
Uses shared utilities to minimize duplication.
"""

import torch
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hrl_cube.environments.cube2 import Cube2x2Batch
from hrl_cube.scripts.tests import load_model, get_scramble_sequence, print_model_costs, print_cube_state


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
    k_values = torch.tensor([8], device=device)  # All stickers visible
    scramble_res = env.scramble(args.scramble, k_values=k_values, return_action_ids=True)

    # Extract scramble sequence
    if isinstance(scramble_res, tuple):
        lengths, action_ids = scramble_res
    else:
        lengths = scramble_res
        action_ids = None

    scramble_moves = get_scramble_sequence(action_ids, lengths, env.move_names)

    print(f"Cube scrambled with {args.scramble} random moves (applied {len(scramble_moves)} moves)\n")
    if scramble_moves:
        print("Scramble sequence:", " ".join(scramble_moves))
    else:
        print("Scramble sequence: <none>")
    print()

    # Print cube state and model output
    print_cube_state(env)
    print_model_costs(model, env, env.move_names)


if __name__ == "__main__":
    main()

