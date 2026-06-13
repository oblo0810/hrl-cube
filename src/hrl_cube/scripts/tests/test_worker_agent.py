"""
Test script: scramble a cube and use WorkerAgent (BWAS) to solve only
the 4 white-face pieces (piece IDs 0-3, i.e. UBL, UBR, UFR, UFL).
"""

import torch
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hrl_cube.environments.cube2 import Cube2x2Batch, get_sticker_mask_from_piece_mask
from hrl_cube.models.model import WorkerAgent
from hrl_cube.scripts.tests import load_model, get_scramble_sequence, print_cube_state


# Pieces 0-3 contain white (color 0); pieces 4-7 do not.
WHITE_PIECE_MASK = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.long)

"""
run with
python -m hrl_cube.scripts.tests.test_worker_agent --model saved_models/2026-06-09_18-19-10/model_final.pt --scramble 5 --max-expansions 1000 --weight 1.0
"""


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Test WorkerAgent BWAS on white pieces"
    )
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
        help="Max number of scramble moves",
    )
    parser.add_argument(
        "--max-expansions",
        type=int,
        default=1000,
        help="A* expansion budget",
    )
    parser.add_argument(
        "--weight",
        type=float,
        default=1.0,
        help="Heuristic weight for weighted A*",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="BWAS batch size",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # --- Load model ---
    print(f"Loading model from {args.model}...")
    model = load_model(args.model, device)

    # --- Create environment and scramble ---
    env = Cube2x2Batch(batch_size=1, device=device)
    k_values = torch.tensor([8], device=device)  # All stickers visible
    scramble_res = env.scramble(
        args.scramble, k_values=k_values, return_action_ids=True
    )

    if isinstance(scramble_res, tuple):
        lengths, action_ids = scramble_res
    else:
        lengths, action_ids = scramble_res, None

    scramble_moves = get_scramble_sequence(action_ids, lengths, env.move_names)
    print(f"Scrambled with up to {args.scramble} moves (applied {len(scramble_moves)})")
    print(
        f"Scramble sequence: {' '.join(scramble_moves) if scramble_moves else '<none>'}\n"
    )

    print_cube_state(env)

    # --- Check if white pieces are already solved ---
    piece_mask = WHITE_PIECE_MASK.to(device)
    sticker_mask = get_sticker_mask_from_piece_mask(env.state, piece_mask)

    print("=" * 60)
    print("MASKED STATE")
    print("=" * 60)
    masked_state = torch.where(
        sticker_mask.bool(), env.state, torch.tensor(-1, device=device)
    )
    print(f"Masked State tensor: {masked_state}")
    print(f"Sticker Mask (visible=True): {sticker_mask.bool()}")
    print()

    already_solved = env.check_if_solved(env.state, sticker_mask).item()
    print(f"White pieces already solved: {already_solved}\n")

    # --- Run BWAS ---
    worker = WorkerAgent(
        heuristic_model=model,
        env=env,
        max_expansions=args.max_expansions,
        weight=args.weight,
        batch_size=args.batch_size,
    )

    print("Running Batch Weighted A* Search...")
    result = worker.search(env.state.squeeze(0), piece_mask)

    print(f"\n{'=' * 60}")
    print("SEARCH RESULT")
    print(f"{'=' * 60}")
    print(f"  Solved:     {result.solved}")
    print(f"  Moves:      {result.num_moves}")
    print(f"  Expansions: {result.num_expansions}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
