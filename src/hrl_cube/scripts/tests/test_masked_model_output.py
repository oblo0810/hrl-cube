"""
Test: load model, manually mask pieces, and print model output.
"""

import torch
import torch.nn.functional as F
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hrl_cube.environments.cube2 import (
    Cube2x2Batch,
    apply_sticker_mask,
    sample_visible_stickers,
)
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

    parser = argparse.ArgumentParser(
        description="Test model output with manually masked cube"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to saved model checkpoint",
    )
    parser.add_argument(
        "--mask-k",
        type=int,
        default=4,
        help="Number of visible corner positions (k) out of 8. Lower k = more pieces masked.",
    )

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # Load model
    print(f"Loading model from {args.model}...")
    model = load_model(args.model, device)

    # Create environment: solved cube
    env = Cube2x2Batch(batch_size=1, device=device)
    env.reset()

    # Generate a random mask with k visible positions
    k_values = torch.tensor([args.mask_k], device=device)
    mask = sample_visible_stickers(k_values, device)
    env.set_mask(mask)

    # Count visible/masked stickers
    num_visible = int(mask.sum().item())
    num_masked = 24 - num_visible

    print(f"Cube: SOLVED (initial state)")
    print(f"Mask: k={args.mask_k} visible positions out of 8")
    print(f"       {num_visible} visible stickers, {num_masked} masked stickers\n")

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
    print(f"Mask (visible=True): {env.mask}")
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
