# Deep Approcimate Value iteration as in the DeepCubeA Paper
import copy
import random
from itertools import combinations

import rapidcube as rc
from rapidcube import CubeBatch

import torch
import torch.nn as nn
import torch.nn.functional as F
from hrl_cube.models.model import ResNetModel

# 1. Pre-calculated mapping of 24 stickers to their 8 parent positions
STICKER_TO_POS = torch.tensor(
    [0, 1, 3, 2, 2, 1, 6, 5, 3, 2, 7, 6, 7, 6, 4, 5, 0, 3, 4, 7, 1, 0, 5, 4],
    dtype=torch.int64,
)


def mask_cube_states(states, k_tensor):
    """
    Masks the stickers based on the number of visible positions (k).
    states: [N, 24, 6] float tensor
    k_tensor: [N] int64 tensor (number of visible positions per cube)
    """
    batch_size = states.shape[0]
    device = states.device

    # Generate random position visibility masks (0 to 7)
    rand_ranks = torch.rand(batch_size, 8, device=device).argsort(dim=1)
    visible_positions = rand_ranks < k_tensor.unsqueeze(1)

    # Broadcast the 8 position bools to the 24 stickers
    visible_stickers = visible_positions[:, STICKER_TO_POS.to(device)]

    # Apply the mask natively
    return states * visible_stickers.unsqueeze(-1)


def davi(
    batch_size=2048,
    max_scramble_length=20,
    training_iterations=10_000,
    convergence_check_interval=50,
    error_threshold=0.05,
    cube_type=2,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    model = ResNetModel(
        state_dim=24,  # Redundant goal state dropped
        one_hot_depth=6,
        h1_dim=1024,
        resnet_dim=256,
        num_resnet_blocks=2,
        out_dim=1,
        batch_norm=True,
    ).to(device)

    model_theta = copy.deepcopy(model)

    for iteration in range(training_iterations):
        # --- 1. Scramble Generation ---
        scramble_lengths = torch.randint(
            low=1, high=max_scramble_length + 1, size=(batch_size,)
        )
        batch = CubeBatch(batch_size, cube_type)
        batch.scramble(scramble_lengths.numpy())

        # --- 2. State Extraction & Flattening ---
        # Get raw states from Rust. Shape: [batch_size, next_states_count, 24]
        raw_states = torch.from_numpy(batch.get_next_states())

        # Flatten batch and next_states dims for vectorized GPU processing.
        # Shape becomes: [N, 24]
        flat_states = raw_states.view(-1, 24).long()

        # --- 3. One-Hot Encoding ---
        # Shape becomes: [N, 24, 6]
        states_one_hot = F.one_hot(flat_states, num_classes=6).float().to(device)

        # --- 4. Mask Generation ---
        # Generate random `k` values (1 to 8 visible pieces) for every cube in the flat batch
        num_cubes = states_one_hot.shape[0]
        k_values = torch.randint(low=1, high=9, size=(num_cubes,), device=device)

        # Apply the optimized position mask
        masked_flat_states = mask_cube_states(states_one_hot, k_values)

        # --- 5. Reshape & Model Evaluation ---
        # Reshape back to expected batch dimensions: [batch_size, next_states_count, 24, 6]
        masked_batch = masked_flat_states.view(batch_size, -1, 24, 6)

        for cube in masked_batch:
            # y is the cost-to-go estimate
            y = torch.min(1 + model_theta(cube))
            print(y.item())


if __name__ == "__main__":
    # # print(precompute_masks())
    # batch = CubeBatch(1, 2)

    # # --- 2. State Extraction & Flattening ---
    # # Get raw states from Rust. Shape: [batch_size, next_states_count, 24]
    # raw_states = torch.from_numpy(batch.get_next_states())

    # # Flatten batch and next_states dims for vectorized GPU processing.
    # # Shape becomes: [N, 24]
    # flat_states = raw_states.view(-1, 24).long()

    # # --- 3. One-Hot Encoding ---
    # # Shape becomes: [N, 24, 6]
    # states_one_hot = F.one_hot(flat_states, num_classes=6).float().to("cuda")

    # print(mask_cube_states(states_one_hot, torch.tensor([3], device="cuda")).shape)
    davi(batch_size=4, training_iterations=1)
