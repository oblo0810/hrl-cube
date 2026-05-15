import argparse
import random
from typing import Tuple

import matplotlib.pyplot as plt

import rapidcube as rc
import torch
import torch.nn.functional as F

MOVES = (
    "R",
    "R'",
    "L",
    "L'",
    "F",
    "F'",
    "B",
    "B'",
    "U",
    "U'",
    "D",
    "D'"
)

PIECE_MAP = {
    0: [0, 16, 21],
    1: [1, 5, 20],
    2: [3, 4, 9],
    3: [2, 8, 17],
    4: [14, 18, 23],
    5: [7, 15, 22],
    6: [6, 11, 13],
    7: [10, 12, 19]
}

import time


def run_benchmark(iterations=10):
    print("\n" + "=" * 30)
    print("🚀 STARTING BENCHMARK")
    print("=" * 30)

    batch_sizes = [10, 100, 1000]
    mask_size = 3

    for n in batch_sizes:
        print(f"\nTesting Batch Size: {n} (Averaged over {iterations} runs)")

        # Benchmark Fast
        start_time = time.perf_counter()
        for _ in range(iterations):
            generate_batch_fast(n, mask_size=mask_size)
        fast_time = (time.perf_counter() - start_time) / iterations

        print(f"  -> Fast:     {fast_time:.5f} seconds")


def plot_distribution(tensor: torch.Tensor, m: int):
    """Plots a histogram of the tensor values."""
    # Convert the tensor to a numpy array for plotting
    data = tensor.cpu().numpy()

    # Create bins for each integer from 0 to m.
    # range(m + 2) and align='left' ensures the bars center directly over the integers.
    plt.hist(data, bins=range(m + 2), align='left', rwidth=0.8)

    # Minimal formatting
    plt.xticks(range(m + 1))
    plt.xlabel('Tensor Values')
    plt.ylabel('Frequency')
    plt.title(f'Tensor Distribution (m={m})')
    plt.show()


def generate_scramble_length_distribution(m: int, std: float, n_samples: int) -> torch.Tensor:
    offsets = torch.abs(torch.normal(mean=0, std=std, size=(n_samples,)))
    tensor = (m + 1) - offsets
    tensor = torch.round(tensor)
    tensor = torch.clamp(tensor, min=0, max=m)
    return tensor.to(torch.int)


def generate_batch_fast(num_samples: int, scramble_length: int = 10, mask_size: int = -1, n_stickers: int = 24,
                        one_hot_size: int = 6) -> Tuple[torch.Tensor, torch.Tensor]:
    c_arrays = []
    c_masks = []

    # Generate arrays
    for i in range(num_samples):
        # Scrambled Cube (masked)
        c = rc.Cube2x2()
        scramble = " ".join([random.choice(MOVES) for _ in range(scramble_length)])

        c.do_moves(scramble)
        # c_arrays.append(c.to_sticker_array())
        cube = c.to_sticker_array()

        selected_pieces = random.sample(sorted(PIECE_MAP.keys()), mask_size)

        # c_masks.append([PIECE_MAP[j] for j in selected_pieces])
        mask = [PIECE_MAP[j] for j in selected_pieces]

        # Solved Cube (masked)
        s = rc.Cube2x2()
        cube.extend(s.to_sticker_array())
        # s_arrays.append(s.to_sticker_array())
        c_corners = [idx for idx, _ in c.get_corners()]
        print(c_corners)

        mask.extend([[p + n_stickers for p in PIECE_MAP[c_corners[j]]] for j in selected_pieces])
        # s_masks.append([PIECE_MAP[c_corners[j]] for j in selected_pieces])
        print(len(cube))
        print(len(mask))

        c_arrays.append(cube)
        c_masks.append(mask)

    # Scrambled Cube (masked)
    samples = torch.tensor(c_arrays)
    mask = torch.tensor(c_masks).flatten(start_dim=1, end_dim=-1)

    all_one_hot = F.one_hot(samples, num_classes=one_hot_size)

    bool_mask = torch.zeros(num_samples, n_stickers * 2, dtype=torch.bool)
    bool_mask.scatter_(dim=1, index=mask, value=True)

    print((all_one_hot * bool_mask.unsqueeze(-1))[0, :24])
    print((all_one_hot * bool_mask.unsqueeze(-1))[0, 24:])

    return all_one_hot * bool_mask.unsqueeze(-1), torch.full((1, num_samples), scramble_length)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--num_samples", type=int, help="Number of samples to generate")
    parser.add_argument("-s", "--scramble_length", type=int, help="Length of the scrambles")
    parser.add_argument("-m", "--mask_size", type=int, help="Amount of pieces included in the mask")
    args = parser.parse_args()

    random.seed(1)

    generate_scramble_length_distribution(3, 0.5, 5)
    plot_distribution(generate_scramble_length_distribution(5, 5 / 3, 1000), 10)

    # bf = generate_batch_fast(1, mask_size=3)[0].flatten(start_dim=1, end_dim=-1)
    # print(bf.shape)
    # print(
    #     f"Number of pieces in each sample: {torch.count_nonzero(torch.count_nonzero(bf.view(1, 48, 6), dim=-1), dim=-1) / 3}")
    #
    # # run_benchmark(iterations=100)
    #
    # random.seed(1)
    #
    # # Generate 1 sample with 3 pieces masked
    # batch_data, _ = generate_batch_fast(1, mask_size=3)
    #
    # # Shape is [1, 48, 6]
    # print(f"Total Output Shape: {batch_data.shape}")
    #
    # # Let's split it to verify the logic!
    # scrambled_half = batch_data[:, :24, :]
    # solved_half = batch_data[:, 24:, :]
    #
    # scrambled_count = torch.count_nonzero(torch.count_nonzero(scrambled_half, dim=-1), dim=-1) / 3
    # solved_count = torch.count_nonzero(torch.count_nonzero(solved_half, dim=-1), dim=-1) / 3
    #
    # print(f"Masked pieces in Scrambled Half: {scrambled_count.item()}")  # Should be 3.0
    # print(f"Masked pieces in Solved Half:    {solved_count.item()}")  # Should be 3.0
