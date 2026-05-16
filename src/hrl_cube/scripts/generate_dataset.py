import argparse
import random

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
    data = tensor.cpu().numpy()
    plt.hist(data, bins=range(m + 2), align='left', rwidth=0.8)

    plt.xticks(range(m + 1))
    plt.xlabel('Tensor Values')
    plt.ylabel('Frequency')
    plt.title(f'Tensor Distribution (m={m})')
    plt.show()


def generate_length_distribution(m: int, std: float, n_samples: int) -> torch.Tensor:
    if m < 0:
        m = 0

    offsets = torch.abs(torch.normal(mean=0.0, std=std, size=(n_samples,)))
    tensor = (m + 1) - offsets
    tensor = torch.round(tensor)
    tensor = torch.clamp(tensor, min=0, max=m)
    return tensor.to(torch.int)


def generate_length_distribution_uniform(m: int, n_samples: int) -> torch.Tensor:
    return torch.randint(low=1, high=m + 1, size=(n_samples,))


def generate_batch_fast(num_samples: int, scramble_length: int = 10, mask_size: int = -1,
                        n_stickers: int = 24, one_hot_size: int = 6,
                        distribute_sl: bool = True, distribute_ms: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    # Safely handle the default -1 mask_size
    if mask_size == -1:
        mask_size = len(PIECE_MAP)

    if distribute_sl:
        scramble_lengths = generate_length_distribution_uniform(m=scramble_length, n_samples=num_samples)
    else:
        scramble_lengths = torch.full(size=(num_samples,), fill_value=scramble_length)

    if distribute_ms:
        mask_sizes = generate_length_distribution_uniform(m=mask_size, n_samples=num_samples)
    else:
        mask_sizes = torch.full(size=(num_samples,), fill_value=mask_size)

    c_arrays = []

    bool_mask = torch.zeros(num_samples, n_stickers * 2, dtype=torch.bool)

    # Generate arrays
    for i in range(num_samples):
        sl = int(scramble_lengths[i].item())
        ms = int(mask_sizes[i].item())

        ms = min(ms, len(PIECE_MAP))

        # Scrambled Cube
        c = rc.Cube2x2()

        # Generate and apply scramble
        if sl > 0:
            scramble = " ".join([random.choice(MOVES) for _ in range(sl)])
            c.do_moves(scramble)

        cube = c.to_sticker_array()

        # Solved Cube appended
        s = rc.Cube2x2()
        cube.extend(s.to_sticker_array())
        c_arrays.append(cube)

        # Generate masks dynamically
        selected_pieces = random.sample(sorted(PIECE_MAP.keys()), ms)
        c_corners = [idx for idx, _ in c.get_corners()]

        for j in selected_pieces:
            # 1. Masking the original scrambled piece
            bool_mask[i, PIECE_MAP[j]] = True

            # 2. Masking the corresponding solved piece offset by n_stickers
            solved_stickers = [p + n_stickers for p in PIECE_MAP[c_corners[j]]]
            bool_mask[i, solved_stickers] = True

    samples = torch.tensor(c_arrays, dtype=torch.int64)
    all_one_hot = F.one_hot(samples, num_classes=one_hot_size)

    return all_one_hot * bool_mask.unsqueeze(-1), scramble_lengths.unsqueeze(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--num_samples", type=int, help="Number of samples to generate")
    parser.add_argument("-s", "--scramble_length", type=int, help="Length of the scrambles")
    parser.add_argument("-m", "--mask_size", type=int, help="Amount of pieces included in the mask")
    args = parser.parse_args()

    random.seed(1)

    generate_length_distribution(10, 0.5, 5)
    plot_distribution(generate_length_distribution_uniform(10, 10000), 10)

    bf = generate_batch_fast(1, mask_size=3)[0].flatten(start_dim=1, end_dim=-1)
    print(bf.shape)
    print(
        f"Number of pieces in each sample: {torch.count_nonzero(torch.count_nonzero(bf.view(1, 48, 6), dim=-1), dim=-1) / 3}")

    # run_benchmark(iterations=100)

    random.seed(1)

    # Generate 1 sample with 3 pieces masked
    batch_data, _ = generate_batch_fast(1, mask_size=3)

    # Shape is [1, 48, 6]
    print(f"Total Output Shape: {batch_data.shape}")

    # Let's split it to verify the logic!
    scrambled_half = batch_data[:, :24, :]
    solved_half = batch_data[:, 24:, :]

    scrambled_count = torch.count_nonzero(torch.count_nonzero(scrambled_half, dim=-1), dim=-1) / 3
    solved_count = torch.count_nonzero(torch.count_nonzero(solved_half, dim=-1), dim=-1) / 3

    print(f"Masked pieces in Scrambled Half: {scrambled_count.item()}")  # Should be 3.0
    print(f"Masked pieces in Solved Half:    {solved_count.item()}")  # Should be 3.0
