import argparse
import random
from typing import Tuple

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

        # Benchmark Original
        start_time = time.perf_counter()
        for _ in range(iterations):
            generate_batch(n, mask_size=mask_size)
        original_time = (time.perf_counter() - start_time) / iterations

        # Benchmark Fast
        start_time = time.perf_counter()
        for _ in range(iterations):
            generate_batch_fast(n, mask_size=mask_size)
        fast_time = (time.perf_counter() - start_time) / iterations

        print(f"  -> Original: {original_time:.5f} seconds")
        print(f"  -> Fast:     {fast_time:.5f} seconds")

        if fast_time < original_time:
            speedup = original_time / fast_time
            print(f"  ✨ Fast version is {speedup:.2f}x faster!")
        else:
            speedup = fast_time / original_time
            print(f"  🐢 Fast version is {speedup:.2f}x slower (overhead might be dominating at this size).")


def generate_batch_fast(num_samples: int, scramble_length: int = 10, mask_size: int = -1, n_stickers: int = 24,
                        one_hot_size: int = 6) -> Tuple[torch.Tensor, torch.Tensor]:
    result = torch.zeros(num_samples, n_stickers, one_hot_size, dtype=torch.long)

    c_arrays = []
    masks = []

    # Generate arrays
    for i in range(num_samples):
        c = rc.Cube2x2()
        scramble = " ".join([random.choice(MOVES) for _ in range(scramble_length)])
        # print(scramble)
        c.do_moves(scramble)
        c_arrays.append(c.to_sticker_array())

        masks.append([PIECE_MAP[j] for j in random.sample(sorted(PIECE_MAP.keys()), mask_size)])

    mask = torch.tensor(masks).flatten(start_dim=1, end_dim=-1)
    samples = torch.tensor(c_arrays)

    all_one_hot = F.one_hot(samples, num_classes=one_hot_size)

    bool_mask = torch.zeros(num_samples, n_stickers, dtype=torch.bool)
    bool_mask.scatter_(dim=1, index=mask, value=True)

    return all_one_hot * bool_mask.unsqueeze(-1), torch.full((1, num_samples), scramble_length)


def generate_batch(num_samples: int, scramble_length: int = 10, mask_size: int = -1, n_stickers: int = 24,
                   one_hot_size: int = 6) -> torch.Tensor:
    samples = torch.zeros(num_samples, n_stickers, one_hot_size, dtype=torch.long)

    for i in range(num_samples):
        c = rc.Cube2x2()
        scramble = " ".join([random.choice(MOVES) for _ in range(scramble_length)])
        # print(scramble)
        c.do_moves(scramble)
        c_array = c.to_sticker_array()

        if mask_size > 0:
            masks = random.sample(sorted(PIECE_MAP.keys()), mask_size)
            mask = torch.tensor([PIECE_MAP[j] for j in masks]).flatten()
            # print(mask)
            # print(samples[i][mask])
            samples[i][mask] = F.one_hot(torch.tensor(c_array)[mask], num_classes=one_hot_size)
        else:
            samples[i] = F.one_hot(torch.tensor(c_array), num_classes=one_hot_size)

    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--num_samples", type=int, help="Number of samples to generate")
    parser.add_argument("-s", "--scramble_length", type=int, help="Length of the scrambles")
    parser.add_argument("-m", "--mask_size", type=int, help="Amount of pieces included in the mask")
    args = parser.parse_args()

    random.seed(1)

    b = generate_batch(3, mask_size=3).flatten(start_dim=1, end_dim=-1)
    print(b.shape)
    print(
        f"Number of pieces in each sample: {torch.count_nonzero(torch.count_nonzero(b.view(3, 24, 6), dim=-1), dim=-1) / 3}")
    #
    # c = generate_batch(1, mask_size=3)
    # print(c.shape)

    bf = generate_batch_fast(3, mask_size=3).flatten(start_dim=1, end_dim=-1)
    print(bf.shape)
    print(
        f"Number of pieces in each sample: {torch.count_nonzero(torch.count_nonzero(b.view(3, 24, 6), dim=-1), dim=-1) / 3}")
    #
    print(b.shape == bf.shape)

    run_benchmark(iterations=100)
