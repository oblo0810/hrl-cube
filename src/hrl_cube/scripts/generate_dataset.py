import argparse
import random

import rapidcube as rc
import torch
import torch.nn.functional as F
from triton.language import dtype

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

    b = generate_batch(3, mask_size=3).flatten(start_dim=1, end_dim=-1)
    print(b.shape)
    print(f"Number of pieces in each sample: {torch.count_nonzero(torch.count_nonzero(b, dim=-1), dim=-1) / 3}")
