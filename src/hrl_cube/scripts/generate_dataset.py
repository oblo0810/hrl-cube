import argparse
import random

import rapidcube as rc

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


def generate_batch(num_samples: int, scramble_length: int = 10, num_solved: int = 1):
    samples = []

    for _ in range(num_samples):
        c = rc.Cube2x2()
        scramble = " ".join([random.choice(MOVES) for _ in range(scramble_length)])
        print(scramble)
        c.do_moves(scramble)
        samples.append(c.to_sticker_array())

    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--num_samples", type=int, help="Number of samples to generate")
    parser.add_argument("-s", "--scramble_length", type=int, help="Length of the scrambles")
    parser.add_argument("-m", "--mask_size", type=int, help="Amount of pieces included in the mask")
    args = parser.parse_args()

    if args.num_samples:
        print(args.num_samples)
