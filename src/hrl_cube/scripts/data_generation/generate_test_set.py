"""Generate a frozen, folder-per-length test set of scrambled 2x2 cubes.

``evaluate.py`` draws its test cases in-process, tied together only by a seed.
This writes the cases down instead, so a set can be generated once and replayed
by every run that follows -- the state, the random ordering each case is scored
against, and the number of moves actually applied.

One folder per scramble length, holding ``cases.json``:

    <out>/length_01/cases.json   100 cases at exactly 1 move
    ...
    <out>/length_14/cases.json   100 cases at exactly 14 moves
    <out>/metadata.json          seed, environment, git commit, counts

``exact`` scrambling applies ``max_len`` moves to every cube rather than
sampling a length in ``[0, max_len]``, so a folder's cases all carry the
difficulty the folder is named for -- and a figure can condition on it without
the near-solved cases that uniform sampling mixes in.

Plain JSON, one entry per case with integer sticker classes, so the set can be
inspected and replayed with no torch, no model and no GPU.
"""

import argparse
import json
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch

from hrl_cube.environments import make_env


def git_commit() -> str | None:
    """The commit the set was generated from, so results name their puzzles."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def generate_cases(
    env, length: int, per_length: int, seed: int
) -> list[dict]:
    """``per_length`` cubes scrambled with exactly ``length`` moves each.

    Seeded per length rather than once for the whole set, so extending a set
    with another folder does not silently change the cases already written.
    The ordering is drawn here and frozen into the case, because the
    random-ordering baseline is scored against *this* permutation, and a set
    whose orderings drift between runs is not one any two runs share.
    """
    torch.manual_seed(seed)
    random.seed(seed)

    cases = []
    for _ in range(per_length):
        env.reset()
        env.scramble(max_len=length, exact=True)
        ordering = list(range(env.mask_dim))
        random.shuffle(ordering)
        cases.append(
            {
                "state": env.state[0].tolist(),
                "ordering": ordering,
                "scramble_length": length,
            }
        )
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a frozen test set of scrambled cubes, one folder per scramble length."
    )
    parser.add_argument(
        "--out",
        type=str,
        default="test_sets/cube2x2",
        help="Directory to write the set into. Created if missing; an existing "
        "set is never overwritten.",
    )
    parser.add_argument(
        "--per-length",
        type=int,
        default=100,
        help="Cubes per scramble length.",
    )
    parser.add_argument(
        "--lengths",
        type=str,
        default="1-14",
        help="Scramble lengths to generate, as a comma-separated list with "
        "inclusive ranges, e.g. '1-14' or '1,3,7'. Every cube in a folder is "
        "scrambled with exactly that many moves.",
    )
    parser.add_argument(
        "--env",
        type=str,
        default="Cube2x2Batch",
        help="Environment name, as the evaluation harness knows it.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base seed; each length uses seed + length so folders are "
        "independently reproducible.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device for the environment (defaults to cuda when available).",
    )
    args = parser.parse_args()

    lengths = parse_lengths(args.lengths)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(
            f"{out} exists and is not empty; pass a fresh directory so an "
            "existing set is never silently replaced"
        )

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    env = make_env(args.env, batch_size=1, device=device)

    total = 0
    for length in lengths:
        folder = out / f"length_{length:02d}"
        folder.mkdir(parents=True, exist_ok=True)

        cases = generate_cases(env, length, args.per_length, args.seed + length)
        with open(folder / "cases.json", "w") as f:
            json.dump(cases, f, indent=2)

        total += len(cases)
        print(f"length {length:02d}: wrote {len(cases)} cases to {folder}")

    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "env": type(env).__name__,
        "per_length": args.per_length,
        "lengths": lengths,
        "seed": args.seed,
        "seed_note": "length L uses seed + L",
        "num_cases": total,
        "scramble_exact": True,
    }
    with open(out / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nWrote {total} cases across {len(lengths)} lengths to {out}")


def parse_lengths(spec: str) -> list[int]:
    """``'1-14'`` or ``'1,3,7'`` into a sorted list, rejecting junk early."""
    lengths: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            lengths.update(range(int(lo), int(hi) + 1))
        else:
            lengths.add(int(part))
    if not lengths or min(lengths) < 0:
        raise ValueError(f"no valid scramble lengths in {spec!r}")
    return sorted(lengths)


if __name__ == "__main__":
    main()
