"""Measure how consistent the manager's piece ordering is across puzzles.

The manager only ever sees ``(state, current_mask)``. If it learned a genuinely
state-conditional policy, different scrambles should elicit different orderings.
If it instead collapsed onto the marginal -- one fixed sequence that pays off on
average -- every puzzle comes back with the same ordering no matter the scramble.
Both can produce the same solve rate, so this script separates them.
"""

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np
import torch
from tqdm import tqdm

from hrl_cube.scripts.solve import Solver
from hrl_cube.scripts.utils import blind_ordering


@dataclass
class OrderingRecord:
    """One puzzle attempt and the order the manager chose to place pieces in."""

    success: bool
    ordering: list[int]
    total_moves: int
    reason: str = ""


def collect_orderings(
    solver: Solver,
    num_puzzles: int,
    scramble_length: int,
    seed: int | None = None,
) -> list[OrderingRecord]:
    """Scramble ``num_puzzles`` puzzles and record the manager's ordering on each."""
    if seed is not None:
        torch.manual_seed(seed)

    env = solver.env
    states = []
    for _ in range(num_puzzles):
        env.reset()
        env.scramble(max_len=scramble_length)
        states.append(env.state[0].clone())

    records = []
    for state in tqdm(states, desc="Solving puzzles"):
        result = solver.solve(state)
        records.append(
            OrderingRecord(
                success=bool(result["success"]),
                ordering=[step["piece_solved"] for step in result["steps"]],
                total_moves=result["total_moves"],
                reason=result.get("reason", ""),
            )
        )
    return records


def placement_steps(ordering: list[int], num_pieces: int) -> np.ndarray:
    """Invert an ordering: ``out[p]`` is the step at which piece ``p`` was placed."""
    steps = np.full(num_pieces, -1, dtype=int)
    for step, piece in enumerate(ordering):
        steps[piece] = step
    return steps


def footrule_distance(
    ordering: list[int], reference: list[int], num_pieces: int
) -> int:
    """Spearman footrule: total displacement of pieces between two orderings.

    Zero means identical. Unlike comparing piece *labels* step by step, this is
    insensitive to how the pieces happen to be numbered -- it only asks how far
    each piece moved in the schedule.
    """
    delta = placement_steps(ordering, num_pieces) - placement_steps(
        reference, num_pieces
    )
    return int(np.abs(delta).sum())


def shannon_bits(values: list[int]) -> float:
    """Entropy of a categorical sample, in bits. 0 means every draw was identical."""
    counts = np.fromiter(Counter(values).values(), dtype=float)
    probs = counts / counts.sum()
    # + 0.0 normalises the -0.0 that a single-outcome sample produces.
    return float(-(probs * np.log2(probs)).sum()) + 0.0


def report(
    records: list[OrderingRecord],
    num_pieces: int,
    solved_only: bool,
    fixed_ordering: list[int] | None = None,
) -> None:
    num_puzzles = len(records)
    solved = [r for r in records if r.success]

    print("\n" + "=" * 68)
    print("  ORDERING CONSISTENCY")
    print("=" * 68)

    rate = (len(solved) / num_puzzles) * 100 if num_puzzles else 0.0
    print(f"\nSolve rate: {rate:.1f}% ({len(solved)}/{num_puzzles})")
    if solved:
        avg_moves = sum(r.total_moves for r in solved) / len(solved)
        print(f"Avg moves (solved): {avg_moves:.1f}")

    if fixed_ordering is not None:
        # Everything below this point measures variation across puzzles, and a
        # blind manager has none available to it -- it never sees the state, so
        # one ordering is all it can express. Reporting "0 bits of entropy, 100%
        # agreement" here would read as a collapse it chose, rather than the
        # shape of the model. Ask ``compare_orderings`` whether the ordering is
        # any good; that is the only open question left for a blind manager.
        print("\nManager is BLIND -- the state never reaches it, so its ordering")
        print("is fixed by construction and the consistency analysis is vacuous.")
        print(f"\nFixed ordering: {fixed_ordering}")
        return

    if not solved:
        print("\nNo puzzle was solved -- no complete ordering to analyse.")
        _report_per_step(records, num_pieces, solved_only=False)
        return

    # --- Exact-ordering agreement -----------------------------------------
    # solve() only emits a full-length ordering on success, so "complete
    # ordering" and "solved" are the same set.
    orderings = [tuple(r.ordering) for r in solved]
    counts = Counter(orderings)
    modal_ordering, modal_count = counts.most_common(1)[0]
    modal_share = (modal_count / len(solved)) * 100

    print(f"\nDistinct orderings among solved: {len(counts)} / {len(solved)}")
    print(
        f"Most common ordering used by:    {modal_count}/{len(solved)} ({modal_share:.1f}%)"
    )
    print(f"  {list(modal_ordering)}")

    if len(counts) > 1:
        print("\nTop orderings:")
        for ordering, count in counts.most_common(5):
            share = (count / len(solved)) * 100
            print(f"  {count:4d} ({share:5.1f}%)  {list(ordering)}")

    # --- Spread around the modal ordering ---------------------------------
    distances = np.array(
        [
            footrule_distance(r.ordering, list(modal_ordering), num_pieces)
            for r in solved
        ],
        dtype=float,
    )
    print("\nDeviation from the most common ordering (Spearman footrule):")
    print(
        f"  mean {distances.mean():.2f}   std {distances.std(ddof=1) if len(distances) > 1 else 0.0:.2f}"
    )
    print(
        f"  min {distances.min():.0f}   median {np.median(distances):.1f}   max {distances.max():.0f}"
    )

    _report_per_step(records, num_pieces, solved_only)


def _report_per_step(
    records: list[OrderingRecord], num_pieces: int, solved_only: bool
) -> None:
    """Per-step breakdown: where in the schedule the manager stops agreeing with itself."""
    pool = [r for r in records if r.success] if solved_only else records
    pool = [r for r in pool if r.ordering]
    if not pool:
        return

    scope = "solved only" if solved_only else "all attempts, incl. partial"
    print(f"\nPer-step choice ({scope}):")
    print("  step   n   modal  agree     std   entropy   unif")

    for step in range(num_pieces):
        picks = [r.ordering[step] for r in pool if len(r.ordering) > step]
        if not picks:
            break

        modal_piece, modal_count = Counter(picks).most_common(1)[0]
        agree = (modal_count / len(picks)) * 100
        std = float(np.std(picks, ddof=1)) if len(picks) > 1 else 0.0
        bits = shannon_bits(picks)
        # What a coin-flip among the pieces still unplaced *within one episode*
        # would score. Not an upper bound on the pooled figure: once orderings
        # diverge, episodes arrive at this step holding different remaining sets,
        # so observed entropy above this line means the histories have split.
        unif_bits = np.log2(num_pieces - step) if num_pieces - step > 1 else 0.0

        print(
            f"  {step:4d} {len(picks):4d}  {modal_piece:4d}  {agree:5.1f}%  "
            f"{std:6.2f}  {bits:6.2f}  {unif_bits:5.2f}"
        )

    print(
        "\n  entropy: 0 bits = the manager picked the same piece on every puzzle."
        "\n  unif:    a uniform-random pick among one episode's remaining pieces."
        "\n  std:     spread of the piece index; meaningful here because pancake"
        "\n           labels are ordinal (15 is the largest pancake)."
    )


def run(
    worker_path: str,
    manager_path: str,
    num_puzzles: int = 100,
    scramble_length: int = 20,
    env_name: str | None = None,
    max_expansions: int = 10_000,
    seed: int | None = None,
    solved_only: bool = False,
    save_json: str = "",
) -> list[OrderingRecord]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    solver = Solver(worker_path, manager_path, device, env_name=env_name)
    solver.worker.max_expansions = max_expansions

    fixed = (
        blind_ordering(solver.manager_net, solver.env.mask_dim, device)
        if solver.manager_net.blind
        else None
    )

    records = collect_orderings(solver, num_puzzles, scramble_length, seed=seed)
    report(records, solver.env.mask_dim, solved_only, fixed_ordering=fixed)

    if save_json:
        with open(save_json, "w") as f:
            json.dump([asdict(r) for r in records], f, indent=2)
        print(f"\nWrote {len(records)} records to {save_json}")

    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Measure how consistent the manager's piece ordering is across puzzles."
    )
    parser.add_argument(
        "--worker-model", type=str, required=True, help="Path to worker checkpoint"
    )
    parser.add_argument(
        "--manager-model",
        type=str,
        default="",
        help="Path to manager checkpoint (leave empty for an untrained manager)",
    )
    parser.add_argument("--num-puzzles", type=int, default=100)
    parser.add_argument("--scramble", type=int, default=20)
    parser.add_argument(
        "--env",
        type=str,
        default=None,
        help="Environment name (e.g. PancakePuzzleBatch). If omitted, inferred from config.",
    )
    parser.add_argument(
        "--max-expansions",
        type=int,
        default=10_000,
        help="Worker search budget per subgoal. Lower it to trade solve rate for speed.",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Seed the scrambles for a repeatable run"
    )
    parser.add_argument(
        "--solved-only",
        action="store_true",
        help="Restrict the per-step breakdown to solved puzzles (default pools partial orderings too)",
    )
    parser.add_argument(
        "--save-json",
        type=str,
        default="",
        help="Write the raw per-puzzle records here",
    )
    args = parser.parse_args()

    run(
        worker_path=args.worker_model,
        manager_path=args.manager_model,
        num_puzzles=args.num_puzzles,
        scramble_length=args.scramble,
        env_name=args.env,
        max_expansions=args.max_expansions,
        seed=args.seed,
        solved_only=args.solved_only,
        save_json=args.save_json,
    )
