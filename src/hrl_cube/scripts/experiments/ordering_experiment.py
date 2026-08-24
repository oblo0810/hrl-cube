"""
Ordering Experiment: Does piece ordering matter for solving the 2x2 Rubik's cube?

For each scrambled cube, evaluates multiple piece orderings **stateully**
(each step builds on the previous solved state) and measures total moves.

If ordering matters → the Manager has something meaningful to learn.
If ordering doesn't matter → the HRL approach needs rethinking.

Usage:
    python -m hrl_cube.scripts.ordering_experiment --model path/to/model.pt
    python -m hrl_cube.scripts.ordering_experiment --model path/to/model.pt --num-cubes 50 --num-orderings 1000
    python -m hrl_cube.scripts.ordering_experiment --model path/to/model.pt --exhaustive  # all 40320 orderings
    python -m hrl_cube.scripts.ordering_experiment --model worker.pt --manager-model blind_manager.pt  # rank a blind manager
"""

import argparse
import itertools
import random
import statistics

import torch
from tqdm import tqdm

from hrl_cube.environments import make_env
from hrl_cube.agents import WorkerAgent
from hrl_cube.scripts.utils import blind_ordering, load_manager_model, load_model


def evaluate_ordering(
    worker: WorkerAgent,
    initial_state: torch.Tensor,
    ordering: tuple[int, ...],
) -> tuple[bool, int, list[int]]:
    """Evaluate a single piece ordering stateully.

    Starting from *initial_state*, the worker solves piece-by-piece in the
    given order.  Each step starts from the **solved state returned by the
    previous step**, so the ordering genuinely matters.

    Returns
    -------
    success : bool
        ``True`` if the worker solved every step.
    total_moves : int
        Sum of moves across all 8 steps (``-1`` on failure).
    step_moves : list[int]
        Moves needed at each step (partial list on failure).
    """
    current_state = initial_state.clone()
    current_mask = torch.zeros(len(ordering), device=initial_state.device)
    total_moves = 0
    step_moves: list[int] = []

    for piece in ordering:
        current_mask[piece] = 1.0
        result = worker.search(current_state, current_mask)

        if not result.solved:
            return False, -1, step_moves

        total_moves += result.num_moves
        step_moves.append(result.num_moves)

        # KEY: advance to the solved state so the next step builds on it
        assert result.solved_state is not None
        current_state = result.solved_state

    return True, total_moves, step_moves


def run_experiment(
    env_name: str,
    model_path: str,
    num_cubes: int = 20,
    num_orderings: int = 200,
    max_scramble: int = 8,
    max_expansions: int = 500,
    exhaustive: bool = False,
    manager_path: str | None = None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = load_model(model_path, device)

    # Environment only used for move permutations / goal checking by the Worker
    env = make_env(env_name, batch_size=num_cubes, device=device)
    num_pieces = env.num_pieces

    worker = WorkerAgent(
        heuristic_model=model,
        env=env,
        max_expansions=max_expansions,
        weight=1.0,
        batch_size=100,
    )

    # A blind manager commits to one ordering for every puzzle, which is exactly
    # what this experiment samples a population of. So it can be dropped into
    # that population and ranked -- the question "is the ordering it learned any
    # good" becomes a percentile against orderings drawn at random.
    manager_ordering: tuple[int, ...] | None = None
    if manager_path:
        manager = load_manager_model(manager_path, device)
        if not manager.blind:
            raise ValueError(
                "this experiment ranks one fixed ordering against a sample, but a "
                "sighted manager picks a different ordering per puzzle. Use "
                "hrl_cube.scripts.compare_orderings for a sighted manager."
            )
        manager_ordering = tuple(blind_ordering(manager, num_pieces, device))
        print(f"Blind manager ordering: {list(manager_ordering)}")

    # --- Generate scrambled cubes ---
    env.scramble(max_len=max_scramble)
    all_states = env.state.clone()  # [num_cubes, 24]

    if exhaustive:
        import math
        total_perms = math.factorial(num_pieces)
        if total_perms > 100_000:
            print(f"Warning: Exhaustive mode will evaluate {total_perms:,} orderings! This will take a long time.")
        # Create a generator so we don't blow up memory
        orderings_to_test = list(itertools.permutations(range(num_pieces)))
        print(f"Exhaustive mode: testing all {total_perms:,} orderings per state")
    else:
        # Generate random unique orderings
        orderings_set = set()
        while len(orderings_set) < num_orderings:
            p = list(range(num_pieces))
            random.shuffle(p)
            orderings_set.add(tuple(p))
        orderings_to_test = list(orderings_set)
        print(f"Sampling {len(orderings_to_test)} random orderings per state")

    total_searches = num_cubes * len(orderings_to_test) * num_pieces
    print(
        f"Cubes: {num_cubes} | Max scramble: {max_scramble} | Max expansions: {max_expansions}"
    )
    print(f"Estimated A* searches: {total_searches:,}\n")

    # --- Run experiment ---
    results_per_cube: list[list[dict]] = []

    for cube_idx in tqdm(range(num_cubes), desc="Cubes"):
        state = all_states[cube_idx]
        cube_results = []

        for ordering in tqdm(
            orderings_to_test,
            desc=f"  Cube {cube_idx}",
            leave=False,
        ):
            success, total_moves, step_moves = evaluate_ordering(
                worker, state, ordering
            )
            cube_results.append(
                {
                    "ordering": ordering,
                    "total_moves": total_moves,
                    "step_moves": step_moves,
                    "success": success,
                }
            )

        results_per_cube.append(cube_results)

    # --- Analysis ---
    print("\n" + "=" * 70)
    print("  ORDERING EXPERIMENT RESULTS")
    print("=" * 70)

    all_ranges: list[int] = []
    all_stds: list[float] = []
    all_means: list[float] = []
    manager_percentiles: list[float] = []
    manager_failures = 0

    for cube_idx, cube_results in enumerate(results_per_cube):
        successful = [r for r in cube_results if r["success"]]
        n_tested = len(cube_results)

        if not successful:
            print(f"\nCube {cube_idx}: ALL {n_tested} ORDERINGS FAILED")
            continue

        moves = [r["total_moves"] for r in successful]
        min_m = min(moves)
        max_m = max(moves)
        mean_m = statistics.mean(moves)
        std_m = statistics.stdev(moves) if len(moves) > 1 else 0.0

        best = min(successful, key=lambda r: r["total_moves"])
        worst = max(successful, key=lambda r: r["total_moves"])

        all_ranges.append(max_m - min_m)
        all_stds.append(std_m)
        all_means.append(mean_m)

        print(f"\nCube {cube_idx}:")
        print(f"  Successful: {len(successful)}/{n_tested}")
        print(
            f"  Total moves — Min: {min_m}  Max: {max_m}  "
            f"Mean: {mean_m:.1f}  Std: {std_m:.1f}  Range: {max_m - min_m}"
        )
        print(
            f"  Best:  {list(best['ordering'])} → {best['total_moves']} moves "
            f"(per step: {best['step_moves']})"
        )
        print(
            f"  Worst: {list(worst['ordering'])} → {worst['total_moves']} moves "
            f"(per step: {worst['step_moves']})"
        )

        if manager_ordering is not None:
            ok, mgr_moves, _ = evaluate_ordering(worker, all_states[cube_idx], manager_ordering)
            if not ok:
                manager_failures += 1
                print("  Manager ordering: FAILED on this puzzle")
            else:
                # Midrank percentile against the sampled orderings that also
                # succeeded. Ties count half, so an ordering that matches every
                # sample lands at 50 rather than being credited with beating
                # them -- on a near-solved puzzle every ordering costs 0 moves,
                # and that is a tie, not a win.
                cheaper = sum(1 for m in moves if m < mgr_moves)
                tied = sum(1 for m in moves if m == mgr_moves)
                pct = ((cheaper + 0.5 * tied) / len(moves)) * 100
                manager_percentiles.append(pct)
                print(
                    f"  Manager ordering: {mgr_moves} moves — {cheaper} cheaper, "
                    f"{tied} tied, {len(moves) - cheaper - tied} costlier "
                    f"(percentile {pct:.1f}; 50 = indistinguishable from random)"
                )

    # --- Summary ---
    print("\n" + "=" * 70)
    print("  OVERALL ANALYSIS")
    print("=" * 70)

    if not all_ranges:
        print("\nNo cubes had any successful orderings. Increase --max-expansions.")
        return

    avg_range = statistics.mean(all_ranges)
    avg_std = statistics.mean(all_stds)
    avg_mean = statistics.mean(all_means)

    print(f"\n  Cubes analysed:                    {len(all_ranges)}")
    print(f"  Average total moves per ordering:  {avg_mean:.1f}")
    print(f"  Average range  (max − min):        {avg_range:.1f}")
    print(f"  Average std of total moves:        {avg_std:.1f}")

    if manager_ordering is not None:
        print(f"\n  Blind manager ordering:            {list(manager_ordering)}")
        if manager_percentiles:
            mean_pct = statistics.mean(manager_percentiles)
            print(f"  Its mean percentile (0 = best):    {mean_pct:.1f}")
            print(
                f"  Puzzles it failed outright:        {manager_failures}/"
                f"{len(manager_percentiles) + manager_failures}"
            )
            verdict = (
                "better than a random ordering" if mean_pct < 40
                else "no better than picking at random" if mean_pct < 60
                else "WORSE than a random ordering"
            )
            print(f"  -> on the puzzles it solved, the learned ordering is {verdict}.")
            if manager_failures:
                print(
                    "     Read that alongside the failures above: an ordering that "
                    "gives up\n     on hard puzzles is only being scored on the easy ones."
                )
        else:
            print("  It failed on every puzzle -- no percentile to report.")

    print("\n  " + "-" * 50)

    if avg_std > 2.0:
        print(
            "  ✅ CONCLUSION: Ordering SIGNIFICANTLY affects solve cost.\n"
            "     The Manager has meaningful signal to learn from.\n"
            "     Proceed with the HRL approach."
        )
    elif avg_std > 0.5:
        print(
            "  ⚠️  CONCLUSION: Ordering has a MODERATE effect.\n"
            "     The Manager may learn something, but the signal is weak.\n"
            "     Consider whether the effort is justified."
        )
    else:
        print(
            "  ❌ CONCLUSION: Ordering has MINIMAL effect on solve cost.\n"
            "     The Manager cannot learn useful sequencing.\n"
            "     Consider rethinking the subgoal representation."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Does piece ordering matter for the 2x2 Rubik's cube?"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to trained worker value-network checkpoint",
    )
    parser.add_argument(
        "--env",
        type=str,
        default="Cube2x2Batch",
        help="Environment name (default: Cube2x2Batch)",
    )
    parser.add_argument(
        "--num-cubes",
        type=int,
        default=20,
        help="Number of scrambled cubes to test (default: 20)",
    )
    parser.add_argument(
        "--num-orderings",
        type=int,
        default=200,
        help="Random orderings per cube (default: 200, ignored with --exhaustive)",
    )
    parser.add_argument(
        "--max-scramble",
        type=int,
        default=8,
        help="Maximum scramble length (default: 8)",
    )
    parser.add_argument(
        "--max-expansions",
        type=int,
        default=500,
        help="A* search budget per step (default: 500)",
    )
    parser.add_argument(
        "--exhaustive",
        action="store_true",
        help="Test all 40,320 orderings per cube (slow but complete)",
    )
    parser.add_argument(
        "--manager-model",
        type=str,
        default=None,
        help="Blind manager checkpoint; ranks its fixed ordering against the sample",
    )
    args = parser.parse_args()

    run_experiment(
        env_name=args.env,
        model_path=args.model,
        num_cubes=args.num_cubes,
        num_orderings=args.num_orderings,
        max_scramble=args.max_scramble,
        max_expansions=args.max_expansions,
        exhaustive=args.exhaustive,
        manager_path=args.manager_model,
    )
