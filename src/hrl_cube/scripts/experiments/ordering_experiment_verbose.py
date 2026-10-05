"""
Transparent Ordering Experiment

Loads a single scrambled cube, tries many orderings stateully, and prints
the exact scramble and solution moves in cube notation for the shortest
and longest successful orderings.

Usage:
    python -m hrl_cube.scripts.ordering_experiment_verbose --model path/to/model.pt
    python -m hrl_cube.scripts.ordering_experiment_verbose --model path/to/model.pt --num-orderings 1000
    python -m hrl_cube.scripts.ordering_experiment_verbose --model path/to/model.pt --scramble-length 5
"""

import argparse
import itertools
import random

import torch
from tqdm import tqdm

from hrl_cube.environments import make_env
from hrl_cube.agents import WorkerAgent
from hrl_cube.scripts.utils import blind_ordering, load_manager_model, load_model


def actions_to_notation(action_ids: list[int], move_names: tuple[str, ...]) -> str:
    """Convert a list of action indices to cube notation string."""
    if not action_ids:
        return "(already solved)"
    return " ".join(move_names[a] for a in action_ids)


def evaluate_ordering_verbose(
    worker: WorkerAgent,
    initial_state: torch.Tensor,
    ordering: tuple[int, ...],
) -> dict:
    """Evaluate a single ordering stateully, tracking move paths."""
    current_state = initial_state.clone()
    current_mask = torch.zeros(len(ordering), device=initial_state.device)
    total_moves = 0
    steps: list[dict] = []

    for piece in ordering:
        current_mask[piece] = 1.0
        result = worker.search(current_state, current_mask, track_path=True)

        if not result.solved:
            return {
                "ordering": ordering,
                "success": False,
                "total_moves": -1,
                "steps": steps,
            }

        total_moves += result.num_moves
        steps.append(
            {
                "piece": piece,
                "num_moves": result.num_moves,
                "move_path": result.move_path or [],
                "mask_so_far": current_mask.clone().tolist(),
            }
        )
        assert result.solved_state is not None
        current_state = result.solved_state

    return {
        "ordering": ordering,
        "success": True,
        "total_moves": total_moves,
        "steps": steps,
    }


def print_solution(
    label: str,
    result: dict,
    move_names: tuple[str, ...],
) -> None:
    """Pretty-print a single ordering's solution with full move notation."""
    ordering = result["ordering"]
    total = result["total_moves"]
    steps = result["steps"]

    ordering_str = " → ".join(str(p) for p in ordering)
    print(f"\n{'=' * 60}")
    print(f"  {label}: {total} total moves")
    print(f"{'=' * 60}")
    print(f"  Ordering: piece {ordering_str}\n")

    cumulative_mask: list[int] = []
    for i, step in enumerate(steps):
        piece = step["piece"]
        n_moves = step["num_moves"]
        path = step["move_path"]
        cumulative_mask.append(piece)
        mask_str = "{" + ", ".join(str(p) for p in sorted(cumulative_mask)) + "}"

        moves_str = actions_to_notation(path, move_names)

        print(f"  Step {i + 1} — Solve piece {piece:<4}  Mask: {mask_str}")
        print(f"    Moves: {moves_str}  ({n_moves} moves)")
        print()


def run_experiment(
    env_name: str,
    model_path: str,
    num_orderings: int = 200,
    scramble_length: int = 8,
    max_expansions: int = 500,
    exhaustive: bool = False,
    manager_path: str | None = None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    model = load_model(model_path, device)
    env = make_env(env_name, batch_size=1, device=device)
    num_pieces = env.num_pieces

    worker = WorkerAgent(
        heuristic_model=model,
        env=env,
        max_expansions=max_expansions,
        weight=1.0,
        batch_size=100,
    )

    move_names = env.move_names

    # A blind manager plays one ordering everywhere, so it can be shown move by
    # move next to the best and worst the sample found.
    manager_ordering: tuple[int, ...] | None = None
    if manager_path:
        manager = load_manager_model(manager_path, device)
        if not manager.blind:
            raise ValueError(
                "only a blind manager has a single ordering to print here; a "
                "sighted one picks per puzzle -- use hrl_cube.scripts.solve"
            )
        manager_ordering = tuple(blind_ordering(manager, num_pieces, device))

    # --- Scramble one cube and capture the exact moves ---
    env.reset()
    k_values = torch.tensor([num_pieces], device=device)  # all pieces visible

    lengths, action_ids = env.scramble(
        scramble_length, k_values=k_values, return_action_ids=True
    )

    actual_length = lengths[0].item()
    action_ids_applied = action_ids[:actual_length, 0]

    scramble_state = env.state[0].clone()
    scramble_moves = [move_names[a.item()] for a in action_ids_applied]

    print("=" * 60)
    print("  TRANSPARENT ORDERING EXPERIMENT")
    print("=" * 60)
    print(f"\n  Scramble ({scramble_length} moves): {' '.join(scramble_moves)}")
    print(f"  State tensor: {scramble_state.tolist()}")

    # --- Select orderings to test ---
    if exhaustive:
        import math

        total_perms = math.factorial(num_pieces)
        if total_perms > 100_000:
            print(
                f"\n  Warning: Exhaustive mode will evaluate {total_perms:,} orderings! This will take a long time."
            )
        orderings = list(itertools.permutations(range(num_pieces)))
        print(f"\n  Testing ALL {total_perms:,} orderings...")
    else:
        orderings_set = set()
        while len(orderings_set) < num_orderings:
            p = list(range(num_pieces))
            random.shuffle(p)
            orderings_set.add(tuple(p))
        orderings = list(orderings_set)
        print(f"\n  Testing {len(orderings)} random orderings...")

    # --- Evaluate all orderings ---
    results: list[dict] = []
    for ordering in tqdm(orderings, desc="  Evaluating"):
        result = evaluate_ordering_verbose(worker, scramble_state, ordering)
        results.append(result)

    # --- Analyse ---
    successful = [r for r in results if r["success"]]
    failed = len(results) - len(successful)

    print(f"\n  Successful: {len(successful)}/{len(results)}")
    if failed:
        print(f"  Failed: {failed} (Worker couldn't solve within budget)")

    if not successful:
        print("\n  ❌ No orderings succeeded. Try increasing --max-expansions.")
        return

    # Sort by total moves
    successful.sort(key=lambda r: r["total_moves"])
    moves_list = [r["total_moves"] for r in successful]

    print(f"\n  Move distribution:")
    print(f"    Min:  {min(moves_list)}")
    print(f"    Max:  {max(moves_list)}")
    print(f"    Mean: {sum(moves_list) / len(moves_list):.1f}")
    if len(moves_list) > 1:
        mean = sum(moves_list) / len(moves_list)
        variance = sum((x - mean) ** 2 for x in moves_list) / (len(moves_list) - 1)
        print(f"    Std:  {variance**0.5:.1f}")

    # --- Print shortest and longest solutions with full move notation ---
    best = successful[0]
    worst = successful[-1]

    print_solution("SHORTEST SOLUTION", best, move_names)
    print_solution("LONGEST SOLUTION", worst, move_names)

    if manager_ordering is not None:
        mgr = evaluate_ordering_verbose(worker, scramble_state, manager_ordering)
        if not mgr["success"]:
            print(
                f"\n  Blind manager ordering {list(manager_ordering)} FAILED on this puzzle."
            )
        else:
            cheaper = sum(1 for m in moves_list if m < mgr["total_moves"])
            tied = sum(1 for m in moves_list if m == mgr["total_moves"])
            pct = ((cheaper + 0.5 * tied) / len(moves_list)) * 100
            print_solution("BLIND MANAGER SOLUTION", mgr, move_names)
            print(
                f"  Rank against the sample: {cheaper} cheaper, {tied} tied, "
                f"{len(moves_list) - cheaper - tied} costlier (percentile {pct:.1f})"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Transparent ordering experiment — shows exact moves in cube notation"
    )
    parser.add_argument(
        "--model", type=str, required=True, help="Path to trained worker checkpoint"
    )
    parser.add_argument(
        "--env",
        type=str,
        default="Cube2x2Batch",
        help="Environment name (default: Cube2x2Batch)",
    )
    parser.add_argument(
        "--num-orderings",
        type=int,
        default=200,
        help="Random orderings to test (default: 200, ignored with --exhaustive)",
    )
    parser.add_argument(
        "--scramble-length",
        type=int,
        default=8,
        help="Exact number of scramble moves (default: 8)",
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
        help="Test all 40,320 orderings (slow but complete)",
    )
    parser.add_argument(
        "--manager-model",
        type=str,
        default=None,
        help="Blind manager checkpoint; prints its ordering's solution and rank",
    )
    args = parser.parse_args()

    run_experiment(
        env_name=args.env,
        model_path=args.model,
        num_orderings=args.num_orderings,
        scramble_length=args.scramble_length,
        max_expansions=args.max_expansions,
        exhaustive=args.exhaustive,
        manager_path=args.manager_model,
    )
