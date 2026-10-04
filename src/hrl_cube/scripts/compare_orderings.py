"""Compare the manager's ordering against fixed hand-written orderings.

``evaluate_ordering_consistency`` answers "does the manager pick the same order
every time?". This answers the follow-up: "is that order any good?" -- by pitting
it against descending (largest pancake first, the textbook pancake-sorting
strategy), ascending, and random on the *same* scrambles.

It also runs a collapse check: if the manager's per-puzzle move count matches its
own most-common ordering on every puzzle, then whatever variation it shows is
confined to steps that don't affect cost, and it is functionally a constant.
"""

import argparse
import random
import statistics as st

import torch
from tqdm import tqdm

from hrl_cube.scripts.evaluation.evaluate import evaluate_ordering
from hrl_cube.scripts.solve import Solver
from hrl_cube.scripts.utils import blind_ordering


def parse_ordering(spec: str, num_pieces: int) -> tuple[str, list[int]]:
    """Parse a ``LABEL=3,1,2,0`` (or bare ``3,1,2,0``) ordering spec."""
    label, _, body = spec.partition("=")
    if not body:
        label, body = "custom", label

    ordering = [int(tok) for tok in body.replace(" ", "").split(",") if tok]
    if sorted(ordering) != list(range(num_pieces)):
        raise ValueError(
            f"ordering '{label}' must be a permutation of 0..{num_pieces - 1}, got {ordering}"
        )
    return label.strip(), ordering


def make_states(env, num_puzzles: int, scramble_length: int) -> list[torch.Tensor]:
    states = []
    for _ in range(num_puzzles):
        env.reset()
        env.scramble(max_len=scramble_length)
        states.append(env.state[0].clone())
    return states


def summarise(name: str, moves: list[int], num_puzzles: int) -> str:
    if not moves:
        return f"{name:<14} {0:>4}/{num_puzzles:<4} {'-':>10} {'-':>8} {'-':>7}"
    avg = st.mean(moves)
    med = st.median(moves)
    sd = st.stdev(moves) if len(moves) > 1 else 0.0
    return f"{name:<14} {len(moves):>4}/{num_puzzles:<4} {avg:>10.2f} {med:>8.1f} {sd:>7.2f}"


def paired_report(
    name: str, candidate: dict[int, int], reference: dict[int, int], ref_name: str
) -> None:
    """Compare two orderings only on the puzzles where both succeeded."""
    shared = sorted(set(candidate) & set(reference))
    if not shared:
        print(f"  {name:<14} no puzzle solved by both")
        return

    diffs = [candidate[i] - reference[i] for i in shared]
    better = sum(d < 0 for d in diffs)
    tied = sum(d == 0 for d in diffs)
    worse = sum(d > 0 for d in diffs)
    print(
        f"  {name:<14} {st.mean(diffs):+7.2f} moves   "
        f"better {better:>3}  tied {tied:>3}  worse {worse:>3}   (n={len(shared)})"
    )


def run(
    worker_path: str,
    manager_path: str,
    num_puzzles: int = 100,
    scramble_length: int = 20,
    env_name: str | None = None,
    max_expansions: int = 10_000,
    seed: int | None = 0,
    reference: str = "descending",
    extra_orderings: list[str] | None = None,
    collapse_check: bool = True,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    solver = Solver(worker_path, manager_path, device, env_name=env_name)
    solver.worker.max_expansions = max_expansions
    env = solver.env
    num_pieces = env.mask_dim

    if seed is not None:
        torch.manual_seed(seed)
        random.seed(seed)

    states = make_states(env, num_puzzles, scramble_length)

    candidates: dict[str, list[int]] = {
        "descending": list(range(num_pieces - 1, -1, -1)),
        "ascending": list(range(num_pieces)),
    }
    for spec in extra_orderings or []:
        label, ordering = parse_ordering(spec, num_pieces)
        candidates[label] = ordering

    # moves[name][puzzle_index] = total moves, present only if solved
    moves: dict[str, dict[int, int]] = {name: {} for name in candidates}
    moves["manager"] = {}
    moves["random"] = {}
    manager_orderings: list[tuple[int, ...]] = []

    for i, state in enumerate(tqdm(states, desc="Comparing orderings")):
        for name, ordering in candidates.items():
            result = evaluate_ordering(solver.worker, state, ordering)
            if result["success"]:
                moves[name][i] = result["total_moves"]

        mgr = solver.solve(state)
        if mgr["success"]:
            moves["manager"][i] = mgr["total_moves"]
            manager_orderings.append(tuple(s["piece_solved"] for s in mgr["steps"]))

        shuffled = list(range(num_pieces))
        random.shuffle(shuffled)
        result = evaluate_ordering(solver.worker, state, shuffled)
        if result["success"]:
            moves["random"][i] = result["total_moves"]

    # --- Absolute results --------------------------------------------------
    print("\n" + "=" * 68)
    print(f"  ORDERING COMPARISON  ({num_puzzles} puzzles, scramble {scramble_length},")
    print(f"                        BWAS {max_expansions} expansions/subgoal)")
    print("=" * 68 + "\n")
    print(f"{'ordering':<14} {'solved':>9} {'avg moves':>10} {'median':>8} {'std':>7}")

    order = ["manager"] + list(candidates) + ["random"]
    for name in order:
        print(summarise(name, list(moves[name].values()), num_puzzles))

    # --- Paired comparison -------------------------------------------------
    if reference in moves:
        print(f"\nPaired against '{reference}' (same puzzle, both solved):")
        for name in order:
            if name != reference:
                paired_report(name, moves[name], moves[reference], reference)
    else:
        print(f"\nReference '{reference}' not among the evaluated orderings; skipping.")

    # --- Collapse check ----------------------------------------------------
    if collapse_check and manager_orderings:
        if solver.manager_net.blind:
            # Replaying the modal ordering would re-solve every puzzle to prove
            # something the architecture already guarantees, so skip the work.
            print("\nCollapse check skipped -- a blind manager has no state to vary on.")
            print(f"  fixed ordering: {blind_ordering(solver.manager_net, num_pieces, device)}")
        else:
            _collapse_check(
                solver, states, moves["manager"], manager_orderings, num_puzzles
            )


def _collapse_check(
    solver: Solver,
    states: list[torch.Tensor],
    manager_moves: dict[int, int],
    manager_orderings: list[tuple[int, ...]],
    num_puzzles: int,
) -> None:
    """Is the manager's apparent variety actually doing anything?

    Replays the manager's single most-common ordering as a fixed schedule. If the
    move counts agree everywhere, the orderings it varies are cost-equivalent and
    the manager is behaving as a constant function.
    """
    from collections import Counter

    modal, modal_count = Counter(manager_orderings).most_common(1)[0]
    modal_list = list(modal)

    same_moves = 0
    compared = 0
    for i, state in enumerate(states):
        if i not in manager_moves:
            continue
        result = evaluate_ordering(solver.worker, state, modal_list)
        if not result["success"]:
            continue
        compared += 1
        same_moves += result["total_moves"] == manager_moves[i]

    print("\nCollapse check -- manager vs. its own most-common ordering:")
    print(f"  modal ordering: {modal_list}")
    print(f"  used verbatim on {modal_count}/{len(manager_orderings)} solved puzzles")
    if compared:
        pct = (same_moves / compared) * 100
        print(f"  identical move count on {same_moves}/{compared} ({pct:.1f}%)")
        if pct == 100.0:
            print(
                "  -> the manager's ordering variation costs nothing; it is"
                "\n     functionally a constant that returns the modal ordering."
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare the manager's ordering against fixed baselines."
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
        help="Worker search budget per subgoal",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Seed the scrambles (use -1 for unseeded)"
    )
    parser.add_argument(
        "--reference",
        type=str,
        default="descending",
        help="Which ordering the paired comparison is measured against",
    )
    parser.add_argument(
        "--ordering",
        action="append",
        default=[],
        metavar="LABEL=A,B,C",
        help="Extra ordering to evaluate; repeatable",
    )
    parser.add_argument(
        "--no-collapse-check",
        action="store_true",
        help="Skip replaying the manager's modal ordering as a fixed schedule",
    )
    args = parser.parse_args()

    run(
        worker_path=args.worker_model,
        manager_path=args.manager_model,
        num_puzzles=args.num_puzzles,
        scramble_length=args.scramble,
        env_name=args.env,
        max_expansions=args.max_expansions,
        seed=None if args.seed == -1 else args.seed,
        reference=args.reference,
        extra_orderings=args.ordering,
        collapse_check=not args.no_collapse_check,
    )
