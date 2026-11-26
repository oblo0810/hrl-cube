"""Measure how consistent the manager's piece ordering is across puzzles.

The manager only ever sees ``(state, current_mask)``. If it learned a genuinely
state-conditional policy, different scrambles should elicit different orderings.
If it instead collapsed onto the marginal -- one fixed sequence that pays off on
average -- every puzzle comes back with the same ordering no matter the scramble.
Both can produce the same solve rate, so this script separates them.

The puzzles come from a frozen test set written by ``generate_test_set.py``,
the same one ``evaluate.py`` replays, so the orderings measured here belong to
the very puzzles every other figure is drawn from. The headline number is
Kendall's W over the solved puzzles: each puzzle ranks the pieces by the step
it placed them at, and W says how far those rankings agree -- 0 for orderings
as unrelated as a random manager's, 1 for one ordering on every puzzle. Unlike
the share of the most common ordering, it does not drop to zero the moment two
puzzles swap a single pair, and unlike a raw distance it is comparable between
puzzles with different numbers of pieces. It is reported per scramble length
too: on a short scramble most pieces are already in place and the manager
tends to claim those first, so an ordering pooled over all lengths mixes plan
with circumstance.

The worker is assembled by ``evaluate.build_worker``, the same call
``evaluate.py`` makes, so a search here is the search there. A solve rate that
differs from the results file would otherwise be read as the manager behaving
differently, when it is only the worker searching differently -- and a worker
that fails at another subgoal leaves another ordering behind. ``--from-results``
takes every setting from a results file's metadata: the models, the test set,
the budget, BWAS lambda and N, and the pattern database.
"""

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np
import torch
from tqdm import tqdm

from hrl_cube.scripts.evaluation.evaluate import (
    WORKER_KINDS,
    TestCase,
    build_worker,
    load_or_build_pdb,
    load_test_cases,
)
from hrl_cube.scripts.evaluation.plots import agreement
from hrl_cube.scripts.solve import Solver
from hrl_cube.scripts.utils import blind_ordering


@dataclass
class OrderingRecord:
    """One puzzle attempt and the order the manager chose to place pieces in."""

    case: int
    scramble_length: int
    success: bool
    ordering: list[int]
    total_moves: int
    reason: str = ""


def collect_orderings(
    solver: Solver,
    cases: list[TestCase],
    lengths: set[int] | None = None,
) -> list[OrderingRecord]:
    """Solve the test cases and record the manager's ordering on each.

    ``case`` is the position in the full test set, as in ``evaluate.py``'s
    results, so a record here can be matched to the same puzzle there even
    when ``lengths`` leaves some out.
    """
    selected = [
        (index, case)
        for index, case in enumerate(cases)
        if lengths is None or case.scramble_length in lengths
    ]
    if not selected:
        raise ValueError(f"the test set holds no cases at scramble lengths {lengths}")

    records = []
    for index, case in tqdm(selected, desc="Solving puzzles"):
        result = solver.solve(case.state)
        records.append(
            OrderingRecord(
                case=index,
                scramble_length=case.scramble_length,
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


def kendall_w(orderings: list[list[int]], num_pieces: int) -> float:
    """Kendall's W over complete orderings, one piece per step.

    Delegates to ``plots.agreement`` so this script and the comparison table
    compute the same number.
    """
    return agreement.kendall_w(
        np.array([placement_steps(o, num_pieces) for o in orderings], dtype=float)
    ) if len(orderings) >= 2 else float("nan")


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

    w = kendall_w([r.ordering for r in solved], num_pieces)
    print(f"\nKendall's W (solved):            {w:.3f}")
    print(f"Distinct orderings among solved: {len(counts)} / {len(solved)}")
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

    _report_per_length(records, num_pieces)
    _report_per_step(records, num_pieces, solved_only)


def _report_per_length(records: list[OrderingRecord], num_pieces: int) -> None:
    """W and exact agreement at each scramble length, solved puzzles only."""
    lengths = sorted({r.scramble_length for r in records})
    if len(lengths) < 2:
        return

    print("\nPer scramble length (solved only):")
    print("  length  solved  distinct   modal   Kendall's W")
    for length in lengths:
        at_length = [r for r in records if r.scramble_length == length]
        solved = [r for r in at_length if r.success]
        if not solved:
            print(f"  {length:6d}  {0:3d}/{len(at_length):<3d}")
            continue
        counts = Counter(tuple(r.ordering) for r in solved)
        modal_share = counts.most_common(1)[0][1] / len(solved) * 100
        w = kendall_w([r.ordering for r in solved], num_pieces)
        print(
            f"  {length:6d}  {len(solved):3d}/{len(at_length):<3d}  {len(counts):8d}  "
            f"{modal_share:5.1f}%   {w:11.3f}"
        )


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
    test_set: str,
    lengths: set[int] | None = None,
    env_name: str | None = None,
    worker_kind: str = "net",
    max_expansions: int = 10_000,
    search_lambda: float = 1.0,
    search_batch_size: int = 100,
    pdb_path: str | None = None,
    pdb_full_path: str | None = None,
    pdb_store_path: str | None = None,
    pdb_max_mask_size: int = 4,
    solved_only: bool = False,
    save_json: str = "",
) -> list[OrderingRecord]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    solver = Solver(worker_path, manager_path, device, env_name=env_name)
    pdb = (
        load_or_build_pdb(
            solver.env, pdb_path, pdb_max_mask_size, pdb_full_path, pdb_store_path
        )
        if worker_kind != "net"
        else None
    )
    solver.worker = build_worker(
        worker_kind, solver, pdb, max_expansions, search_lambda, search_batch_size
    )
    print(f"Worker [{worker_kind}]: {solver.worker.description}")
    print(f"  max expansions per subgoal: {max_expansions}\n")

    fixed = (
        blind_ordering(solver.manager_net, solver.env.mask_dim, device)
        if solver.manager_net.blind
        else None
    )

    cases = load_test_cases(test_set, solver.env)
    print(f"Loaded {len(cases)} test cases from {test_set}\n")
    records = collect_orderings(solver, cases, lengths)
    report(records, solver.env.mask_dim, solved_only, fixed_ordering=fixed)

    if save_json:
        with open(save_json, "w") as f:
            json.dump([asdict(r) for r in records], f, indent=2)
        print(f"\nWrote {len(records)} records to {save_json}")

    return records


# evaluate.py's defaults, for a setting neither the command line nor a results
# file supplies.
EVALUATE_DEFAULTS = {
    "manager_model": "",
    "env": None,
    "max_expansions": 10_000,
    "search_lambda": 1.0,
    "search_batch_size": 100,
    "pdb": None,
    "pdb_full": None,
    "pdb_store": None,
    "pdb_max_mask_size": 4,
}


def settings_from_results(path: str) -> dict:
    """The run settings a results file was written with, keyed like the CLI.

    Files written before BWAS lambda and N were recorded hold None there; the
    search then ran with the Solver's fixed weight 1 and batch 100, which is
    what the defaults reproduce.
    """
    with open(path) as f:
        meta = json.load(f)["metadata"]
    pdb = meta.get("pdb") or {}
    settings = {
        "worker_model": meta.get("worker_model"),
        "manager_model": meta.get("manager_model"),
        "test_set": meta.get("test_set"),
        "env": meta.get("env"),
        "max_expansions": meta.get("max_expansions"),
        "search_lambda": meta.get("search_lambda"),
        "search_batch_size": meta.get("search_batch_size"),
        "pdb": pdb.get("file"),
        "pdb_full": pdb.get("full_table"),
        "pdb_store": pdb.get("store"),
        "pdb_max_mask_size": pdb.get("max_mask_size"),
    }
    return {key: value for key, value in settings.items() if value is not None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Measure how consistent the manager's piece ordering is across puzzles."
    )
    # Every setting defaults to None so that a value given here can be told
    # apart from one left to --from-results or to evaluate.py's default.
    parser.add_argument(
        "--from-results",
        type=str,
        default=None,
        help="Results JSON written by evaluate.py. Models, test set, environment, "
        "search budget, BWAS lambda and N and the pattern database are taken from "
        "its metadata; a flag given explicitly still overrides.",
    )
    parser.add_argument("--worker-model", type=str, default=None, help="Path to worker checkpoint")
    parser.add_argument(
        "--manager-model",
        type=str,
        default=None,
        help="Path to manager checkpoint (leave empty for an untrained manager)",
    )
    parser.add_argument(
        "--test-set",
        type=str,
        default=None,
        help="Frozen test set written by generate_test_set.py: a directory of "
        "length_*/cases.json folders or a single JSON file.",
    )
    parser.add_argument(
        "--lengths",
        type=str,
        default="",
        help="Comma-separated scramble lengths to solve, e.g. 11,12,13,14. "
        "Defaults to every length in the test set.",
    )
    parser.add_argument(
        "--env",
        type=str,
        default=None,
        help="Environment name (e.g. PancakePuzzleBatch). If omitted, inferred from config.",
    )
    parser.add_argument(
        "--worker",
        choices=WORKER_KINDS,
        default="net",
        help="Which worker performs the subgoal solves, as in evaluate.py.",
    )
    parser.add_argument(
        "--max-expansions",
        type=int,
        default=None,
        help="Worker search budget per subgoal (evaluate.py default: 10000).",
    )
    parser.add_argument(
        "--lambda",
        dest="search_lambda",
        type=float,
        default=None,
        help="BWAS path-cost weight lambda in (0, 1], as in evaluate.py "
        "(default: 1). The thesis runs used 0.6 on the cube and 0.8 on the "
        "15-puzzle and pancake puzzle.",
    )
    parser.add_argument(
        "--search-batch-size",
        type=int,
        default=None,
        help="BWAS batch size N, as in evaluate.py (default: 100).",
    )
    parser.add_argument("--pdb", type=str, default=None, help="Pattern database file, as in evaluate.py.")
    parser.add_argument(
        "--pdb-store", type=str, default=None, help="Pattern database store directory, as in evaluate.py."
    )
    parser.add_argument(
        "--pdb-full", type=str, default=None, help="Full-mask table to attach, as in evaluate.py."
    )
    parser.add_argument(
        "--pdb-max-mask-size",
        type=int,
        default=None,
        help="Largest subgoal to build tables for, as in evaluate.py (default: 4).",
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

    # Precedence: explicit flag, then the results file, then evaluate.py.
    settings = dict(EVALUATE_DEFAULTS)
    if args.from_results:
        settings.update(settings_from_results(args.from_results))
    for key in (*EVALUATE_DEFAULTS, "worker_model", "test_set"):
        value = getattr(args, key, None)
        if value is not None:
            settings[key] = value
    for key in ("worker_model", "test_set"):
        if not settings.get(key):
            parser.error(f"--{key.replace('_', '-')} is required without --from-results")

    run(
        worker_path=settings["worker_model"],
        manager_path=settings["manager_model"],
        test_set=settings["test_set"],
        lengths={int(x) for x in args.lengths.split(",") if x.strip()} or None,
        env_name=settings["env"],
        worker_kind=args.worker,
        max_expansions=settings["max_expansions"],
        search_lambda=settings["search_lambda"],
        search_batch_size=settings["search_batch_size"],
        pdb_path=settings["pdb"],
        pdb_full_path=settings["pdb_full"],
        pdb_store_path=settings["pdb_store"],
        pdb_max_mask_size=settings["pdb_max_mask_size"],
        solved_only=args.solved_only,
        save_json=args.save_json,
    )
