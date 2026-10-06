"""Evaluate a manager against the usual baselines.

The worker that carries out each subgoal solve is selectable, because the three
options answer different questions:

``net``    the learned worker -- what the trained system actually does.
``pdb``    an exact pattern database -- removes worker error entirely, so a
           failure is the manager's ordering and nothing else.
``split``  the database for subgoals it covers, the network above that -- the
           database is exact and fast on small subgoals but its fallback bound
           saturates on large ones, where the network is better informed.
"""

import argparse
import random
from pathlib import Path

import torch
from tqdm import tqdm

from hrl_cube.agents import WorkerAgent
from hrl_cube.environments.environment import Environment
from hrl_cube.heuristics.base import MaskedHeuristic
from hrl_cube.heuristics.learned import LearnedHeuristic
from hrl_cube.heuristics.fingerprint_table import FingerprintTable
from hrl_cube.heuristics.pattern_db import PDB, PdbHeuristic, get_index_from_mask
from hrl_cube.scripts.solve import Solver
from hrl_cube.scripts.utils import blind_ordering

WORKER_KINDS = ("net", "pdb", "split")


class SplitHeuristic(MaskedHeuristic):
    """Pattern database where it has a table, a fallback heuristic above that.

    ``PdbHeuristic`` already answers uncovered subgoals, but only with
    ``max over sub-subsets``, which is capped by the deepest value any
    cap-sized table holds and so saturates well below the true distance on
    large subgoals. This routes those rows to the learned worker instead and
    keeps the database for the subgoals where it is exact.

    Which subgoals those are comes from the database, not from a size
    threshold, so a table attached after the fact -- the full one, say -- is
    used rather than handed to the network.

    Neither admissible nor exact overall: the database half is exact, the
    network half carries no guarantee, and the weaker claim wins.
    """

    def __init__(self, pdb_heuristic: PdbHeuristic, fallback: MaskedHeuristic) -> None:
        self.pdb_heuristic = pdb_heuristic
        self.fallback = fallback

    def __call__(self, states: torch.Tensor, piece_masks: torch.Tensor) -> torch.Tensor:
        if piece_masks.dim() == 1:
            piece_masks = piece_masks.expand(states.shape[0], -1)

        covered = (
            torch.count_nonzero(piece_masks, dim=-1) <= self.pdb_heuristic.max_mask_size
        )
        values = torch.empty(states.shape[0], dtype=torch.float32, device=states.device)

        if covered.any():
            values[covered] = self.pdb_heuristic(states[covered], piece_masks[covered])
        if (~covered).any():
            values[~covered] = self.fallback(states[~covered], piece_masks[~covered])

        return values


def load_or_build_pdb(
    env: Environment,
    path: str | None,
    max_mask_size: int,
    full_table_path: str | None = None,
    store_path: str | None = None,
) -> PDB:
    """Reuse a saved database when there is one, otherwise build and save it.

    A cap-4 build is about a minute; loading the same tables is under two
    seconds, which is the difference between an evaluation you rerun freely and
    one you do not.

    ``store_path`` is the complete form: a directory written by
    ``PDB.build_all``, holding one fingerprint table per subgoal. It supersedes
    the other two arguments, because a database that covers every subgoal has
    nothing left to bound.

    ``full_table_path`` attaches a separately built table -- in practice the
    complete one for the full mask, which is 88 million entries and so neither
    buildable alongside the small ones nor storable in the same file. Once
    attached, that subgoal is answered exactly instead of by the sub-subset
    bound, which otherwise cannot exceed the deepest value a cap-sized table
    holds and so understates deep states badly.
    """
    if store_path:
        # A store covers whole subgoal sizes rather than a cap plus extras, so
        # it supersedes the other two rather than combining with them.
        pdb = PDB.load_store(store_path, env)
        print(
            f"Loaded {len(pdb.fingerprint_tables)} tables "
            f"({sum(len(t) for t in pdb.fingerprint_tables.values()):,} entries) "
            f"from {store_path}"
        )
        return pdb

    if path and Path(path).exists():
        pdb = PDB.load(path, env=env)
        print(f"Loaded pattern database from {path}")
    else:
        pdb = PDB(env)
        pdb.search(max_mask_size=max_mask_size)
        if path:
            pdb.save(path)
            print(f"Built pattern database and saved it to {path}")

    if full_table_path:
        table = FingerprintTable.load(full_table_path, device=env.device)
        index = pdb.attach(table)
        print(
            f"Attached {len(table):,}-entry table from {full_table_path} "
            f"for subgoal {index}"
        )

    return pdb


def build_worker(
    kind: str,
    solver: Solver,
    pdb: PDB | None,
    max_expansions: int,
) -> WorkerAgent:
    """Assemble the agent that performs every subgoal solve in a run.

    Takes an already-loaded ``pdb`` so that a multi-worker run shares one set of
    tables rather than rebuilding them per worker.
    """
    if kind not in WORKER_KINDS:
        raise ValueError(f"worker must be one of {WORKER_KINDS}, got {kind!r}")

    env = solver.env

    if kind == "net":
        heuristic: MaskedHeuristic = LearnedHeuristic(solver.worker_net, env)
        description = "learned network"
    else:
        if pdb is None:
            raise ValueError(f"worker {kind!r} needs a pattern database")
        pdb_heuristic = PdbHeuristic(env, pdb=pdb)
        total = 2**env.mask_dim
        bounded = len(pdb_heuristic.submask_indeces)
        coverage = (
            f"exact on {total - bounded}/{total} subgoals"
            f"{' (including the full solve)' if not pdb_heuristic.needs_fallback(total - 1) else ''}"
        )

        if kind == "pdb":
            heuristic = pdb_heuristic
            description = (
                f"pattern database only -- {coverage}, "
                f"max-over-sub-subsets on the rest"
            )
        else:
            heuristic = SplitHeuristic(
                pdb_heuristic, LearnedHeuristic(solver.worker_net, env)
            )
            description = (
                f"pattern database {coverage}, learned network on the rest"
            )

    agent = WorkerAgent(
        env=env,
        heuristic=heuristic,
        max_expansions=max_expansions,
        weight=1.0,
        batch_size=100,
    )
    agent.description = description
    return agent


def evaluate_ordering(
    worker: WorkerAgent,
    initial_state: torch.Tensor,
    ordering: list[int],
    one_shot_rest: bool = False,
) -> dict:
    """Evaluates a specific ordering of pieces."""
    current_state = initial_state.clone()
    current_mask = torch.zeros(worker.env.mask_dim, device=initial_state.device)
    total_moves = 0
    total_expansions = 0

    for piece in ordering:
        current_mask[piece] = 1.0
        result = worker.search(current_state, current_mask)

        if not result.solved:
            return {"success": False, "total_moves": -1, "total_expansions": -1}

        total_moves += result.num_moves
        total_expansions += result.num_expansions
        current_state = result.solved_state

    if one_shot_rest and current_mask.sum().item() < worker.env.mask_dim:
        current_mask = torch.ones(worker.env.mask_dim, device=initial_state.device)
        result = worker.search(current_state, current_mask)

        if not result.solved:
            return {"success": False, "total_moves": -1, "total_expansions": -1}

        total_moves += result.num_moves
        total_expansions += result.num_expansions
        current_state = result.solved_state

    return {
        "success": True,
        "total_moves": total_moves,
        "total_expansions": total_expansions,
    }


def generate_test_cases(
    env: Environment,
    num_cubes: int,
    scramble_length: int,
    seed: int | None,
) -> list[tuple[torch.Tensor, list[int]]]:
    """Scrambled states paired with the random ordering each is scored against.

    Both are drawn once and replayed for every worker. Without that, a run of
    ``--all`` would compare workers on different puzzles *and* different random
    orderings, and none of the differences between them would mean anything.
    """
    if seed is not None:
        torch.manual_seed(seed)
        random.seed(seed)

    cases = []
    for _ in range(num_cubes):
        env.reset()
        env.scramble(max_len=scramble_length)
        ordering = list(range(env.mask_dim))
        random.shuffle(ordering)
        cases.append((env.state[0].clone(), ordering))
    return cases


def evaluate_worker(
    solver: Solver,
    cases: list[tuple[torch.Tensor, list[int]]],
    backtrack: bool,
    hybrid: bool,
    static: bool,
    label: str,
) -> dict:
    """Run every selected evaluation for whichever worker ``solver`` is holding."""
    worker = solver.worker
    env = solver.env
    device = solver.device

    stats = {
        "manager": {"successes": 0, "moves": [], "expansions": []},
        "random": {"successes": 0, "moves": [], "expansions": []},
        "no_hrl": {"successes": 0, "moves": [], "expansions": []},
    }
    if backtrack:
        stats["manager_backtrack"] = {
            "successes": 0, "moves": [], "expansions": [], "tries": []
        }
    if hybrid:
        stats["manager_hybrid"] = {"successes": 0, "moves": [], "expansions": []}
    if static:
        stats["static_hybrid"] = {"successes": 0, "moves": [], "expansions": []}

    def record(bucket, moves, expansions, tries=None):
        stats[bucket]["successes"] += 1
        stats[bucket]["moves"].append(moves)
        stats[bucket]["expansions"].append(expansions)
        if tries is not None:
            stats[bucket]["tries"].append(tries)

    for state, rand_ordering in tqdm(cases, desc=f"Evaluating [{label}]"):
        # 1. Manager
        res = solver.solve(state)
        if res.get("success"):
            record("manager", res["total_moves"], res.get("total_expansions", 0))

        # 1b. Manager with backtracking
        if backtrack:
            res = solver.solve_backtracking(state, max_tries=100)
            if res.get("success"):
                record(
                    "manager_backtrack",
                    res["total_moves"],
                    res.get("total_expansions", 0),
                    res.get("tries", 0),
                )

        # 1c. Manager, then one full shot for whatever is left
        if hybrid:
            res = solver.solve_hybrid(state, hrl_steps=env.mask_dim // 2)
            if res.get("success"):
                record("manager_hybrid", res["total_moves"], res.get("total_expansions", 0))

        # 1d. The same shape of schedule, but fixed rather than chosen
        if static:
            res = evaluate_ordering(
                worker, state, list(range(env.mask_dim // 2)), one_shot_rest=True
            )
            if res.get("success"):
                record("static_hybrid", res["total_moves"], res.get("total_expansions", 0))

        # 2. A random ordering -- the same one for every worker
        res = evaluate_ordering(worker, state, rand_ordering)
        if res["success"]:
            record("random", res["total_moves"], res["total_expansions"])

        # 3. No HRL at all
        full_mask = torch.ones(env.mask_dim, device=device)
        res = worker.search(state, full_mask)
        if res.solved:
            record("no_hrl", res.num_moves, res.num_expansions)

    return stats


def print_results(stats: dict, num_cubes: int, header: str) -> None:
    print("\n" + "=" * 60)
    print("  EVALUATION RESULTS")
    print(f"  {header}")
    print("=" * 60)

    for name, data in stats.items():
        succ = data["successes"]
        rate = (succ / num_cubes) * 100
        avg_moves = sum(data["moves"]) / succ if succ > 0 else 0
        avg_expansions = sum(data["expansions"]) / succ if succ > 0 else 0

        print(f"\n[{name.upper()}]")
        print(f"  Solve Rate: {rate:.1f}% ({succ}/{num_cubes})")
        if succ > 0:
            print(f"  Avg Moves: {avg_moves:.1f}")
            print(f"  Avg A* Expansions: {avg_expansions:.1f}")
            if "tries" in data:
                print(f"  Avg Backtrack Tries: {sum(data['tries']) / succ:.1f}")


def print_comparison(by_worker: dict[str, dict], num_cubes: int, header: str) -> None:
    """Side-by-side solve rate and move count, one column per worker."""
    print("\n" + "=" * 60)
    print("  WORKER COMPARISON   (solve rate / avg moves)")
    print(f"  {header}")
    print("=" * 60)

    workers = list(by_worker)
    rows = list(by_worker[workers[0]])

    print(f"\n  {'':<18}" + "".join(f"{w:>18}" for w in workers))
    for row in rows:
        cells = []
        for worker in workers:
            data = by_worker[worker][row]
            succ = data["successes"]
            moves = sum(data["moves"]) / succ if succ else 0
            cells.append(f"{succ / num_cubes * 100:5.1f}% / {moves:5.1f}")
        print(f"  {row.upper():<18}" + "".join(f"{c:>18}" for c in cells))
    print()


def run_evaluation(
    manager_path: str,
    worker_path: str,
    num_cubes: int = 100,
    scramble_length: int = 14,
    backtrack: bool = False,
    hybrid: bool = False,
    static: bool = False,
    env_name: str | None = None,
    worker_kind: str = "net",
    pdb_path: str | None = None,
    pdb_full_path: str | None = None,
    pdb_store_path: str | None = None,
    pdb_max_mask_size: int = 4,
    max_expansions: int = 10_000,
    seed: int | None = None,
    run_all: bool = False,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    if run_all:
        # Everything this harness can measure, on one set of puzzles.
        worker_kinds = list(WORKER_KINDS)
        backtrack = hybrid = static = True
    else:
        worker_kinds = [worker_kind]

    solver = Solver(worker_path, manager_path, device, env_name=env_name)
    env = solver.env

    # Without this line a blind manager's results read exactly like a sighted
    # one's, and the [MANAGER] row below would look state-conditional when it
    # is really a single fixed schedule replayed on every puzzle.
    if solver.manager_net.blind:
        print("Manager is BLIND -- one fixed ordering on every puzzle:")
        print(f"  {blind_ordering(solver.manager_net, env.mask_dim, device)}\n")

    # Loaded once and shared: building tables per worker would cost a minute
    # each and, worse, is unnecessary -- they are the same tables.
    pdb = None
    if any(kind != "net" for kind in worker_kinds):
        pdb = load_or_build_pdb(
            env, pdb_path, pdb_max_mask_size, pdb_full_path, pdb_store_path
        )

    cases = generate_test_cases(env, num_cubes, scramble_length, seed)
    header = (
        f"env={type(env).__name__}  cubes={num_cubes}  "
        f"scramble={scramble_length}  seed={seed}"
    )

    by_worker = {}
    for kind in worker_kinds:
        # Every solve in a run -- the manager's, the baselines', and the direct
        # one -- goes through this single agent, so the comparison between rows
        # is not confounded by which worker each happened to use.
        solver.worker = build_worker(kind, solver, pdb, max_expansions)
        print(f"\nWorker [{kind}]: {solver.worker.description}")

        by_worker[kind] = evaluate_worker(
            solver, cases, backtrack, hybrid, static, kind
        )
        print_results(by_worker[kind], num_cubes, f"worker={kind}  {header}")

    if len(by_worker) > 1:
        print_comparison(by_worker, num_cubes, header)

    return by_worker


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Manager against baselines.")
    parser.add_argument(
        "--worker-model", type=str, required=True, help="Path to worker checkpoint"
    )
    parser.add_argument(
        "--manager-model",
        type=str,
        default="",
        help="Path to trained manager checkpoint (leave empty for untrained)",
    )
    parser.add_argument("--num-cubes", type=int, default=100)
    parser.add_argument("--scramble", type=int, default=14)
    parser.add_argument(
        "--env",
        type=str,
        default=None,
        help="Environment name (e.g. PancakePuzzleBatch). If not provided, inferred from model configs.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run every evaluation this harness offers for the environment: all "
        "three workers against the same puzzles, with backtracking, hybrid and "
        "static schedules enabled. Overrides --worker and the three flags below.",
    )
    parser.add_argument(
        "--backtrack",
        action="store_true",
        help="Evaluate the backtracking version of the manager alongside the baseline.",
    )
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Evaluate the hybrid manager (half the pieces in order, then one full shot).",
    )
    parser.add_argument(
        "--static",
        action="store_true",
        help="Evaluate a static hybrid ordering (the first half of the pieces, then a full shot).",
    )
    parser.add_argument(
        "--worker",
        choices=WORKER_KINDS,
        default="net",
        help="Which worker performs the subgoal solves: the learned network, an "
        "exact pattern database, or the database for the subgoals it covers and "
        "the network above that.",
    )
    parser.add_argument(
        "--pdb",
        type=str,
        default=None,
        help="Pattern database file. Loaded if it exists, otherwise built and "
        "saved there. Ignored when no selected worker needs one.",
    )
    parser.add_argument(
        "--pdb-store",
        type=str,
        default=None,
        help="Directory written by PDB.build_all, holding one fingerprint table "
        "per subgoal. Supersedes --pdb and --pdb-full: with every subgoal "
        "covered there is nothing left for the sub-subset bound to answer.",
    )
    parser.add_argument(
        "--pdb-full",
        type=str,
        default=None,
        help="A separately built FingerprintTable to attach, normally the "
        "complete table for the full mask. That subgoal is then answered "
        "exactly instead of by the sub-subset bound, which saturates on deep "
        "states. Build it with FingerprintTable.build.",
    )
    parser.add_argument(
        "--pdb-max-mask-size",
        type=int,
        default=4,
        help="Largest subgoal to build tables for when the database has to be "
        "built. 4 is about a minute and 1.2 GB.",
    )
    parser.add_argument(
        "--max-expansions",
        type=int,
        default=10_000,
        help="Search budget per subgoal before a solve counts as failed.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for the scrambles and the random-ordering baseline, so a run "
        "is reproducible and two runs are comparable.",
    )
    args = parser.parse_args()

    run_evaluation(
        manager_path=args.manager_model,
        worker_path=args.worker_model,
        num_cubes=args.num_cubes,
        scramble_length=args.scramble,
        backtrack=args.backtrack,
        hybrid=args.hybrid,
        static=args.static,
        env_name=args.env,
        worker_kind=args.worker,
        pdb_path=args.pdb,
        pdb_full_path=args.pdb_full,
        pdb_store_path=args.pdb_store,
        pdb_max_mask_size=args.pdb_max_mask_size,
        max_expansions=args.max_expansions,
        seed=args.seed,
        run_all=args.all,
    )
