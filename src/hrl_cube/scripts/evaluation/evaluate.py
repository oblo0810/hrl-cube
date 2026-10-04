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
from hrl_cube.heuristics.pattern_db import PDB, PdbHeuristic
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


def load_or_build_pdb(env: Environment, path: str | None, max_mask_size: int) -> PDB:
    """Reuse a saved database when there is one, otherwise build and save it.

    A cap-4 build is about a minute; loading the same tables is under two
    seconds, which is the difference between an evaluation you rerun freely and
    one you do not.
    """
    if path and Path(path).exists():
        pdb = PDB.load(path, env=env)
        print(f"Loaded pattern database from {path}")
        return pdb

    pdb = PDB()
    pdb.search(env, max_mask_size=max_mask_size)
    if path:
        pdb.save(path)
        print(f"Built pattern database and saved it to {path}")
    return pdb


def build_worker(
    kind: str,
    solver: Solver,
    pdb_path: str | None,
    pdb_max_mask_size: int,
    max_expansions: int,
) -> WorkerAgent:
    """Assemble the agent that performs every subgoal solve in this run."""
    if kind not in WORKER_KINDS:
        raise ValueError(f"worker must be one of {WORKER_KINDS}, got {kind!r}")

    env = solver.env

    if kind == "net":
        heuristic: MaskedHeuristic = LearnedHeuristic(solver.worker_net, env)
        print("Worker: learned network")
    else:
        pdb = load_or_build_pdb(env, pdb_path, pdb_max_mask_size)
        pdb_heuristic = PdbHeuristic(env, pdb=pdb)
        covered = pdb_heuristic.max_mask_size

        if kind == "pdb":
            heuristic = pdb_heuristic
            print(
                f"Worker: pattern database only -- exact for |S| <= {covered}, "
                f"max-over-sub-subsets above that"
            )
        else:
            heuristic = SplitHeuristic(
                pdb_heuristic, LearnedHeuristic(solver.worker_net, env)
            )
            print(
                f"Worker: pattern database for |S| <= {covered}, "
                f"learned network for |S| > {covered}"
            )

    return WorkerAgent(
        env=env,
        heuristic=heuristic,
        max_expansions=max_expansions,
        weight=1.0,
        batch_size=100,
    )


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
    pdb_max_mask_size: int = 4,
    max_expansions: int = 10_000,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    solver = Solver(worker_path, manager_path, device, env_name=env_name)
    env = solver.env

    # Every solve in this run -- the manager's, the baselines', and the direct
    # one -- goes through this single agent, so the comparison between them is
    # not confounded by which worker each happened to use.
    solver.worker = build_worker(
        worker_kind, solver, pdb_path, pdb_max_mask_size, max_expansions
    )
    worker = solver.worker
    print()

    # Without this line a blind manager's results read exactly like a sighted
    # one's, and the [MANAGER] row below would look state-conditional when it
    # is really a single fixed schedule replayed on every puzzle.
    if solver.manager_net.blind:
        print("Manager is BLIND -- one fixed ordering on every puzzle:")
        print(f"  {blind_ordering(solver.manager_net, env.mask_dim, device)}\n")

    # Metrics
    stats = {
        "manager": {"successes": 0, "moves": [], "expansions": []},
        "random": {"successes": 0, "moves": [], "expansions": []},
        "no_hrl": {
            "successes": 0,
            "moves": [],
            "expansions": [],
        },  # Try to solve all 8 at once
    }
    if backtrack:
        stats["manager_backtrack"] = {
            "successes": 0,
            "moves": [],
            "expansions": [],
            "tries": [],
        }
    if hybrid:
        stats["manager_hybrid"] = {"successes": 0, "moves": [], "expansions": []}
    if static:
        stats["static_hybrid"] = {"successes": 0, "moves": [], "expansions": []}

    test_states = []
    for _ in range(num_cubes):
        env.reset()
        env.scramble(max_len=scramble_length)
        test_states.append(env.state[0].clone())

    for i in tqdm(range(num_cubes), desc="Evaluating Baselines"):
        state = test_states[i]

        # 1. Manager Performance
        mgr_res = solver.solve(state)
        if mgr_res.get("success"):
            stats["manager"]["successes"] += 1
            stats["manager"]["moves"].append(mgr_res["total_moves"])
            stats["manager"]["expansions"].append(mgr_res.get("total_expansions", 0))

        # 1b. Manager Backtrack Performance
        if backtrack:
            mgr_bt_res = solver.solve_backtracking(state, max_tries=100)
            if mgr_bt_res.get("success"):
                stats["manager_backtrack"]["successes"] += 1
                stats["manager_backtrack"]["moves"].append(mgr_bt_res["total_moves"])
                stats["manager_backtrack"]["expansions"].append(
                    mgr_bt_res.get("total_expansions", 0)
                )
                stats["manager_backtrack"]["tries"].append(mgr_bt_res.get("tries", 0))

        # 1c. Manager Hybrid Performance
        if hybrid:
            mgr_hyb_res = solver.solve_hybrid(state, hrl_steps=env.mask_dim // 2)
            if mgr_hyb_res.get("success"):
                stats["manager_hybrid"]["successes"] += 1
                stats["manager_hybrid"]["moves"].append(mgr_hyb_res["total_moves"])
                stats["manager_hybrid"]["expansions"].append(
                    mgr_hyb_res.get("total_expansions", 0)
                )

        # 1d. Static Hybrid Performance
        if static:
            half_mask = env.mask_dim // 2
            static_res = evaluate_ordering(
                worker, state, list(range(half_mask)), one_shot_rest=True
            )
            if static_res.get("success"):
                stats["static_hybrid"]["successes"] += 1
                stats["static_hybrid"]["moves"].append(static_res["total_moves"])
                stats["static_hybrid"]["expansions"].append(
                    static_res.get("total_expansions", 0)
                )

        # 2. Random Ordering Performance
        rand_ordering = list(range(env.mask_dim))
        random.shuffle(rand_ordering)
        rand_res = evaluate_ordering(worker, state, rand_ordering)
        if rand_res["success"]:
            stats["random"]["successes"] += 1
            stats["random"]["moves"].append(rand_res["total_moves"])
            stats["random"]["expansions"].append(rand_res["total_expansions"])

        # 3. No HRL Performance (Direct solve)
        full_mask = torch.ones(env.mask_dim, device=device)
        direct_res = worker.search(state, full_mask)
        if direct_res.solved:
            stats["no_hrl"]["successes"] += 1
            stats["no_hrl"]["moves"].append(direct_res.num_moves)
            stats["no_hrl"]["expansions"].append(direct_res.num_expansions)

    print("\n" + "=" * 60)
    print("  EVALUATION RESULTS")
    print(f"  worker={worker_kind}  cubes={num_cubes}  scramble={scramble_length}")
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
                avg_tries = sum(data["tries"]) / succ
                print(f"  Avg Backtrack Tries: {avg_tries:.1f}")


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
        "--backtrack",
        action="store_true",
        help="Evaluate the backtracking version of the manager alongside the baseline.",
    )
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Evaluate the hybrid manager (4 HRL steps + 1 full shot).",
    )
    parser.add_argument(
        "--static",
        action="store_true",
        help="Evaluate a static hybrid ordering (pieces 0, 1, 2, 3 then full shot).",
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
        "saved there. Ignored for --worker net.",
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
        pdb_max_mask_size=args.pdb_max_mask_size,
        max_expansions=args.max_expansions,
    )
