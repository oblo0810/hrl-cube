import argparse
import random

import torch
from tqdm import tqdm

from hrl_cube.agents import WorkerAgent
from hrl_cube.scripts.solve import Solver
from hrl_cube.scripts.utils import blind_ordering


def evaluate_ordering(
    worker: WorkerAgent, initial_state: torch.Tensor, ordering: list[int], one_shot_rest: bool = False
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
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    solver = Solver(worker_path, manager_path, device, env_name=env_name)
    worker = solver.worker
    worker.max_expansions = 10_000
    env = solver.env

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
        stats["manager_backtrack"] = {"successes": 0, "moves": [], "expansions": [], "tries": []}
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
                stats["manager_backtrack"]["expansions"].append(mgr_bt_res.get("total_expansions", 0))
                stats["manager_backtrack"]["tries"].append(mgr_bt_res.get("tries", 0))

        # 1c. Manager Hybrid Performance
        if hybrid:
            mgr_hyb_res = solver.solve_hybrid(state, hrl_steps=env.mask_dim // 2)
            if mgr_hyb_res.get("success"):
                stats["manager_hybrid"]["successes"] += 1
                stats["manager_hybrid"]["moves"].append(mgr_hyb_res["total_moves"])
                stats["manager_hybrid"]["expansions"].append(mgr_hyb_res.get("total_expansions", 0))

        # 1d. Static Hybrid Performance
        if static:
            half_mask = env.mask_dim // 2
            static_res = evaluate_ordering(worker, state, list(range(half_mask)), one_shot_rest=True)
            if static_res.get("success"):
                stats["static_hybrid"]["successes"] += 1
                stats["static_hybrid"]["moves"].append(static_res["total_moves"])
                stats["static_hybrid"]["expansions"].append(static_res.get("total_expansions", 0))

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
    )
