import argparse
import random

import torch
from tqdm import tqdm

from hrl_cube.environments.cube2 import Cube2x2Batch
from hrl_cube.models.model import WorkerAgent
from hrl_cube.models.model_manager import ManagerAgent, ManagerModel
from hrl_cube.scripts.utils import load_model


def evaluate_ordering(
    worker: WorkerAgent, initial_state: torch.Tensor, ordering: list[int]
) -> dict:
    """Evaluates a specific ordering of pieces."""
    current_state = initial_state.clone()
    current_mask = torch.zeros(8, device=initial_state.device)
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

    return {
        "success": True,
        "total_moves": total_moves,
        "total_expansions": total_expansions,
    }


def evaluate_manager(
    manager: ManagerAgent, worker: WorkerAgent, initial_state: torch.Tensor
) -> dict:
    """Evaluates the sequence dynamically chosen by the Manager model."""
    current_state = initial_state.clone()
    current_mask = torch.zeros(8, device=initial_state.device)
    # The manager takes batched input, so we unsqueeze
    state_batched = current_state.unsqueeze(0)
    mask_batched = current_mask.unsqueeze(0)

    total_moves = 0
    total_expansions = 0
    ordering = []

    for _ in range(8):
        # Manager picks the next piece deterministically (argmax instead of sample)
        # Note: ManagerAgent.sample_subgoal currently samples, we might want greedy selection for eval
        with torch.no_grad():
            probs = manager.model(state_batched, mask_batched)
            # Mask out already solved pieces
            probs[mask_batched.bool()] = 0.0
            piece = probs.argmax(dim=1).item()
            ordering.append(piece)

        current_mask[piece] = 1.0
        result = worker.search(current_state, current_mask)

        if not result.solved:
            return {
                "success": False,
                "total_moves": -1,
                "total_expansions": -1,
                "ordering": ordering,
            }

        total_moves += result.num_moves
        total_expansions += result.num_expansions
        current_state = result.solved_state
        mask_batched = current_mask.unsqueeze(0)
        state_batched = current_state.unsqueeze(0)

    return {
        "success": True,
        "total_moves": total_moves,
        "total_expansions": total_expansions,
        "ordering": ordering,
    }


def run_evaluation(
    manager_path: str, worker_path: str, num_cubes: int = 100, scramble_length: int = 14
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # Load Worker
    worker_net = load_model(worker_path, device)
    env = Cube2x2Batch(batch_size=1, device=device)
    worker = WorkerAgent(heuristic_model=worker_net, env=env, max_expansions=500)

    # Load Manager
    manager_net = ManagerModel().to(device)
    if manager_path:
        manager_net.load_state_dict(
            torch.load(manager_path, map_location=device, weights_only=True)
        )
    manager_net.eval()
    manager = ManagerAgent(model=manager_net)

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

    env.reset()
    # Generate identical scrambles for fair comparison
    env.scramble(max_len=scramble_length)
    test_states = [env.state[0].clone() for _ in range(num_cubes)]

    for i in tqdm(range(num_cubes), desc="Evaluating Baselines"):
        state = test_states[i]

        # 1. Manager Performance
        mgr_res = evaluate_manager(manager, worker, state)
        if mgr_res["success"]:
            stats["manager"]["successes"] += 1
            stats["manager"]["moves"].append(mgr_res["total_moves"])
            stats["manager"]["expansions"].append(mgr_res["total_expansions"])

        # 2. Random Ordering Performance
        rand_ordering = list(range(8))
        random.shuffle(rand_ordering)
        rand_res = evaluate_ordering(worker, state, rand_ordering)
        if rand_res["success"]:
            stats["random"]["successes"] += 1
            stats["random"]["moves"].append(rand_res["total_moves"])
            stats["random"]["expansions"].append(rand_res["total_expansions"])

        # 3. No HRL Performance (Direct solve)
        full_mask = torch.ones(8, device=device)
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
    args = parser.parse_args()

    run_evaluation(
        manager_path=args.manager_model,
        worker_path=args.worker_model,
        num_cubes=args.num_cubes,
        scramble_length=args.scramble,
    )
