import argparse
import torch

from hrl_cube.environments.cube2 import Cube2x2Batch
from hrl_cube.models.model import WorkerAgent
from hrl_cube.models.model_manager import ManagerAgent, ManagerModel
from hrl_cube.scripts.utils import load_model


class Solver:
    """Minimal solver utilizing the HRL Manager-Worker architecture."""

    def __init__(
        self,
        worker_model_path: str,
        manager_model_path: str,
        device: torch.device | None = None,
    ):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        # Load environment
        self.env = Cube2x2Batch(batch_size=1, device=device)

        # Load Worker
        self.worker_net = load_model(worker_model_path, device)
        self.worker = WorkerAgent(
            heuristic_model=self.worker_net,
            env=self.env,
            max_expansions=200,
            weight=1.0,
            batch_size=100,
        )

        # Load Manager
        self.manager_net = ManagerModel().to(device)
        self.manager_net.load_state_dict(
            torch.load(manager_model_path, map_location=device, weights_only=True)
        )
        self.manager_net.eval()
        self.manager = ManagerAgent(model=self.manager_net)

    def solve(self, initial_state: torch.Tensor) -> dict:
        """
        Solves a single scrambled cube.

        Args:
            initial_state: [24] integer tensor representing the scrambled cube.

        Returns:
            Dictionary with success flag, total_moves, and step-by-step details.
        """
        current_state = initial_state.clone().to(self.device)
        current_mask = torch.zeros(8, device=self.device)

        total_moves = 0
        steps = []

        for step_idx in range(8):
            # 1. Manager queries: Which piece next?
            # select_subgoal expects batched inputs [1, 24] and [1, 8]
            next_mask_batched = self.manager.select_subgoal(
                current_state.unsqueeze(0), current_mask.unsqueeze(0)
            )
            next_mask = next_mask_batched.squeeze(0)

            # Deduce which piece was picked (for logging)
            diff = next_mask - current_mask
            selected_piece = diff.nonzero(as_tuple=True)[0][0].item()

            # 2. Worker attempts to reach the new subgoal
            result = self.worker.search(current_state, next_mask, track_path=True)

            if not result.solved:
                return {
                    "success": False,
                    "total_moves": -1,
                    "steps": steps,
                    "reason": f"Worker failed to solve piece {selected_piece} at step {step_idx + 1}",
                }

            total_moves += result.num_moves
            move_path = result.move_path or []
            moves_notation = (
                " ".join([self.env.move_names[a] for a in move_path])
                if move_path
                else "(already solved)"
            )

            steps.append(
                {
                    "step": step_idx + 1,
                    "piece_solved": selected_piece,
                    "mask_so_far": next_mask.clone().tolist(),
                    "num_moves": result.num_moves,
                    "move_path": move_path,
                    "moves_notation": moves_notation,
                }
            )

            # 3. Step forward!
            assert result.solved_state is not None
            current_state = result.solved_state
            current_mask = next_mask

        return {"success": True, "total_moves": total_moves, "steps": steps}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Solve a scrambled 2x2 cube using HRL."
    )
    parser.add_argument(
        "--worker-model", type=str, required=True, help="Path to worker checkpoint"
    )
    parser.add_argument(
        "--manager-model", type=str, required=True, help="Path to manager checkpoint"
    )
    parser.add_argument(
        "--scramble-length",
        type=int,
        default=20,
        help="Length of random scramble to test",
    )
    args = parser.parse_args()

    print("Loading models...")
    solver = Solver(args.worker_model, args.manager_model)

    print(f"\nGenerating scramble of length {args.scramble_length}...")
    solver.env.reset()
    solver.env.scramble(max_len=args.scramble_length)
    scramble_state = solver.env.state[0].clone()

    print("\nSolving...")
    result = solver.solve(scramble_state)

    if result["success"]:
        print(f"\n✅ Cube Solved in {result['total_moves']} total moves!\n")
        for step in result["steps"]:
            print(f"Step {step['step']}: Manager picked piece {step['piece_solved']}")
            print(
                f"         Worker moves: {step['moves_notation']} ({step['num_moves']} moves)\n"
            )
    else:
        print(f"\n❌ Failed: {result['reason']}")
