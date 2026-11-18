import argparse
import torch

from hrl_cube.agents import WorkerAgent
from hrl_cube.models.model_manager import ManagerAgent, ManagerModel, _mask_logits
from hrl_cube.scripts.utils import load_manager_model, load_model, load_env_from_config


class Solver:
    """Minimal solver utilizing the HRL Manager-Worker architecture."""

    def __init__(
        self,
        worker_model_path: str,
        manager_model_path: str,
        device: torch.device | None = None,
        env_name: str | None = None,
    ):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        # Load environment
        if env_name is not None:
            from hrl_cube.environments import make_env

            self.env = make_env(env_name, batch_size=1, device=device)
        else:
            path_to_check = (
                manager_model_path if manager_model_path else worker_model_path
            )
            self.env = load_env_from_config(path_to_check, batch_size=1, device=device)

        # Load Worker
        self.worker_net = load_model(worker_model_path, device)
        self.worker = WorkerAgent(
            heuristic_model=self.worker_net,
            env=self.env,
            max_expansions=10000,
            weight=1.0,
            batch_size=100,
        )

        # Load Manager
        if manager_model_path:
            self.manager_net = load_manager_model(manager_model_path, device)
        else:
            from hrl_cube.models.model_manager import ManagerModel

            self.manager_net = ManagerModel(
                state_dim=self.env.state_dim,
                one_hot_depth=self.env.num_classes,
                mask_dim=self.env.mask_dim,
                hidden_dim=256,
                num_resnet_blocks=4,
            ).to(device)
        self.manager_net.eval()
        self.manager = ManagerAgent(model=self.manager_net)

    def solve(self, initial_state: torch.Tensor) -> dict:
        """
        Solves a single scrambled cube.

        Args:
            initial_state: [24] integer tensor representing the scrambled cube.

        Returns:
            Dictionary with success flag, total_moves, total_expansions and
            step-by-step details. On a failure ``total_moves`` is ``-1`` but
            ``total_expansions`` is real: it includes the search that gave up,
            which is usually the most expensive one in the attempt.
        """
        current_state = initial_state.clone().to(self.device)
        current_mask = torch.zeros(self.env.mask_dim, device=self.device)

        total_moves = 0
        total_expansions = 0
        steps = []

        for step_idx in range(self.env.mask_dim):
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
                    "total_expansions": total_expansions + result.num_expansions,
                    "steps": steps,
                    "reason": f"Worker failed to solve piece {selected_piece} at step {step_idx + 1}",
                }

            total_moves += result.num_moves
            total_expansions += result.num_expansions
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
                    "num_expansions": result.num_expansions,
                    "move_path": move_path,
                    "moves_notation": moves_notation,
                }
            )

            # 3. Step forward!
            assert result.solved_state is not None
            current_state = result.solved_state
            current_mask = next_mask

        return {
            "success": True,
            "total_moves": total_moves,
            "total_expansions": total_expansions,
            "steps": steps,
        }

    def solve_backtracking(
        self, initial_state: torch.Tensor, max_tries: int = 100
    ) -> dict:
        """
        Solves a single scrambled cube using DFS backtracking on Manager subgoals.

        ``total_expansions`` covers every try, the abandoned branches included,
        so it is the real cost of the solve and comparable to ``solve``. The
        successful path alone is in ``path_expansions``.
        """
        current_state = initial_state.clone().to(self.device)
        current_mask = torch.zeros(self.env.mask_dim, device=self.device)

        stack = []

        def push_children(state, mask, steps):
            with torch.no_grad():
                logits = self.manager_net(state.unsqueeze(0), mask.unsqueeze(0))
            masked_logits = _mask_logits(logits, mask.unsqueeze(0)).squeeze(0)
            valid_pieces = (mask == 0).nonzero(as_tuple=True)[0]
            valid_logits = masked_logits[valid_pieces]
            sorted_indices = valid_logits.argsort()  # ascending
            sorted_pieces = valid_pieces[sorted_indices]

            for piece in sorted_pieces:
                stack.append((state, mask, piece.item(), steps))

        push_children(current_state, current_mask, [])

        tries = 0
        expansions_spent = 0

        while stack and tries < max_tries:
            state, mask, piece_to_try, steps = stack.pop()
            tries += 1

            next_mask = mask.clone()
            next_mask[piece_to_try] = 1.0

            result = self.worker.search(state, next_mask, track_path=True)
            expansions_spent += result.num_expansions

            if result.solved:
                move_path = result.move_path or []
                moves_notation = (
                    " ".join([self.env.move_names[a] for a in move_path])
                    if move_path
                    else "(already solved)"
                )

                new_step = {
                    "step": len(steps) + 1,
                    "piece_solved": piece_to_try,
                    "mask_so_far": next_mask.clone().tolist(),
                    "num_moves": result.num_moves,
                    "num_expansions": result.num_expansions,
                    "move_path": move_path,
                    "moves_notation": moves_notation,
                }
                new_steps = steps + [new_step]

                if next_mask.sum().item() == self.env.mask_dim:
                    total_moves = sum(s["num_moves"] for s in new_steps)
                    path_expansions = sum(s["num_expansions"] for s in new_steps)
                    return {
                        "success": True,
                        "total_moves": total_moves,
                        "total_expansions": expansions_spent,
                        "path_expansions": path_expansions,
                        "steps": new_steps,
                        "tries": tries,
                    }
                else:
                    push_children(result.solved_state, next_mask, new_steps)

        return {
            "success": False,
            "total_moves": -1,
            # Summed over every try, abandoned branches included: with no
            # surviving path there is nothing else to charge the work to.
            "total_expansions": expansions_spent,
            "steps": [],
            "reason": f"Exceeded max_tries ({max_tries}) or exhausted search space.",
            "tries": tries,
        }

    def solve_hybrid(
        self, initial_state: torch.Tensor, hrl_steps: int | None = None
    ) -> dict:
        """
        Solves the puzzle by using the Manager for the first `hrl_steps` subgoals,
        and then letting the Worker solve the rest directly.
        """
        if hrl_steps is None:
            hrl_steps = self.env.mask_dim // 2
        current_state = initial_state.clone().to(self.device)
        current_mask = torch.zeros(self.env.mask_dim, device=self.device)

        total_moves = 0
        total_expansions = 0
        steps = []

        # 1. Manager-guided steps
        for step_idx in range(hrl_steps):
            next_mask_batched = self.manager.select_subgoal(
                current_state.unsqueeze(0), current_mask.unsqueeze(0)
            )
            next_mask = next_mask_batched.squeeze(0)

            diff = next_mask - current_mask
            selected_piece = diff.nonzero(as_tuple=True)[0][0].item()

            result = self.worker.search(current_state, next_mask, track_path=True)

            if not result.solved:
                return {
                    "success": False,
                    "total_moves": -1,
                    "total_expansions": total_expansions + result.num_expansions,
                    "steps": steps,
                    "reason": f"Worker failed to solve piece {selected_piece} at step {step_idx + 1}",
                }

            total_moves += result.num_moves
            total_expansions += result.num_expansions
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
                    "num_expansions": result.num_expansions,
                    "move_path": move_path,
                    "moves_notation": moves_notation,
                }
            )

            assert result.solved_state is not None
            current_state = result.solved_state
            current_mask = next_mask

        # 2. Worker solves the rest directly
        if current_mask.sum().item() < self.env.mask_dim:
            next_mask = torch.ones(self.env.mask_dim, device=self.device)
            result = self.worker.search(current_state, next_mask, track_path=True)

            if not result.solved:
                return {
                    "success": False,
                    "total_moves": -1,
                    "total_expansions": total_expansions + result.num_expansions,
                    "steps": steps,
                    "reason": (
                        "Worker failed to solve the remaining pieces "
                        f"at step {hrl_steps + 1}"
                    ),
                }

            total_moves += result.num_moves
            total_expansions += result.num_expansions
            move_path = result.move_path or []
            moves_notation = (
                " ".join([self.env.move_names[a] for a in move_path])
                if move_path
                else "(already solved)"
            )

            steps.append(
                {
                    "step": hrl_steps + 1,
                    "piece_solved": "Rest of Puzzle",
                    "mask_so_far": next_mask.clone().tolist(),
                    "num_moves": result.num_moves,
                    "num_expansions": result.num_expansions,
                    "move_path": move_path,
                    "moves_notation": moves_notation,
                }
            )

        return {
            "success": True,
            "total_moves": total_moves,
            "total_expansions": total_expansions,
            "steps": steps,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Solve a scrambled puzzle using HRL.")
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
    parser.add_argument(
        "--env",
        type=str,
        default=None,
        help="Environment name (e.g. PancakePuzzleBatch). If omitted, infers from config.",
    )
    parser.add_argument(
        "--backtrack",
        action="store_true",
        help="Use backtracking if the worker fails.",
    )
    parser.add_argument(
        "--max-tries",
        type=int,
        default=1000,
        help="Maximum number of worker searches during backtracking.",
    )
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Use hybrid mode: Manager solves first subgoals, Worker solves the rest directly.",
    )
    parser.add_argument(
        "--hrl-steps",
        type=int,
        default=None,
        help="How many subgoals the manager suggests before one-shotting the rest in hybrid mode.",
    )
    args = parser.parse_args()

    print("Loading models...")
    solver = Solver(args.worker_model, args.manager_model, env_name=args.env)

    print(f"\nGenerating scramble of max length {args.scramble_length}...")
    solver.env.reset()
    lengths, action_ids = solver.env.scramble(
        max_len=args.scramble_length, return_action_ids=True
    )
    actual_length = lengths[0].item()
    scramble_moves = [
        solver.env.move_names[action_ids[step, 0].item()]
        for step in range(actual_length)
    ]
    scramble_notation = " ".join(scramble_moves) if scramble_moves else "(0 moves)"
    print(f"Scramble ({actual_length} moves): {scramble_notation}")

    scramble_state = solver.env.state[0].clone()

    print("\nSolving...")
    if args.hybrid:
        result = solver.solve_hybrid(scramble_state, hrl_steps=args.hrl_steps)
    elif args.backtrack:
        result = solver.solve_backtracking(scramble_state, max_tries=args.max_tries)
    else:
        result = solver.solve(scramble_state)

    if result["success"]:
        tries_info = f" (in {result['tries']} tries)" if "tries" in result else ""
        print(
            f"\n✅ Puzzle Solved in {result['total_moves']} total moves{tries_info}!\n"
        )
        for step in result["steps"]:
            print(f"Step {step['step']}: Manager picked piece {step['piece_solved']}")
            print(
                f"         Worker moves: {step['moves_notation']} ({step['num_moves']} moves)\n"
            )
    else:
        print(f"\n❌ Failed: {result['reason']}")
