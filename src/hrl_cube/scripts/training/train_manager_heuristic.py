"""Train the HRL manager with heuristic (worker-rollout) rewards.

The manager proposes one piece at a time; a greedy worker rollout tries to reach
that subgoal and pays out ``-steps`` on success, a flat penalty on failure and a
bonus once every piece is placed. REINFORCE with a per-timestep batch baseline
turns that into a gradient.

Everything the loop needs lives in ``RunConfig``/``ManagerModelConfig``; the
per-puzzle constants at the bottom of this file are the entry points.
"""

import argparse
import json
import os
from dataclasses import asdict, dataclass

import torch
from tqdm import tqdm

from hrl_cube.environments import make_env
from hrl_cube.agents import WorkerAgent
from hrl_cube.models.model_manager import ManagerAgent, ManagerModel, ManagerModelConfig
from hrl_cube.scripts.utils import load_model, load_pdb_heuristic, save_final_model


@dataclass
class RunConfig:
    model_type: str = "ManagerModel"
    env_name: str = "Cube2x2Batch"
    # Worker the manager hands its subgoals to: the trained checkpoint
    # (``net``) or a precomputed pattern database store (``pdb``). The worker
    # defines the reward, so a run is only comparable to another that used the
    # same one, which is why the kind and the store are saved with the run.
    worker_kind: str = "net"  # "net" | "pdb"
    worker_model_path: str = ""
    # Store directory written by scripts/heuristics/fingerprint.py; required
    # when worker_kind is "pdb". Only the cube2 store exists so far.
    pdb_store_path: str = ""
    epochs: int = 5_000
    batch_size: int = 8192
    lr: float = 1e-4

    # --- REINFORCE ---
    entropy_coeff: float = 0.01
    gamma: float = 0.99
    max_grad_norm: float = 1.0

    # --- Curriculum: ramp the scramble length over the first epochs ---
    min_scramble_length: int = 1
    max_scramble_length: int = 20
    curriculum_epochs: int = 200

    # --- Hybrid mode: the manager picks the first ``hybrid_steps`` pieces and
    # the worker one-shots the remainder. ``None`` means half the pieces. ---
    hybrid: bool = False
    hybrid_steps: int | None = None

    # --- Worker rollout ---
    worker_max_steps: int = 20
    worker_batch_size: int = 4096
    worker_max_expansions: int = 1  # We don't actually run search
    worker_weight: float = 1.0

    # --- Reward shaping ---
    failure_penalty: float = -5.0
    completion_bonus: float = 20.0
    # Scales the per-subgoal move cost. At 1.0 the moves an episode spends
    # dominate the completion bonus, which makes an early failure genuinely
    # cheaper than a late one and rewards front-loading the risky subgoals.
    # Turn it down to make finishing the puzzle the thing being optimised and
    # leave move count as a tie-breaker.
    move_cost_coeff: float = 1.0

    def save(self, save_dir: str):
        config_path = os.path.join(save_dir, "run_config.json")
        with open(config_path, "w") as f:
            json.dump(asdict(self), f, indent=4)


def build_env_and_agents(
    run_config: RunConfig,
    model_config: ManagerModelConfig,
    device: torch.device,
):
    """Create the env, the frozen worker and a fresh manager from the configs.

    The model config's dimensions are overwritten from the environment, so the
    constants below only have to carry the parts that are a real choice (width,
    depth) rather than the parts the puzzle dictates.
    """
    env = make_env(run_config.env_name, batch_size=run_config.batch_size, device=device)

    model_config.env_name = run_config.env_name
    model_config.state_dim = env.state_dim
    model_config.one_hot_depth = env.num_classes
    model_config.mask_dim = env.mask_dim
    model_config.is_hybrid = run_config.hybrid

    manager_model = ManagerModel(
        state_dim=model_config.state_dim,
        one_hot_depth=model_config.one_hot_depth,
        mask_dim=model_config.mask_dim,
        hidden_dim=model_config.hidden_dim,
        num_resnet_blocks=model_config.num_resnet_blocks,
        blind=model_config.blind,
    ).to(device)

    if run_config.worker_kind == "net":
        worker_agent = WorkerAgent(
            heuristic_model=load_model(run_config.worker_model_path, device),
            env=env,
            max_expansions=run_config.worker_max_expansions,
            weight=run_config.worker_weight,
            batch_size=run_config.worker_batch_size,
        )
    elif run_config.worker_kind == "pdb":
        # The database heuristic drives the same greedy rollout and search the
        # learned one does; only where the values come from changes. A rollout
        # against an exact PDB is an optimal solve, so the reward's move costs
        # become the true optimal ones.
        if not run_config.pdb_store_path:
            raise ValueError("worker_kind 'pdb' needs a pdb_store_path")
        worker_agent = WorkerAgent(
            heuristic=load_pdb_heuristic(run_config.pdb_store_path, env),
            env=env,
            max_expansions=run_config.worker_max_expansions,
            weight=run_config.worker_weight,
            batch_size=run_config.worker_batch_size,
        )
    else:
        raise ValueError(
            f"worker_kind must be 'net' or 'pdb', got {run_config.worker_kind!r}"
        )

    return env, worker_agent, manager_model


def train_heuristic_hrl(
    run_config: RunConfig,
    model_config: ManagerModelConfig,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env, worker_agent, manager_model = build_env_and_agents(
        run_config, model_config, device
    )

    optimizer = torch.optim.Adam(manager_model.parameters(), lr=run_config.lr)
    batch_size = run_config.batch_size

    h_steps = (
        (env.mask_dim // 2)
        if run_config.hybrid_steps is None
        else run_config.hybrid_steps
    )
    max_steps = (h_steps + 1) if run_config.hybrid else env.mask_dim

    try:
        pbar = tqdm(
            range(run_config.epochs),
            desc=f"Training HRL Manager (Heuristic, {run_config.env_name}, {device})",
        )
        for epoch in pbar:
            if epoch < run_config.curriculum_epochs:
                scramble_len = run_config.min_scramble_length + int(
                    (run_config.max_scramble_length - run_config.min_scramble_length)
                    * (epoch / run_config.curriculum_epochs)
                )
            else:
                scramble_len = run_config.max_scramble_length

            env.reset()
            env.scramble(max_len=scramble_len)
            state = env.state

            current_mask = torch.zeros(batch_size, env.mask_dim, device=device)
            active_mask = torch.ones(batch_size, dtype=torch.bool, device=device)

            saved_log_probs = []
            saved_entropies = []
            rewards = []
            valid_masks = []
            manager_steps = torch.zeros(batch_size, device=device)

            for step in range(max_steps):
                if not active_mask.any():
                    break

                manager_steps[active_mask] += 1
                valid_masks.append(active_mask.clone())

                if run_config.hybrid and step == h_steps:
                    # Final shot: No Manager, just set next_mask to full ones
                    next_mask = torch.ones(batch_size, env.mask_dim, device=device)
                    dist = None
                    selected_piece = None
                else:
                    # 1. Manager forward pass
                    selected_piece, next_mask, dist = ManagerAgent(
                        model=manager_model
                    ).sample_subgoal(
                        state=state,
                        current_mask=current_mask.detach(),
                    )

                # 2. Hand off to Worker (Greedy Rollout)
                active_indices = active_mask.nonzero(as_tuple=True)[0]
                steps_taken = torch.zeros(batch_size, dtype=torch.long, device=device)
                success = torch.zeros(batch_size, dtype=torch.bool, device=device)

                if len(active_indices) > 0:
                    worker_steps, worker_success, solved_states = (
                        worker_agent.greedy_solve_batch(
                            state[active_indices],
                            piece_masks=next_mask[active_indices],
                            max_steps=run_config.worker_max_steps,
                        )
                    )
                    steps_taken[active_indices] = worker_steps
                    success[active_indices] = worker_success

                    # UPDATE STATE: Manager and Worker now step forward!
                    successful_local_indices = worker_success.nonzero(as_tuple=True)[0]
                    if len(successful_local_indices) > 0:
                        successful_global_indices = active_indices[
                            successful_local_indices
                        ]
                        state[successful_global_indices] = solved_states[
                            successful_local_indices
                        ]

                # 3. Calculate Reward
                acted = active_mask
                succeeded = acted & success
                failed = acted & ~success

                step_reward = torch.zeros(batch_size, device=device)
                step_reward = torch.where(succeeded, -steps_taken.float(), step_reward)
                step_reward = torch.where(
                    failed, run_config.failure_penalty, step_reward
                )

                current_mask = torch.where(
                    succeeded.unsqueeze(1), next_mask.detach(), current_mask
                )

                completed = succeeded & (current_mask.sum(dim=1) == env.mask_dim)
                step_reward = (
                    step_reward + completed.float() * run_config.completion_bonus
                )

                # An episode ends on worker failure or once every piece is placed.
                active_mask = succeeded & ~completed

                # 4. Store log probabilities, entropies, and rewards
                if dist is not None:
                    saved_log_probs.append(dist.log_prob(selected_piece))
                    saved_entropies.append(dist.entropy())
                rewards.append(step_reward)

            # --- Policy Gradient Update ---
            if not saved_log_probs:
                continue

            returns = []
            G = torch.zeros(batch_size, device=device)
            for r in reversed(rewards):
                G = r + run_config.gamma * G
                returns.insert(0, G.clone())

            returns = torch.stack(returns)
            log_probs = torch.stack(saved_log_probs)
            entropies = torch.stack(saved_entropies)
            valid_masks = torch.stack(valid_masks)

            # Truncate returns and valid_masks to match the number of manager actions
            num_manager_actions = len(saved_log_probs)
            returns = returns[:num_manager_actions]
            valid_masks = valid_masks[:num_manager_actions]

            num_valid = valid_masks.sum()

            # Per-timestep baseline: subtract the mean return of the *other episodes
            # at the same step*. A single pooled mean makes the advantage mostly
            # encode which timestep an action came from, which gets worse the longer
            # the episode (16 subgoals for pancakes vs 8 for the cube).
            valid_f = valid_masks.float()
            step_counts = valid_f.sum(dim=1, keepdim=True)
            step_baseline = (returns * valid_f).sum(
                dim=1, keepdim=True
            ) / step_counts.clamp(min=1.0)
            advantages = (returns - step_baseline) * valid_f

            # Steps with a single surviving episode carry no comparison, so their
            # baseline is the return itself and the advantage is already 0.
            if num_valid > 1:
                advantages = advantages / (advantages[valid_masks].std() + 1e-8)

            policy_loss = (
                -(log_probs * advantages * valid_masks.float()).sum() / num_valid
            )
            entropy_bonus = -(entropies * valid_masks.float()).sum() / num_valid

            loss = policy_loss + run_config.entropy_coeff * entropy_bonus

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                manager_model.parameters(), run_config.max_grad_norm
            )
            optimizer.step()

            # Metrics
            fully_solved_mask = current_mask.sum(dim=1) == env.mask_dim
            fully_solved = fully_solved_mask.sum().item()
            avg_pieces = current_mask.sum(dim=1).float().mean().item()

            if fully_solved > 0:
                avg_steps = manager_steps[fully_solved_mask].mean().item()
            else:
                avg_steps = 0.0

            pbar.set_postfix(
                {
                    "Loss": f"{loss.item():.3f}",
                    "Solved": f"{fully_solved}/{batch_size}",
                    "Avg Pieces": f"{avg_pieces:.2f}",
                    "Avg Steps": f"{avg_steps:.2f}",
                    "Scramble": scramble_len,
                }
            )

    except KeyboardInterrupt:
        # The bar is closed by then, so this is safe to print.
        print("\nTraining interrupted by user! Saving current model progress...")

    return manager_model


CUBE2_RUN_CONFIG = RunConfig(
    env_name="Cube2x2Batch",
    worker_model_path="pretrained_models/cube2_worker/2026-06-19_20-16-19/model_final.pt",
    pdb_store_path="precomputed_pdbs/cube2",
    epochs=10_000,
    batch_size=2048,
    min_scramble_length=1,
    max_scramble_length=20,
    curriculum_epochs=200,
)

CUBE2_MANAGER_MODEL_CONFIG = ManagerModelConfig(
    env_name="Cube2x2Batch",
    state_dim=24,
    one_hot_depth=6,
    mask_dim=8,
    hidden_dim=1024,
    num_resnet_blocks=3,
)


PANCAKE_PUZZLE_RUN_CONFIG = RunConfig(
    env_name="PancakePuzzleBatch",
    worker_model_path="pretrained_models/pancake_worker/2026-07-24_17-54-07/model_final.pt",
    epochs=5_000,
    batch_size=8192,
    min_scramble_length=1,
    max_scramble_length=20,
    curriculum_epochs=200,
)

PANCAKE_PUZZLE_MANAGER_MODEL_CONFIG = ManagerModelConfig(
    env_name="PancakePuzzleBatch",
    state_dim=16,
    one_hot_depth=16,
    mask_dim=16,
    hidden_dim=1024,
    num_resnet_blocks=3,
)


# No pretrained manager exists for this puzzle yet; the scramble bounds follow
# the worker's DAVI curriculum and the batch size is kept small because a
# 15-puzzle worker rollout is the most expensive of the three.
FIFTEEN_PUZZLE_RUN_CONFIG = RunConfig(
    env_name="FifteenPuzzleBatch",
    worker_model_path="pretrained_models/fifteen_worker/2026-08-17_20-38-29/model_final.pt",
    epochs=1_000,
    batch_size=1028,
    min_scramble_length=5,
    max_scramble_length=100,
    curriculum_epochs=200,
    worker_max_steps=50,
)

FIFTEEN_PUZZLE_MANAGER_MODEL_CONFIG = ManagerModelConfig(
    env_name="FifteenPuzzleBatch",
    state_dim=16,
    one_hot_depth=16,
    mask_dim=16,
    hidden_dim=1024,
    num_resnet_blocks=3,
)


CONFIGS = {
    "Cube2x2Batch": (CUBE2_RUN_CONFIG, CUBE2_MANAGER_MODEL_CONFIG),
    "PancakePuzzleBatch": (
        PANCAKE_PUZZLE_RUN_CONFIG,
        PANCAKE_PUZZLE_MANAGER_MODEL_CONFIG,
    ),
    "FifteenPuzzleBatch": (
        FIFTEEN_PUZZLE_RUN_CONFIG,
        FIFTEEN_PUZZLE_MANAGER_MODEL_CONFIG,
    ),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train HRL Manager using Heuristic Rewards"
    )
    parser.add_argument(
        "--env",
        type=str,
        default="Cube2x2Batch",
        help="Environment name",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override the worker checkpoint set in the run config",
    )
    parser.add_argument(
        "--worker-kind",
        type=str,
        default=None,
        choices=("net", "pdb"),
        help="Hand subgoals to the trained worker checkpoint (net, default) or "
        "to the precomputed pattern database (pdb) instead.",
    )
    parser.add_argument(
        "--pdb-store",
        type=str,
        default=None,
        help="PDB store directory for --worker-kind pdb, e.g. "
        "precomputed_pdbs/cube2",
    )
    args = parser.parse_args()

    if args.env not in CONFIGS:
        raise ValueError(f"Unknown env '{args.env}'. Available: {list(CONFIGS.keys())}")

    run_config, model_config = CONFIGS[args.env]
    if args.model is not None:
        run_config.worker_model_path = args.model
    if args.worker_kind is not None:
        run_config.worker_kind = args.worker_kind
    if args.pdb_store is not None:
        run_config.pdb_store_path = args.pdb_store

    model_manager = train_heuristic_hrl(run_config, model_config)

    save_dir = save_final_model(model_manager, base_dir="saved_manager_models")
    run_config.save(save_dir)
    model_config.save(save_dir)
