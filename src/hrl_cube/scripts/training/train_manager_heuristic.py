import argparse
import os
import torch
from tqdm import tqdm

from hrl_cube.environments import make_env
from hrl_cube.models.model import WorkerAgent
from hrl_cube.models.model_manager import ManagerAgent, ManagerModel, ManagerModelConfig
from hrl_cube.scripts.utils import load_model, save_final_model
from hrl_cube.scripts.training.train_manager import RunConfig


def train_heuristic_hrl(
    manager_model,
    worker_agent,
    env,
    epochs,
    entropy_coeff=0.01,
    gamma=0.99,
    max_grad_norm=1.0,
    curriculum_epochs=200,
    min_scramble=1,
    max_scramble=20,
    hybrid=False,
    hybrid_steps=None,
):
    optimizer = torch.optim.Adam(manager_model.parameters(), lr=1e-4)
    device = env.device
    batch_size = env.batch_size

    pbar = tqdm(range(epochs), desc="Training HRL Manager (Heuristic)")
    for epoch in pbar:
        if epoch < curriculum_epochs:
            scramble_len = min_scramble + int(
                (max_scramble - min_scramble) * (epoch / curriculum_epochs)
            )
        else:
            scramble_len = max_scramble

        env.reset()
        env.scramble(max_len=scramble_len)
        state = env.state  # We never update this state!

        current_mask = torch.zeros(batch_size, env.mask_dim, device=device)
        active_mask = torch.ones(batch_size, dtype=torch.bool, device=device)

        saved_log_probs = []
        saved_entropies = []
        rewards = []
        valid_masks = []
        manager_steps = torch.zeros(batch_size, device=device)

        h_steps = (env.mask_dim // 2) if hybrid_steps is None else hybrid_steps
        max_steps = (h_steps + 1) if hybrid else env.mask_dim
        for step in range(max_steps):
            if not active_mask.any():
                break

            manager_steps[active_mask] += 1
            valid_masks.append(active_mask.clone())

            if hybrid and step == h_steps:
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
                        max_steps=20,
                    )
                )
                steps_taken[active_indices] = worker_steps
                success[active_indices] = worker_success

                # UPDATE STATE: Manager and Worker now step forward!
                successful_local_indices = worker_success.nonzero(as_tuple=True)[0]
                if len(successful_local_indices) > 0:
                    successful_global_indices = active_indices[successful_local_indices]
                    state[successful_global_indices] = solved_states[
                        successful_local_indices
                    ]

            # 3. Calculate Reward
            # Kept branch-free: a Python loop over the batch here costs one GPU
            # sync per element per step (~131k syncs/epoch at batch 8192).
            acted = active_mask
            succeeded = acted & success
            failed = acted & ~success

            step_reward = torch.zeros(batch_size, device=device)
            step_reward = torch.where(succeeded, -steps_taken.float(), step_reward)
            step_reward = torch.where(failed, -5.0, step_reward)

            current_mask = torch.where(
                succeeded.unsqueeze(1), next_mask.detach(), current_mask
            )

            completed = succeeded & (current_mask.sum(dim=1) == env.mask_dim)
            step_reward = step_reward + completed.float() * 20.0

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
            G = r + gamma * G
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
        step_baseline = (returns * valid_f).sum(dim=1, keepdim=True) / step_counts.clamp(
            min=1.0
        )
        advantages = (returns - step_baseline) * valid_f

        # Steps with a single surviving episode carry no comparison, so their
        # baseline is the return itself and the advantage is already 0.
        if num_valid > 1:
            advantages = advantages / (advantages[valid_masks].std() + 1e-8)

        policy_loss = -(log_probs * advantages * valid_masks.float()).sum() / num_valid
        entropy_bonus = -(entropies * valid_masks.float()).sum() / num_valid

        loss = policy_loss + entropy_coeff * entropy_bonus

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(manager_model.parameters(), max_grad_norm)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train HRL Manager using Heuristic Rewards"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to saved worker model checkpoint",
    )
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Train the manager to only predict up to hybrid_steps pieces before one-shotting.",
    )
    parser.add_argument(
        "--hybrid-steps",
        type=int,
        default=None,
        help="How many piece subgoals the manager suggests before one-shotting the rest in hybrid mode.",
    )
    parser.add_argument(
        "--env",
        type=str,
        default="Cube2x2Batch",
        help="Environment name",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = RunConfig(epochs=5_000, batch_size=8192)
    config.env_name = args.env

    env = make_env(args.env, batch_size=config.batch_size, device=device)
    model_worker = load_model(args.model, device)
    manager_config = ManagerModelConfig(
        env_name=args.env,
        state_dim=env.state_dim,
        one_hot_depth=env.num_classes,
        mask_dim=env.mask_dim,
        is_hybrid=args.hybrid,
    )
    model_manager = ManagerModel(
        state_dim=manager_config.state_dim,
        one_hot_depth=manager_config.one_hot_depth,
        mask_dim=manager_config.mask_dim,
        hidden_dim=manager_config.hidden_dim,
        num_resnet_blocks=manager_config.num_resnet_blocks,
    ).to(device)

    worker_agent = WorkerAgent(
        heuristic_model=model_worker,
        env=env,
        max_expansions=1,  # We don't actually run search
        weight=1.0,
        batch_size=4096,
    )

    print(f"Starting Heuristic HRL Training on {device}...")
    try:
        train_heuristic_hrl(
            manager_model=model_manager,
            worker_agent=worker_agent,
            env=env,
            epochs=config.epochs,
            hybrid=args.hybrid,
            hybrid_steps=args.hybrid_steps,
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted by user! Saving current model progress...")

    save_dir = save_final_model(model_manager, base_dir="saved_manager_models")
    config.save(save_dir)
    manager_config.save(save_dir)
