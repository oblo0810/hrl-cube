import argparse
import os
import torch
from tqdm import tqdm

from hrl_cube.environments.cube2 import Cube2x2Batch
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

        current_mask = torch.zeros(batch_size, env.num_pieces, device=device)
        active_mask = torch.ones(batch_size, dtype=torch.bool, device=device)

        saved_log_probs = []
        saved_entropies = []
        rewards = []
        valid_masks = []
        manager_steps = torch.zeros(batch_size, device=device)

        # Episode loop: each step selects exactly 1 new piece (max 8 steps)
        max_steps = 5 if hybrid else env.num_pieces
        for step in range(max_steps):
            if not active_mask.any():
                break

            manager_steps[active_mask] += 1
            valid_masks.append(active_mask.clone())

            if hybrid and step == 4:
                # 1. Final shot: No Manager, just set next_mask to full ones
                next_mask = torch.ones(batch_size, env.num_pieces, device=device)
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
            step_reward = torch.zeros(batch_size, device=device)

            for i in active_indices:
                if success[i]:
                    step_reward[i] = -steps_taken[i].float()
                    current_mask[i] = next_mask[i].detach()
                    if current_mask[i].sum() == env.num_pieces:
                        active_mask[i] = False
                        step_reward[i] += 20.0
                else:
                    step_reward[i] = -5.0
                    active_mask[i] = False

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

        if num_valid > 1:
            mean_return = returns[valid_masks].mean()
            std_return = returns[valid_masks].std()
            returns = (returns - mean_return) / (std_return + 1e-8)

        policy_loss = -(log_probs * returns * valid_masks.float()).sum() / num_valid
        entropy_bonus = -(entropies * valid_masks.float()).sum() / num_valid

        loss = policy_loss + entropy_coeff * entropy_bonus

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(manager_model.parameters(), max_grad_norm)
        optimizer.step()

        # Metrics
        fully_solved_mask = current_mask.sum(dim=1) == env.num_pieces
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
        help="Train the manager to only predict the first 4 pieces.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = RunConfig(epochs=20_000, batch_size=4096)

    model_worker = load_model(args.model, device)
    manager_config = ManagerModelConfig(is_hybrid=args.hybrid)
    model_manager = ManagerModel(
        state_dim=manager_config.state_dim,
        one_hot_depth=manager_config.one_hot_depth,
        mask_dim=manager_config.mask_dim,
        hidden_dim=manager_config.hidden_dim,
        num_resnet_blocks=manager_config.num_resnet_blocks,
    ).to(device)
    env = Cube2x2Batch(batch_size=config.batch_size, device=device)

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
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted by user! Saving current model progress...")

    save_dir = save_final_model(model_manager, base_dir="saved_manager_models")
    config.save(save_dir)
    manager_config.save(save_dir)
