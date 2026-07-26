import json
import os
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from tqdm import tqdm

from hrl_cube.environments import make_env
from hrl_cube.models.model import WorkerAgent
from hrl_cube.models.model_manager import ManagerAgent, ManagerModel, ManagerModelConfig
from hrl_cube.scripts.utils import load_model, save_final_model


@dataclass
class RunConfig:
    model_type: str = "ManagerModel"
    env_name: str = "Cube2x2Batch"
    epochs: int = 1000
    batch_size: int = 256
    max_scramble_length: int = 20

    def save(self, save_dir: str):
        config_path = os.path.join(save_dir, "run_config.json")
        with open(config_path, "w") as f:
            json.dump(asdict(self), f, indent=4)


def train_unsupervised_hrl(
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
):
    optimizer = torch.optim.Adam(manager_model.parameters(), lr=1e-4)
    device = env.device
    batch_size = env.batch_size

    pbar = tqdm(range(epochs), desc="Training HRL Manager")
    for epoch in pbar:
        # ----- Curriculum: gradually increase scramble difficulty -----
        if epoch < curriculum_epochs:
            scramble_len = min_scramble + int(
                (max_scramble - min_scramble) * (epoch / curriculum_epochs)
            )
        else:
            scramble_len = max_scramble

        # Reset environment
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

        # Episode loop: each step selects exactly 1 new piece
        for step in range(env.mask_dim):
            if not active_mask.any():
                break

            manager_steps[active_mask] += 1
            valid_masks.append(active_mask.clone())

            # 1. Manager forward pass → Categorical over unsolved pieces
            selected_piece, next_mask, dist = ManagerAgent(
                model=manager_model
            ).sample_subgoal(
                state=state,
                current_mask=current_mask.detach(),
            )

            # 2. Hand off to the Worker — only for active cubes
            active_indices = active_mask.nonzero(as_tuple=True)[0]

            steps_taken = torch.zeros(batch_size, dtype=torch.long, device=device)
            success = torch.zeros(batch_size, dtype=torch.bool, device=device)

            if len(active_indices) > 0:
                worker_steps, worker_success, solved_states = worker_agent.solve_batch(
                    state[active_indices],
                    piece_masks=next_mask[active_indices],
                )
                steps_taken[active_indices] = worker_steps
                success[active_indices] = worker_success

                # UPDATE STATE: Manager and Worker now step forward in the environment!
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
                    step_reward[i] = -steps_taken[i].float()  # Shorter paths = better
                    current_mask[i] = next_mask[i].detach()
                    if current_mask[i].sum() == env.mask_dim:
                        active_mask[i] = False  # Fully solved!
                        step_reward[i] += (
                            20.0  # Bonus for successfully finishing the puzzle!
                        )
                else:
                    step_reward[i] = -5.0  # Harsher penalty for worker failure
                    active_mask[i] = False

            # 4. Store log probabilities, entropies, and rewards
            saved_log_probs.append(dist.log_prob(selected_piece))
            saved_entropies.append(dist.entropy())
            rewards.append(step_reward)

        # --- Policy Gradient Update (End of Episode) ---
        if not rewards:
            continue

        # Calculate discounted returns
        returns = []
        G = torch.zeros(batch_size, device=device)
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G.clone())

        returns = torch.stack(returns)  # [steps, batch]
        log_probs = torch.stack(saved_log_probs)  # [steps, batch]
        entropies = torch.stack(saved_entropies)  # [steps, batch]
        valid_masks = torch.stack(valid_masks)  # [steps, batch]

        num_valid = valid_masks.sum()

        # Normalize returns for stability
        if num_valid > 1:
            mean_return = returns[valid_masks].mean()
            std_return = returns[valid_masks].std()
            returns = (returns - mean_return) / (std_return + 1e-8)

        # REINFORCE loss + entropy bonus to prevent collapse
        policy_loss = -(log_probs * returns * valid_masks.float()).sum() / num_valid
        entropy_bonus = -(entropies * valid_masks.float()).sum() / num_valid

        loss = policy_loss + entropy_coeff * entropy_bonus

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(manager_model.parameters(), max_grad_norm)
        optimizer.step()

        # Calculate extra metrics for the progress bar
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
    import argparse

    parser = argparse.ArgumentParser(description="Train HRL Manager")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to saved worker model checkpoint",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        required=False,
        default=1000,
        help="Number of training iterations",
    )
    parser.add_argument(
        "--env",
        type=str,
        default="Cube2x2Batch",
        help="Environment name",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = RunConfig(
        env_name=args.env, epochs=args.epochs, batch_size=1028, max_scramble_length=30
    )

    # Initialize complex objects outside of the configuration
    env = make_env(args.env, batch_size=config.batch_size, device=device)
    model_worker = load_model(args.model, device)
    manager_config = ManagerModelConfig(
        env_name=args.env,
        state_dim=env.state_dim,
        one_hot_depth=env.num_classes,
        mask_dim=env.mask_dim,
    )
    model_manager = ManagerModel(
        state_dim=manager_config.state_dim,
        one_hot_depth=manager_config.one_hot_depth,
        mask_dim=manager_config.mask_dim,
        hidden_dim=manager_config.hidden_dim,
        num_resnet_blocks=manager_config.num_resnet_blocks,
    ).to(device)
    agent_manager = ManagerAgent(model=model_manager)

    worker_agent = WorkerAgent(
        heuristic_model=model_worker,
        env=env,
        max_expansions=200,
        weight=1.0,
        batch_size=1028,
    )

    print(f"Starting Unsupervised HRL Training on {device}...")
    try:
        train_unsupervised_hrl(
            manager_model=model_manager,
            worker_agent=worker_agent,
            env=env,
            epochs=config.epochs,
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted by user! Saving current model progress...")

    # Save the model and the configuration
    save_dir = save_final_model(model_manager, base_dir="saved_manager_models")
    config.save(save_dir)
    manager_config.save(save_dir)
