from hrl_cube.environments.cube2 import Cube2x2Batch
from hrl_cube.models.model_manager import ManagerAgent, ManagerModel
from hrl_cube.models.model import ResNetModel, WorkerAgent
from hrl_cube.scripts.utils import load_model

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli


@dataclass
class RunConfig:
    model_worker: ResNetModel
    agent_manager: ManagerAgent
    env: Cube2x2Batch
    epochs: int = 1000
    batch_size: int = 1024
    max_scramble_length: int = 20


def get_config() -> RunConfig:
    import argparse

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    parser = argparse.ArgumentParser(description="Test model output on scrambled cube")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to saved model checkpoint",
    )

    args = parser.parse_args()

    model = load_model(args.model, device)

    model_manager = ManagerModel()
    agent_manager = ManagerAgent(model=model_manager)

    env = Cube2x2Batch(batch_size=2048, device=device)

    return RunConfig(model_worker=model, agent_manager=agent_manager, env=env)


def train_unsupervised_hrl(manager_model, worker_agent, env, epochs, max_worker_steps=1000):
    optimizer = torch.optim.Adam(manager_model.parameters(), lr=1e-4)
    device = env.device
    batch_size = env.batch_size

    for epoch in range(epochs):
        # Using the batched environment logic
        env.reset()
        env.scramble(max_len=20)
        state = env.state
        
        current_mask = torch.zeros(batch_size, 8, device=device) # No pieces solved initially
        active_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
        
        saved_log_probs = []
        rewards = []
        valid_masks = []
        
        # Episode loop: Runs until the cube is solved or the Manager fails
        while active_mask.any() and (current_mask.sum(dim=1) < 8).any():
            valid_masks.append(active_mask.clone())

            # 1. Manager forward pass
            probs = manager_model(state, current_mask)
            
            # 2. Sample an action (Exploration) instead of thresholding
            m = Bernoulli(probs)
            sampled_action = m.sample()
            
            # 3. Enforce Monotonicity (Cannot unsolve pieces)
            next_mask = torch.max(current_mask, sampled_action)
            
            step_reward = torch.zeros(batch_size, device=device)
            
            # 4. Check for stalling
            no_progress = (next_mask == current_mask).all(dim=1)
            
            # 5. Hand off to the Low-Level Worker
            # The worker attempts to solve the pieces defined in next_mask
            # Note: worker_agent.solve_batch handles the batched evaluation efficiently.
            steps_taken, success = worker_agent.solve_batch(
                state, piece_masks=next_mask
            )
            
            # 6. Calculate Reward
            for i in range(batch_size):
                if not active_mask[i]:
                    continue
                    
                if no_progress[i]:
                    step_reward[i] = -10.0 # Penalty for not progressing
                    active_mask[i] = False # Terminate episode early
                elif success[i]:
                    step_reward[i] = -steps_taken[i].float() # Reward encourages shorter paths
                    current_mask[i] = next_mask[i]
                    if current_mask[i].sum() == 8:
                        active_mask[i] = False # Terminate episode (Success)
                else:
                    step_reward[i] = -100.0 # Huge penalty for impossible/hard subgoals
                    active_mask[i] = False # Terminate episode early
                    
            # Store log probabilities and rewards for backprop
            saved_log_probs.append(m.log_prob(sampled_action).sum(dim=1))
            rewards.append(step_reward)
            
        # --- Policy Gradient Update (End of Episode) ---
        # Calculate discounted returns (Standard RL math)
        returns = []
        G = torch.zeros(batch_size, device=device)
        for r in reversed(rewards):
            G = r + 0.99 * G
            returns.insert(0, G.clone())
            
        returns = torch.stack(returns)
        log_probs = torch.stack(saved_log_probs)
        valid_masks = torch.stack(valid_masks)
        
        # Normalize returns for stability
        if valid_masks.sum() > 1:
            mean_return = returns[valid_masks].mean()
            std_return = returns[valid_masks].std()
            returns = (returns - mean_return) / (std_return + 1e-8)

        # Apply valid_masks so we only penalize/reward active steps
        policy_loss = -(log_probs * returns * valid_masks.float())
        
        optimizer.zero_grad()
        loss = policy_loss.sum() / valid_masks.sum()
        loss.backward()
        optimizer.step()
        
        fully_solved = (current_mask.sum(dim=1) == 8).sum().item()
        print(f"Epoch {epoch:04d}/{epochs} | Loss: {loss.item():.4f} | Fully Solved: {fully_solved}/{batch_size}")


def train_manager(config: RunConfig):
    worker_agent = WorkerAgent(
        heuristic_model=config.model_worker,
        env=config.env,
        max_expansions=1000,
        weight=1.0,
        batch_size=100
    )
    
    print(f"Starting Unsupervised HRL Training on {config.env.device}...")
    train_unsupervised_hrl(
        manager_model=config.agent_manager.model,
        worker_agent=worker_agent,
        env=config.env,
        epochs=config.epochs
    )


if __name__ == "__main__":
    config = get_config()
    train_manager(config=config)
