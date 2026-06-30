# Deep Approcimate Value iteration as in the DeepCubeA Paper
import copy
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import os
import shutil

import torch
import torch.nn as nn
import torch.nn.functional as F

from hrl_cube.models.model import ResNetModel, ModelConfig
from hrl_cube.environments.cube2 import Cube2x2Batch
from hrl_cube.environments.fifteen_puzzle import FifteenPuzzleBatch


# Best model so far: src/hrl_cube/scripts/saved_models/2026-05-27_15-36-22/model_final.pt


from hrl_cube.scripts.utils import save_final_model


def log(msg: str, log_file: str):
    print(msg)
    with open(log_file, "a") as f:
        f.write(msg + "\n")


@dataclass
class RunConfig:
    batch_size: int = 2048
    max_scramble_length: int = 20
    training_iterations: int = 10_000
    convergence_check_interval: int = 50
    error_threshold: float = 0.05
    env_name: str = "cube2"

    def save(self, save_dir: str):
        config_path = os.path.join(save_dir, "run_config.json")

        with open(config_path, "w") as f:
            json.dump(asdict(self), f, indent=4)


def train(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    masked_states: torch.Tensor,
    y: torch.Tensor,
):
    model.train()
    optimizer.zero_grad()
    pred = model(masked_states).view(-1)
    loss = loss_fn(pred, y)
    loss.backward()
    optimizer.step()
    return loss.item()


def davi(
    run_config: RunConfig,
    model_config: ModelConfig,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs("worker_training_logs", exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file = os.path.join("worker_training_logs", f"training_log_{timestamp}.txt")

    log(f"Training on: {device}", log_file)

    running_error = run_config.error_threshold

    model = ResNetModel(
        state_dim=model_config.state_dim,
        one_hot_depth=model_config.one_hot_depth,
        h1_dim=model_config.h1_dim,
        resnet_dim=model_config.resnet_dim,
        num_resnet_blocks=model_config.num_resnet_blocks,
        out_dim=model_config.out_dim,
        batch_norm=model_config.batch_norm,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    model_theta = copy.deepcopy(model)

    if run_config.env_name == "cube2":
        env = Cube2x2Batch(batch_size=run_config.batch_size, device=device)
    elif run_config.env_name == "15puzzle":
        env = FifteenPuzzleBatch(batch_size=run_config.batch_size, device=device)
    else:
        raise ValueError(f"Unknown environment {run_config.env_name}")

    try:
        for iteration in range(run_config.training_iterations):
            # --- 1. Scramble Generation (mask before scramble) ---
            k_values = torch.randint(
                low=1, high=env.num_pieces + 1, size=(run_config.batch_size,), device=device
            )
            env.scramble(run_config.max_scramble_length, k_values=k_values)

            # --- 2. Next States ---
            raw_states, raw_masks = env.get_next_states_and_masks()
            flat_states = raw_states.view(-1, env.state_dim).long()
            flat_masks = raw_masks.view(-1, env.state_dim)
            states_one_hot = F.one_hot(flat_states, num_classes=env.num_classes).float()

            # --- 3. Masking (same mask per cube across all its neighbors) ---
            num_actions = raw_states.shape[1]
            masked_flat_batch = env.apply_internal_mask(flat_states, flat_masks)

            masked_current = env.apply_internal_mask(env.state, env.mask)

            with torch.no_grad():
                next_state_costs = model_theta(masked_flat_batch).view(
                    run_config.batch_size, num_actions
                )
                is_solved = env.check_if_solved(raw_states, raw_masks)
                next_state_costs = next_state_costs.masked_fill(is_solved, 0.0)
                y, _ = torch.min(1.0 + next_state_costs, dim=1)

                # Zero out the target cost if the current state is the goal
                is_current_solved = env.check_if_solved(env.state, env.mask)
                y = torch.where(is_current_solved, torch.zeros_like(y), y)

            loss = train(
                model=model,
                optimizer=optimizer,
                loss_fn=loss_fn,
                masked_states=masked_current,
                y=y,
            )

            if iteration % (run_config.convergence_check_interval // 10) == 0:
                log(f"Iteration {iteration} | Loss: {loss:.4f}", log_file)

            if (
                iteration % run_config.convergence_check_interval == 0
                and loss < running_error
            ):
                log(f"Iteration {iteration} | Loss: {loss:.4f}", log_file)
                log(
                    "Overwriting Model_Theta with current model parameters for next iteration...",
                    log_file,
                )
                model_theta.load_state_dict(model.state_dict())
    except KeyboardInterrupt:
        log(
            "\nTraining interrupted by user! Saving current model progress...", log_file
        )

    return model, log_file


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train Worker (DAVI)")
    parser.add_argument("--env", type=str, choices=["cube2", "15puzzle"], default="cube2", help="Environment to train on")
    args = parser.parse_args()

    max_scramble = 30 if args.env == "cube2" else 50
    state_dim = 24 if args.env == "cube2" else 16
    one_hot_depth = 6 if args.env == "cube2" else 16

    run_config = RunConfig(
        batch_size=4096,
        max_scramble_length=max_scramble,
        training_iterations=400_000,
        convergence_check_interval=200,
        error_threshold=0.05,
        env_name=args.env,
    )
    model_config = ModelConfig(
        state_dim=state_dim,
        one_hot_depth=one_hot_depth,
        h1_dim=2048,
        resnet_dim=512,
        num_resnet_blocks=2,
        batch_norm=True,
    )

    model, log_file = davi(run_config, model_config)
    save_dir = save_final_model(model)
    run_config.save(save_dir)
    model_config.save(save_dir)

    shutil.copy(log_file, os.path.join(save_dir, "training_log.txt"))
