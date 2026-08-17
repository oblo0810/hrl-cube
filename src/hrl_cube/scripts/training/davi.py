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
from tqdm import tqdm

import argparse
from hrl_cube.models.model import ResNetModel, ModelConfig
from hrl_cube.environments import make_env


# Best model so far: src/hrl_cube/scripts/saved_models/2026-05-27_15-36-22/model_final.pt


from hrl_cube.scripts.utils import save_final_model


def log(msg: str, log_file: str, console: bool = False):
    """Append a line to the run log.

    Progress lives on the tqdm bar, so writing to the terminal is opt-in and
    reserved for messages that are not progress -- anything printed mid-run
    would tear the bar apart. The log file still records every event in full.
    """
    if console:
        print(msg)
    with open(log_file, "a") as f:
        f.write(msg + "\n")


@dataclass
class RunConfig:
    env_name: str = "Cube2x2Batch"
    batch_size: int = 2048
    max_scramble_length: int = 20
    training_iterations: int = 10_000
    convergence_check_interval: int = 50
    error_threshold: float = 0.05
    puzzle_type: int = 2
    # Curriculum learning: start with short scrambles, increase on model_theta update
    curriculum: bool = False
    curriculum_start: int = 3
    curriculum_step: int = 1
    curriculum_max: int = 20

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

    # The device is on the bar's description, the curriculum bounds on its
    # "Scramble" field, so neither needs a line of its own on the terminal.
    log(f"Training on: {device}", log_file)

    running_error = run_config.error_threshold

    # Curriculum learning state
    if run_config.curriculum:
        current_scramble_length = run_config.curriculum_start
        log(
            f"Curriculum learning enabled: starting at scramble depth {current_scramble_length}, "
            f"stepping by {run_config.curriculum_step} up to {run_config.curriculum_max}",
            log_file,
        )
    else:
        current_scramble_length = run_config.max_scramble_length

    env = make_env(run_config.env_name, batch_size=run_config.batch_size, device=device)
    model_config.env_name = run_config.env_name
    model_config.state_dim = env.state_dim
    model_config.one_hot_depth = env.num_classes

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

    # Counts Model_Theta overwrites. Curriculum promotions ride along with them,
    # so watching this and "Scramble" together tells the whole convergence story
    # that the per-event lines used to.
    theta_updates = 0

    try:
        with tqdm(
            range(run_config.training_iterations),
            desc=f"DAVI {run_config.env_name} ({device})",
        ) as pbar:
            for iteration in pbar:
                # --- 1. Scramble Generation (mask before scramble) ---
                k_values = torch.randint(
                    low=1,
                    high=env.mask_dim + 1,
                    size=(run_config.batch_size,),
                    device=device,
                )
                env.reset()
                env.scramble(current_scramble_length, k_values=k_values)

                # --- 2. Next States ---
                raw_states, raw_masks = env.get_next_states_and_masks()
                num_actions = raw_states.shape[1]
                flat_states = raw_states.reshape(-1, env.state_dim)
                flat_masks = raw_masks.reshape(-1, raw_masks.shape[-1])

                # --- 3. Masking ---
                masked_flat_batch = env.get_masked_states(flat_states, flat_masks)
                masked_current = env.get_masked_states(env.state, env.mask)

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

                # Refreshing the postfix every iteration would cost more in string
                # formatting than the training step does at small batch sizes, so
                # reuse the cadence the log lines already ran at.
                report_step = (
                    iteration % (run_config.convergence_check_interval // 10) == 0
                )
                if report_step:
                    log(
                        f"Iteration {iteration} | Loss: {loss:.4f} | Scramble: {current_scramble_length}",
                        log_file,
                    )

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
                    theta_updates += 1

                    # Curriculum: increase scramble depth
                    if (
                        run_config.curriculum
                        and current_scramble_length < run_config.curriculum_max
                    ):
                        current_scramble_length = min(
                            current_scramble_length + run_config.curriculum_step,
                            run_config.curriculum_max,
                        )
                        log(
                            f"Curriculum: increasing scramble depth to {current_scramble_length}",
                            log_file,
                        )

                # Set after the convergence block so a promotion shows up on the
                # same refresh that reported the loss which earned it.
                if report_step:
                    pbar.set_postfix(
                        {
                            "Loss": f"{loss:.4f}",
                            "Scramble": (
                                f"{current_scramble_length}/{run_config.curriculum_max}"
                                if run_config.curriculum
                                else f"{current_scramble_length}"
                            ),
                            "Theta Updates": theta_updates,
                        }
                    )
    except KeyboardInterrupt:
        # The bar is already closed by the context manager, so this is safe to print.
        log(
            "\nTraining interrupted by user! Saving current model progress...",
            log_file,
            console=True,
        )

    return model, log_file


CUBE2_RUN_CONFIG = RunConfig(
    env_name="Cube2x2Batch",
    batch_size=4096,
    max_scramble_length=30,  # 2x2 God's number is 11-14. 15 is plenty.
    training_iterations=400_000,
    convergence_check_interval=200,  # Check frequently so Model_Theta updates!
    error_threshold=0.05,
)

CUBE2_MODEL_CONFIG = ModelConfig(
    env_name="Cube2x2Batch",
    h1_dim=2048,
    resnet_dim=512,
    num_resnet_blocks=2,
    batch_norm=True,
)


PANCAKE_PUZZLE_RUN_CONFIG = RunConfig(
    env_name="PancakePuzzleBatch",
    batch_size=4096,
    max_scramble_length=20,
    training_iterations=500_000,
    convergence_check_interval=1_000,
    error_threshold=0.06,
    curriculum=True,
    curriculum_start=3,
    curriculum_step=1,
    curriculum_max=20,
)

PANCAKE_PUZZLE_MODEL_CONFIG = ModelConfig(
    env_name="PancakePuzzleBatch",
    state_dim=16,
    one_hot_depth=16,
    h1_dim=2048,
    resnet_dim=1024,
    num_resnet_blocks=4,
    batch_norm=True,
)


FIFTEEN_PUZZLE_RUN_CONFIG = RunConfig(
    env_name="FifteenPuzzleBatch",
    batch_size=4096,
    max_scramble_length=100,  # 15-puzzle God's number is 80 single-tile moves
    training_iterations=500_000,
    convergence_check_interval=1_000,
    error_threshold=0.05,
    curriculum=True,
    curriculum_start=5,
    curriculum_step=10,
    curriculum_max=80,
)

FIFTEEN_PUZZLE_MODEL_CONFIG = ModelConfig(
    env_name="FifteenPuzzleBatch",
    state_dim=16,
    one_hot_depth=16,
    h1_dim=2048,
    resnet_dim=1024,
    num_resnet_blocks=4,
    batch_norm=True,
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run DAVI training")
    parser.add_argument(
        "--env", type=str, default="PancakePuzzleBatch", help="Environment name"
    )
    args = parser.parse_args()

    configs = {
        "Cube2x2Batch": (CUBE2_RUN_CONFIG, CUBE2_MODEL_CONFIG),
        "PancakePuzzleBatch": (PANCAKE_PUZZLE_RUN_CONFIG, PANCAKE_PUZZLE_MODEL_CONFIG),
        "FifteenPuzzleBatch": (FIFTEEN_PUZZLE_RUN_CONFIG, FIFTEEN_PUZZLE_MODEL_CONFIG),
    }

    if args.env not in configs:
        raise ValueError(f"Unknown env '{args.env}'. Available: {list(configs.keys())}")

    run_config, model_config = configs[args.env]

    model, log_file = davi(run_config, model_config)
    save_dir = save_final_model(model)
    run_config.save(save_dir)
    model_config.save(save_dir)

    shutil.copy(log_file, os.path.join(save_dir, "training_log.txt"))
