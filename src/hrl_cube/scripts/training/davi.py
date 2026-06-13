# Deep Approcimate Value iteration as in the DeepCubeA Paper
import copy
from datetime import datetime
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from hrl_cube.models.model import ResNetModel
from hrl_cube.environments.cube2 import Cube2x2Batch, apply_sticker_mask


# Best model so far: src/hrl_cube/scripts/saved_models/2026-05-27_15-36-22/model_final.pt


def save_final_model(model: torch.nn.Module, base_dir: str = "saved_models"):
    run_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    save_dir = os.path.join(base_dir, run_timestamp)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "model_final.pt")
    torch.save(model.state_dict(), save_path)
    print(f"\n✅ Training Complete! Final model saved to: {save_path}")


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
    batch_size=2048,
    max_scramble_length=20,
    training_iterations=10_000,
    convergence_check_interval=50,
    error_threshold=0.05,
    cube_type=2,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    running_error = error_threshold

    model = ResNetModel(
        state_dim=24,  # Redundant goal state dropped
        one_hot_depth=6,
        h1_dim=1024,
        resnet_dim=256,
        num_resnet_blocks=2,
        out_dim=1,
        batch_norm=True,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    model_theta = copy.deepcopy(model)

    env = Cube2x2Batch(batch_size=batch_size, device=device)

    for iteration in range(training_iterations):
        # --- 1. Scramble Generation (mask before scramble) ---
        k_values = torch.randint(low=1, high=9, size=(batch_size,), device=device)
        env.scramble(max_scramble_length, k_values=k_values)

        # --- 2. Next States ---
        raw_states, raw_masks = env.get_next_states_and_masks()
        flat_states = raw_states.view(-1, 24).long()
        flat_masks = raw_masks.view(-1, 24)
        states_one_hot = F.one_hot(flat_states, num_classes=6).float()

        # --- 3. Masking (same mask per cube across all its neighbors) ---
        num_actions = raw_states.shape[1]
        masked_flat_batch = apply_sticker_mask(states_one_hot, flat_masks)

        current_one_hot = F.one_hot(env.state, num_classes=6).float()
        masked_current = apply_sticker_mask(current_one_hot, env.mask)

        with torch.no_grad():
            next_state_costs = model_theta(masked_flat_batch).view(
                batch_size, num_actions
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

        if iteration % convergence_check_interval / 10 == 0:
            print(f"Iteration {iteration} | Loss: {loss:.4f}")

        if iteration % convergence_check_interval == 0 and loss < running_error:
            print(f"Iteration {iteration} | Loss: {loss:.4f}")
            print(
                "Overwriting Model_Theta with current model parameters for next iteration..."
            )
            model_theta.load_state_dict(model.state_dict())

    return model


if __name__ == "__main__":
    model = davi(
        batch_size=2048,
        training_iterations=100_000,
        convergence_check_interval=500,
        error_threshold=0.05,
    )
    save_final_model(model)
