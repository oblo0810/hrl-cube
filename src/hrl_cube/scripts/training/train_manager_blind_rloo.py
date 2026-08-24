import argparse
from dataclasses import dataclass
from re import escape

import torch
from tqdm import tqdm

from hrl_cube.models.model_manager import ManagerAgent, ManagerModelConfig
from hrl_cube.scripts.compare_orderings import run
from hrl_cube.scripts.utils import save_final_model
from hrl_cube.scripts.training.train_manager_heuristic import build_env_and_agents
from hrl_cube.scripts.training.train_manager_heuristic_rloo import RunConfig


def train_heuristic_hrl_blind_rloo(
    run_config: RunConfig,
    model_config: ManagerModelConfig,
):
    """Train the manager with REINFORCE and an RLOO (leave-one-out) baseline.

    This variant only trains on the previous mask, disregarding the cube state, with
    the hopes of finding the optimal piece ordering.
    """
    batch_size = run_config.batch_size
    group_size = run_config.group_size

    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    if batch_size % group_size != 0:
        raise ValueError(
            f"batch_size ({batch_size}) must be divisible by group_size ({group_size})"
        )
    num_groups = batch_size // group_size

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env, worker_agent, manager_model = build_env_and_agents(
        run_config, model_config, device
    )

    optimizer = torch.optim.Adam(manager_model.parameters(), lr=run_config.lr)

    h_steps = (
        (env.mask_dim // 2)
        if run_config.hybrid_steps is None
        else run_config.hybrid_steps
    )
    max_steps = (h_steps + 1) if run_config.hybrid else env.mask_dim

    try:
        pbar = tqdm(
            range(run_config.epochs),
            desc=f"Training HRL Manager (Heuristic RLOO, {run_config.env_name}, {device})",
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
            # Take num_groups distinct scrambles and attempt each group_size times.
            # repeat_interleave lays them out as [g0, g0, ..., g1, g1, ...] so a later
            # .view(T, num_groups, group_size) lines the groups up on the last axis.
            # It also copies, so `state` no longer aliases env.state and the in-place
            # update below cannot reach back into the environment.
            state = env.state[:num_groups].repeat_interleave(group_size, dim=0)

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
                    selected_piece, next_mask, dist = 

    except KeyboardInterrupt:
        pass
