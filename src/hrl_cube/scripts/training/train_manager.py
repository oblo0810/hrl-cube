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


def train_manager(config: RunConfig):
    manager_model = config.agent_manager.model
    environment = config.env
    optimizer = torch.optim.Adam(manager_model.parameters(), lr=1e-4)

    for epoch in range(config.epochs):
        environment.reset()
        environment.scramble(max_len=config.max_scramble_length)
        current_mask = torch.zeros(1, 8)

        saved_log_probs = []
        rewards = []

        # Run until the cube is solved or until the manager fails
        while current_mask.sum() < 8:
            sampled_mask, next_state, bernoulli = config.agent_manager.sample_subgoal(
                state=environment.state,
                current_mask=current_mask,
            )

            if torch.equal(next_state, current_mask):
                # No new subgoals predicted, end episode with negative reward
                rewards.append(-10.0)  # penalty for not progressing
                saved_log_probs.append(bernoulli.log_prob(sampled_mask).sum())
                break


if __name__ == "__main__":
    config = get_config()
    train_manager(config=config)
