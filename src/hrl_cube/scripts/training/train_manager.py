from hrl_cube.environments.cube2 import Cube2x2Batch
from hrl_cube.models.model_manager import ManagerAgent, ManagerModel
from hrl_cube.models.model import ResNetModel, WorkerAgent
from hrl_cube.scripts.utils import load_model

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RunConfig:
    model_worker: ResNetModel
    agent_manager: ManagerAgent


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

    return RunConfig(model_worker=model, agent_manager=agent_manager)


def train_manager(config: RunConfig):
    print(config)


if __name__ == "__main__":
    config = get_config()
    train_manager(config=config)
