from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    env_name: str = "Cube2x2Batch"
    state_dim: int = 24  # Redundant goal state dropped
    one_hot_depth: int = 6
    h1_dim: int = 1024
    resnet_dim: int = 256
    num_resnet_blocks: int = 2
    out_dim: int = 1
    batch_norm: bool = True

    def save(self, save_dir: str):
        config_path = os.path.join(save_dir, "model_config.json")

        with open(config_path, "w") as f:
            json.dump(asdict(self), f, indent=4)


class ResNetBlock(nn.Module):
    """A standard fully-connected ResNet block."""

    def __init__(self, dim: int, batch_norm: bool):
        super().__init__()

        layers: list[nn.Module] = [nn.Linear(dim, dim)]
        if batch_norm:
            layers.append(nn.BatchNorm1d(dim))

        layers.append(nn.ReLU())
        layers.append(nn.Linear(dim, dim))

        if batch_norm:
            layers.append(nn.BatchNorm1d(dim))

        # Group the block operations into a Sequential container
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The residual connection
        return F.relu(self.block(x) + x)


class ResNetModel(nn.Module):
    def __init__(
        self,
        state_dim: int,
        one_hot_depth: int,
        h1_dim: int,
        resnet_dim: int,
        num_resnet_blocks: int,
        out_dim: int,
        batch_norm: bool,
    ):
        super().__init__()
        self.one_hot_depth = one_hot_depth
        self.state_dim = state_dim

        # 1. Input dimension calculation
        in_features = (
            self.state_dim * self.one_hot_depth
            if self.one_hot_depth > 0
            else self.state_dim
        )

        # 2. Build initial layers using nn.Sequential
        initial_layers: list[nn.Module] = [nn.Linear(in_features, h1_dim)]
        if batch_norm:
            initial_layers.append(nn.BatchNorm1d(h1_dim))
        initial_layers.append(nn.ReLU())

        initial_layers.append(nn.Linear(h1_dim, resnet_dim))
        if batch_norm:
            initial_layers.append(nn.BatchNorm1d(resnet_dim))
        initial_layers.append(nn.ReLU())

        self.input_net = nn.Sequential(*initial_layers)

        # 3. Build ResNet blocks
        # Using nn.Sequential avoids the need to iterate through a ModuleList in the forward pass
        self.blocks = nn.Sequential(
            *[ResNetBlock(resnet_dim, batch_norm) for _ in range(num_resnet_blocks)]
        )

        # 4. Output layer
        self.fc_out = nn.Linear(resnet_dim, out_dim)

    def forward(self, states_nnet: torch.Tensor) -> torch.Tensor:
        x = states_nnet

        # --- Dynamic Preprocessing ---

        if x.dim() == 3:
            # SCENARIO A: Data is already one-hot encoded (from Curriculum Dataset)
            # Shape is [Batch, 48, 6] -> We just need to cast to float and flatten
            x = x.float()
            x = torch.flatten(x, start_dim=1)

        elif self.one_hot_depth > 0:
            # SCENARIO B: Data is raw integers (from standard inference later)
            # Shape is [Batch, 48] -> We need to one-hot encode, then flatten
            x = F.one_hot(x.long(), self.one_hot_depth).float()
            x = torch.flatten(x, start_dim=1)

        else:
            # SCENARIO C: Continuous state inputs (no one-hot needed)
            x = x.float()

        # --- Forward Pass ---

        x = self.input_net(x)
        x = self.blocks(x)
        x = self.fc_out(x)

        return x
