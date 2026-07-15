import json
import os
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


@dataclass
class ManagerModelConfig:
    env_name: str = "Cube2x2Batch"
    state_dim: int = 24
    one_hot_depth: int = 6
    mask_dim: int = 8
    hidden_dim: int = 1024
    num_resnet_blocks: int = 3
    is_hybrid: bool = False

    def save(self, save_dir: str):
        config_path = os.path.join(save_dir, "manager_model_config.json")

        with open(config_path, "w") as f:
            json.dump(asdict(self), f, indent=4)


class ResidualBlock(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x):
        residual = x
        out = F.relu(self.fc1(x))
        out = self.fc2(out)
        return F.relu(out + residual)


class ManagerModel(nn.Module):
    """Outputs raw logits over the 8 pieces (no sigmoid).

    The caller is responsible for masking already-solved pieces to ``-inf``
    and constructing a ``Categorical`` distribution from the logits.
    """

    def __init__(
        self,
        state_dim: int = 24,  # input dim
        one_hot_depth: int = 6,
        mask_dim: int = 8,  # output dim (one logit per piece)
        hidden_dim: int = 1024,
        num_resnet_blocks: int = 3,
    ):
        super().__init__()
        self.one_hot_depth = one_hot_depth
        self.state_dim = state_dim
        self.mask_dim = mask_dim

        in_features = (
            self.state_dim * self.one_hot_depth
            if self.one_hot_depth > 0
            else self.state_dim
        )
        in_features += self.mask_dim  # Account for concatenating current_mask

        self.input_layer = nn.Sequential(nn.Linear(in_features, hidden_dim), nn.ReLU())

        self.res_blocks = nn.ModuleList(
            [ResidualBlock(hidden_dim) for _ in range(num_resnet_blocks)]
        )

        self.output_layer = nn.Linear(hidden_dim, mask_dim)

    def forward(self, state: torch.Tensor, current_mask: torch.Tensor):
        """Returns raw logits ``[batch, 8]`` — one score per piece."""
        if self.one_hot_depth > 0:
            state_processed = F.one_hot(state.long(), self.one_hot_depth).float()
            state_processed = torch.flatten(state_processed, start_dim=1)
        else:
            state_processed = state.float()

        x = torch.cat([state_processed, current_mask], dim=1)
        x = self.input_layer(x)

        for block in self.res_blocks:
            x = block(x)

        logits = self.output_layer(x)
        return logits


def _mask_logits(logits: torch.Tensor, current_mask: torch.Tensor) -> torch.Tensor:
    """Set logits for already-solved pieces to ``-inf`` so they cannot be selected."""
    masked_logits = logits.clone()
    masked_logits[current_mask.bool()] = float("-inf")
    return masked_logits


class ManagerAgent:
    def __init__(self, model: nn.Module):
        self.model = model

    def select_subgoal(
        self, state: torch.Tensor, current_mask: torch.Tensor
    ) -> torch.Tensor:
        """Inference: greedily pick the highest-scoring unsolved piece."""
        with torch.no_grad():
            logits = self.model(state, current_mask)

        masked_logits = _mask_logits(logits, current_mask)
        selected_piece = masked_logits.argmax(dim=1)  # [batch]

        next_mask = current_mask.clone()
        next_mask.scatter_(1, selected_piece.unsqueeze(1), 1.0)
        return next_mask

    def sample_subgoal(
        self, state: torch.Tensor, current_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, Categorical]:
        """Training: sample one unsolved piece from a Categorical distribution.

        Returns:
            selected_piece: ``[batch]`` integer index of the chosen piece.
            next_mask: ``[batch, 8]`` updated mask with the new piece added.
            dist: The ``Categorical`` distribution (for computing log_prob / entropy).
        """
        logits = self.model(state, current_mask)
        masked_logits = _mask_logits(logits, current_mask)

        dist = Categorical(logits=masked_logits)
        selected_piece = dist.sample()  # [batch]

        next_mask = current_mask.clone()
        next_mask.scatter_(1, selected_piece.unsqueeze(1), 1.0)

        return selected_piece, next_mask, dist
