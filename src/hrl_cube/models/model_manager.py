import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli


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
    def __init__(
        self,
        state_dim: int = 24,  # input dim
        one_hot_depth: int = 6,
        mask_dim: int = 8,  # output dim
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
        """
        Predicts the next few cubes to be solved.
        """
        if self.one_hot_depth > 0:
            state_processed = F.one_hot(state.long(), self.one_hot_depth).float()
            state_processed = torch.flatten(state_processed, start_dim=1)
        else:
            state_processed = state.float()

        x = torch.cat([state_processed, current_mask], dim=1)
        x = self.input_layer(x)

        for block in self.res_blocks:
            x = block(x)

        x = self.output_layer(x)
        probabilities = torch.sigmoid(x)

        return probabilities


class ManagerAgent:
    def __init__(self, model: nn.Module, threshold: float = 0.5):
        self.model = model
        self.threshold = threshold

    def select_subgoal(self, state: torch.Tensor, current_mask: torch.Tensor):
        with torch.no_grad():
            probs = self.model(state, current_mask)

        new_predictions = (probs > self.threshold).float()
        next_mask = torch.max(current_mask, new_predictions)

        return next_mask

    def sample_subgoal(self, state: torch.Tensor, current_mask: torch.Tensor):
        """
        Used during training to sample a subgoal based on the model's predicted probabilities, allowing for exploration.
        """
        probs = self.model(state, current_mask)

        bernoulli = Bernoulli(probs)
        sampled_mask = bernoulli.sample()
        next_mask = torch.max(current_mask, sampled_mask)

        return sampled_mask, next_mask, bernoulli
