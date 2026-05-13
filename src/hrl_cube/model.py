import torch
import torch.nn as nn
import torch.nn.functional as F


class ResNetBlock(nn.Module):
    """A standard fully-connected ResNet block."""

    def __init__(self, dim: int, batch_norm: bool):
        super().__init__()

        layers = [nn.Linear(dim, dim)]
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
        initial_layers = [nn.Linear(in_features, h1_dim)]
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

        # Preprocess input
        if self.one_hot_depth > 0:
            x = F.one_hot(x.long(), self.one_hot_depth).float()
            print(x.shape)
            x = torch.flatten(x, start_dim=1)
            print(x.shape)
        else:
            x = x.float()

        # Clean, linear forward pass
        x = self.input_net(x)
        x = self.blocks(x)
        x = self.fc_out(x)

        return x
