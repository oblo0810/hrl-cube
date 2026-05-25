# Deep Approcimate Value iteration as in the DeepCubeA Paper
import copy

from rapidcube import CubeBatch

import torch
import torch.nn as nn
import torch.nn.functional as F
from hrl_cube.models.model import ResNetModel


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

    model = ResNetModel(
        state_dim=48,
        one_hot_depth=6,
        h1_dim=1024,
        resnet_dim=256,
        num_resnet_blocks=2,
        out_dim=1,
        batch_norm=True,
    ).to(device)

    model_theta: ResNetModel = copy.deepcopy(model)

    for iteration in range(training_iterations):
        scramble_lengths = torch.randint(
            low=1, high=max_scramble_length + 1, size=(batch_size,)
        )
        batch = CubeBatch(batch_size, cube_type)
        batch.scramble(scramble_lengths.numpy())

        expanded_batch = torch.from_numpy(batch.get_next_states())
        expanded_batch = expanded_batch.view(batch_size, -1, 24)

        expanded_batch_one_hot = (
            F.one_hot(expanded_batch, num_classes=6).flatten(-2, -1).to(device)
        )

        for cube in expanded_batch_one_hot:
            print(cube.shape)
            y = torch.min(1 + model_theta(cube))
            print(y)


if __name__ == "__main__":
    davi(batch_size=4, training_iterations=1)
