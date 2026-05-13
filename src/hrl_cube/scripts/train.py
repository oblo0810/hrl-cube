import torch

from hrl_cube.data.dataset import CubeCurriculumDataset
from torch.utils.data import DataLoader


def main():
    dataset = CubeCurriculumDataset(batches_per_epoch=128, batch_size=32)
    dataloader = DataLoader(dataset, batch_size=None)

    n_epochs = 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for epoch in range(n_epochs):
        # This loop naturally ends when the dataset finishes yielding its batches
        for batch in dataloader:
            data = batch.to(device)

        print("Epoch finished! Updating curriculum...")
