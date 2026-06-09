import torch
from torch.utils.data import IterableDataset
from hrl_cube.scripts.data_generation.generate_dataset import generate_batch_fast


class CubeCurriculumDataset(IterableDataset):
    def __init__(self, batches_per_epoch: int, batch_size: int, start_scramble: int = 1, start_mask: int = 1):
        super().__init__()
        self.batches_per_epoch = batches_per_epoch
        self.batch_size = batch_size
        self.scramble_length = start_scramble
        self.mask_size = start_mask

    def __iter__(self):
        for _ in range(self.batches_per_epoch):
            data_batch, label_batch = generate_batch_fast(
                num_samples=self.batch_size,
                scramble_length=self.scramble_length,
                mask_size=self.mask_size,
            )
            yield data_batch, label_batch

    def increase_difficulty(self, scramble_step=1, mask_step=1,
                            max_scramble=20, max_mask=8):
        """Helper method to step up the difficulty safely."""
        self.scramble_length = min(self.scramble_length + scramble_step, max_scramble)
        self.mask_size = min(self.mask_size + mask_step, max_mask)
        print(f"Difficulty increased! Scramble: {self.scramble_length}, Mask: {self.mask_size}")
