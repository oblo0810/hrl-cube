from hrl_cube.environments.pancake_puzzle import PancakePuzzleBatch
from .environment import Environment
from .cube2 import (
    Cube2x2Batch,
    apply_sticker_mask,
    mask_cube_states,
    sample_visible_stickers,
)
from .fifteen_puzzle import FifteenPuzzleBatch
import torch


def make_env(env_name: str, batch_size: int, device: torch.device) -> Environment:
    """Factory function to instantiate puzzle environments by name."""
    if env_name in ("Cube2x2Batch", "cube2", "Cube2x2"):
        return Cube2x2Batch(batch_size=batch_size, device=device)
    elif env_name in ("FifteenPuzzleBatch", "15puzzle", "FifteenPuzzle"):
        return FifteenPuzzleBatch(batch_size=batch_size, device=device)
    elif env_name in ("PancakePuzzleBatch", "PancakePuzzle"):
        return PancakePuzzleBatch(batch_size=batch_size, device=device)
    raise ValueError(f"Unknown environment name: {env_name}")


__all__ = [
    "Environment",
    "Cube2x2Batch",
    "FifteenPuzzleBatch",
    "PancakePuzzleBatch",
    "make_env",
    "apply_sticker_mask",
    "mask_cube_states",
    "sample_visible_stickers",
]
