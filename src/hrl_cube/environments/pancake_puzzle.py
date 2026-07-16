import torch
import torch.nn.functional as F
from hrl_cube.environments.environment import Environment

PUZZLE_SIZE = 16


class PancakePuzzleBatch(Environment):
    def __init__(self, batch_size: int, device: torch.device, number_of_pancakes: int):
        """
        Initializes the batched 16-Pancake-Puzzle Environment.
        """
        self._solved_state = torch.arange(PUZZLE_SIZE, device=device)
        self._move_names = tuple([str(n) for n in range(16)])
        super().__init__(
            state_dim=PUZZLE_SIZE,
            num_classes=PUZZLE_SIZE,
            batch_size=batch_size,
            device=device,
            _solved_state=self._solved_state,
            move_names=self._move_names,
            move_perms=[],
            mask_dim=PUZZLE_SIZE,
            num_actions=PUZZLE_SIZE,
            num_pieces=PUZZLE_SIZE,
        )

    def reset(self) -> torch.Tensor:
        self.state = self._solved_state.repeat(self.batch_size, 1)
        self.mask = torch.ones(
            self.batch_size, PUZZLE_SIZE, dtype=torch.bool, device=self.device
        )
        return self.state

    def set_mask(self, mask: torch.Tensor) -> torch.Tensor:
        mask_tensor = mask.to(self.device)
        if mask_tensor.shape != (self.batch_size, PUZZLE_SIZE):
            raise ValueError(f"mask must have shape {(self.batch_size, PUZZLE_SIZE)}")
        self.mask = mask_tensor > 0.5
        return self.mask

    def apply_piece_mask(self, piece_mask: torch.Tensor) -> torch.Tensor:
        """Applies a piece-level mask to the environment and updates self.mask."""
        self.mask = piece_mask.to(self.device).bool()
        return self.mask

    def expand(self, states: torch.Tensor) -> torch.Tensor:
        """
        Apply all 16 moves (0-15) to each state.
        Returns: [B, 16, 16]
        """
        # x[:3] = x[:3].flip(0)
        B = states.shape[0]
