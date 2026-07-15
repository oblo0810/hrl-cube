import torch
import torch.nn.functional as F
from hrl_cube.environments.environment import Environment


class FifteenPuzzleBatch(Environment):
    def __init__(self, batch_size: int, device: torch.device):
        """
        Initializes the batched 15-Puzzle environment.
        """
        self._solved_state = torch.arange(16, device=device)
        self._move_names = ("U", "D", "L", "R")
        super().__init__(
            state_dim=16,
            num_pieces=16,
            num_classes=16,
            batch_size=batch_size,
            device=device,
            _solved_state=self._solved_state,
            move_names=self._move_names,
            move_perms=[],  # Not used for dynamic expansion
        )

    def reset(self) -> torch.Tensor:
        self.state = self._solved_state.repeat(self.batch_size, 1)
        self.mask = torch.ones(
            self.batch_size, 16, dtype=torch.bool, device=self.device
        )
        return self.state

    def set_mask(self, mask: torch.Tensor) -> torch.Tensor:
        mask_tensor = mask.to(self.device)
        if mask_tensor.shape != (self.batch_size, 16):
            raise ValueError(f"mask must have shape {(self.batch_size, 16)}")
        self.mask = mask_tensor > 0.5
        return self.mask

    def apply_piece_mask(self, piece_mask: torch.Tensor) -> torch.Tensor:
        pass  # Not directly used if we rely on get_masked_states

    def expand(self, states: torch.Tensor) -> torch.Tensor:
        """
        Applies all 4 moves (U, D, L, R) to each state.
        Returns: [B, 4, 16]
        """
        B = states.shape[0]
        # Find the empty space (0)
        zero_idx = (states == 0).nonzero()[:, 1]

        # We have 4 actions: U, D, L, R
        exp_states = states.unsqueeze(1).repeat(1, 4, 1)

        row = zero_idx // 4
        col = zero_idx % 4

        # Precompute valid moves
        valid_u = row > 0
        valid_d = row < 3
        valid_l = col > 0
        valid_r = col < 3

        batch_idx = torch.arange(B, device=self.device)

        # U: swap with zero_idx - 4
        u_swap = zero_idx - 4
        exp_states[batch_idx[valid_u], 0, zero_idx[valid_u]] = states[
            batch_idx[valid_u], u_swap[valid_u]
        ]
        exp_states[batch_idx[valid_u], 0, u_swap[valid_u]] = 0

        # D: swap with zero_idx + 4
        d_swap = zero_idx + 4
        exp_states[batch_idx[valid_d], 1, zero_idx[valid_d]] = states[
            batch_idx[valid_d], d_swap[valid_d]
        ]
        exp_states[batch_idx[valid_d], 1, d_swap[valid_d]] = 0

        # L: swap with zero_idx - 1
        l_swap = zero_idx - 1
        exp_states[batch_idx[valid_l], 2, zero_idx[valid_l]] = states[
            batch_idx[valid_l], l_swap[valid_l]
        ]
        exp_states[batch_idx[valid_l], 2, l_swap[valid_l]] = 0

        # R: swap with zero_idx + 1
        r_swap = zero_idx + 1
        exp_states[batch_idx[valid_r], 3, zero_idx[valid_r]] = states[
            batch_idx[valid_r], r_swap[valid_r]
        ]
        exp_states[batch_idx[valid_r], 3, r_swap[valid_r]] = 0

        return exp_states

    def scramble(
        self,
        max_len: int,
        k_values: torch.Tensor | None = None,
        return_action_ids: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if k_values is not None:
            # simple masking of pieces, though for 15-puzzle this is non-trivial.
            # We'll just randomly drop some pieces from mask
            for i in range(self.batch_size):
                k = k_values[i].item()
                idx = torch.randperm(16, device=self.device)[: 16 - k]
                self.mask[i, idx] = False

        if max_len == 0:
            return torch.zeros(self.batch_size, dtype=torch.int64, device=self.device)

        lengths = torch.randint(0, max_len + 1, (self.batch_size,), device=self.device)

        action_ids_list = []
        for step in range(max_len):
            active = step < lengths
            if not active.any():
                break

            # get current valid moves
            zero_idx = (self.state == 0).nonzero()[:, 1]
            row = zero_idx // 4
            col = zero_idx % 4

            # create a mask of valid moves [B, 4]
            valid_moves = torch.zeros(
                self.batch_size, 4, dtype=torch.bool, device=self.device
            )
            valid_moves[:, 0] = row > 0
            valid_moves[:, 1] = row < 3
            valid_moves[:, 2] = col > 0
            valid_moves[:, 3] = col < 3

            # pick random valid move
            rand_vals = torch.rand(self.batch_size, 4, device=self.device)
            rand_vals[~valid_moves] = -1.0  # don't pick invalid
            action_ids = rand_vals.argmax(dim=1)
            action_ids_list.append(action_ids)

            # apply moves
            exp_states = self.expand(self.state)
            new_state = exp_states[torch.arange(self.batch_size), action_ids]
            self.state = torch.where(active.unsqueeze(1), new_state, self.state)

        return lengths

    def get_next_states(self) -> torch.Tensor:
        return self.expand(self.state)

    def get_next_states_and_masks(self) -> tuple[torch.Tensor, torch.Tensor]:
        next_states = self.expand(self.state)
        # Masks don't actually move in 15-puzzle because we predict the tile ID!
        next_masks = self.mask.unsqueeze(1).expand(-1, 4, -1)
        return next_states, next_masks

    def check_if_solved(self, states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # For 15 puzzle, we want state[i] == i for all i where mask[i] is True.
        # Wait! The mask specifies WHICH PIECES are solved.
        # piece_mask[i] means piece i must be in position i.
        # So we check if states[:, i] == i
        target = self._solved_state.unsqueeze(0).expand(states.shape[0], -1)
        matches = states == target

        # We only care about the pieces specified in the mask.
        # wait, the Manager predicts a mask over PIECES.
        # In 15-Puzzle, piece 'p' must end up at index 'p'.
        # so matches[:, p] must be true if mask[:, p] is true.
        # So (matches | ~mask).all(dim=1)
        return (matches | ~mask).all(dim=1)

    def get_masked_states(
        self, states: torch.Tensor, piece_mask: torch.Tensor
    ) -> torch.Tensor:
        """Returns the one-hot encoded and masked states for the heuristic."""
        # states: [B, 16]
        # piece_mask: [B, 16]
        one_hot = F.one_hot(states.long(), num_classes=16).float()  # [B, 16, 16]

        # Mask out pieces that are not active.
        # piece_mask[B, p] == 1 means piece p is visible.
        # one_hot[B, loc, p] represents whether piece p is at location loc.
        # We zero out the slice if piece p is not masked.
        masked = one_hot * piece_mask.unsqueeze(1)
        return masked
