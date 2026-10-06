import torch
import torch.nn.functional as F
from hrl_cube.environments.environment import Environment

PUZZLE_SIZE = 16


def resolve_piece_mask(states: torch.Tensor, piece_mask: torch.Tensor) -> torch.Tensor:
    """Map an identity-indexed piece mask onto the positions its pancakes occupy.

    ``piece_mask[p]`` says "pancake ``p`` belongs to the subgoal". Because a
    pancake's id is the value stored at its position, the position-indexed mask
    is just a gather by the state. This is the pancake analogue of
    ``cube2.get_sticker_mask_from_piece_mask`` and keeps the subgoal attached to
    the pancakes as they move, which is the convention the heuristic is trained
    under.

    Args:
        states: ``[..., 16]`` integer states.
        piece_mask: ``[16]``, ``[batch, 16]`` or ``[batch, num_actions, 16]``.

    Returns:
        A position-indexed mask broadcast to the shape of ``states``.
    """
    piece_mask = piece_mask.to(states.device)
    if piece_mask.dim() == 1:
        piece_mask = piece_mask.unsqueeze(0).expand(states.shape[0], -1)
    if states.dim() == 3 and piece_mask.dim() == 2:
        piece_mask = piece_mask.unsqueeze(1).expand(-1, states.shape[1], -1)
    return piece_mask.gather(-1, states.long())


class PancakePuzzleBatch(Environment):
    def __init__(self, batch_size: int, device: torch.device):
        """
        Initializes the batched 16-Pancake-Puzzle Environment.
        """
        self._solved_state = torch.arange(PUZZLE_SIZE, device=device)
        self._move_names = tuple([str(n) for n in range(1, PUZZLE_SIZE)])
        super().__init__(
            state_dim=PUZZLE_SIZE,
            num_classes=PUZZLE_SIZE,
            batch_size=batch_size,
            device=device,
            _solved_state=self._solved_state,
            move_names=self._move_names,
            move_perms=[],
            mask_dim=PUZZLE_SIZE,
            num_actions=PUZZLE_SIZE - 1,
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
        Apply all 15 moves (1-15) to each state.
        Returns: [B, 15, 16]
        """
        # x[:k+1] = x[:k+1].flip(0)
        # expand states
        B = states.shape[0]
        exp_states = states.unsqueeze(1).repeat(1, PUZZLE_SIZE - 1, 1)

        M, N = PUZZLE_SIZE - 1, PUZZLE_SIZE

        rows = torch.arange(1, M + 1, device=self.device).unsqueeze(1)
        cols = torch.arange(N, device=self.device).unsqueeze(0)

        flip_ends = torch.clamp(rows, max=N - 1)

        indices_2d = torch.where(cols <= flip_ends, flip_ends - cols, cols)
        indices_3d = indices_2d.unsqueeze(0).expand(B, M, N)

        return torch.gather(exp_states, dim=-1, index=indices_3d)

    def scramble(
        self,
        max_len: int,
        k_values: torch.Tensor | None = None,
        return_action_ids: bool = False,
        exact: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Scrambles the environment batches by applying random valid moves.

        Args:
            max_len: Maximum length of the scramble sequence.
            k_values: Optional tensor of k values for scrambling.
            return_action_ids: Whether to return the sequence of action IDs.

        Returns:
            Either the lengths of scrambles, or a tuple of (lengths, action_ids).
        """
        if k_values is not None:
            rand = torch.rand(self.batch_size, PUZZLE_SIZE, device=self.device)
            ranks = rand.argsort(dim=1).argsort(dim=1)
            self.mask = ranks >= (PUZZLE_SIZE - k_values.unsqueeze(1))

        cols = torch.arange(PUZZLE_SIZE, device=self.device).unsqueeze(0)

        if max_len == 0:
            if return_action_ids:
                return torch.zeros(
                    self.batch_size, dtype=torch.int64, device=self.device
                ), torch.empty(
                    0, self.batch_size, dtype=torch.int64, device=self.device
                )
            return torch.zeros(self.batch_size, dtype=torch.int64, device=self.device)

        if exact:
            lengths = torch.randint(
                max_len, max_len + 1, (self.batch_size,), device=self.device
            )
        else:
            lengths = torch.randint(
                0, max_len + 1, (self.batch_size,), device=self.device
            )

        action_ids_list = []

        for step in range(max_len):
            active = step < lengths
            if not active.any():
                break

            # do moves in batch
            moves = torch.randint(
                1, PUZZLE_SIZE, (self.batch_size,), device=self.device
            ).unsqueeze(1)
            flip_idx = torch.where(cols <= moves, moves - cols, cols)

            new_state = torch.gather(self.state, dim=-1, index=flip_idx)

            self.state = torch.where(active.unsqueeze(1), new_state, self.state)
            # self.mask is identity-indexed, so a flip leaves it unchanged.

            if return_action_ids:
                action_ids_list.append(moves.squeeze(1) - 1)

        if return_action_ids:
            action_ids_tensor = (
                torch.stack(action_ids_list, dim=0)
                if action_ids_list
                else torch.empty(
                    0, self.batch_size, dtype=torch.int64, device=self.device
                )
            )
            return lengths, action_ids_tensor
        return lengths

    def closed_piece_mask(self, piece_masks: torch.Tensor) -> torch.Tensor:
        """One pancake left over has only one slot, so it is already home.

        ``P(16,15) = 16!`` equals the number of reachable stacks, so the
        abstraction onto fifteen pancakes is injective. Two left over gives
        ``16!/2`` -- two stacks per abstract state -- and is not equivalent,
        since prefix reversals generate every permutation including a swap of
        the remaining pair.
        """
        piece_masks = piece_masks.to(self.device)
        unconstrained = (piece_masks == 0).sum(dim=-1, keepdim=True)
        return torch.where(
            unconstrained <= 1, torch.ones_like(piece_masks), piece_masks
        )

    def visible_elements(
        self, states: torch.Tensor, piece_masks: torch.Tensor
    ) -> torch.Tensor:
        """Positions holding a masked pancake, wherever that pancake has moved to."""
        return resolve_piece_mask(states, piece_masks).bool()

    def get_masked_states(
        self, states: torch.Tensor, piece_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Retrieves the one-hot encoded and masked states for neural network processing.

        Args:
            states (torch.Tensor): The current states.
            piece_mask (torch.Tensor): Identity-indexed mask over pancakes.

        Returns:
            torch.Tensor: The masked states ready for neural network evaluation.
        """
        one_hot = F.one_hot(states.long(), num_classes=self.num_classes).float()
        pos_mask = self.visible_elements(states, piece_mask)
        return one_hot * pos_mask.unsqueeze(-1).to(one_hot.dtype)

    def check_if_solved(
        self, states: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Checks whether the given states are solved according to the provided mask.

        Args:
            states (torch.Tensor): The states to check.
            mask (torch.Tensor | None): Identity-indexed mask over pancakes.
                A state counts as solved when every masked pancake is home.

        Returns:
            torch.Tensor: A boolean tensor indicating which states are solved.
        """
        target = self._solved_state.to(states.device)
        matches = states.eq(target)

        if mask is None:
            return matches.all(dim=-1)

        pos_mask = resolve_piece_mask(states, mask).bool()

        return (matches | ~pos_mask).all(dim=-1)

    def get_next_states(self) -> torch.Tensor:
        """
        Retrieves all possible next states from the current state.

        Returns:
            torch.Tensor: Tensor of next states for the batch.
        """
        return self.expand(self.state)

    def get_next_states_and_masks(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieves all possible next states and their corresponding masks.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: A tuple of (next_states, next_masks).
        """
        next_states = self.expand(self.state)
        # Identity-indexed, so every child carries the parent's mask unchanged.
        next_masks = self.mask.unsqueeze(1).expand(-1, self.num_actions, -1)

        return next_states, next_masks
