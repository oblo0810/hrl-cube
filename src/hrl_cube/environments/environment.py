import torch
from abc import ABC, abstractmethod


class Environment(ABC):
    def __init__(
        self,
        state_dim: int,
        num_pieces: int,
        num_classes: int,
        batch_size: int,
        device: torch.device,
        _solved_state: torch.Tensor,
        move_names: tuple[str],
        move_perms: list[torch.Tensor],
    ):
        """
        Initializes the base batched puzzle environment.

        Args:
            state_dim: The total number of elements in a single state representation.
            batch_size: The number of environment instances to run in parallel.
            device: The PyTorch device (CPU or CUDA) to use for tensor operations.
            _solved_state: A 1D tensor representing the canonical solved state.
            move_names: A tuple of string names for each valid move.
            move_perms: A list of 1D tensors, where each tensor is a permutation
                array representing the state transition for a specific move.
        """
        self.state_dim = state_dim
        self.num_pieces = num_pieces
        self.num_classes = num_classes
        self.batch_size = batch_size
        self.device = device
        self._solved_state = _solved_state.to(device)
        self.state = self._solved_state.repeat(batch_size, 1)
        self.mask = torch.ones(batch_size, state_dim, dtype=torch.bool, device=device)
        self.move_names = move_names
        self.move_perm = torch.stack(move_perms, dim=0).to(device)

    @abstractmethod
    def reset(self) -> torch.Tensor:
        """
        Resets all entries back to the solved state.

        Returns:
            torch.Tensor: The now reset state tensor.
        """
        pass

    @abstractmethod
    def set_mask(self, mask: torch.Tensor) -> torch.Tensor:
        """
        Manually assign a visibility mask for the current batch. The mask is moved to the environment device and converted to boolean

        Args:
            mask (torch.Tensor): A tensor of size [batch_size, state_dim]

        Returns:
            torch.Tensor: The mask.
        """
        pass

    @abstractmethod
    def apply_internal_mask(self, states: torch.Tensor, internal_mask: torch.Tensor) -> torch.Tensor:
        """
        Applies the internal environment mask directly to states.
        """
        pass

    @abstractmethod
    def scramble(
        self,
        max_len: int,
        k_values: torch.Tensor | None = None,
        return_action_ids: bool = False,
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
        pass

    @abstractmethod
    def get_next_states(self) -> torch.Tensor:
        """
        Retrieves all possible next states from the current state.

        Returns:
            torch.Tensor: Tensor of next states for the batch.
        """
        pass

    @abstractmethod
    def get_next_states_and_masks(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieves all possible next states and their corresponding masks.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: A tuple of (next_states, next_masks).
        """
        pass

    @abstractmethod
    def check_if_solved(self, states: torch.Tensor, piece_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Checks whether the given states are solved according to the provided mask.

        Args:
            states (torch.Tensor): The states to check.
            piece_mask (torch.Tensor): The piece mask to apply during the check.

        Returns:
            torch.Tensor: A boolean tensor indicating which states are solved.
        """
        pass

    @abstractmethod
    def expand(self, states: torch.Tensor) -> torch.Tensor:
        """
        Applies all possible moves to the given states.

        Args:
            states: Tensor of shape [B, state_dim]
            
        Returns:
            Tensor of shape [B, num_actions, state_dim]
        """
        pass

    @abstractmethod
    def get_masked_states(self, states: torch.Tensor, piece_mask: torch.Tensor) -> torch.Tensor:
        """
        Returns the one-hot encoded and masked states for the heuristic.
        """
        pass
