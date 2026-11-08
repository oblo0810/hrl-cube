import torch
from abc import ABC, abstractmethod


class Environment(ABC):
    def __init__(
        self,
        state_dim: int,
        num_classes: int,
        batch_size: int,
        device: torch.device,
        _solved_state: torch.Tensor,
        move_names: tuple[str, ...],
        move_perms: list[torch.Tensor] | None = None,
        mask_dim: int | None = None,
        num_actions: int | None = None,
        num_pieces: int | None = None,
    ):
        """
        Initializes the base batched puzzle environment.

        Args:
            state_dim: The total number of elements in a single state representation.
            num_classes: The number of distinct values/classes each element in the state can take.
            batch_size: The number of environment instances to run in parallel.
            device: The PyTorch device (CPU or CUDA) to use for tensor operations.
            _solved_state: A 1D tensor representing the canonical solved state.
            move_names: A tuple of string names for each valid move.
            move_perms: A list of 1D tensors, where each tensor is a permutation
                array representing the state transition for a specific move.
            mask_dim: The dimension of the subgoal piece mask (defaults to num_pieces or state_dim).
            num_actions: The number of available actions (defaults to len(move_names)).
            num_pieces: Alias for mask_dim representing the number of pieces in the puzzle.
        """
        self.state_dim = state_dim
        self.num_classes = num_classes
        self.batch_size = batch_size
        self.device = device
        self._solved_state = _solved_state.to(device)
        self.state = self._solved_state.repeat(batch_size, 1)
        self.mask = torch.ones(batch_size, state_dim, dtype=torch.bool, device=device)
        self.move_names = move_names
        if move_perms and len(move_perms) > 0:
            self.move_perm = torch.stack(move_perms, dim=0).to(device)
        else:
            self.move_perm = torch.empty(0, device=device)
        self.mask_dim = (
            mask_dim
            if mask_dim is not None
            else (num_pieces if num_pieces is not None else state_dim)
        )
        self.num_pieces = self.mask_dim
        self.num_actions = num_actions if num_actions is not None else len(move_names)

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
    def apply_piece_mask(self, piece_mask: torch.Tensor) -> torch.Tensor:
        """
        Applies a piece-level mask to the environment.

        Args:
            piece_mask (torch.Tensor): A tensor indicating which pieces to mask.

        Returns:
            torch.Tensor: The resulting masked state.
        """
        pass

    @abstractmethod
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
            exact: Whether every puzzle should be scrambled exaclte ``max_len`` times.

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
    def check_if_solved(
        self, states: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Checks whether the given states are solved according to the provided mask.

        Args:
            states (torch.Tensor): The states to check.
            mask (torch.Tensor | None): The mask to apply during the check.

        Returns:
            torch.Tensor: A boolean tensor indicating which states are solved.
        """
        pass

    @abstractmethod
    def expand(self, states: torch.Tensor) -> torch.Tensor:
        """
        Expands the given states to all possible next states based on valid moves.

        Args:
            states (torch.Tensor): The current states to expand.

        Returns:
            torch.Tensor: A tensor containing all possible next states.
        """
        pass

    def closed_piece_mask(self, piece_masks: torch.Tensor) -> torch.Tensor:
        """Widen a subgoal to any pieces its placement already forces.

        Two subgoals with the same *goal set* have the same distance function,
        so the smaller one can be answered by the larger one's table. The
        classic case is a permutation puzzle with one piece left unconstrained:
        there is only one slot for it, so it is home whether or not the subgoal
        says so.

        Used by the pattern database to avoid storing a table whose contents are
        already implied -- on the 2x2 that is the eight 7-corner subgoals, 6.35
        of the 11.8 GB a complete database would otherwise need. It is domain
        knowledge, so it stays here and in the database; nothing in ``agents`` or
        the manager consults it.

        The default is the identity: claiming an equivalence that does not hold
        would silently answer with the wrong distance, so an environment must
        opt in and be able to prove it.

        Args:
            piece_masks (torch.Tensor): ``[..., mask_dim]`` identity-indexed mask.

        Returns:
            torch.Tensor: A mask with the same goal set, possibly naming more
            pieces.
        """
        return piece_masks

    def goal_states(self, piece_mask: torch.Tensor) -> torch.Tensor:
        """One reachable state for every masked goal state of a subgoal.

        A pattern database measures distance from these by breadth-first
        search, so every key that satisfies the subgoal has to be among them --
        one that is missing is stored at a positive depth and the table
        overestimates. Which states those are depends on what
        ``visible_elements`` shows beyond the subgoal's own pieces, so it is
        domain knowledge and belongs here alongside ``closed_piece_mask``.

        The default is the solved state alone. That is exact whenever the
        subgoal fixes every visible entry -- true on the cube and the pancakes,
        where only the masked pieces are visible -- and wrong as soon as
        something else stays visible, which is why the 15-puzzle overrides it.

        Args:
            piece_mask (torch.Tensor): ``[mask_dim]`` identity-indexed mask.

        Returns:
            torch.Tensor: ``[M, state_dim]`` states, each satisfying the
            subgoal, with pairwise distinct masked states.
        """
        return self._solved_state.unsqueeze(0)

    @abstractmethod
    def visible_elements(
        self, states: torch.Tensor, piece_masks: torch.Tensor
    ) -> torch.Tensor:
        """Which entries of the state belong to the subgoal.

        Position-indexed and *state-dependent*: an entry is visible when the
        piece currently occupying it is named by ``piece_masks``, so the subgoal
        follows its pieces as they move. That is what makes the result closed
        under moves, which is what both a masked network input and a pattern
        database key require -- a mask pinned to fixed positions would lose
        track of a piece the moment a move carried it elsewhere.

        Args:
            states (torch.Tensor): ``[..., state_dim]`` integer states.
            piece_masks (torch.Tensor): Identity-indexed mask over pieces,
                shaped ``[mask_dim]`` or broadcastable to ``states``.

        Returns:
            torch.Tensor: A boolean tensor shaped like ``states``.
        """
        pass

    @abstractmethod
    def get_masked_states(
        self, states: torch.Tensor, piece_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Retrieves the one-hot encoded and masked states for neural network processing.

        Args:
            states (torch.Tensor): The current states.
            piece_mask (torch.Tensor): The mask over pieces/stickers.

        Returns:
            torch.Tensor: The masked states ready for neural network evaluation.
        """
        pass
