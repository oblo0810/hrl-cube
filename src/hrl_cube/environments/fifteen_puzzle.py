import torch
import torch.nn.functional as F
from hrl_cube.environments.environment import Environment

PUZZLE_SIZE = 16  # for 15 puzzle, since one piece is empty
GRID_SIZE = 4  # states are the 4x4 board flattened row-major


class FifteenPuzzleBatch(Environment):
    def __init__(self, batch_size: int, device: torch.device):
        """
        Initializes the batched 15-Puzzle Environment.
        """

        _state = torch.arange(start=1, end=PUZZLE_SIZE + 1, device=device)
        _state[-1] = 0  # for the empty piece
        self._solved_state = _state
        self._move_names = ("U", "D", "L", "R")

        # A move is named by the direction the blank travels, and shifts it by this
        # much in the flattened board. Unlike the cube and the pancakes, the moves
        # are not fixed permutations -- which cells swap depends on where the blank
        # currently is -- so ``move_perms`` stays empty and ``expand`` builds the
        # gather index per state instead.
        self._move_deltas = torch.tensor([-GRID_SIZE, GRID_SIZE, -1, 1], device=device)

        super().__init__(
            state_dim=PUZZLE_SIZE,
            num_classes=PUZZLE_SIZE,
            batch_size=batch_size,
            device=device,
            _solved_state=self._solved_state,
            move_names=self._move_names,
            move_perms=[],
            mask_dim=PUZZLE_SIZE,
            num_actions=len(self._move_names),
            num_pieces=PUZZLE_SIZE - 1,
        )

        # The mask is identity-indexed (``mask[t]`` means "tile t belongs to the
        # subgoal"), matching the pancake convention. Tile t is home exactly when
        # position ``_solved_state.index(t)`` holds it, and that is a fixed
        # bijection, so translating the mask to positions is a constant reindex
        # rather than a data-dependent gather -- see ``check_if_solved``.
        self._goal_not_blank = self._solved_state != 0  # drops the blank's goal
        self._blank_class = self._solved_state.new_zeros(PUZZLE_SIZE, dtype=torch.bool)
        self._blank_class[0] = True  # tile 0 stays visible whatever the mask says

    def reset(self) -> torch.Tensor:
        self.state = self._solved_state.repeat(self.batch_size, 1)
        self.mask = torch.ones(
            self.batch_size, PUZZLE_SIZE, dtype=torch.bool, device=self.device
        )
        return self.state

    def set_mask(self, mask: torch.Tensor) -> torch.Tensor:
        mask_tensor = mask.to(self.device)
        if mask_tensor.shape != (self.batch_size, self.mask_dim):
            raise ValueError(f"mask must have shape {(self.batch_size, self.mask_dim)}")
        self.mask = mask_tensor > 0.5
        return self.mask

    def apply_piece_mask(self, piece_mask: torch.Tensor) -> torch.Tensor:
        """Applies a piece-level mask to the environment and updates self.mask."""
        self.mask = piece_mask.to(self.device).bool()
        return self.mask

    def expand(self, states: torch.Tensor) -> torch.Tensor:
        """
        Apply all 4 moves (U, D, L, R) to each state.
        Note: moves that don't change the state are also allowed -- a direction
        that would take the blank off the board returns the state unchanged, so
        every state has exactly 4 children regardless of where the blank sits.
        Returns: [B, 4, 16]
        """
        blank = states.eq(0).to(torch.uint8).argmax(dim=1, keepdim=True)  # [B, 1]
        row, col = blank // GRID_SIZE, blank % GRID_SIZE

        legal = torch.cat(
            [row > 0, row < GRID_SIZE - 1, col > 0, col < GRID_SIZE - 1], dim=1
        )  # [B, 4]

        # Off-board directions target the blank itself, so the swap below collapses
        # into the identity -- that is what makes the no-op branch-free.
        target = torch.where(legal, blank + self._move_deltas, blank).unsqueeze(-1)
        blank = blank.unsqueeze(-1)  # [B, 1, 1], broadcasts across the 4 moves

        # Swapping two cells is just an identity gather with those two entries
        # traded, which keeps the whole expansion to a single gather.
        cols = torch.arange(PUZZLE_SIZE, device=states.device)
        index = torch.where(cols == blank, target, cols)
        index = torch.where(cols == target, blank, index)

        exp_states = states.unsqueeze(1).expand(-1, self.num_actions, -1)
        return torch.gather(exp_states, dim=-1, index=index)

    def scramble(
        self,
        max_len: int,
        k_values: torch.Tensor | None = None,
        return_action_ids: bool = False,
        exact: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Scrambles the environment batches by applying random valid moves.

        The walk only ever takes legal moves, so every scrambled board stays in
        the solvable half of the state space. Action ids are recorded for every
        step, including for entries that have already finished -- use ``lengths``
        to truncate.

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

        if max_len == 0:
            lengths = torch.zeros(
                self.batch_size, dtype=torch.int64, device=self.device
            )
            if return_action_ids:
                return lengths, torch.empty(
                    0, self.batch_size, dtype=torch.int64, device=self.device
                )
            return lengths

        if exact:
            lengths = torch.randint(
                max_len, max_len + 1, (self.batch_size,), device=self.device
            )
        else:
            lengths = torch.randint(
                0, max_len + 1, (self.batch_size,), device=self.device
            )

        cols = torch.arange(PUZZLE_SIZE, device=self.device)
        # Locate the blank once. Each move tells us exactly where it went, so the
        # loop below carries it forward instead of re-scanning the board.
        blank = self.state.eq(0).to(torch.uint8).argmax(dim=1, keepdim=True)

        action_ids_list = []

        for step in range(max_len):
            active = step < lengths
            if not active.any():
                break

            row, col = blank // GRID_SIZE, blank % GRID_SIZE
            legal = torch.cat(
                [row > 0, row < GRID_SIZE - 1, col > 0, col < GRID_SIZE - 1], dim=1
            )

            # Uniform over the legal directions only -- the blank always has at
            # least two, so the argmax never falls back on an illegal one.
            scores = torch.where(
                legal,
                torch.rand(self.batch_size, self.num_actions, device=self.device),
                -1.0,
            )
            action = scores.argmax(dim=1, keepdim=True)

            target = blank + self._move_deltas[action]
            # Finished entries stay put: target == blank makes the swap below the
            # identity, which is the same trick ``expand`` uses for off-board moves.
            target = torch.where(active.unsqueeze(1), target, blank)

            index = torch.where(cols == blank, target, cols)
            index = torch.where(cols == target, blank, index)
            self.state = self.state.gather(1, index)
            # self.mask is identity-indexed, so sliding tiles leaves it unchanged.
            blank = target

            if return_action_ids:
                action_ids_list.append(action.squeeze(1))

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
        """No equivalence is claimed here, and the obvious one would be wrong.

        ``check_if_solved`` pins *goal* positions, so omitting tile ``j`` leaves
        both ``home(j)`` and the blank's home unchecked. The state with those two
        swapped is reachable exactly when the blank's displacement is odd, which
        depends on where ``j`` belongs rather than on how many tiles are omitted:

            equivalent     tiles  1, 3, 6, 8, 9, 11, 14
            NOT equivalent tiles  2, 4, 5, 7, 10, 12, 13, 15

        Confirmed against the group invariant (permutation parity XOR blank
        displacement parity), not by sampling -- random scrambles only ever turn
        up the counterexamples within a move or two of solved, which is half of
        them, and would have made a uniform "omit one" rule look safe.

        Encoding the parity rule is possible; it is left out until something
        needs it, because a wrong equivalence returns wrong distances silently.
        """
        return piece_masks

    def goal_states(self, piece_mask: torch.Tensor) -> torch.Tensor:
        """The blank on every cell it can occupy while the subgoal holds.

        The blank is always visible but never part of a subgoal, so each cell
        not reserved for a masked tile is a separate masked goal state. Seeding
        a table with the solved state alone measures distance to "subgoal met
        *and* blank home", which is 1 rather than 0 one move away from solved.

        Each state is the solved board with the blank swapped onto its cell.
        That swap is one transposition, so the board is reachable exactly when
        the blank ends an odd number of steps from home (permutation parity
        equals blank displacement parity). At even distance a second swap
        between two hidden tiles restores the parity without changing the
        masked state; with fewer than two hidden tiles there is nothing to
        swap, and that cell is genuinely unreachable.
        """
        reserved = (
            piece_mask.to(self.device).bool().flatten()[self._solved_state]
            & self._goal_not_blank
        )
        blank_home = PUZZLE_SIZE - 1
        free = [cell for cell in range(PUZZLE_SIZE) if not reserved[cell]]

        states = []
        for cell in free:
            state = self._solved_state.clone()
            if cell != blank_home:
                state[blank_home], state[cell] = state[cell].clone(), 0

                row, col = divmod(cell, GRID_SIZE)
                if (abs(row - (GRID_SIZE - 1)) + abs(col - (GRID_SIZE - 1))) % 2 == 0:
                    # Hidden tiles are those on free cells other than the
                    # blank's -- the one moved to the blank's home included.
                    hidden = [c for c in free if c != cell]
                    if len(hidden) < 2:
                        continue
                    a, b = hidden[:2]
                    state[a], state[b] = state[b].clone(), state[a].clone()
            states.append(state)

        return torch.stack(states)

    def visible_elements(
        self, states: torch.Tensor, piece_masks: torch.Tensor
    ) -> torch.Tensor:
        """Positions holding a masked tile, wherever that tile has moved to.

        Note this is *not* the mask ``check_if_solved`` builds. That one is
        indexed by a tile's home position and is state-independent; the two
        agree on whether the subgoal is met, but only this one is closed under
        moves. A key built from the other would observe a fixed window of the
        board and lose track of any tile a move carried into it.

        The blank is always visible: its position is what decides which moves
        are legal, so an abstraction without it would not be closed either.
        """
        visible = piece_masks.to(states.device).bool() | self._blank_class

        # ``visible`` is indexed by tile id; line it up with ``states`` so the
        # gather below can translate it into board positions.
        if visible.dim() == 1:
            visible = visible.reshape((1,) * (states.dim() - 1) + (-1,))
        elif visible.dim() < states.dim():
            visible = visible.unsqueeze(1)
        visible = visible.expand(*states.shape[:-1], -1)

        return visible.gather(-1, states.long())

    def get_masked_states(
        self, states: torch.Tensor, piece_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Retrieves the one-hot encoded and masked states for neural network processing.

        Args:
            states (torch.Tensor): The current states.
            piece_mask (torch.Tensor): Identity-indexed mask over tiles.

        Returns:
            torch.Tensor: The masked states ready for neural network evaluation.
        """
        one_hot = F.one_hot(states.long(), num_classes=self.num_classes).float()

        # One nonzero per position row, so zeroing the row whose tile is hidden
        # is the same thing the old class-axis broadcast did -- but stated in the
        # position-indexed terms the rest of the codebase uses.
        pos_mask = self.visible_elements(states, piece_mask)
        return one_hot * pos_mask.unsqueeze(-1).to(one_hot.dtype)

    def check_if_solved(
        self, states: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Checks whether the given states are solved according to the provided mask.

        Args:
            states (torch.Tensor): The states to check.
            mask (torch.Tensor | None): Identity-indexed mask over tiles.
                A state counts as solved when every masked tile is home.

        Returns:
            torch.Tensor: A boolean tensor indicating which states are solved.
        """
        matches = states.eq(self._solved_state)

        if mask is None:
            return matches.all(dim=-1)

        # Identity -> position indexed. Tile ``_solved_state[j]`` is the one that
        # belongs at position j, so ``pos_mask[j] = mask[_solved_state[j]]`` is a
        # constant reindex, cheaper than gathering by the state itself. The blank
        # is excluded: with the other 15 tiles home it has nowhere else to be, so
        # requiring it adds nothing and would only make partial subgoals harder.
        pos_mask = mask.to(states.device)[..., self._solved_state].bool()
        pos_mask = pos_mask & self._goal_not_blank
        if states.dim() == 3 and pos_mask.dim() == 2:
            pos_mask = pos_mask.unsqueeze(1)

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
