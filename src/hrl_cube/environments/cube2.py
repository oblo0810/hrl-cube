import torch

from hrl_cube.environments.environment import Environment

# 2x2 facelet indexing uses 3x3 corner positions in URFDLB order.
_FACELETS_2X2_IN_3X3 = torch.tensor(
    [
        0,
        2,
        6,
        8,  # U face corners
        9,
        11,
        15,
        17,  # R face corners
        18,
        20,
        24,
        26,  # F face corners
        27,
        29,
        33,
        35,  # D face corners
        36,
        38,
        42,
        44,  # L face corners
        45,
        47,
        51,
        53,  # B face corners
    ],
    dtype=torch.int64,
)

_SOLVED_STATE = torch.tensor(
    [
        0,
        0,
        0,
        0,  # U (white)
        1,
        1,
        1,
        1,  # R (red)
        2,
        2,
        2,
        2,  # F (green)
        3,
        3,
        3,
        3,  # D (yellow)
        4,
        4,
        4,
        4,  # L (orange)
        5,
        5,
        5,
        5,  # B (blue)
    ],
    dtype=torch.int64,
)

_FACE_CYCLES_3X3 = {
    "U": [
        [2, 8, 6, 0],
        [5, 7, 3, 1],
        [20, 9, 53, 36],
        [19, 10, 52, 37],
        [18, 11, 51, 38],
    ],
    "D": [
        [29, 35, 33, 27],
        [28, 32, 34, 30],
        [24, 44, 45, 17],
        [25, 43, 46, 16],
        [26, 42, 47, 15],
    ],
    "F": [
        [18, 24, 26, 20],
        [19, 21, 25, 23],
        [17, 2, 36, 33],
        [14, 1, 39, 34],
        [11, 0, 42, 35],
    ],
    "B": [
        [51, 45, 47, 53],
        [52, 48, 46, 50],
        [9, 29, 44, 6],
        [12, 28, 41, 7],
        [15, 27, 38, 8],
    ],
    "L": [
        [36, 38, 44, 42],
        [37, 41, 43, 39],
        [33, 18, 6, 47],
        [30, 21, 3, 50],
        [27, 24, 0, 53],
    ],
    "R": [
        [17, 15, 9, 11],
        [16, 12, 10, 14],
        [45, 8, 20, 35],
        [48, 5, 23, 32],
        [51, 2, 26, 29],
    ],
}

_MOVE_NAMES = ("U", "U'", "D", "D'", "F", "F'", "B", "B'", "L", "L'", "R", "R'")


def _invert_perm(perm: torch.Tensor) -> torch.Tensor:
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel(), dtype=perm.dtype, device=perm.device)
    return inv


def _apply_cycles(mapping: torch.Tensor, cycles: list[list[int]]) -> torch.Tensor:
    temp = mapping.clone()
    for cycle in cycles:
        cycle_tensor = torch.tensor(cycle + [cycle[0]], dtype=torch.int64)
        mapping[cycle_tensor[:-1]] = temp[cycle_tensor[1:]]
    return mapping


def _build_3x3_move_perms() -> dict[str, torch.Tensor]:
    perms: dict[str, torch.Tensor] = {}
    identity = torch.arange(54, dtype=torch.int64)
    for face, cycles in _FACE_CYCLES_3X3.items():
        mapping = _apply_cycles(identity.clone(), cycles)
        perms[face] = mapping
        perms[f"{face}_INV"] = _invert_perm(mapping)
    return perms


def _build_2x2_move_perms() -> dict[str, torch.Tensor]:
    perms_3x3 = _build_3x3_move_perms()
    idx_map = {int(v): i for i, v in enumerate(_FACELETS_2X2_IN_3X3.tolist())}
    perms_2x2: dict[str, torch.Tensor] = {}
    for face in ("U", "D", "F", "B", "L", "R"):
        for key in (face, f"{face}_INV"):
            perm_3x3 = perms_3x3[key]
            perm_2x2 = torch.empty(24, dtype=torch.int64)
            for i, facelet in enumerate(_FACELETS_2X2_IN_3X3.tolist()):
                perm_2x2[i] = idx_map[int(perm_3x3[facelet].item())]
            perms_2x2[key] = perm_2x2
    return perms_2x2


_MOVE_PERMS_2X2 = _build_2x2_move_perms()

# 1. Pre-calculated mapping of 24 stickers to their 8 parent positions
STICKER_TO_POS = torch.tensor(
    [3, 2, 0, 1, 1, 2, 5, 6, 3, 2, 7, 6, 4, 5, 7, 6, 3, 0, 7, 4, 5, 4, 1, 0],
    dtype=torch.int64,
)

# 2. Pre-calculated mapping of 8 positions to their 3 stickers
POS_TO_STICKERS = torch.tensor(
    [
        [2, 17, 23],  # 0
        [3, 4, 22],  # 1
        [1, 5, 9],  # 2
        [0, 8, 16],  # 3
        [12, 19, 21],  # 4
        [6, 13, 20],  # 5
        [7, 11, 15],  # 6
        [10, 14, 18],  # 7
    ],
    dtype=torch.int64,
)

# 3. Mapping from color signature (sum of 2^color) to piece ID (0-7)
_SIGNATURE_TO_PIECE = torch.full((64,), -1, dtype=torch.int64)
_SIGNATURE_TO_PIECE[49] = 0
_SIGNATURE_TO_PIECE[35] = 1
_SIGNATURE_TO_PIECE[7] = 2
_SIGNATURE_TO_PIECE[21] = 3
_SIGNATURE_TO_PIECE[56] = 4
_SIGNATURE_TO_PIECE[42] = 5
_SIGNATURE_TO_PIECE[14] = 6
_SIGNATURE_TO_PIECE[28] = 7


def get_piece_ids_from_states(states: torch.Tensor) -> torch.Tensor:
    """
    Given a tensor of states [..., 24] with integer color IDs 0-5,
    returns the piece ID (0-7) currently at each of the 8 positions.
    Returns: [..., 8]
    """
    device = states.device
    pos_to_stickers = POS_TO_STICKERS.to(device)
    sig_to_piece = _SIGNATURE_TO_PIECE.to(device)

    pos_colors = states[..., pos_to_stickers]
    signatures = (1 << pos_colors).sum(dim=-1)
    return sig_to_piece[signatures]


def get_sticker_mask_from_piece_mask(
    states: torch.Tensor, piece_mask: torch.Tensor
) -> torch.Tensor:
    """
    Given states [batch, 24] and piece_mask [batch, 8] or [8],
    returns a sticker mask [batch, 24] indicating visibility.
    """
    device = states.device
    piece_mask = piece_mask.to(device)
    if piece_mask.dim() == 1:
        piece_mask = piece_mask.unsqueeze(0).expand(states.shape[0], -1)

    piece_ids = get_piece_ids_from_states(states)
    pos_visible = piece_mask.gather(-1, piece_ids)

    sticker_to_pos = STICKER_TO_POS.to(device)
    return pos_visible[..., sticker_to_pos]


def sample_visible_stickers(
    k_tensor: torch.Tensor, device: torch.device
) -> torch.Tensor:
    batch_size = k_tensor.shape[0]
    rand_ranks = torch.rand(batch_size, 8, device=device).argsort(dim=1)
    visible_positions = rand_ranks < k_tensor.unsqueeze(1)
    return visible_positions[:, STICKER_TO_POS.to(device)]


def apply_sticker_mask(
    states: torch.Tensor, sticker_mask: torch.Tensor
) -> torch.Tensor:
    return states * sticker_mask.unsqueeze(-1)


def mask_cube_states(states, k_tensor):
    """
    Masks the stickers based on the number of visible positions (k).
    states: [N, 24, 6] float tensor
    k_tensor: [N] int64 tensor (number of visible positions per cube)
    """
    sticker_mask = sample_visible_stickers(k_tensor, states.device)
    return apply_sticker_mask(states, sticker_mask)


class Cube2x2Batch(Environment):
    def __init__(self, batch_size: int, device: torch.device):
        """
        Initializes the batched 2x2 Rubik's Cube environment.

        Args:
            batch_size: The number of cubes to simulate in parallel.
            device: The PyTorch device (CPU or CUDA) to store tensors on.
        """
        move_perms = [
            _MOVE_PERMS_2X2["U"],
            _MOVE_PERMS_2X2["U_INV"],
            _MOVE_PERMS_2X2["D"],
            _MOVE_PERMS_2X2["D_INV"],
            _MOVE_PERMS_2X2["F"],
            _MOVE_PERMS_2X2["F_INV"],
            _MOVE_PERMS_2X2["B"],
            _MOVE_PERMS_2X2["B_INV"],
            _MOVE_PERMS_2X2["L"],
            _MOVE_PERMS_2X2["L_INV"],
            _MOVE_PERMS_2X2["R"],
            _MOVE_PERMS_2X2["R_INV"],
        ]
        super().__init__(
            state_dim=24,
            num_classes=6,
            batch_size=batch_size,
            device=device,
            _solved_state=_SOLVED_STATE,
            move_names=_MOVE_NAMES,
            move_perms=move_perms,
            mask_dim=8,
            num_actions=12,
        )

    def reset(self) -> torch.Tensor:
        self.state = self._solved_state.repeat(self.batch_size, 1)
        return self.state

    def set_mask(self, mask: torch.Tensor) -> torch.Tensor:
        """Manually assign a visibility mask for the current batch.

        The expected shape is [batch_size, 24]. The mask is moved to the
        environment device and converted to boolean.
        """
        mask_tensor: torch.Tensor = mask.to(self.device)
        if mask_tensor.shape != (self.batch_size, 24):
            raise ValueError(
                f"mask must have shape {(self.batch_size, 24)}, got {tuple(mask_tensor.shape)}"
            )
        self.mask = mask_tensor.bool()
        return self.mask

    def apply_piece_mask(self, piece_mask: torch.Tensor) -> torch.Tensor:
        """Apply a visibility mask based on the 8 pieces.

        piece_mask: [batch_size, 8] or [8] bool/int tensor indicating which pieces should be visible.
        Identifies where each piece currently is and updates self.mask accordingly.
        """
        self.mask = get_sticker_mask_from_piece_mask(self.state, piece_mask).bool()
        return self.mask

    def scramble(
        self,
        max_len: int,
        k_values: torch.Tensor | None = None,
        return_action_ids: bool = False,
        exact: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        self.reset()
        if k_values is None:
            k_tensor = torch.randint(1, 9, (self.batch_size,), device=self.device)
        else:
            k_tensor = k_values.to(self.device)
        self.mask = sample_visible_stickers(k_tensor, self.device)
        if max_len <= 0:
            return torch.zeros(self.batch_size, dtype=torch.int64, device=self.device)
        if exact:
            lengths = torch.randint(
                max_len, max_len + 1, (self.batch_size,), device=self.device
            )
        else:
            lengths = torch.randint(
                0, max_len + 1, (self.batch_size,), device=self.device
            )

        action_ids = torch.randint(
            0, self.move_perm.shape[0], (max_len, self.batch_size), device=self.device
        )
        for step in range(max_len):
            active = step < lengths
            if not torch.any(active):
                break
            perm = self.move_perm[action_ids[step]]
            new_state = self.state.gather(1, perm)
            new_mask = self.mask.gather(1, perm)
            self.state = torch.where(active.unsqueeze(1), new_state, self.state)
            self.mask = torch.where(active.unsqueeze(1), new_mask, self.mask)
        if return_action_ids:
            return lengths, action_ids
        return lengths

    def expand(self, states: torch.Tensor) -> torch.Tensor:
        """Expands the given states [batch, 24] to all possible next states based on valid moves -> [batch, 12, 24]."""
        perm = self.move_perm.unsqueeze(0).expand(states.shape[0], -1, -1)
        states_exp = states.unsqueeze(1).expand(-1, self.num_actions, -1)
        return torch.gather(states_exp, 2, perm)

    def closed_piece_mask(self, piece_masks: torch.Tensor) -> torch.Tensor:
        """Seven corners home forces the eighth, so that subgoal is the full one.

        Decisive rather than sampled: the abstraction onto seven corners has
        ``P(8,7) * 3**7 = 88,179,840`` states, exactly the number of reachable
        cubes, so it is injective -- its goal has a single preimage. Six corners
        leaves ``P(8,6) * 3**6``, six cubes per abstract state, and is not
        equivalent.
        """
        piece_masks = piece_masks.to(self.device)
        unconstrained = (piece_masks == 0).sum(dim=-1, keepdim=True)
        return torch.where(
            unconstrained <= 1, torch.ones_like(piece_masks), piece_masks
        )

    def visible_elements(
        self, states: torch.Tensor, piece_masks: torch.Tensor
    ) -> torch.Tensor:
        """Stickers belonging to the masked corners, wherever those corners are."""
        return get_sticker_mask_from_piece_mask(states, piece_masks).bool()

    def get_masked_states(
        self, states: torch.Tensor, piece_mask: torch.Tensor
    ) -> torch.Tensor:
        """Returns one-hot encoded and masked states for neural network processing -> [batch, 24, 6]."""
        sticker_mask = self.visible_elements(states, piece_mask)
        one_hot = torch.nn.functional.one_hot(
            states.long(), num_classes=self.num_classes
        ).float()
        return apply_sticker_mask(one_hot, sticker_mask)

    def get_next_states(self) -> torch.Tensor:
        return self.expand(self.state)

    def get_next_states_and_masks(self) -> tuple[torch.Tensor, torch.Tensor]:
        perm = self.move_perm.unsqueeze(0).expand(self.batch_size, -1, -1)
        state = self.state.unsqueeze(1).expand(-1, self.move_perm.shape[0], -1)
        mask = self.mask.unsqueeze(1).expand(-1, self.move_perm.shape[0], -1)
        next_states = torch.gather(state, 2, perm)
        next_masks = torch.gather(mask, 2, perm)
        return next_states, next_masks

    def check_if_solved(
        self, states: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return a boolean tensor indicating which states are solved.

        If `mask` is provided, masked stickers/pieces count as solved (i.e. they are
        ignored when checking correctness). `states` may have shape
        [batch, 24] or [batch, num_actions, 24]. `mask` should match either
        the sticker dimension ([..., 24]) or piece dimension ([..., 8]).
        """
        eq = states.eq(self._solved_state)

        if mask is None:
            return eq.all(dim=-1)

        mask = mask.to(eq.device)
        if mask.shape[-1] == self.mask_dim and self.mask_dim != self.state_dim:
            if states.dim() == 3 and mask.dim() == 2:
                mask_expanded = mask.unsqueeze(1).expand(-1, states.shape[1], -1)
                flat_states = states.reshape(-1, self.state_dim)
                flat_masks = mask_expanded.reshape(-1, self.mask_dim)
                mask = get_sticker_mask_from_piece_mask(
                    flat_states, flat_masks
                ).reshape(states.shape)
            elif states.dim() == 3 and mask.dim() == 3:
                flat_states = states.reshape(-1, self.state_dim)
                flat_masks = mask.reshape(-1, self.mask_dim)
                mask = get_sticker_mask_from_piece_mask(
                    flat_states, flat_masks
                ).reshape(states.shape)
            else:
                mask = get_sticker_mask_from_piece_mask(states, mask)

        if mask.dtype != torch.bool:
            mask = mask.bool()

        solved_sticker = eq | (~mask)
        return solved_sticker.all(dim=-1)
