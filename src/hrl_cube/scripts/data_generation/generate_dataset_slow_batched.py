PIECE_MAP = {
    0: [0, 16, 21],
    1: [1, 5, 20],
    2: [3, 4, 9],
    3: [2, 8, 17],
    4: [14, 18, 23],
    5: [7, 15, 22],
    6: [6, 11, 13],
    7: [10, 12, 19],
}

# Sorted once to avoid repeating work inside loops
AVAILABLE_PIECES = sorted(PIECE_MAP.keys())

# Solved cube stickers for mapping colors to piece ids
SOLVED_CUBE_ARRAY = rc.Cube2x2().to_sticker_array()


def _build_color_to_piece_map(
    solved_state: torch.Tensor, piece_map: dict[int, list[int]]
) -> dict[tuple[int, int, int], int]:
    color_to_piece: dict[tuple[int, int, int], int] = {}
    for piece_idx, sticker_idxs in piece_map.items():
        colors = tuple(sorted(int(solved_state[idx]) for idx in sticker_idxs))
        color_to_piece[colors] = piece_idx
    return color_to_piece


def expand_and_mask_states(
    states: torch.Tensor,
    mask_size: int | torch.Tensor | None = None,
    piece_map: dict[int, list[int]] = PIECE_MAP,
    solved_state: torch.Tensor | None = None,
    one_hot_depth: int = 6,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Expand 24-sticker states to 48 (current + goal) and apply piece masks.

    Args:
        states: Tensor shaped (..., 24) of sticker ids or (..., 24, one_hot_depth).
        mask_size: Number of pieces to mask. If None, choose randomly per sample.
        piece_map: Mapping from piece index to sticker indices.
        solved_state: Solved cube sticker ids, shape (24,). Uses default if None.
        one_hot_depth: Depth of one-hot encoding.
        device: Optional device to move output to.

    Returns:
        Tensor shaped (..., 48, one_hot_depth) with masks applied.
    """
    single_example = False
    if states.dim() >= 2 and states.size(-1) == one_hot_depth:
        if states.dim() == 2 and states.size(0) == 24:
            single_example = True
        states_idx = states.argmax(dim=-1)
    else:
        if states.dim() == 1 and states.numel() == 24:
            single_example = True
        states_idx = states

    if states_idx.dim() == 1 and states_idx.numel() == 24:
        states_idx = states_idx.unsqueeze(0)

    if states_idx.dim() < 2 or states_idx.size(-1) != 24:
        raise ValueError("states must have shape (..., 24) or (..., 24, one_hot_depth)")

    leading_shape = states_idx.shape[:-1]
    flat_states = states_idx.reshape(-1, 24).to("cpu")
    n_samples = flat_states.size(0)

    if solved_state is None:
        solved_state = torch.tensor(SOLVED_CUBE_ARRAY, dtype=flat_states.dtype)

    solved_state = solved_state.to("cpu")
    color_to_piece = _build_color_to_piece_map(solved_state, piece_map)

    if mask_size is None:
        mask_sizes = torch.randint(
            low=1, high=len(AVAILABLE_PIECES) + 1, size=(n_samples,)
        )
    elif isinstance(mask_size, int):
        clamped = max(0, min(mask_size, len(AVAILABLE_PIECES)))
        mask_sizes = torch.full((n_samples,), fill_value=clamped, dtype=torch.int64)
    else:
        mask_sizes = mask_size.to("cpu").to(torch.int64)
        if mask_sizes.numel() != n_samples:
            raise ValueError("mask_size tensor must have one entry per sample")

    bool_mask = torch.zeros(n_samples, 48, dtype=torch.bool)

    for i in range(n_samples):
        state = flat_states[i].tolist()
        piece_at_pos: dict[int, int] = {}
        for pos in AVAILABLE_PIECES:
            colors = tuple(sorted(state[idx] for idx in piece_map[pos]))
            piece_at_pos[pos] = color_to_piece[colors]

        ms = int(mask_sizes[i].item())
        if ms > 0:
            selected_positions = random.sample(AVAILABLE_PIECES, ms)
            for pos in selected_positions:
                for idx in piece_map[pos]:
                    bool_mask[i, idx] = True

                goal_piece = piece_at_pos[pos]
                for idx in piece_map[goal_piece]:
                    bool_mask[i, idx + 24] = True

    combined = torch.cat(
        [flat_states, solved_state.unsqueeze(0).expand(n_samples, -1)], dim=1
    )
    combined_one_hot = F.one_hot(combined, num_classes=one_hot_depth)
    masked = combined_one_hot * bool_mask.unsqueeze(-1)

    if device is None and isinstance(states, torch.Tensor):
        device = states.device
    if device is not None:
        masked = masked.to(device)

    if single_example:
        return masked.reshape(48, one_hot_depth)

    return masked.reshape(*leading_shape, 48, one_hot_depth)


def precompute_masks(piece_map=PIECE_MAP, mask_size=24):
    """Precomputes the masks used to create the goal state.

    Args:
        piece_map (dict, optional): Mapping of piece index to sticker index. Defaults to PIECE_MAP.
        mask_size (int, optional): Number of pieces in the final mask. Defaults to 24.

    Returns:
        list[list[torch.tensor]: A list of all possible masks for a given piece map and mask size.
    """
    masks = []
    for r in range(len(piece_map) + 1):
        for mask_idxs in combinations(range(len(piece_map.keys())), r):
            mask = torch.zeros(mask_size, dtype=torch.bool)
            for piece in mask_idxs:
                for idx in piece_map[piece]:
                    mask[idx] = True
            masks.append(mask)
    return masks
