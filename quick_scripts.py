from functorch.dim import index
import torch

from hrl_cube.environments.pancake_puzzle import PUZZLE_SIZE


def tenflip(states: torch.Tensor) -> torch.Tensor:
    B, M, N = states.shape

    # 1. Create the 2D grid for a single batch
    rows = torch.arange(M, device=states.device).unsqueeze(1)
    cols = torch.arange(N, device=states.device).unsqueeze(0)

    # 2. Prevent out-of-bounds indices if M > N
    flip_ends = torch.clamp(rows, max=N - 1)

    # 3. Calculate the 2D indices (Shape: M, N)
    indices_2d = torch.where(cols <= flip_ends, flip_ends - cols, cols)
    print(indices_2d)

    # 4. EXPAND to 3D instead of repeating (Zero extra memory!)
    # unsqueeze(0) makes it (1, M, N), expand makes it (B, M, N)
    indices_3d = indices_2d.unsqueeze(0).expand(B, M, N)

    # 5. Gather all batches instantly
    return torch.gather(states, dim=-1, index=indices_3d)


def scramble(
    states: torch.Tensor,
    max_len: int,
    k_values: torch.Tensor | None = None,
    return_action_ids: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    B, N = states.shape
    device = torch.device("cuda")
    cols = torch.arange(N, device=states.device).unsqueeze(0)

    if k_values is not None:
        rand = torch.rand(B, PUZZLE_SIZE, device=states.device)
        ranks = rand.argsort(dim=1).argsort(dim=1)
        mask = ranks >= (PUZZLE_SIZE - k_values.unsqueeze(1))

    if max_len == 0:
        if return_action_ids:
            return torch.zeros(B, dtype=torch.int64, device=device), torch.empty(
                0, B, dtype=torch.int64, device=device
            )
        return torch.zeros(B, dtype=torch.int64, device=device)

    lengths = torch.randint(0, max_len + 1, (B,), device=device)

    action_ids_list = []
    for step in range(max_len):
        active = step < lengths
        if not active.any():
            break

        # do moves in batch
        moves = torch.randint(0, PUZZLE_SIZE, (B,), device=device).unsqueeze(1)
        flip_idx = torch.where(cols <= moves, moves - cols, cols)

        states = torch.gather(states, dim=-1, index=flip_idx)

        action_ids_list.append(moves)

    if return_action_ids:
        action_ids_tensor = (
            torch.stack(action_ids_list, dim=0)
            if action_ids_list
            else torch.empty(0, B, dtype=torch.int64, device=device)
        )
        return lengths, action_ids_tensor
    return lengths


if __name__ == "__main__":
    _solved_state = torch.arange(16, device=torch.device("cuda"))
    batch_state = _solved_state.repeat(4, 1)
    # print(batch_state)
    state = batch_state.unsqueeze(1).repeat(1, 16, 1)
    # print(state.shape)
    scramble(batch_state, 4, torch.tensor([3, 3, 3, 3], device=torch.device("cuda")))
    # print(tenflip(state))
