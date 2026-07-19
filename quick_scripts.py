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

    # 4. EXPAND to 3D instead of repeating (Zero extra memory!)
    # unsqueeze(0) makes it (1, M, N), expand makes it (B, M, N)
    indices_3d = indices_2d.unsqueeze(0).expand(B, M, N)

    # 5. Gather all batches instantly
    return torch.gather(states, dim=-1, index=indices_3d)


PUZZLE_SIZE = 16


def scramble(
    states: torch.Tensor,
    max_len: int,
    k_values: torch.Tensor | None = None,
    return_action_ids: bool = False,
) -> torch.Tensor:
    B, M, N = states.shape
    if k_values is not None:
        rand = torch.rand(self.batch_size, PUZZLE_SIZE, device=self.device)
        ranks = rand.argsort(dim=1).argsort(dim=1)
        self.mask = ranks >= (PUZZLE_SIZE - k_values.unsqueeze(1))


if __name__ == "__main__":
    _solved_state = torch.arange(16, device=torch.device("cuda"))
    batch_state = _solved_state.repeat(4, 1)
    print(batch_state)
    state = batch_state.unsqueeze(1).repeat(1, 16, 1)
    print(state.shape)
    print(tenflip(state)[-2])
