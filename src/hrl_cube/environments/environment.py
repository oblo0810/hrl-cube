import torch


class Environment:
    def __init__(
        self,
        state_dim: int,
        batch_size: int,
        device: torch.device,
        _solved_state: torch.Tensor,
        move_names: tuple[str],
        move_perms: list[torch.Tensor],
    ):
        self.batch_size = batch_size
        self.device = device
        self._solved_state = _solved_state.to(device)
        self.state = self._solved_state.repeat(batch_size, 1)
        self.mask = torch.ones(batch_size, state_dim, dtype=torch.bool, device=device)
        self.move_names = move_names
        self.move_perms = torch.stack(move_perms, dim=0).to(device)
