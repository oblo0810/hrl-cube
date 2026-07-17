import torch


def tenflip(states: torch.Tensor):
    print(states.shape)
    print(states)
    states_flipped = states.flip(-1)
    mask = torch.tril(torch.ones(states.shape, dtype=torch.bool))
    states[mask] = states_flipped
    print(states)


if __name__ == "__main__":
    _solved_state = torch.arange(16, device=torch.device("cuda"))
    state = _solved_state.repeat(2, 1)
    tenflip(state)
