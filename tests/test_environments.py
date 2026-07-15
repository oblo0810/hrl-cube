import pytest
import torch
from hrl_cube.environments import make_env, Environment, Cube2x2Batch, FifteenPuzzleBatch


@pytest.fixture
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_make_env_factory(device):
    cube = make_env("Cube2x2Batch", batch_size=4, device=device)
    assert isinstance(cube, Cube2x2Batch)
    assert isinstance(cube, Environment)

    puzzle = make_env("FifteenPuzzleBatch", batch_size=4, device=device)
    assert isinstance(puzzle, FifteenPuzzleBatch)
    assert isinstance(puzzle, Environment)

    with pytest.raises(ValueError):
        make_env("UnknownEnv", batch_size=4, device=device)


def test_cube2_properties_and_methods(device):
    cube = make_env("Cube2x2Batch", batch_size=4, device=device)
    assert cube.state_dim == 24
    assert cube.num_classes == 6
    assert cube.mask_dim == 8
    assert cube.num_actions == 12
    assert cube.num_pieces == 8

    # Test reset and expand
    state = cube.reset()
    assert state.shape == (4, 24)
    expanded = cube.expand(state)
    assert expanded.shape == (4, 12, 24)

    # Test get_masked_states
    piece_mask = torch.ones(4, 8, dtype=torch.bool, device=device)
    masked = cube.get_masked_states(state, piece_mask)
    assert masked.shape == (4, 24, 6)

    # Test check_if_solved with and without mask
    solved_no_mask = cube.check_if_solved(state)
    assert solved_no_mask.all()

    solved_with_mask = cube.check_if_solved(state, piece_mask)
    assert solved_with_mask.all()


def test_fifteen_puzzle_properties_and_methods(device):
    puzzle = make_env("FifteenPuzzleBatch", batch_size=4, device=device)
    assert puzzle.state_dim == 16
    assert puzzle.num_classes == 16
    assert puzzle.mask_dim == 16
    assert puzzle.num_actions == 4
    assert puzzle.num_pieces == 16

    # Test reset and expand
    state = puzzle.reset()
    assert state.shape == (4, 16)
    expanded = puzzle.expand(state)
    assert expanded.shape == (4, 4, 16)

    # Test get_masked_states
    piece_mask = torch.ones(4, 16, dtype=torch.bool, device=device)
    masked = puzzle.get_masked_states(state, piece_mask)
    assert masked.shape == (4, 16, 16)

    # Test check_if_solved with and without mask
    solved_no_mask = puzzle.check_if_solved(state)
    assert solved_no_mask.all()

    solved_with_mask = puzzle.check_if_solved(state, piece_mask)
    assert solved_with_mask.all()


def test_scramble_and_action_ids(device):
    cube = make_env("Cube2x2Batch", batch_size=2, device=device)
    lengths, actions = cube.scramble(max_len=3, return_action_ids=True)
    assert lengths.shape == (2,)
    assert actions.shape == (3, 2)

    puzzle = make_env("FifteenPuzzleBatch", batch_size=2, device=device)
    lengths_p, actions_p = puzzle.scramble(max_len=3, return_action_ids=True)
    assert lengths_p.shape == (2,)
    assert actions_p.shape == (3, 2)
