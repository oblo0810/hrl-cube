import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hrl_cube.environments.cube2 import (
    Cube2x2Batch,
    apply_sticker_mask,
    sample_visible_stickers,
)


def test_mask_scramble_consistency():
    device = torch.device("cpu")
    batch_size = 4
    max_len = 6
    env = Cube2x2Batch(batch_size=batch_size, device=device)
    k_values = torch.tensor([1, 2, 3, 4], device=device)
    seed = 1234

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        initial_mask = sample_visible_stickers(k_values, device)
        lengths = torch.randint(0, max_len + 1, (batch_size,), device=device)
        action_ids = torch.randint(
            0, env.move_perm.shape[0], (max_len, batch_size), device=device
        )
        expected_mask = initial_mask
        for step in range(max_len):
            active = step < lengths
            if not torch.any(active):
                break
            perm = env.move_perm[action_ids[step]]
            expected_mask = torch.where(
                active.unsqueeze(1),
                expected_mask.gather(1, perm),
                expected_mask,
            )

    torch.manual_seed(seed)
    env.scramble(max_len, k_values=k_values)
    assert torch.equal(env.mask, expected_mask)


def test_masked_neighbors_match_permuted_masked_state():
    device = torch.device("cpu")
    batch_size = 3
    max_len = 4
    env = Cube2x2Batch(batch_size=batch_size, device=device)
    k_values = torch.tensor([2, 4, 6], device=device)
    seed = 5678

    torch.manual_seed(seed)
    env.scramble(max_len, k_values=k_values)

    next_states, next_masks = env.get_next_states_and_masks()
    next_states_flat = next_states.view(-1, 24)
    next_masks_flat = next_masks.view(-1, 24)
    masked_next = apply_sticker_mask(
        F.one_hot(next_states_flat, num_classes=6).float(),
        next_masks_flat,
    ).view(batch_size, -1, 24, 6)

    current_one_hot = F.one_hot(env.state, num_classes=6).float()
    masked_current = apply_sticker_mask(current_one_hot, env.mask)

    perm = env.move_perm.unsqueeze(0).unsqueeze(-1)
    perm = perm.expand(batch_size, -1, -1, masked_current.shape[-1])
    masked_current_expanded = masked_current.unsqueeze(1).expand(
        batch_size, env.move_perm.shape[0], -1, -1
    )
    expected_masked_next = torch.gather(masked_current_expanded, 2, perm)

    assert torch.equal(masked_next, expected_masked_next)


def test_check_if_solved_detects_batched_solved_states():
    device = torch.device("cpu")
    env = Cube2x2Batch(batch_size=2, device=device)

    env.reset()
    solved_state = env.state[0]

    unsolved_state = solved_state.gather(0, env.move_perm[0])

    states = torch.stack([solved_state, unsolved_state], dim=0).unsqueeze(1)
    states = states.expand(-1, 4, -1)

    is_solved = env.check_if_solved(states)

    assert is_solved.shape == (2, 4)
    assert torch.all(is_solved[0])
    assert not torch.any(is_solved[1])


def test_set_mask_allows_manual_masking_for_model_input():
    device = torch.device("cpu")
    env = Cube2x2Batch(batch_size=1, device=device)

    env.reset()
    custom_mask = torch.tensor(
        [[
            True, False, True, False,
            True, True, False, False,
            True, True, True, False,
            False, True, True, False,
            True, False, True, True,
            False, True, False, True,
        ]],
        device=device,
    )

    env.set_mask(custom_mask)
    assert torch.equal(env.mask, custom_mask.bool())

    state_one_hot = F.one_hot(env.state, num_classes=6).float()
    masked_state = apply_sticker_mask(state_one_hot, env.mask)

    # Masked stickers should be all zeros in the one-hot representation
    assert torch.all(masked_state[0, ~env.mask[0]] == 0)

    # Visible stickers should be preserved exactly
    assert torch.equal(masked_state[0, env.mask[0]], state_one_hot[0, env.mask[0]])


