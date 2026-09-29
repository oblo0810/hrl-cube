"""Tests for the pattern-database abstract key.

The key is the whole foundation of the PDB: if it loses information the table
overestimates, and if it keeps too much the table stops being a function of the
subgoal. The load-bearing test is ``test_key_is_a_homomorphism``.
"""

from collections import namedtuple
from math import factorial

import pytest
import torch

from hrl_cube.environments import make_env
from hrl_cube.environments.cube2 import get_sticker_mask_from_piece_mask
from hrl_cube.heuristics.pattern_db import (
    HIDDEN,
    PDB,
    abstract_keys,
    get_mask_from_index,
    masked_state,
)


@pytest.fixture
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sample(device, n=4000, scramble=14, seed=0):
    env = make_env("Cube2x2Batch", batch_size=n, device=device)
    torch.manual_seed(seed)
    env.scramble(scramble)
    return env, env.state.clone()


def pmask(env, pieces, n=None):
    shape = (env.mask_dim,) if n is None else (n, env.mask_dim)
    mask = torch.zeros(shape, device=env.device)
    mask[..., list(pieces)] = 1.0
    return mask


def abstract_size(k, pieces=8, orientations=3):
    """``P(pieces, k) * orientations**k`` -- the exact number of abstract states."""
    return factorial(pieces) // factorial(pieces - k) * orientations**k


def group_by_key(keys):
    groups: dict[bytes, list[int]] = {}
    for i, key in enumerate(keys):
        groups.setdefault(key, []).append(i)
    return groups


# -- shape and content --------------------------------------------------------


def test_masked_state_matches_env_visibility(device):
    env, states = sample(device, n=64)
    mask = pmask(env, [1, 4, 6])

    out = masked_state(states, mask)
    visible = get_sticker_mask_from_piece_mask(states, mask.expand(64, -1)).bool()

    assert out.shape == states.shape
    assert torch.equal(out[visible], states[visible])
    assert torch.all(out[~visible] == HIDDEN)
    # Three stickers per piece stay visible, wherever those pieces have moved to.
    assert torch.all(visible.sum(dim=1) == 9)


def test_keys_are_bytes_of_state_width(device):
    env, states = sample(device, n=64)
    keys = abstract_keys(states, pmask(env, [0, 3]))

    assert len(keys) == 64
    assert all(isinstance(k, bytes) and len(k) == env.state_dim for k in keys)


def test_batched_and_shared_masks_agree(device):
    env, states = sample(device, n=256)

    shared = abstract_keys(states, pmask(env, [2, 5]))
    per_state = abstract_keys(states, pmask(env, [2, 5], n=256))

    assert shared == per_state


def test_rejects_unbatched_states(device):
    env, states = sample(device, n=4)

    with pytest.raises(ValueError):
        masked_state(states[0], pmask(env, [0]))


# -- the abstraction properties -----------------------------------------------


def test_key_ignores_pieces_outside_the_subgoal(device):
    """States sharing a key must genuinely differ off the subgoal."""
    env, states = sample(device)
    groups = group_by_key(abstract_keys(states, pmask(env, [0])))

    # scramble() draws random lengths, so a group can hold repeats of one state.
    # What matters is that some group holds two genuinely different cubes.
    distinct_pairs = 0
    for members in groups.values():
        for i in members[1:]:
            if not torch.equal(states[members[0]], states[i]):
                distinct_pairs += 1
                break
    assert distinct_pairs > 0, "expected distinct states to share a 1-piece key"


def test_key_separates_different_placements(device):
    """Moving a subgoal piece must change the key."""
    env, states = sample(device, n=256)
    mask = pmask(env, [0, 3])
    before = abstract_keys(states, mask)

    changed = 0
    for action in range(env.num_actions):
        after_states = states[:, env.move_perm[action]]
        after = abstract_keys(after_states, mask)
        assert not torch.equal(states, after_states)
        changed += sum(x != y for x, y in zip(before, after))
    assert changed > 0


def test_key_is_a_homomorphism(device):
    """Same key in, same key out -- for every move.

    This is what lets the BFS run over concrete states while deduplicating by
    key, and what makes distance-to-subgoal a function of the key at all.
    """
    env, states = sample(device)

    for pieces in ([0], [0, 3], [1, 4, 6]):
        mask = pmask(env, pieces)
        groups = group_by_key(abstract_keys(states, mask))
        representatives = [g for g in groups.values() if len(g) > 1]
        assert representatives, f"no key collisions to check for {pieces}"

        for action in range(env.num_actions):
            successors = states[:, env.move_perm[action]]
            succ_keys = abstract_keys(successors, mask)
            for members in representatives:
                first = succ_keys[members[0]]
                assert all(succ_keys[i] == first for i in members[1:]), (
                    f"move {env.move_names[action]} split an abstract state for {pieces}"
                )


@pytest.mark.parametrize("pieces", [[0], [0, 3], [1, 4, 6]])
def test_key_resolution_matches_abstract_state_count(device, pieces):
    """The key must be exactly as fine as (slot, orientation) per subgoal piece."""
    env, states = sample(device)
    distinct = len(set(abstract_keys(states, pmask(env, pieces))))
    limit = abstract_size(len(pieces))

    assert distinct <= limit, "key is finer than the abstraction -- table would blow up"
    if len(pieces) == 1:
        # 8 slots x 3 twists, and 4000 samples is far past covering 24 of them.
        assert distinct == limit


def test_key_equals_solved_key_exactly_when_subgoal_is_solved(device):
    """Ties the key to the goal test, so a table lookup of 0 means solved."""
    env, states = sample(device)
    mask = pmask(env, [2, 5])

    solved_key = abstract_keys(env._solved_state.unsqueeze(0), mask)[0]
    at_goal = torch.tensor(
        [k == solved_key for k in abstract_keys(states, mask)], device=device
    )

    assert torch.equal(at_goal, env.check_if_solved(states, mask))
    assert at_goal.any() and not at_goal.all()


# -- the pattern database itself ----------------------------------------------


Built = namedtuple("Built", "env pdb")


@pytest.fixture(scope="session")
def built():
    """One real ``PDB.search``, capped at two-piece subgoals so it stays fast.

    Those tables run to exhaustion well inside the ``max_depth`` safety limit
    (a 2-piece subgoal is at most 5 moves deep), so they are *complete* -- which
    is what makes the exact entry counts below meaningful. CPU rather than the
    ``device`` fixture: this is session-scoped, and the device-specific paths
    are already covered by the key tests above.
    """
    env = make_env("Cube2x2Batch", batch_size=1, device=torch.device("cpu"))
    pdb = PDB()
    pdb.search(env, max_mask_size=2)
    return Built(env, pdb)


def subgoal_indices(mask_dim, k):
    """Every table index whose mask selects exactly ``k`` pieces."""
    return [i for i in range(2**mask_dim) if bin(i).count("1") == k]


def mask_for(env, index):
    return get_mask_from_index(
        torch.tensor([index], device=env.device), mask_dim=env.mask_dim
    ).flatten()


def brute_force_distance(env, state, mask, limit=8):
    """Plain BFS from ``state`` until the subgoal is satisfied.

    Deliberately independent of the pattern database: no keys, no abstraction,
    just states and ``check_if_solved``.
    """
    if env.check_if_solved(state.unsqueeze(0), mask).item():
        return 0

    frontier, seen = state.unsqueeze(0), {tuple(state.tolist())}
    for depth in range(1, limit + 1):
        children = env.expand(frontier).flatten(0, 1)
        if env.check_if_solved(children, mask).any().item():
            return depth
        fresh = []
        for i, row in enumerate(children.tolist()):
            key = tuple(row)
            if key not in seen:
                seen.add(key)
                fresh.append(i)
        frontier = children[fresh]

    raise AssertionError(f"no solution within {limit} moves")


@pytest.mark.parametrize("k", [0, 1, 2])
def test_tables_hold_the_whole_abstract_space(built, k):
    """``P(8,k)*3**k`` entries exactly -- the check that catches key and dedupe bugs.

    Short means children are being dropped; over means the key is leaking
    information about pieces outside the subgoal.
    """
    expected = abstract_size(k)
    for index in subgoal_indices(built.env.mask_dim, k):
        assert len(built.pdb.databases[index]) == expected, f"subgoal index {index}"


def test_solved_state_sits_at_depth_zero(built):
    """``h == 0`` must mean "solved", or greedy descent can never terminate.

    Moves that touch no subgoal piece regenerate the goal key at depth 1, so
    without an explicit seed it lands in the table as 1.
    """
    solved = built.env.reset()

    for k in (0, 1, 2):
        for index in subgoal_indices(built.env.mask_dim, k):
            mask = mask_for(built.env, index)
            assert built.pdb.get(solved, mask).item() == 0.0
            assert min(built.pdb.databases[index].database.values()) == 0.0


@pytest.mark.parametrize("index", [129, 36])  # pieces {0,7} and {2,5}
def test_lookups_match_brute_force_bfs(built, index):
    """Stored distances equal true distances -- these are exact values, not bounds.

    This is the only check that catches a table built from the wrong origin: if
    the frontier is not reset per subgoal, every table still fills to the right
    size while measuring distance to the wrong target.
    """
    mask = mask_for(built.env, index)

    probe = make_env("Cube2x2Batch", batch_size=6, device=built.env.device)
    torch.manual_seed(index)
    probe.scramble(8)

    looked_up = built.pdb.get(probe.state, mask)
    truth = torch.tensor(
        [float(brute_force_distance(built.env, s, mask)) for s in probe.state]
    )

    assert torch.equal(looked_up, truth), f"{looked_up.tolist()} != {truth.tolist()}"
    assert truth.max() > 0, "scramble produced only already-solved states"
