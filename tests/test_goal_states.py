"""A table must be seeded with every masked goal state, not just the solved one.

The breadth-first search measures distance from its seeds, so a key that
satisfies the subgoal but is not seeded gets a positive depth and the table
overestimates. On the cube and the pancakes the subgoal fixes every visible
entry, so the solved state is the only seed needed. On the 15-puzzle the blank
is visible without being part of any subgoal, and every free cell it can sit on
is a separate masked goal state.

``test_goal_states_match_brute_force`` pins ``Environment.goal_states`` against
an exhaustive search, so the 15-puzzle's parity rule is checked rather than
trusted. The Bellman tests then check the finished tables from both builders
without reference to how they were made.
"""

import pytest
import torch

from hrl_cube.environments import make_env
from hrl_cube.heuristics.fingerprint_table import FingerprintTable
from hrl_cube.heuristics.keys import abstract_keys, make_multiplier
from hrl_cube.heuristics.pattern_db import PDB

ENV_NAMES = ["Cube2x2Batch", "FifteenPuzzleBatch", "PancakePuzzleBatch"]

# Small enough to enumerate by brute force on every puzzle. Each includes the
# piece whose home is next to the 15-puzzle's blank, and ``(0, 15)`` names the
# blank itself, which is visible whatever the mask says.
MASKS = [(), (15,), (3, 15), (0, 15), (1, 6)]


@pytest.fixture
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pmask(env, pieces):
    mask = torch.zeros(env.mask_dim, dtype=torch.long, device=env.device)
    mask[[p % env.mask_dim for p in pieces]] = 1
    return mask


def reachable_goal_keys(env, mask):
    """Every masked goal state reachable from solved, by exhaustive search."""
    frontier = env.reset()[:1]
    seen = set(abstract_keys(env, frontier, mask))
    goals = set()

    while frontier.shape[0]:
        solved = env.check_if_solved(frontier, mask.expand(frontier.shape[0], -1))
        goals.update(k for k, s in zip(abstract_keys(env, frontier, mask), solved.tolist()) if s)

        children = env.expand(frontier).flatten(0, 1)
        keep = []
        for row, key in enumerate(abstract_keys(env, children, mask)):
            if key not in seen:
                seen.add(key)
                keep.append(row)
        frontier = children[keep]

    return goals


def probe(env_name, device, mask, n=512):
    """Scrambled states plus every goal state, so both branches are exercised."""
    env = make_env(env_name, batch_size=n, device=device)
    torch.manual_seed(0)
    env.scramble(10)
    return torch.cat([env.state.clone(), env.goal_states(mask)])


def assert_bellman(env, table, states, mask):
    """``h`` is zero exactly on the goal and one more than its best child elsewhere.

    This holds for the true distance and, checked on enough states, for nothing
    else -- an overestimate on a goal state fails the first half outright.
    """
    masks = mask.expand(states.shape[0], -1)
    h = table(states, masks)
    solved = env.check_if_solved(states, masks)

    assert torch.equal(h == 0, solved), (
        f"{int(((h == 0) != solved).sum())} states where h == 0 disagrees with "
        "check_if_solved"
    )

    children = env.expand(states)
    child_h = table(
        children.flatten(0, 1), mask.expand(children.shape[0] * children.shape[1], -1)
    ).view(children.shape[0], children.shape[1])
    expected = torch.where(solved, 0.0, 1.0 + child_h.amin(dim=1))
    assert torch.equal(h, expected)


@pytest.mark.parametrize("pieces", MASKS)
@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_goal_states_match_brute_force(env_name, pieces, device):
    env = make_env(env_name, batch_size=1, device=device)
    mask = pmask(env, pieces)

    seeds = env.goal_states(mask)
    keys = abstract_keys(env, seeds, mask)

    assert len(set(keys)) == len(keys), "goal_states returned a duplicate key"
    assert set(keys) == reachable_goal_keys(env, mask)


@pytest.mark.parametrize("pieces", MASKS)
@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_goal_states_are_reachable_goals(env_name, pieces, device):
    env = make_env(env_name, batch_size=1, device=device)
    mask = pmask(env, pieces)
    seeds = env.goal_states(mask)

    assert bool(env.check_if_solved(seeds, mask.expand(seeds.shape[0], -1)).all())


@pytest.mark.parametrize(
    "hidden_tile, blank_cells",
    [
        # Tile 15 lives one step from the blank's home: swapping the two is an
        # odd permutation at odd distance, which is reachable.
        (15, [14, 15]),
        # Tile 11 lives two steps away: the swap is odd at even distance, and
        # with no second hidden tile to swap back, that state is unreachable.
        (11, [15]),
    ],
)
def test_fifteen_goal_states_with_one_hidden_tile(hidden_tile, blank_cells, device):
    """Too large to brute-force, so pinned by where the blank may sit."""
    env = make_env("FifteenPuzzleBatch", batch_size=1, device=device)
    mask = pmask(env, [t for t in range(1, 16) if t != hidden_tile])

    seeds = env.goal_states(mask)
    assert sorted(seeds.eq(0).int().argmax(dim=1).tolist()) == blank_cells


@pytest.mark.parametrize("pieces", MASKS)
@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_search_tables_are_exact(env_name, pieces, device):
    env = make_env(env_name, batch_size=1, device=device)
    mask = pmask(env, pieces)

    pdb = PDB(env)
    pdb.search(max_mask_size=len(set(p % env.mask_dim for p in pieces)))

    assert_bellman(env, pdb.get, probe(env_name, device, mask), mask)


@pytest.mark.parametrize("pieces", MASKS)
@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_fingerprint_tables_are_exact(env_name, pieces, device):
    env = make_env(env_name, batch_size=1, device=device)
    mask = pmask(env, pieces)
    table = FingerprintTable.build(
        env, mask, make_multiplier(env.state_dim, 7, device), progress=False
    )

    def lookup(states, masks):
        values, found = table.lookup(env, states, masks)
        assert bool(found.all()), "a reachable key is missing from the table"
        return values

    assert_bellman(env, lookup, probe(env_name, device, mask), mask)
