"""The pattern-database key contract, checked on every environment.

``keys.py`` is only environment-agnostic if ``Environment.visible_elements`` is
implemented consistently everywhere, and that is not something a type signature
can establish. The two tests that matter are the homomorphism and the goal
agreement: together they are the reason a table holds exact distances rather
than a bound, and they are what catches an environment whose mask is pinned to
positions rather than following its pieces.
"""

from types import SimpleNamespace

import pytest
import torch

from hrl_cube.environments import make_env
from hrl_cube.heuristics.keys import (
    HIDDEN,
    abstract_keys,
    fingerprints,
    make_multiplier,
    masked_state,
)

ENV_NAMES = ["Cube2x2Batch", "FifteenPuzzleBatch", "PancakePuzzleBatch"]
SEED = 20261005


@pytest.fixture
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sample(env_name, device, n=2000, scramble=14, seed=0):
    env = make_env(env_name, batch_size=n, device=device)
    torch.manual_seed(seed)
    env.scramble(scramble)
    return env, env.state.clone()


def subgoal_mask(env):
    """A small subgoal: coarse enough that random states collide heavily.

    Deliberately not piece 0. On the 15-puzzle that id is the blank, which is
    forced visible anyway -- a subgoal naming only it is indistinguishable from
    the empty subgoal, and every test below would pass vacuously.
    """
    mask = torch.zeros(env.mask_dim, device=env.device)
    mask[[1, 2]] = 1.0
    return mask


def assert_partition_is_informative(keys, n):
    """Guard against a vacuous test: the key must actually separate states."""
    distinct = len(set(keys))
    assert distinct > 1, "key collapsed every state into one group"
    assert distinct < n, "key separated every state; nothing to compare"


def group_by_key(keys):
    groups: dict[bytes, list[int]] = {}
    for i, key in enumerate(keys):
        groups.setdefault(key, []).append(i)
    return {k: v for k, v in groups.items() if len(v) > 1}


@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_key_is_a_homomorphism(env_name, device):
    """Same key in, same key out -- for every action.

    This is what lets a BFS run over concrete states while deduplicating by key,
    and what makes distance-to-subgoal a function of the key at all. An
    environment that masked fixed positions instead of following its pieces
    would fail here: a move would carry in a piece the key never tracked.
    """
    env, states = sample(env_name, device)
    mask = subgoal_mask(env)

    keys = abstract_keys(env, states, mask)
    assert_partition_is_informative(keys, len(states))
    groups = group_by_key(keys)
    assert groups, f"no key collisions to check on {env_name}"

    children = env.expand(states)
    for action in range(env.num_actions):
        successor_keys = abstract_keys(env, children[:, action], mask)
        for members in groups.values():
            first = successor_keys[members[0]]
            assert all(successor_keys[i] == first for i in members[1:]), (
                f"{env_name}: action {env.move_names[action]} split an abstract state"
            )


@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_states_sharing_a_key_agree_on_the_goal(env_name, device):
    """The key must be at least as fine as the goal test.

    Otherwise one table entry would cover both solved and unsolved states, and
    a stored distance of 0 would stop meaning "solved".
    """
    env, states = sample(env_name, device)
    mask = subgoal_mask(env)

    keys = abstract_keys(env, states, mask)
    assert_partition_is_informative(keys, len(states))

    solved = env.check_if_solved(states, mask)
    for members in group_by_key(keys).values():
        assert solved[members].all() or (~solved[members]).all()


@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_fingerprints_partition_exactly_like_byte_keys(env_name, device):
    """The int64 encoding must separate precisely what the byte encoding does.

    Fewer distinct fingerprints means a collision; more would mean the hash is
    reading something the key does not contain.
    """
    env, states = sample(env_name, device)
    mask = subgoal_mask(env)
    multiplier = make_multiplier(env.state_dim, SEED, device)

    byte_keys = abstract_keys(env, states, mask)
    assert_partition_is_informative(byte_keys, len(states))
    fps = fingerprints(env, states, mask, multiplier)

    assert fps.unique().numel() == len(set(byte_keys))

    # And the grouping agrees state by state, not just in count.
    by_byte = {k: i for i, k in enumerate(dict.fromkeys(byte_keys))}
    by_fp = {int(f): i for i, f in enumerate(dict.fromkeys(fps.tolist()))}
    assert [by_byte[k] for k in byte_keys] == [by_fp[int(f)] for f in fps.tolist()]


@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_hidden_sentinel_is_outside_the_value_range(env_name, device):
    """Hidden entries must not be confusable with real ones."""
    env = make_env(env_name, batch_size=1, device=device)
    assert HIDDEN >= env.num_classes


def test_masked_state_rejects_a_colliding_sentinel():
    """A future environment with a wider value range must fail loudly."""
    wide = SimpleNamespace(num_classes=HIDDEN + 1)

    with pytest.raises(ValueError, match="HIDDEN"):
        masked_state(wide, torch.zeros(2, 4, dtype=torch.long), torch.ones(4))


@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_multiplier_is_reproducible_and_sized_from_the_environment(env_name, device):
    """A table is unreadable without the exact multiplier that keyed it."""
    env = make_env(env_name, batch_size=1, device=device)

    first = make_multiplier(env.state_dim, SEED, device)
    again = make_multiplier(env.state_dim, SEED, device)

    assert first.shape == (env.state_dim,)
    assert first.dtype == torch.int64
    assert torch.equal(first, again)
    assert not torch.equal(first, make_multiplier(env.state_dim, SEED + 1, device))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_fingerprints_match_across_devices(env_name):
    """Build on one device, query on the other: the wraparound must agree."""
    env, states = sample(env_name, torch.device("cpu"), n=256)
    mask = subgoal_mask(env)

    on_cpu = fingerprints(env, states, mask, make_multiplier(env.state_dim, SEED))

    gpu = torch.device("cuda")
    env_gpu = make_env(env_name, batch_size=256, device=gpu)
    on_gpu = fingerprints(
        env_gpu,
        states.to(gpu),
        mask.to(gpu),
        make_multiplier(env.state_dim, SEED, gpu),
    )

    assert torch.equal(on_cpu, on_gpu.cpu())


@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_a_full_mask_hides_nothing(env_name, device):
    """Contract relied on by ``FingerprintTable.build``'s shortcut.

    With every piece in the subgoal there is nothing left to hide, so the key
    collapses to the state itself. The builder skips ``visible_elements``
    entirely on that basis -- on the cube it is several large int64
    intermediates per batch to compute a result known in advance.
    """
    env, states = sample(env_name, device, n=256)
    full = torch.ones(env.mask_dim, device=device)

    assert env.visible_elements(states, full).all()
    assert torch.equal(masked_state(env, states, full), states)


# -- subgoal closure ----------------------------------------------------------


@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_closure_preserves_the_goal_set(env_name, device):
    """The property the alias rests on: a wider mask must accept the same states.

    If a closure ever widened a subgoal whose goal set was genuinely larger, the
    database would answer it with the wrong distance and nothing would complain.
    """
    env, states = sample(env_name, device, n=20_000, scramble=30)

    for omit in range(env.mask_dim):
        mask = torch.ones(env.mask_dim, device=device)
        mask[omit] = 0.0
        closed = env.closed_piece_mask(mask)
        if torch.equal(closed, mask):
            continue  # no claim made for this subgoal
        assert torch.equal(
            env.check_if_solved(states, mask), env.check_if_solved(states, closed)
        ), f"{env_name}: closure of omit-{omit} changed the goal set"


def test_cube_closes_one_corner_but_not_two(device):
    """P(8,7)*3^7 equals the reachable count; P(8,6)*3^6 does not."""
    env = make_env("Cube2x2Batch", batch_size=1, device=device)

    one = torch.ones(env.mask_dim, device=device)
    one[2] = 0.0
    assert env.closed_piece_mask(one).all()

    two = torch.ones(env.mask_dim, device=device)
    two[[2, 5]] = 0.0
    assert torch.equal(env.closed_piece_mask(two), two)


def test_fifteen_claims_no_closure(device):
    """Deliberate: the condition is per-tile parity, not a count.

    Tiles 2, 4, 5, 7, 10, 12, 13 and 15 can swap with the blank reachably, so a
    uniform "omit one" rule would be wrong for eight of the fifteen.
    """
    env = make_env("FifteenPuzzleBatch", batch_size=1, device=device)

    for omit in range(env.mask_dim):
        mask = torch.ones(env.mask_dim, device=device)
        mask[omit] = 0.0
        assert torch.equal(env.closed_piece_mask(mask), mask)
