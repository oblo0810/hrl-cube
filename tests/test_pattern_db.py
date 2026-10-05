"""Tests for the pattern-database abstract key.

The key is the whole foundation of the PDB: if it loses information the table
overestimates, and if it keeps too much the table stops being a function of the
subgoal. The load-bearing test is ``test_key_is_a_homomorphism``.
"""

from collections import namedtuple
from math import comb, factorial

import pytest
import torch

from hrl_cube.environments import make_env
from hrl_cube.environments.cube2 import get_sticker_mask_from_piece_mask
from hrl_cube.heuristics.keys import HIDDEN, abstract_keys, masked_state
from hrl_cube.heuristics.pattern_db import (
    PDB,
    COMPLETE,
    PdbHeuristic,
    get_mask_from_index,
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

    out = masked_state(env, states, mask)
    visible = get_sticker_mask_from_piece_mask(states, mask.expand(64, -1)).bool()

    assert out.shape == states.shape
    assert torch.equal(out[visible], states[visible])
    assert torch.all(out[~visible] == HIDDEN)
    # Three stickers per piece stay visible, wherever those pieces have moved to.
    assert torch.all(visible.sum(dim=1) == 9)


def test_keys_are_bytes_of_state_width(device):
    env, states = sample(device, n=64)
    keys = abstract_keys(env, states, pmask(env, [0, 3]))

    assert len(keys) == 64
    assert all(isinstance(k, bytes) and len(k) == env.state_dim for k in keys)


def test_batched_and_shared_masks_agree(device):
    env, states = sample(device, n=256)

    shared = abstract_keys(env, states, pmask(env, [2, 5]))
    per_state = abstract_keys(env, states, pmask(env, [2, 5], n=256))

    assert shared == per_state


def test_rejects_unbatched_states(device):
    env, states = sample(device, n=4)

    with pytest.raises(ValueError):
        masked_state(env, states[0], pmask(env, [0]))


# -- the abstraction properties -----------------------------------------------


def test_key_ignores_pieces_outside_the_subgoal(device):
    """States sharing a key must genuinely differ off the subgoal."""
    env, states = sample(device)
    groups = group_by_key(abstract_keys(env, states, pmask(env, [0])))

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
    before = abstract_keys(env, states, mask)

    changed = 0
    for action in range(env.num_actions):
        after_states = states[:, env.move_perm[action]]
        after = abstract_keys(env, after_states, mask)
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
        groups = group_by_key(abstract_keys(env, states, mask))
        representatives = [g for g in groups.values() if len(g) > 1]
        assert representatives, f"no key collisions to check for {pieces}"

        for action in range(env.num_actions):
            successors = states[:, env.move_perm[action]]
            succ_keys = abstract_keys(env, successors, mask)
            for members in representatives:
                first = succ_keys[members[0]]
                assert all(succ_keys[i] == first for i in members[1:]), (
                    f"move {env.move_names[action]} split an abstract state for {pieces}"
                )


@pytest.mark.parametrize("pieces", [[0], [0, 3], [1, 4, 6]])
def test_key_resolution_matches_abstract_state_count(device, pieces):
    """The key must be exactly as fine as (slot, orientation) per subgoal piece."""
    env, states = sample(device)
    distinct = len(set(abstract_keys(env, states, pmask(env, pieces))))
    limit = abstract_size(len(pieces))

    assert distinct <= limit, "key is finer than the abstraction -- table would blow up"
    if len(pieces) == 1:
        # 8 slots x 3 twists, and 4000 samples is far past covering 24 of them.
        assert distinct == limit


def test_key_equals_solved_key_exactly_when_subgoal_is_solved(device):
    """Ties the key to the goal test, so a table lookup of 0 means solved."""
    env, states = sample(device)
    mask = pmask(env, [2, 5])

    solved_key = abstract_keys(env, env._solved_state.unsqueeze(0), mask)[0]
    at_goal = torch.tensor(
        [k == solved_key for k in abstract_keys(env, states, mask)], device=device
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
    pdb = PDB(env)
    pdb.search(max_mask_size=2)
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


# -- the sub-subgoal fallback table -------------------------------------------


def index_of(mask_bits):
    """Mask vector -> table index, with piece 0 in the most significant bit.

    Reimplemented from the convention rather than calling ``get_index_from_mask``
    so these tests do not check that function against itself.
    """
    width = len(mask_bits)
    return sum(int(bit) << (width - 1 - i) for i, bit in enumerate(mask_bits))


@pytest.fixture(scope="session")
def heuristic(built):
    """Reuses the already-built cap-2 tables; the precompute does no searching."""
    return PdbHeuristic(built.env, pdb=built.pdb)


def test_precompute_covers_exactly_the_subgoals_without_a_table(built, heuristic):
    """Subgoals at or below the cap have real tables and need no fallback."""
    cap = built.pdb.searched_mask_size
    needs_fallback = {
        i for i in range(2**built.env.mask_dim) if bin(i).count("1") > cap
    }

    assert set(heuristic.submask_indeces) == needs_fallback


def test_precomputed_submasks_are_the_cap_sized_subsets(built, heuristic):
    """``{T : T subset S, |T| == cap}`` for every uncovered subgoal S.

    Cap-sized exactly: a smaller subset is dominated by any cap-sized one that
    contains it, so including it could only cost lookups, never tighten the max.
    """
    cap = built.pdb.searched_mask_size
    candidates = [
        t for t in range(2**built.env.mask_dim) if bin(t).count("1") == cap
    ]

    for subgoal, submasks in heuristic.submask_indeces.items():
        expected = sorted(t for t in candidates if t & subgoal == t)
        assert sorted(index_of(m) for m in submasks) == expected, f"subgoal {subgoal}"
        assert len(submasks) == comb(bin(subgoal).count("1"), cap)


def test_every_submask_is_a_genuine_subset(built, heuristic):
    """The property the admissibility argument rests on.

    ``h_S = max over T of PDB_T`` is a lower bound only because every S-solved
    state is also T-solved, which requires T to be a subset of S.
    """
    cap = built.pdb.searched_mask_size

    for subgoal, submasks in heuristic.submask_indeces.items():
        for bits in submasks:
            t = index_of(bits)
            assert t & subgoal == t, f"{t} is not a subset of {subgoal}"
            assert bin(t).count("1") == cap
            assert built.pdb.databases[t].status == COMPLETE


@pytest.mark.parametrize("env_name", ["FifteenPuzzleBatch", "PancakePuzzleBatch"])
def test_precompute_scales_with_mask_dim(env_name):
    """A 16-piece puzzle has 65,536 subgoals, not 256."""
    env = make_env(env_name, batch_size=1, device=torch.device("cpu"))

    # Cap 1 so the build stays trivial: 17 single-piece tables, every one of
    # which is a handful of entries. Enough to make the fallback well defined
    # for all the rest.
    pdb = PDB(env)
    pdb.search(max_mask_size=1)
    heuristic = PdbHeuristic(env, pdb=pdb)

    covered = pdb.covered_indices()
    assert len(covered) == 1 + env.mask_dim
    assert set(heuristic.submask_indeces) == {
        i for i in range(2**env.mask_dim) if i not in covered
    }


def test_precompute_refuses_a_database_too_sparse_to_fall_back_on(device):
    """A cap recorded without the tables to match cannot answer anything.

    Silently producing an empty max would read as a heuristic of 0 everywhere:
    admissible, useless, and indistinguishable from a solved state.
    """
    env = make_env("Cube2x2Batch", batch_size=1, device=device)
    pdb = PDB(env)
    pdb.searched_mask_size = 2  # claimed, but nothing was ever built

    with pytest.raises(ValueError, match="too sparse"):
        PdbHeuristic(env, pdb=pdb)


# -- PdbHeuristic.__call__ ----------------------------------------------------


def test_call_is_exact_for_subgoals_that_have_a_table(built, heuristic):
    """Below the cap the fallback must not get in the way."""
    probe = make_env("Cube2x2Batch", batch_size=128, device=built.env.device)
    torch.manual_seed(0)
    probe.scramble(12)
    mask = pmask(built.env, [0, 3], n=128)

    assert torch.equal(heuristic(probe.state, mask), built.pdb.get(probe.state, mask))


def test_call_is_the_max_over_the_sub_subgoals(built, heuristic):
    """Above the cap, the value is exactly ``max over T of PDB_T``."""
    probe = make_env("Cube2x2Batch", batch_size=128, device=built.env.device)
    torch.manual_seed(1)
    probe.scramble(12)

    pieces = [0, 2, 4, 6, 7]
    mask = pmask(built.env, pieces, n=128)
    submasks = heuristic.submask_indeces[index_of(mask[0].tolist())]

    by_hand = torch.stack(
        [built.pdb.get(probe.state, t) for t in submasks]
    ).amax(dim=0)

    assert torch.equal(heuristic(probe.state, mask), by_hand)


def test_call_treats_rows_independently(built, heuristic):
    """A mixed batch must give every row what it would get on its own.

    The batch is regrouped by subgoal and flattened into one lookup, so a row
    landing in the wrong output slot is the failure mode worth pinning down.
    """
    probe = make_env("Cube2x2Batch", batch_size=60, device=built.env.device)
    torch.manual_seed(2)
    probe.scramble(12)

    subgoals = [(0, 3), (0, 2, 4, 6, 7), (1,), tuple(range(8)), ()]
    masks = torch.stack(
        [pmask(built.env, p, n=1)[0] for p in subgoals]
    ).repeat(12, 1)

    together = heuristic(probe.state, masks)
    alone = torch.cat(
        [heuristic(probe.state[i : i + 1], masks[i : i + 1]) for i in range(60)]
    )

    assert torch.equal(together, alone)


def test_call_accepts_a_shared_mask(built, heuristic):
    probe = make_env("Cube2x2Batch", batch_size=32, device=built.env.device)
    torch.manual_seed(3)
    probe.scramble(12)
    shared = pmask(built.env, [0, 2, 4, 6, 7], n=1)[0]

    assert torch.equal(
        heuristic(probe.state, shared), heuristic(probe.state, shared.expand(32, -1))
    )


def test_call_never_overestimates(built, heuristic):
    """Admissibility is the property the whole fallback rests on.

    Overestimating would cost A* its optimality guarantee, so this is checked
    against true distances rather than against the database.
    """
    probe = make_env("Cube2x2Batch", batch_size=8, device=built.env.device)
    torch.manual_seed(4)
    probe.scramble(4)
    full = torch.ones(built.env.mask_dim, device=built.env.device)

    bound = heuristic(probe.state, full)
    truth = torch.tensor(
        [float(brute_force_distance(built.env, s, full)) for s in probe.state]
    )

    assert (bound <= truth).all(), f"{bound.tolist()} exceeds {truth.tolist()}"
    assert truth.max() > 0, "scramble produced only solved states"


# -- persistence --------------------------------------------------------------


def built_tables(pdb):
    return {i: t for i, t in pdb.databases.items() if len(t)}


def test_save_load_round_trip(built, tmp_path):
    """Loaded tables hold the same keys and depths as the ones that were built."""
    path = tmp_path / "pdb.pt"
    built.pdb.save(path)
    back = PDB.load(path, env=built.env)

    original, restored = built_tables(built.pdb), built_tables(back)
    assert set(restored) == set(original)
    for index, table in original.items():
        # Compare the dicts themselves: PdbDict has no __eq__, so comparing the
        # wrappers would only compare identity.
        assert restored[index].database == table.database
        assert restored[index].status == table.status

    assert back.searched_mask_size == built.pdb.searched_mask_size
    assert back.built_for == built.pdb.built_for


def test_loaded_tables_answer_identically(built, tmp_path):
    """The point of persistence: a reload is interchangeable with a build."""
    path = tmp_path / "pdb.pt"
    built.pdb.save(path)
    back = PDB.load(path, env=built.env)

    probe = make_env("Cube2x2Batch", batch_size=128, device=built.env.device)
    torch.manual_seed(0)
    probe.scramble(12)

    covered = pmask(built.env, [0, 3], n=128)
    assert torch.equal(built.pdb.get(probe.state, covered), back.get(probe.state, covered))

    # And through the heuristic, so the fallback path is exercised too.
    full = torch.ones(128, built.env.mask_dim, device=built.env.device)
    from_build = PdbHeuristic(built.env, pdb=built.pdb)(probe.state, full)
    from_disk = PdbHeuristic(built.env, pdb=back)(probe.state, full)
    assert torch.equal(from_build, from_disk)


def test_load_refuses_a_mismatched_environment(built, tmp_path):
    """Cube tables read by a 15-puzzle would be silently meaningless."""
    path = tmp_path / "pdb.pt"
    built.pdb.save(path)
    other = make_env("FifteenPuzzleBatch", batch_size=1, device=built.env.device)

    with pytest.raises(ValueError):
        PDB.load(path, env=other)


def test_load_refuses_a_stale_format(built, tmp_path):
    """A layout change must fail loudly rather than be misread."""
    path = tmp_path / "pdb.pt"
    built.pdb.save(path)

    payload = torch.load(path, weights_only=False)
    payload["format"] = 0
    torch.save(payload, path)

    with pytest.raises(ValueError):
        PDB.load(path, built.env)
