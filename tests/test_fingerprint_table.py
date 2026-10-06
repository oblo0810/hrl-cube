"""Tests for the sorted-fingerprint storage backend.

The backend trades an exact ``bytes`` key for an int64 hash, so the tests that
matter are the ones that pin down what makes that trade safe: a compacted table
must answer exactly what the dict it came from answered, a collision must be
refused rather than tolerated, and a miss must be reported rather than silently
returning the neighbour ``searchsorted`` lands on.
"""

import pytest
import torch

from hrl_cube.environments import make_env
from hrl_cube.heuristics.fingerprint_table import (
    FINGERPRINT_FORMAT_VERSION,
    FingerprintTable,
)
from hrl_cube.heuristics.keys import fingerprints, make_multiplier
from hrl_cube.heuristics.pattern_db import PDB

ENV_NAMES = ["Cube2x2Batch", "FifteenPuzzleBatch", "PancakePuzzleBatch"]
SEED = 4242


@pytest.fixture
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def small_pdb(env_name, device, max_mask_size=1):
    """A database small enough to build per test, on every environment.

    The default depth budget is generous because the real depths are not
    comparable across puzzles: a 2-piece cube subgoal finishes at 5, the same
    subgoal on the 15-puzzle needs 33.
    """
    env = make_env(env_name, batch_size=1, device=device)
    pdb = PDB(env)
    pdb.search(max_mask_size=max_mask_size)
    return env, pdb


def probe_states(env_name, device, n=256, seed=0):
    env = make_env(env_name, batch_size=n, device=device)
    torch.manual_seed(seed)
    env.scramble(12)
    return env.state.clone()


# -- the conversion is faithful ----------------------------------------------


@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_compacting_preserves_every_answer(env_name, device):
    """A compacted database must be indistinguishable from the dict one."""
    env, pdb = small_pdb(env_name, device)
    states = probe_states(env_name, device)
    mask = torch.zeros(env.mask_dim, device=device)
    mask[1] = 1.0

    before = pdb.get(states, mask)
    pdb.compact()
    assert pdb.fingerprint_tables, "nothing was compacted"
    assert torch.equal(pdb.get(states, mask), before)


@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_keys_recomputed_from_bytes_match_keys_from_states(env_name, device):
    """The conversion reads the stored key bytes rather than re-deriving them.

    That is only valid because a dict key *is* the masked state, cast to uint8.
    If the two ever drifted, every compacted lookup would miss.
    """
    env, pdb = small_pdb(env_name, device)
    states = probe_states(env_name, device)
    mask = torch.zeros(env.mask_dim, device=device)
    mask[1] = 1.0

    index = int((mask.long() * 2 ** torch.arange(env.mask_dim - 1, -1, -1, device=device)).sum())
    pdb.compact([index])
    table = pdb.fingerprint_tables[index]

    from_states = fingerprints(env, states, mask, table.multiplier)
    _, found = table.lookup(env, states, mask)

    assert found.all()
    assert torch.isin(from_states, table.fingerprints).all()


# -- the guarantees ----------------------------------------------------------


def test_duplicate_fingerprints_are_refused():
    """A collision must stop the build, not be averaged over."""
    multiplier = make_multiplier(4, SEED)
    with pytest.raises(ValueError, match="duplicate"):
        FingerprintTable(
            torch.tensor([7, 3, 7], dtype=torch.int64),
            torch.tensor([1, 2, 3], dtype=torch.uint8),
            multiplier,
        )


def test_unsorted_input_is_sorted_and_stays_paired(device):
    """Depths must follow their fingerprints through the sort."""
    multiplier = make_multiplier(4, SEED, device)
    table = FingerprintTable(
        torch.tensor([30, 10, 20], dtype=torch.int64, device=device),
        torch.tensor([3, 1, 2], dtype=torch.uint8, device=device),
        multiplier,
    )

    assert table.fingerprints.tolist() == [10, 20, 30]
    assert table.depths.tolist() == [1, 2, 3]


@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_a_missing_key_is_reported_not_guessed(env_name, device):
    """``searchsorted`` returns an insertion point; a miss must not read as a hit."""
    env, pdb = small_pdb(env_name, device)
    mask = torch.zeros(env.mask_dim, device=device)
    mask[1] = 1.0
    index = int((mask.long() * 2 ** torch.arange(env.mask_dim - 1, -1, -1, device=device)).sum())
    pdb.compact([index])
    table = pdb.fingerprint_tables[index]

    # Drop the first half of the table, then query keys that were in it.
    states = probe_states(env_name, device)
    kept = len(table) // 2
    pruned = FingerprintTable(
        table.fingerprints[kept:], table.depths[kept:], table.multiplier, presorted=True
    )

    _, found = pruned.lookup(env, states, mask)
    assert not found.all(), "pruning the table should have produced misses"

    # Whatever is still present must answer identically to the full table.
    full_values, _ = table.lookup(env, states, mask)
    pruned_values, found = pruned.lookup(env, states, mask)
    assert torch.equal(pruned_values[found], full_values[found])


def test_lookup_refuses_a_device_mismatch(device):
    if device.type != "cuda":
        pytest.skip("needs two devices")
    env, pdb = small_pdb("Cube2x2Batch", torch.device("cpu"))
    pdb.compact()
    index, table = next(iter(pdb.fingerprint_tables.items()))
    states = probe_states("Cube2x2Batch", device, n=8)

    with pytest.raises(ValueError, match="device"):
        table.lookup(env, states, torch.ones(env.mask_dim, device=device))


# -- persistence -------------------------------------------------------------


@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_save_load_round_trip(env_name, device, tmp_path):
    env, pdb = small_pdb(env_name, device)
    pdb.compact()
    index, table = next(iter(pdb.fingerprint_tables.items()))

    path = tmp_path / "table.pt"
    table.save(path)
    back = FingerprintTable.load(path, device=device)

    assert torch.equal(back.fingerprints, table.fingerprints)
    assert torch.equal(back.depths, table.depths)
    assert torch.equal(back.multiplier, table.multiplier)
    assert back.built_for == table.built_for
    assert back.status == table.status

    states = probe_states(env_name, device)
    mask = table.piece_mask
    assert torch.equal(back.lookup(env, states, mask)[0], table.lookup(env, states, mask)[0])


def test_load_refuses_a_stale_format(device, tmp_path):
    env, pdb = small_pdb("Cube2x2Batch", device)
    pdb.compact()
    path = tmp_path / "table.pt"
    next(iter(pdb.fingerprint_tables.values())).save(path)

    payload = torch.load(path, weights_only=False)
    payload["format"] = FINGERPRINT_FORMAT_VERSION + 1
    torch.save(payload, path)

    with pytest.raises(ValueError, match="format"):
        FingerprintTable.load(path)


def test_pdb_save_refuses_to_drop_compacted_tables(device, tmp_path):
    """Saving silently without them would lose the data."""
    env, pdb = small_pdb("Cube2x2Batch", device)
    pdb.compact()

    with pytest.raises(ValueError, match="compacted"):
        pdb.save(tmp_path / "pdb.pt")


# -- the tensor-space builder -------------------------------------------------


@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_build_reproduces_the_dict_builder(env_name, device):
    """The tensor BFS and the dict BFS must agree entry for entry.

    Stage one of trusting it at 88M: a disagreement here is far cheaper to find
    than one in a table too large to cross-check against anything.
    """
    env, pdb = small_pdb(env_name, device, max_mask_size=2)
    multiplier = make_multiplier(env.state_dim, SEED, device)

    mask = torch.zeros(env.mask_dim, device=device)
    mask[[0, 1]] = 1.0
    index = int((mask.long() * 2 ** torch.arange(env.mask_dim - 1, -1, -1, device=device)).sum())

    from_dict = FingerprintTable.from_dict_table(pdb.databases[index], multiplier)
    from_bfs = FingerprintTable.build(env, mask, multiplier, progress=False)

    assert torch.equal(from_bfs.fingerprints, from_dict.fingerprints)
    assert torch.equal(from_bfs.depths, from_dict.depths)


def test_build_is_independent_of_chunk_size(device):
    """Chunking must not change the result.

    A chunk is filtered against the depths already finished *and* against the
    sub-blocks earlier chunks of the same level produced. Without that second
    check the same new key returns from every chunk that can reach it: the
    answer stays correct but the level accumulator grows to a multiple of the
    level it holds, which is what exhausts memory at scale.
    """
    env = make_env("Cube2x2Batch", batch_size=1, device=device)
    multiplier = make_multiplier(env.state_dim, SEED, device)
    mask = torch.zeros(env.mask_dim, device=device)
    mask[[0, 1, 2]] = 1.0

    one_chunk = FingerprintTable.build(env, mask, multiplier, progress=False)
    many_chunks = FingerprintTable.build(
        env, mask, multiplier, chunk_size=64, progress=False
    )

    assert len(one_chunk) == 9072  # P(8,3) * 3**3
    assert torch.equal(many_chunks.fingerprints, one_chunk.fingerprints)
    assert torch.equal(many_chunks.depths, one_chunk.depths)


def test_build_refuses_to_stop_early(device):
    """A table truncated by the safety limit would be silently incomplete."""
    env = make_env("Cube2x2Batch", batch_size=1, device=device)
    multiplier = make_multiplier(env.state_dim, SEED, device)
    mask = torch.zeros(env.mask_dim, device=device)
    mask[[0, 1]] = 1.0  # needs depth 5

    with pytest.raises(RuntimeError, match="max_depth"):
        FingerprintTable.build(env, mask, multiplier, max_depth=3, progress=False)


def test_build_records_what_it_was_built_for(device):
    env = make_env("Cube2x2Batch", batch_size=1, device=device)
    multiplier = make_multiplier(env.state_dim, SEED, device)
    mask = torch.zeros(env.mask_dim, device=device)
    mask[0] = 1.0

    table = FingerprintTable.build(env, mask, multiplier, progress=False)

    assert table.built_for["env"] == "Cube2x2Batch"
    assert table.built_for["moves"] == list(env.move_names)
    assert torch.equal(table.piece_mask, mask)
    assert int(table.depths.min()) == 0, "the solved state must sit at depth 0"


def test_attaching_a_table_makes_its_subgoal_exact(device):
    """A table built separately must be used, not approximated.

    This is how the full ``|S| = 8`` table reaches the heuristic: it is far too
    large to build alongside the others, so it arrives as a file and is adopted.
    The fallback must then stop covering that subgoal.
    """
    from hrl_cube.heuristics.pattern_db import PdbHeuristic, get_index_from_mask

    env = make_env("Cube2x2Batch", batch_size=1, device=device)
    multiplier = make_multiplier(env.state_dim, SEED, device)

    pdb = PDB(env)
    pdb.search(max_mask_size=2)

    mask = torch.zeros(env.mask_dim, device=device)
    mask[[0, 1, 2]] = 1.0
    index = int(get_index_from_mask(mask))

    bounded = PdbHeuristic(env, pdb=pdb)
    assert bounded.needs_fallback(index), "a 3-piece subgoal should be bounded at cap 2"

    states = probe_states("Cube2x2Batch", device, n=256)
    bound = bounded(states, mask)

    assert pdb.attach(FingerprintTable.build(env, mask, multiplier, progress=False)) == index
    exact = PdbHeuristic(env, pdb=pdb)

    assert not exact.needs_fallback(index)
    values = exact(states, mask)
    assert (values >= bound).all(), "the table must never be below the bound it replaces"
    assert (values > bound).any(), "and should be strictly tighter somewhere"


def test_attach_refuses_a_table_from_another_environment(device):
    env = make_env("Cube2x2Batch", batch_size=1, device=device)
    other = make_env("PancakePuzzleBatch", batch_size=1, device=device)
    multiplier = make_multiplier(other.state_dim, SEED, device)

    mask = torch.zeros(other.mask_dim, device=device)
    mask[0] = 1.0
    table = FingerprintTable.build(other, mask, multiplier, progress=False)

    with pytest.raises(ValueError, match="built for"):
        PDB(env).attach(table)


# -- a database covering a whole puzzle ---------------------------------------


def test_build_all_covers_every_subgoal(device):
    """Every subgoal gets a table, so nothing is left to the fallback."""
    from hrl_cube.heuristics.pattern_db import PdbHeuristic

    env = make_env("Cube2x2Batch", batch_size=1, device=device)
    pdb = PDB(env)
    pdb.build_all(mask_sizes=range(3))

    assert set(pdb.covered_indices()) == {
        i for i in range(2**env.mask_dim) if bin(i).count("1") <= 2
    }
    assert not pdb.databases, "build_all should leave no dict tables behind"

    # Sizes above the cap still need the bound, so this one is not yet exact.
    heuristic = PdbHeuristic(env, pdb=pdb)
    assert not heuristic.is_exact

    # But everything it does cover answers from a table.
    mask = torch.zeros(env.mask_dim, device=device)
    mask[[0, 3]] = 1.0
    states = probe_states("Cube2x2Batch", device)
    assert not heuristic.needs_fallback(
        int((mask.long() * 2 ** torch.arange(env.mask_dim - 1, -1, -1, device=device)).sum())
    )
    assert heuristic(states, mask).shape == (states.shape[0],)


def test_build_all_matches_the_dict_builder(device):
    env = make_env("Cube2x2Batch", batch_size=1, device=device)

    reference = PDB(env)
    reference.search(max_mask_size=2)
    states = probe_states("Cube2x2Batch", device)
    mask = torch.zeros(env.mask_dim, device=device)
    mask[[1, 4]] = 1.0
    expected = reference.get(states, mask)

    built = PDB(env)
    built.build_all(mask_sizes=range(3))
    assert torch.equal(built.get(states, mask), expected)


def test_store_round_trip_and_resume(device, tmp_path):
    """A store reloads identically, and a second build reuses what is there."""
    env = make_env("Cube2x2Batch", batch_size=1, device=device)
    store = tmp_path / "store"

    pdb = PDB(env)
    pdb.build_all(mask_sizes=range(3), store=store)
    written = sorted(p.name for p in store.glob("subgoal_*.pt"))
    assert len(written) == 1 + 8 + 28
    assert (store / "manifest.json").exists()

    states = probe_states("Cube2x2Batch", device)
    mask = torch.zeros(env.mask_dim, device=device)
    mask[[2, 6]] = 1.0
    expected = pdb.get(states, mask)

    back = PDB.load_store(store, env)
    assert torch.equal(back.get(states, mask), expected)

    # Resuming must not rebuild, and must not change the answers.
    again = PDB(env)
    again.build_all(mask_sizes=range(3), store=store)
    assert torch.equal(again.get(states, mask), expected)
    assert sorted(p.name for p in store.glob("subgoal_*.pt")) == written


def test_load_store_can_take_a_subset(device, tmp_path):
    """A complete 2x2 store is 11.8 GB; an evaluation rarely needs all of it."""
    env = make_env("Cube2x2Batch", batch_size=1, device=device)
    store = tmp_path / "store"
    PDB(env).build_all(mask_sizes=range(2), store=store)

    partial = PDB.load_store(store, env, indices=[0, 128])
    assert set(partial.fingerprint_tables) == {0, 128}

    with pytest.raises(ValueError, match="does not hold"):
        PDB.load_store(store, env, indices=[255])


def test_load_store_refuses_another_environment(device, tmp_path):
    env = make_env("Cube2x2Batch", batch_size=1, device=device)
    store = tmp_path / "store"
    PDB(env).build_all(mask_sizes=range(2), store=store)

    other = make_env("PancakePuzzleBatch", batch_size=1, device=device)
    with pytest.raises(ValueError, match="holds tables for"):
        PDB.load_store(store, other)


def test_build_all_without_holding_uses_no_memory(device, tmp_path):
    """The path for an artifact larger than RAM: build, write, forget."""
    env = make_env("Cube2x2Batch", batch_size=1, device=device)
    store = tmp_path / "store"

    pdb = PDB(env)
    pdb.build_all(mask_sizes=range(2), store=store, hold=False)

    assert not pdb.fingerprint_tables
    assert len(list(store.glob("subgoal_*.pt"))) == 1 + env.mask_dim
    assert len(PDB.load_store(store, env).fingerprint_tables) == 1 + env.mask_dim


def test_closure_removes_a_subgoal_from_the_fallback(device):
    """A 7-corner subgoal is answered by the full table, not by a bound."""
    from hrl_cube.heuristics.pattern_db import PdbHeuristic, get_index_from_mask

    env = make_env("Cube2x2Batch", batch_size=1, device=device)
    multiplier = make_multiplier(env.state_dim, SEED, device)

    pdb = PDB(env)
    pdb.search(max_mask_size=1)
    full = torch.ones(env.mask_dim, device=device)
    pdb.attach(FingerprintTable.build(env, full, multiplier, progress=False))

    seven = full.clone()
    seven[3] = 0.0
    index = int(get_index_from_mask(seven))

    heuristic = PdbHeuristic(env, pdb=pdb)
    assert not heuristic.needs_fallback(index), "closure should make this exact"

    # And it must answer exactly what the full mask answers.
    states = probe_states("Cube2x2Batch", device)
    assert torch.equal(heuristic(states, seven), heuristic(states, full))


def test_build_all_skips_subgoals_its_closure_answers(device, tmp_path):
    """The eight 7-corner tables are 6.35 GB of distances already stored."""
    env = make_env("Cube2x2Batch", batch_size=1, device=device)
    store = tmp_path / "store"

    pdb = PDB(env)
    pdb.build_all(mask_sizes=range(2), store=store)

    # Size 1 and the empty subgoal, but on an 8-piece cube "omit 7" is not
    # reached at this cap -- so this checks the mechanism, not the saving.
    assert set(pdb.fingerprint_tables) == {
        i for i in range(2**env.mask_dim) if bin(i).count("1") <= 1
    }

    # At the full cap the eight 7-corner subgoals are skipped entirely.
    masks = torch.stack([
        torch.tensor([1.0] * env.mask_dim, device=device).index_fill_(
            0, torch.tensor([j], device=device), 0.0
        )
        for j in range(env.mask_dim)
    ])
    assert env.closed_piece_mask(masks).all(), "every 7-corner mask closes to full"
