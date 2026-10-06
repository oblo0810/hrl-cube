"""The HRL solver must not consult domain knowledge.

``Environment.closed_piece_mask`` encodes a fact about the puzzle -- that some
subgoals force others -- and the pattern database is allowed to use it. The
learned worker and the manager are not: the thesis claim is that they solve
without it, and a stray call would quietly undermine that.

These tests make the claim mechanical rather than a convention: the method is
replaced with one that raises, and the HRL path is run end to end.
"""

import pytest
import torch

from hrl_cube.agents import HeuristicAgent
from hrl_cube.environments import make_env
from hrl_cube.environments.cube2 import Cube2x2Batch
from hrl_cube.heuristics.base import ZeroHeuristic
from hrl_cube.heuristics.keys import make_multiplier
from hrl_cube.heuristics.pattern_db import PDB, PdbHeuristic


@pytest.fixture
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def forbidden(monkeypatch):
    """Make any use of the puzzle-specific equivalence an error."""

    def explode(self, piece_masks):
        raise AssertionError("closed_piece_mask is domain knowledge; not here")

    monkeypatch.setattr(Cube2x2Batch, "closed_piece_mask", explode)


def scrambled(env, n=16, seed=0):
    probe = make_env("Cube2x2Batch", batch_size=n, device=env.device)
    torch.manual_seed(seed)
    probe.scramble(10)
    return probe.state


def test_optional_by_default(device):
    """An environment opts in; the base class claims nothing.

    A wrong equivalence returns wrong distances silently, so the default has to
    be the one that cannot be wrong.
    """
    from hrl_cube.environments.environment import Environment

    assert "closed_piece_mask" not in Environment.__abstractmethods__

    fifteen = make_env("FifteenPuzzleBatch", batch_size=1, device=device)
    mask = torch.ones(fifteen.mask_dim, device=device)
    mask[7] = 0.0
    assert torch.equal(fifteen.closed_piece_mask(mask), mask), "declines, correctly"


def test_search_agent_never_consults_it(device, forbidden):
    """A worker search, the whole HRL inner loop, with it booby-trapped."""
    env = make_env("Cube2x2Batch", batch_size=1, device=device)
    agent = HeuristicAgent(env, heuristic=ZeroHeuristic(), max_expansions=2_000)

    states = scrambled(env, n=4)
    mask = torch.zeros(env.mask_dim, device=device)
    mask[[0, 3]] = 1.0

    for i in range(states.shape[0]):
        agent.search(states[i], mask)

    counts, solved, _ = agent.greedy_solve_batch(states, mask.expand(4, -1), max_steps=6)
    assert counts.shape == (4,)


def test_environment_mechanics_never_consult_it(device, forbidden):
    """Scramble, expand and the goal test are shared by every solver."""
    env = make_env("Cube2x2Batch", batch_size=8, device=device)
    env.scramble(8)
    mask = torch.zeros(8, env.mask_dim, device=device)
    mask[:, [1, 2]] = 1.0

    env.expand(env.state)
    env.check_if_solved(env.state, mask)
    env.get_masked_states(env.state, mask)
    env.get_next_states_and_masks()


def test_the_pattern_database_does_consult_it(device):
    """The other half: without this the tests above would pass vacuously."""
    env = make_env("Cube2x2Batch", batch_size=1, device=device)
    pdb = PDB(env)
    pdb.search(max_mask_size=1)

    calls = []
    original = Cube2x2Batch.closed_piece_mask

    def record(self, piece_masks):
        calls.append(piece_masks)
        return original(self, piece_masks)

    Cube2x2Batch.closed_piece_mask = record
    try:
        PdbHeuristic(env, pdb=pdb)
        covered = torch.zeros(env.mask_dim, device=device)
        covered[0] = 1.0
        pdb.get(scrambled(env, n=4), covered)
    finally:
        Cube2x2Batch.closed_piece_mask = original

    assert calls, "the database should be using the equivalence"
