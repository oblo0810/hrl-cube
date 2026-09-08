"""Tests for the MaskedHeuristic interface and the agents that consume it."""

import pytest
import torch

from hrl_cube.agents import HeuristicAgent, SearchAgent, WorkerAgent
from hrl_cube.environments import make_env
from hrl_cube.heuristics import (
    CompositeHeuristic,
    LearnedHeuristic,
    MaskedHeuristic,
    ZeroHeuristic,
)
from hrl_cube.models.model import ResNetModel


@pytest.fixture
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def env(device):
    return make_env("Cube2x2Batch", batch_size=1, device=device)


@pytest.fixture
def model(env, device):
    torch.manual_seed(0)
    return ResNetModel(
        state_dim=env.state_dim,
        one_hot_depth=env.num_classes,
        h1_dim=32,
        resnet_dim=16,
        num_resnet_blocks=1,
        out_dim=1,
        batch_norm=False,
    ).to(device)


class ConstantHeuristic(MaskedHeuristic):
    """Fixed value, for exercising the combinators."""

    def __init__(self, value: float, *, admissible: bool = True, exact: bool = False):
        self.value = value
        self.is_admissible = admissible
        self.is_exact = exact

    def __call__(self, states, piece_masks):
        return torch.full((states.shape[0],), self.value, device=states.device)


def scrambled(env, actions):
    """Apply ``actions`` to the solved state and return the ``[state_dim]`` result."""
    state = env._solved_state.clone()
    for action in actions:
        state = state[env.move_perm[action]]
    return state


def piece_mask(env, pieces):
    mask = torch.zeros(env.mask_dim, device=env.device)
    mask[list(pieces)] = 1.0
    return mask


# -- the heuristics themselves ------------------------------------------------


def test_zero_heuristic(env):
    states = env._solved_state.repeat(5, 1)
    values = ZeroHeuristic()(states, piece_mask(env, [0, 3]))

    assert values.shape == (5,)
    assert torch.all(values == 0)
    assert ZeroHeuristic.is_admissible and not ZeroHeuristic.is_exact


def test_composite_max_and_sum(env):
    states = env._solved_state.repeat(3, 1)
    mask = piece_mask(env, [1])
    parts = [ConstantHeuristic(2.0), ConstantHeuristic(5.0)]

    assert torch.all(CompositeHeuristic(parts)(states, mask) == 5.0)
    assert torch.all(CompositeHeuristic(parts, mode="sum")(states, mask) == 7.0)


def test_composite_flags():
    admissible = ConstantHeuristic(1.0)
    exact = ConstantHeuristic(1.0, exact=True)
    estimate = ConstantHeuristic(1.0, admissible=False)

    assert CompositeHeuristic([admissible, exact]).is_exact
    assert CompositeHeuristic([admissible, exact]).is_admissible
    # An inadmissible part can overestimate, so the max is neither.
    assert not CompositeHeuristic([exact, estimate]).is_exact
    assert not CompositeHeuristic([exact, estimate]).is_admissible
    # Summing admissible parts is only valid under a cost partition we cannot check.
    assert not CompositeHeuristic([admissible, exact], mode="sum").is_admissible

    with pytest.raises(ValueError):
        CompositeHeuristic([])
    with pytest.raises(ValueError):
        CompositeHeuristic([admissible], mode="mean")


@pytest.mark.parametrize("env_name", ["Cube2x2Batch", "FifteenPuzzleBatch", "PancakePuzzleBatch"])
def test_learned_heuristic_matches_direct_model_call(env_name, device):
    puzzle = make_env(env_name, batch_size=4, device=device)
    torch.manual_seed(0)
    net = ResNetModel(
        state_dim=puzzle.state_dim,
        one_hot_depth=puzzle.num_classes,
        h1_dim=32,
        resnet_dim=16,
        num_resnet_blocks=1,
        out_dim=1,
        batch_norm=False,
    ).to(device)

    puzzle.scramble(5)
    states = puzzle.state
    mask = torch.ones(puzzle.mask_dim, device=device)

    heuristic = LearnedHeuristic(net, puzzle)
    values = heuristic(states, mask)

    with torch.no_grad():
        expected = net(puzzle.get_masked_states(states, mask)).squeeze(-1)

    assert values.shape == (states.shape[0],)
    assert torch.allclose(values, expected)
    # Per-state masks are accepted too -- that is the form greedy_solve_batch uses.
    batched = heuristic(states, mask.unsqueeze(0).expand(states.shape[0], -1))
    assert torch.allclose(values, batched)


# -- agents consuming them ----------------------------------------------------


def test_heuristic_agent_solves_a_subgoal(env):
    """A* with the default ZeroHeuristic (Dijkstra) reaches the subgoal."""
    state = scrambled(env, [4, 10, 0])
    mask = piece_mask(env, [2, 5])

    agent = HeuristicAgent(env, max_expansions=5_000, batch_size=32)
    result = agent.search(state, mask, track_path=True)

    assert result.solved
    assert result.num_moves == len(result.move_path)

    replayed = state.clone()
    for action in result.move_path:
        replayed = replayed[env.move_perm[action]]
    assert env.check_if_solved(replayed.unsqueeze(0), mask).item()
    assert torch.equal(replayed, result.solved_state)


def test_heuristic_agent_reports_failure_within_budget(env):
    agent = HeuristicAgent(env, max_expansions=1, batch_size=1)
    result = agent.search(scrambled(env, [0, 2, 4, 6, 8]), torch.ones(env.mask_dim))

    assert not result.solved
    assert result.num_moves == -1


def test_already_solved_costs_nothing(env):
    agent = HeuristicAgent(env)
    result = agent.search(env._solved_state.clone(), torch.ones(env.mask_dim), track_path=True)

    assert result.solved
    assert result.num_moves == 0
    assert result.num_expansions == 0
    assert result.move_path == []


def test_worker_agent_model_kwarg_still_works(env, model):
    """The historical constructor keeps working and wraps the net for you."""
    agent = WorkerAgent(
        heuristic_model=model,
        env=env,
        max_expansions=1_000,
        weight=1.0,
        batch_size=100,
    )

    assert isinstance(agent.heuristic, LearnedHeuristic)
    assert agent.model is model


def test_worker_agent_matches_base_agent_with_same_heuristic(env, model):
    """Search behaviour depends only on the heuristic, not on which class holds it."""
    state = scrambled(env, [4, 10, 0])
    mask = piece_mask(env, [2, 5])

    worker = WorkerAgent(heuristic_model=model, env=env, max_expansions=2_000, batch_size=16)
    plain = SearchAgent(
        env,
        heuristic=LearnedHeuristic(model, env),
        max_expansions=2_000,
        batch_size=16,
    )

    a = worker.search(state, mask, track_path=True)
    b = plain.search(state, mask, track_path=True)

    assert (a.solved, a.num_moves, a.num_expansions) == (
        b.solved,
        b.num_moves,
        b.num_expansions,
    )
    assert a.move_path == b.move_path


def test_worker_agent_accepts_any_heuristic(env):
    agent = WorkerAgent(env=env, heuristic=ZeroHeuristic(), max_expansions=5_000, batch_size=32)
    result = agent.search(scrambled(env, [4, 10, 0]), piece_mask(env, [2, 5]))

    assert result.solved


def test_worker_agent_rejects_ambiguous_construction(env, model):
    with pytest.raises(ValueError):
        WorkerAgent(env=env)
    with pytest.raises(ValueError):
        WorkerAgent(heuristic_model=model, env=env, heuristic=ZeroHeuristic())
    with pytest.raises(ValueError):
        WorkerAgent(heuristic_model=model)


def test_greedy_solve_batch_uses_the_heuristic(env, device):
    """A heuristic that scores the solved subgoal lowest drives greedy descent."""
    states = torch.stack([scrambled(env, [0]), scrambled(env, [2])])
    masks = torch.ones(2, env.mask_dim, device=device)

    class MisplacedPieces(MaskedHeuristic):
        is_admissible = True

        def __call__(self, s, m):
            return (~env.check_if_solved(s, m)).float()

    agent = HeuristicAgent(env, heuristic=MisplacedPieces())
    move_counts, solved_flags, final_states = agent.greedy_solve_batch(states, masks, max_steps=3)

    assert torch.all(solved_flags)
    assert torch.all(move_counts == 1)
    assert torch.all(final_states == env._solved_state)
