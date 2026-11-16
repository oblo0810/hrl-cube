"""Tests for the expansion accounting of Solver.solve_backtracking."""

from types import SimpleNamespace

import torch

from hrl_cube.scripts.solve import Solver


class FixedLogitManager(torch.nn.Module):
    """Prefers pieces in index order: piece 0 first, then 1, and so on."""

    def __init__(self, mask_dim: int):
        super().__init__()
        self.logits = -torch.arange(mask_dim, dtype=torch.float32)

    def forward(self, state, mask):
        return self.logits.unsqueeze(0).expand(mask.shape[0], -1)


class StubWorker:
    """Fails whenever piece ``fail_piece`` is the first piece of the subgoal."""

    def __init__(self, fail_piece: int, expansions: int):
        self.fail_piece = fail_piece
        self.expansions = expansions

    def search(self, state, mask, track_path=False):
        failed = mask.sum().item() == 1 and mask[self.fail_piece] == 1
        return SimpleNamespace(
            solved=not failed,
            num_expansions=self.expansions,
            num_moves=0 if failed else 1,
            move_path=[] if failed else [0],
            solved_state=state,
        )


def make_solver(mask_dim: int, fail_piece: int, expansions: int) -> Solver:
    solver = Solver.__new__(Solver)
    solver.device = torch.device("cpu")
    solver.env = SimpleNamespace(mask_dim=mask_dim, move_names=["U"])
    solver.manager_net = FixedLogitManager(mask_dim)
    solver.worker = StubWorker(fail_piece, expansions)
    return solver


def test_abandoned_branches_count_towards_total_expansions():
    # Piece 0 fails as the first subgoal, so the search backtracks once and
    # then solves pieces 1, 0, 2 in a row: four worker calls in total.
    solver = make_solver(mask_dim=3, fail_piece=0, expansions=10)
    res = solver.solve_backtracking(torch.zeros(3, dtype=torch.long))

    assert res["success"]
    assert res["tries"] == 4
    assert res["total_expansions"] == 40
    assert res["path_expansions"] == 30


def test_without_backtracking_total_equals_path():
    solver = make_solver(mask_dim=3, fail_piece=-1, expansions=10)
    res = solver.solve_backtracking(torch.zeros(3, dtype=torch.long))

    assert res["success"]
    assert res["tries"] == 3
    assert res["total_expansions"] == res["path_expansions"] == 30
