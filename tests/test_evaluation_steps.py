"""Per-subgoal steps in evaluation records, the static baseline and the criteria."""

from types import SimpleNamespace

import pytest
import torch

from hrl_cube.environments import make_env
from hrl_cube.scripts.evaluation import criteria
from hrl_cube.scripts.evaluation.evaluate import (
    SolveRecord,
    TestCase as EvalCase,
    evaluate_ordering,
    evaluate_schedule,
    human_schedule,
    save_results,
    solver_steps,
)
from hrl_cube.scripts.evaluation.plots.load import Record, load_run

MOVE_NAMES = ["U", "D"]


class StubWorker:
    """Reaches every subgoal in one move per newly added piece, except ``fail_at``."""

    def __init__(self, mask_dim: int, fail_at: int | None = None):
        self.env = SimpleNamespace(mask_dim=mask_dim, move_names=MOVE_NAMES)
        self.fail_at = fail_at
        self.placed = 0
        self.calls = 0

    def search(self, state, mask, track_path=False):
        self.calls += 1
        added = int(mask.sum().item()) - self.placed
        if self.calls == self.fail_at:
            return SimpleNamespace(solved=False, num_moves=-1, num_expansions=7)
        self.placed += added
        return SimpleNamespace(
            solved=True,
            num_moves=added,
            num_expansions=10 * added,
            move_path=[0] * added,
            solved_state=state,
        )


@pytest.mark.parametrize(
    "env_name", ["Cube2x2Batch", "FifteenPuzzleBatch", "PancakePuzzleBatch"]
)
def test_human_schedule_places_every_piece_once(env_name):
    env = make_env(env_name, batch_size=1, device=torch.device("cpu"))
    schedule = human_schedule(env)
    placed = [p for group in schedule for p in group]
    assert sorted(placed) == list(range(env.mask_dim))


def test_human_schedules_follow_the_thesis():
    cpu = torch.device("cpu")
    cube = human_schedule(make_env("Cube2x2Batch", 1, cpu))
    fifteen = human_schedule(make_env("FifteenPuzzleBatch", 1, cpu))
    pancake = human_schedule(make_env("PancakePuzzleBatch", 1, cpu))

    assert cube == [[0], [1], [2], [3], [4, 5, 6, 7]]
    assert [g[0] for g in fifteen] == list(range(1, 16))  # tiles 1..15 in order
    assert fifteen[-1] == [15, 0]  # the blank costs no step of its own
    assert [g[0] for g in pancake] == list(range(15, -1, -1))  # largest first


def test_schedule_records_one_step_per_group():
    worker = StubWorker(mask_dim=4)
    res = evaluate_schedule(worker, torch.zeros(4), [[2], [0, 1], [3]])

    assert res["success"]
    assert res["total_moves"] == 4
    assert [s["pieces"] for s in res["steps"]] == [[2], [0, 1], [3]]
    assert [s["moves"] for s in res["steps"]] == [1, 2, 1]
    assert res["steps"][1]["path"] == "U U"
    assert res["steps"][1]["expansions"] == 20


def test_failed_schedule_keeps_completed_steps_and_names_the_group():
    worker = StubWorker(mask_dim=4, fail_at=2)
    res = evaluate_schedule(worker, torch.zeros(4), [[2], [0, 1], [3]])

    assert not res["success"]
    assert [s["pieces"] for s in res["steps"]] == [[2]]
    assert res["reason"] == "Worker failed to solve pieces [0, 1] at step 2"
    assert res["total_expansions"] == 10 + 7


def test_one_shot_rest_is_a_final_group():
    worker = StubWorker(mask_dim=4)
    res = evaluate_ordering(worker, torch.zeros(4), [1, 3], one_shot_rest=True)

    assert [s["pieces"] for s in res["steps"]] == [[1], [3], [0, 2]]


def test_solver_steps_read_pieces_from_the_mask():
    res = {
        "steps": [
            {"mask_so_far": [0, 1, 0], "num_moves": 2, "num_expansions": 5, "move_path": [0, 1]},
            # A hybrid solve labels its last step with a string, not a piece.
            {"mask_so_far": [1, 1, 1], "num_moves": 0, "num_expansions": 1, "move_path": []},
        ]
    }
    steps = solver_steps(res, MOVE_NAMES)

    assert [s["pieces"] for s in steps] == [[1], [0, 2]]
    assert steps[0]["path"] == "U D"
    assert steps[1]["path"] == ""


def test_steps_survive_save_and_load(tmp_path):
    step = {"pieces": [0], "moves": 1, "expansions": 3, "path": "U"}
    record = SolveRecord("net", "manager", 0, True, 1, 3, steps=[step])
    case = EvalCase(state=torch.zeros(2), ordering=[0, 1], scramble_length=1)
    path = tmp_path / "run.json"
    save_results(path, {"env": "Stub", "mask_dim": 2}, [case], [record], {"net": {}})

    run = load_run(path)
    assert run.records[0].steps == (step,)


def rec(condition, schedule_moves, success=True, paths=None):
    """A solved record whose steps place ``schedule_moves`` = [(pieces, moves), ...]."""
    steps = [
        {"pieces": list(pieces), "moves": moves, "expansions": 0,
         "path": (paths or {}).get(i, "U " * moves).strip()}
        for i, (pieces, moves) in enumerate(schedule_moves)
    ]
    return Record("net", condition, 0, success, sum(m for _, m in schedule_moves), 0,
                  steps=tuple(steps))


def test_footrule_ignores_labels_and_handles_groups():
    a = ((0,), (1,), (2,))
    assert criteria.footrule(a, a, 3) == 0
    assert criteria.footrule(a, ((2,), (1,), (0,)), 3) == 4
    # Placing 1 and 2 together at step 1 moves piece 2 one step earlier.
    assert criteria.footrule(a, ((0,), (1, 2)), 3) == 1


def test_consistency_counts_the_modal_order():
    same = [((0,), 1), ((1,), 1), ((2,), 1)]
    other = [((2,), 1), ((1,), 1), ((0,), 1)]
    rows = [rec("manager", same)] * 3 + [rec("manager", other)]

    c = criteria.consistency(rows, 3)
    assert c["modal_order"] == [[0], [1], [2]]
    assert c["modal_share"] == 0.75
    assert c["footrule_mean"] == 1.0  # three at 0, one at 4
    assert c["distinct_orders"] == 2


def test_horizon_and_macros_split_at_the_limit():
    rows = [
        rec("manager", [((0,), 0), ((1,), 3), ((2,), 7)], paths={2: "R U R'"}),
        rec("manager", [((0,), 2), ((1,), 4), ((2,), 7)], paths={2: "R U R'"}),
    ]
    h = criteria.horizon(rows, limit=5)
    assert h["share_within"] == 4 / 6
    assert h["share_within_nontrivial"] == 3 / 5
    assert h["share_solves_all_within"] == 0.0
    assert h["max_moves"] == 7

    m = criteria.macros(rows, limit=5, top=3)
    assert m["subgoals_beyond_horizon"] == 2
    assert m["distinct_sequences"] == 1
    assert m["top"] == [{"path": "R U R'", "uses": 2}]


def test_score_ignores_failures():
    rows = [rec("manager", [((0,), 1), ((1,), 1)]), rec("manager", [((0,), 1)], success=False)]
    s = criteria.score(rows, num_pieces=2, limit=5, top=1)
    assert s["solves"] == 1 and s["attempts"] == 2
    assert criteria.score([rows[1]], num_pieces=2, limit=5, top=1) is None
