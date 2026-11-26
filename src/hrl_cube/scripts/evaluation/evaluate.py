"""Evaluate a manager against the usual baselines.

The worker that carries out each subgoal solve is selectable, because the three
options answer different questions:

``net``    the learned worker -- what the trained system actually does.
``pdb``    an exact pattern database -- removes worker error entirely, so a
           failure is the manager's ordering and nothing else.
``split``  the database for subgoals it covers, the network above that -- the
           database is exact and fast on small subgoals but its fallback bound
           saturates on large ones, where the network is better informed.
"""

import argparse
import json
import random
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import torch
from tqdm import tqdm

from hrl_cube.agents import WorkerAgent
from hrl_cube.environments import Cube2x2Batch, FifteenPuzzleBatch, PancakePuzzleBatch
from hrl_cube.environments.environment import Environment
from hrl_cube.heuristics.base import MaskedHeuristic
from hrl_cube.heuristics.learned import LearnedHeuristic
from hrl_cube.heuristics.fingerprint_table import FingerprintTable
from hrl_cube.heuristics.pattern_db import PDB, PdbHeuristic, get_index_from_mask
from hrl_cube.scripts.solve import Solver
from hrl_cube.scripts.utils import blind_ordering

WORKER_KINDS = ("net", "pdb", "split")

# Conditions in the order they are reported. Fixed here rather than taken from
# the order the evaluation loop happens to produce them in, so that the printed
# table and the saved summary keep one row order whatever flags a run was given.
CONDITIONS = (
    "manager",
    "static",
    "random",
    "no_hrl",
    "manager_backtrack",
    "manager_hybrid",
    "static_hybrid",
)


@dataclass
class SolveRecord:
    """One attempt: one worker, one condition, one puzzle.

    Written whether or not it succeeded, which is the point. Aggregates alone
    cannot answer the two questions the evaluation exists to answer: *which*
    puzzles a configuration failed and *where* in the schedule it gave up, and
    whether two workers differ on the puzzles they both attempted. ``case``
    is the pairing key -- the index into the frozen test set -- so records from
    different workers line up even when they fail on different puzzles.

    ``time`` is wall-clock seconds for the whole attempt, failure included: an
    ordering-condition record times its entire schedule, not the per-piece
    solves separately. The searches end in host-synced results (move counts,
    expansion counts), so a queued-but-unfinished GPU step is not measured as
    finished work.

    ``steps`` holds one entry per subgoal the attempt reached, in order (see
    ``make_step``). The totals answer how well a schedule did; the interpretability
    criteria ask what it looked like -- which order, how many moves per subgoal,
    which move sequences -- and only the steps can say. A failed attempt keeps
    the steps it completed; the subgoal it gave up on is named in ``reason``.
    """

    worker: str
    condition: str
    case: int
    success: bool
    moves: int  # -1 when unsolved
    expansions: int
    time: float = 0.0  # seconds; 0.0 only in records written before timing
    reason: str = ""  # which subgoal the solve gave up on, when it did
    tries: int | None = None  # backtracking only
    steps: list[dict] = field(default_factory=list)


def make_step(
    pieces: list[int],
    moves: int,
    expansions: int,
    move_path: list[int] | None,
    move_names: list[str],
) -> dict:
    """One reached subgoal: the pieces it added and how the worker got there.

    The path is written in the puzzle's own move notation, space-separated, so
    two subgoals solved by the same sequence compare equal as strings -- which
    is what the macro statistics count -- and a results file can be read
    without the environment that wrote it.
    """
    return {
        "pieces": [int(p) for p in pieces],
        "moves": int(moves),
        "expansions": int(expansions),
        "path": " ".join(move_names[a] for a in (move_path or [])),
    }


def solver_steps(res: dict, move_names: list[str]) -> list[dict]:
    """Translate the steps ``Solver`` reports into ``make_step`` entries.

    The pieces a step added are read off the change in its mask rather than its
    ``piece_solved`` label, which a hybrid solve sets to a string for its final
    one-shot step.
    """
    steps = []
    placed: set[int] = set()
    for s in res.get("steps", []):
        now = {i for i, v in enumerate(s["mask_so_far"]) if v}
        steps.append(
            make_step(
                sorted(now - placed),
                s["num_moves"],
                s["num_expansions"],
                s["move_path"],
                move_names,
            )
        )
        placed = now
    return steps

# An exact heuristic makes search unnecessary. With ``f = g + w * h`` and
# ``w > 1``, an optimal path's nodes get cheaper the deeper they are
# (``f = w * h0 - g * (w - 1)``) while every node off one costs at least ``w``
# more than the on-path node at its depth -- so the search descends straight to
# the goal in ``h0`` steps and the path it returns is still optimal. Any weight
# above 1 does it; 100 is margin.
GREEDY_WEIGHT = 100.0


class SplitHeuristic(MaskedHeuristic):
    """Pattern database where it has a table, a fallback heuristic above that.

    ``PdbHeuristic`` already answers uncovered subgoals, but only with
    ``max over sub-subsets``, which is capped by the deepest value any
    cap-sized table holds and so saturates well below the true distance on
    large subgoals. This routes those rows to the learned worker instead and
    keeps the database for the subgoals where it is exact.

    Which subgoals those are comes from the database, not from a size
    threshold, so a table attached after the fact -- the full one, say -- is
    used rather than handed to the network.

    Neither admissible nor exact overall: the database half is exact, the
    network half carries no guarantee, and the weaker claim wins.
    """

    def __init__(self, pdb_heuristic: PdbHeuristic, fallback: MaskedHeuristic) -> None:
        self.pdb_heuristic = pdb_heuristic
        self.fallback = fallback

    def __call__(self, states: torch.Tensor, piece_masks: torch.Tensor) -> torch.Tensor:
        if piece_masks.dim() == 1:
            piece_masks = piece_masks.expand(states.shape[0], -1)

        covered = (
            torch.count_nonzero(piece_masks, dim=-1) <= self.pdb_heuristic.max_mask_size
        )
        values = torch.empty(states.shape[0], dtype=torch.float32, device=states.device)

        if covered.any():
            values[covered] = self.pdb_heuristic(states[covered], piece_masks[covered])
        if (~covered).any():
            values[~covered] = self.fallback(states[~covered], piece_masks[~covered])

        return values


def load_or_build_pdb(
    env: Environment,
    path: str | None,
    max_mask_size: int,
    full_table_path: str | None = None,
    store_path: str | None = None,
) -> PDB:
    """Reuse a saved database when there is one, otherwise build and save it.

    A cap-4 build is about a minute; loading the same tables is under two
    seconds, which is the difference between an evaluation you rerun freely and
    one you do not.

    ``store_path`` is the complete form: a directory written by
    ``PDB.build_all``, holding one fingerprint table per subgoal. It supersedes
    the other two arguments, because a database that covers every subgoal has
    nothing left to bound.

    ``full_table_path`` attaches a separately built table -- in practice the
    complete one for the full mask, which is 88 million entries and so neither
    buildable alongside the small ones nor storable in the same file. Once
    attached, that subgoal is answered exactly instead of by the sub-subset
    bound, which otherwise cannot exceed the deepest value a cap-sized table
    holds and so understates deep states badly.
    """
    if store_path:
        # A store covers whole subgoal sizes rather than a cap plus extras, so
        # it supersedes the other two rather than combining with them.
        pdb = PDB.load_store(store_path, env)
        print(
            f"Loaded {len(pdb.fingerprint_tables)} tables "
            f"({sum(len(t) for t in pdb.fingerprint_tables.values()):,} entries) "
            f"from {store_path}"
        )
        return pdb

    if path and Path(path).exists():
        pdb = PDB.load(path, env=env)
        print(f"Loaded pattern database from {path}")
    else:
        pdb = PDB(env)
        pdb.search(max_mask_size=max_mask_size)
        if path:
            pdb.save(path)
            print(f"Built pattern database and saved it to {path}")

    if full_table_path:
        table = FingerprintTable.load(full_table_path, device=env.device)
        index = pdb.attach(table)
        print(
            f"Attached {len(table):,}-entry table from {full_table_path} "
            f"for subgoal {index}"
        )

    return pdb


def build_worker(
    kind: str,
    solver: Solver,
    pdb: PDB | None,
    max_expansions: int,
    search_lambda: float = 1.0,
    search_batch_size: int = 100,
) -> WorkerAgent:
    """Assemble the agent that performs every subgoal solve in a run.

    Takes an already-loaded ``pdb`` so that a multi-worker run shares one set of
    tables rather than rebuilding them per worker.

    ``search_lambda`` and ``search_batch_size`` are DeepCubeA's BWAS parameters
    lambda and N. DeepCubeA orders OPEN by ``lambda * g + h``; ``WorkerAgent``
    orders it by ``g + w * h``. Dividing the latter by ``w`` gives the former
    with ``lambda = 1 / w``, so the two produce the same search. Neither applies
    to an exact database, which keeps its greedy descent.
    """
    if not 0.0 < search_lambda <= 1.0:
        raise ValueError(f"search_lambda must be in (0, 1], got {search_lambda}")
    if search_batch_size < 1:
        raise ValueError(f"search_batch_size must be >= 1, got {search_batch_size}")
    if kind not in WORKER_KINDS:
        raise ValueError(f"worker must be one of {WORKER_KINDS}, got {kind!r}")

    env = solver.env

    if kind == "net":
        heuristic: MaskedHeuristic = LearnedHeuristic(solver.worker_net, env)
        description = "learned network"
    else:
        if pdb is None:
            raise ValueError(f"worker {kind!r} needs a pattern database")
        pdb_heuristic = PdbHeuristic(env, pdb=pdb)
        total = 2**env.mask_dim
        bounded = len(pdb_heuristic.submask_indeces)
        coverage = (
            f"exact on {total - bounded}/{total} subgoals"
            f"{' (including the full solve)' if not pdb_heuristic.needs_fallback(total - 1) else ''}"
        )

        if kind == "pdb":
            heuristic = pdb_heuristic
            description = (
                f"pattern database only -- {coverage}, "
                f"max-over-sub-subsets on the rest"
            )
        else:
            heuristic = SplitHeuristic(
                pdb_heuristic, LearnedHeuristic(solver.worker_net, env)
            )
            description = (
                f"pattern database {coverage}, learned network on the rest"
            )

    # Gated on exactness, not on ``kind``: weighted A* is w-suboptimal in
    # general, so this weight on the learned network -- or on a database that
    # answers some subgoals with the sub-subset bound -- would quietly return
    # paths up to GREEDY_WEIGHT times longer than optimal.
    greedy = isinstance(heuristic, PdbHeuristic) and heuristic.is_exact

    agent = WorkerAgent(
        env=env,
        heuristic=heuristic,
        max_expansions=max_expansions,
        weight=GREEDY_WEIGHT if greedy else 1.0 / search_lambda,
        # One node per iteration. The search loop expands ``batch_size`` nodes
        # per iteration and counts every one, so batching a descent that only
        # ever needs its best child pays that factor in both expansions and
        # heuristic evaluations for nothing.
        batch_size=1 if greedy else search_batch_size,
    )
    agent.description = (
        f"{description}; greedy descent, exact heuristic"
        if greedy
        else f"{description}; BWAS lambda={search_lambda:g} N={search_batch_size}"
    )
    return agent


def evaluate_schedule(
    worker: WorkerAgent,
    initial_state: torch.Tensor,
    schedule: list[list[int]],
) -> dict:
    """Reach a fixed sequence of subgoals, each adding a group of pieces.

    A group of one is the usual one-piece-per-subgoal step; a larger group is a
    step that places several pieces at once, like the last layer of a human
    cube method or the one-shot rest of a hybrid schedule.
    """
    env = worker.env
    current_state = initial_state.clone()
    current_mask = torch.zeros(env.mask_dim, device=initial_state.device)
    total_moves = 0
    total_expansions = 0
    steps: list[dict] = []

    # Failures report the search they spent and the subgoal they stopped on, the
    # same way Solver.solve does -- a baseline whose failures cannot be located
    # is one that cannot be compared against the manager it is there to judge.
    for step_idx, group in enumerate(schedule):
        current_mask[group] = 1.0
        result = worker.search(current_state, current_mask, track_path=True)

        if not result.solved:
            what = f"piece {group[0]}" if len(group) == 1 else f"pieces {group}"
            return {
                "success": False,
                "total_moves": -1,
                "total_expansions": total_expansions + result.num_expansions,
                "steps": steps,
                "reason": f"Worker failed to solve {what} at step {step_idx + 1}",
            }

        total_moves += result.num_moves
        total_expansions += result.num_expansions
        steps.append(
            make_step(
                group,
                result.num_moves,
                result.num_expansions,
                result.move_path,
                env.move_names,
            )
        )
        current_state = result.solved_state

    return {
        "success": True,
        "total_moves": total_moves,
        "total_expansions": total_expansions,
        "steps": steps,
    }


def evaluate_ordering(
    worker: WorkerAgent,
    initial_state: torch.Tensor,
    ordering: list[int],
    one_shot_rest: bool = False,
) -> dict:
    """Evaluates a specific ordering of pieces, one piece per subgoal.

    With ``one_shot_rest`` every piece the ordering leaves out is placed in one
    final subgoal.
    """
    schedule = [[piece] for piece in ordering]
    rest = [p for p in range(worker.env.mask_dim) if p not in ordering]
    if one_shot_rest and rest:
        schedule.append(rest)
    return evaluate_schedule(worker, initial_state, schedule)


def human_schedule(env: Environment) -> list[list[int]]:
    """The fixed, human-style subgoal sequence of the static baseline.

    Domain knowledge on purpose: the baseline stands for how people solve the
    puzzle, so it may know what the manager must not. Piece indices are the
    environments' own: mask bit ``k`` follows piece ``k`` wherever it sits.

    2x2x2     The four corners of the U layer one at a time, then the other
              layer in a single subgoal -- the two phases of CLL. Pieces 0-3
              are the U-layer corners.
    15-puzzle Tiles 1 to 15 in order. The blank (piece 0) is always visible,
              so it rides along with the last tile instead of costing a step.
    Pancake   Largest to smallest. Position 0 is the top of the stack and
              pancake ``k`` belongs at position ``k``, so the largest is 15.
    """
    n = env.mask_dim
    if isinstance(env, Cube2x2Batch):
        return [[0], [1], [2], [3], [4, 5, 6, 7]]
    if isinstance(env, FifteenPuzzleBatch):
        return [[tile] for tile in range(1, n - 1)] + [[n - 1, 0]]
    if isinstance(env, PancakePuzzleBatch):
        return [[pancake] for pancake in range(n - 1, -1, -1)]
    raise ValueError(f"no human schedule for {type(env).__name__}")


@dataclass
class TestCase:
    """One puzzle of the frozen test set.

    ``scramble_length`` is the number of moves actually applied, not the
    ``--scramble`` ceiling: ``Environment.scramble`` samples a length uniformly
    in ``[0, max_len]`` per puzzle. A mean taken over a test set therefore mixes
    near-solved puzzles with hard ones, so the length is kept per case and saved
    with the results -- it is what lets a figure condition on difficulty instead
    of averaging it away.
    """

    state: torch.Tensor
    ordering: list[int]
    scramble_length: int


def generate_test_cases(
    env: Environment,
    num_cubes: int,
    scramble_length: int,
    seed: int | None,
) -> list[TestCase]:
    """Scrambled states paired with the random ordering each is scored against.

    Both are drawn once and replayed for every worker. Without that, a run of
    ``--all`` would compare workers on different puzzles *and* different random
    orderings, and none of the differences between them would mean anything.
    """
    if seed is not None:
        torch.manual_seed(seed)
        random.seed(seed)

    cases = []
    for _ in range(num_cubes):
        env.reset()
        lengths = env.scramble(max_len=scramble_length)
        ordering = list(range(env.mask_dim))
        random.shuffle(ordering)
        cases.append(
            TestCase(
                state=env.state[0].clone(),
                ordering=ordering,
                scramble_length=int(lengths[0]),
            )
        )
    return cases


def load_test_cases(path: str, env: Environment) -> list[TestCase]:
    """Read a frozen test set written by ``generate_test_set.py``.

    A directory is read as its ``length_*/cases.json`` folders, a single file
    as the one set it holds; either way ``case`` is the position in the merged
    list, so runs -- and workers within a run -- replay one fixed ordering of
    one fixed set of puzzles. A seed can do that only until someone regenerates
    with a different one; a file on disk does not depend on being remembered.

    Validated against the environment rather than trusted: a set built for one
    puzzle silently replayed on another would otherwise evaluate nothing at
    all, or worse, something.
    """
    root = Path(path)
    if root.is_dir():
        files = sorted(root.glob("length_*/cases.json"))
        if not files:
            raise FileNotFoundError(f"no length_*/cases.json under {root}")
    elif root.is_file():
        files = [root]
    else:
        raise FileNotFoundError(f"no test set at {path}")

    cases: list[TestCase] = []
    for file in files:
        with open(file) as f:
            entries = json.load(f)

        for entry in entries:
            state = torch.tensor(entry["state"], dtype=torch.long, device=env.device)
            if state.shape != (env.state_dim,):
                raise ValueError(
                    f"{file}: state has shape {tuple(state.shape)}, "
                    f"expected ({env.state_dim},) -- is this set for this environment?"
                )
            ordering = [int(i) for i in entry["ordering"]]
            if sorted(ordering) != list(range(env.mask_dim)):
                raise ValueError(
                    f"{file}: ordering is not a permutation of "
                    f"0..{env.mask_dim - 1}"
                )
            cases.append(
                TestCase(
                    state=state,
                    ordering=ordering,
                    scramble_length=int(entry["scramble_length"]),
                )
            )
    return cases


def evaluate_worker(
    solver: Solver,
    cases: list[TestCase],
    backtrack: bool,
    hybrid: bool,
    static: bool,
    label: str,
    baselines: bool = True,
) -> list[SolveRecord]:
    """Run every selected evaluation for whichever worker ``solver`` is holding.

    ``baselines=False`` skips the static, random and direct solves: they do
    not depend on the manager, so a second manager on the same test set can
    reuse them from the first run instead of paying for them again.

    Returns one record per (condition, puzzle), failures included. Aggregating
    here instead would throw away the two things the records are for: the
    identity of the puzzles a configuration failed, and the ability to compare
    two workers on the same puzzle rather than on whichever ones each happened
    to finish.
    """
    worker = solver.worker
    env = solver.env
    device = solver.device

    records: list[SolveRecord] = []

    def record(
        condition: str,
        case: int,
        res: dict,
        tries: int | None = None,
        solve_time: float = 0.0,
        steps: list[dict] | None = None,
    ):
        success = bool(res.get("success"))
        records.append(
            SolveRecord(
                worker=label,
                condition=condition,
                case=case,
                success=success,
                moves=int(res["total_moves"]) if success else -1,
                expansions=int(res.get("total_expansions", 0)),
                time=solve_time,
                reason=str(res.get("reason", "")),
                tries=tries,
                steps=res["steps"] if steps is None else steps,
            )
        )

    for case_idx, case in enumerate(tqdm(cases, desc=f"Evaluating [{label}]")):
        state = case.state

        # 1. Manager
        start = time.perf_counter()
        res = solver.solve(state)
        elapsed = time.perf_counter() - start
        record(
            "manager",
            case_idx,
            res,
            solve_time=elapsed,
            steps=solver_steps(res, env.move_names),
        )

        # 1a. The human-style schedule -- fixed, and the same for every puzzle
        if baselines:
            start = time.perf_counter()
            res = evaluate_schedule(worker, state, human_schedule(env))
            record("static", case_idx, res, solve_time=time.perf_counter() - start)

        # 1b. Manager with backtracking
        if backtrack:
            start = time.perf_counter()
            res = solver.solve_backtracking(state, max_tries=100)
            elapsed = time.perf_counter() - start
            record(
                "manager_backtrack",
                case_idx,
                res,
                tries=int(res.get("tries", 0)),
                solve_time=elapsed,
                steps=solver_steps(res, env.move_names),
            )

        # 1c. Manager, then one full shot for whatever is left
        if hybrid:
            start = time.perf_counter()
            res = solver.solve_hybrid(state, hrl_steps=env.mask_dim // 2)
            elapsed = time.perf_counter() - start
            record(
                "manager_hybrid",
                case_idx,
                res,
                solve_time=elapsed,
                steps=solver_steps(res, env.move_names),
            )

        # 1d. The same shape of schedule, but fixed rather than chosen
        if static:
            start = time.perf_counter()
            res = evaluate_ordering(
                worker, state, list(range(env.mask_dim // 2)), one_shot_rest=True
            )
            record(
                "static_hybrid",
                case_idx,
                res,
                solve_time=time.perf_counter() - start,
            )

        if not baselines:
            continue

        # 2. A random ordering -- the same one for every worker
        start = time.perf_counter()
        res = evaluate_ordering(worker, state, case.ordering)
        record("random", case_idx, res, solve_time=time.perf_counter() - start)

        # 3. No HRL at all
        # Recorded as a single subgoal holding every piece, so the step-based
        # criteria see the whole solve as the one stretch it is.
        full_mask = torch.ones(env.mask_dim, device=device)
        start = time.perf_counter()
        res = worker.search(state, full_mask, track_path=True)
        elapsed = time.perf_counter() - start
        record(
            "no_hrl",
            case_idx,
            {
                "success": res.solved,
                "total_moves": res.num_moves,
                "total_expansions": res.num_expansions,
            },
            solve_time=elapsed,
            steps=(
                [
                    make_step(
                        list(range(env.mask_dim)),
                        res.num_moves,
                        res.num_expansions,
                        res.move_path,
                        env.move_names,
                    )
                ]
                if res.solved
                else []
            ),
        )

    return records


def summarize(records: list[SolveRecord], num_cubes: int) -> dict[str, dict]:
    """Per-condition aggregates, in ``CONDITIONS`` order.

    The single source of truth for both the printed tables and the saved file.
    Computing them twice is how a figure ends up disagreeing with the terminal
    output that was pasted beside it.
    """
    by_condition: dict[str, list[SolveRecord]] = {}
    for r in records:
        by_condition.setdefault(r.condition, []).append(r)

    summary = {}
    for condition in CONDITIONS:
        rows = by_condition.get(condition)
        if not rows:
            continue
        solved = [r for r in rows if r.success]
        n = len(solved)
        entry = {
            "attempts": len(rows),
            "successes": n,
            "solve_rate": n / num_cubes if num_cubes else 0.0,
            "avg_moves": sum(r.moves for r in solved) / n if n else 0.0,
            "avg_expansions": sum(r.expansions for r in solved) / n if n else 0.0,
            # Failures cost search too, and for a budget-limited run they cost
            # the most -- averaged separately so neither hides the other.
            "avg_expansions_failed": (
                sum(r.expansions for r in rows if not r.success) / (len(rows) - n)
                if len(rows) - n
                else 0.0
            ),
            "failed_cases": [r.case for r in rows if not r.success],
        }
        tries = [r.tries for r in solved if r.tries is not None]
        if tries:
            entry["avg_tries"] = sum(tries) / len(tries)
        summary[condition] = entry
    return summary


def print_results(summary: dict[str, dict], num_cubes: int, header: str) -> None:
    print("\n" + "=" * 60)
    print("  EVALUATION RESULTS")
    print(f"  {header}")
    print("=" * 60)

    for name, data in summary.items():
        succ = data["successes"]

        print(f"\n[{name.upper()}]")
        print(f"  Solve Rate: {data['solve_rate'] * 100:.1f}% ({succ}/{num_cubes})")
        if succ > 0:
            print(f"  Avg Moves: {data['avg_moves']:.1f}")
            print(f"  Avg A* Expansions: {data['avg_expansions']:.1f}")
            if "avg_tries" in data:
                print(f"  Avg Backtrack Tries: {data['avg_tries']:.1f}")


def print_comparison(
    by_worker: dict[str, dict[str, dict]], num_cubes: int, header: str
) -> None:
    """Side-by-side solve rate and move count, one column per worker."""
    print("\n" + "=" * 60)
    print("  WORKER COMPARISON   (solve rate / avg moves)")
    print(f"  {header}")
    print("=" * 60)

    workers = list(by_worker)
    rows = list(by_worker[workers[0]])

    print(f"\n  {'':<18}" + "".join(f"{w:>18}" for w in workers))
    for row in rows:
        cells = []
        for worker in workers:
            data = by_worker[worker][row]
            cells.append(
                f"{data['solve_rate'] * 100:5.1f}% / {data['avg_moves']:5.1f}"
            )
        print(f"  {row.upper():<18}" + "".join(f"{c:>18}" for c in cells))
    print()


def git_commit() -> str | None:
    """The commit the run was made from, so a figure can be traced to its code."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        # Not a checkout, or no git -- worth recording as unknown rather than
        # failing a run that has already done all its work.
        return None


def resolve_save_path(save_file: str, header_slug: str) -> Path:
    """Where to write, refusing to clobber an existing run.

    A directory gets a timestamped filename. A file path is honoured as given,
    but only if nothing is there: an evaluation is expensive and a silently
    overwritten result is one a thesis cannot cite.
    """
    path = Path(save_file)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")

    if path.is_dir() or save_file.endswith("/"):
        path = path / f"{header_slug}_{stamp}.json"
    if path.exists():
        raise FileExistsError(
            f"{path} already exists; pass a new path or a directory to get a "
            "timestamped filename"
        )
    return path


def save_results(
    path: Path,
    metadata: dict,
    cases: list[TestCase],
    records: list[SolveRecord],
    by_worker: dict[str, dict],
) -> None:
    """Write one run as a single JSON document.

    ``summary`` duplicates what is in ``records`` on purpose -- it is the part
    that can be read without loading anything -- while ``records`` is the flat
    table the plotting stage consumes, one row per attempt and keyed by
    ``(worker, condition, case)``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata,
        "cases": [
            {"case": i, "scramble_length": c.scramble_length, "ordering": c.ordering}
            for i, c in enumerate(cases)
        ],
        "records": [asdict(r) for r in records],
        "summary": by_worker,
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nWrote {len(records)} records to {path}")


def run_evaluation(
    manager_path: str,
    worker_path: str,
    num_cubes: int = 100,
    scramble_length: int = 14,
    backtrack: bool = False,
    hybrid: bool = False,
    static: bool = False,
    env_name: str | None = None,
    worker_kind: str = "net",
    pdb_path: str | None = None,
    pdb_full_path: str | None = None,
    pdb_store_path: str | None = None,
    pdb_max_mask_size: int = 4,
    max_expansions: int = 10_000,
    search_lambda: float = 1.0,
    search_batch_size: int = 100,
    seed: int | None = None,
    test_set: str | None = None,
    run_all: bool = False,
    manager_only: bool = False,
    save_file: str | None = None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # Resolved first: a run is minutes of work, and finding out only at the end
    # that the destination is taken would throw all of it away.
    save_path = (
        resolve_save_path(
            save_file,
            # --all ignores --worker, so naming the file after it would label a
            # three-worker run after whichever default was never used.
            f"{env_name or 'env'}_{'all' if run_all else worker_kind}"
            + ("_manager" if manager_only else ""),
        )
        if save_file
        else None
    )

    if run_all:
        # Everything this harness can measure, on one set of puzzles.
        worker_kinds = list(WORKER_KINDS)
        backtrack = hybrid = static = True
    else:
        worker_kinds = [worker_kind]
    if manager_only:
        backtrack = hybrid = static = False

    solver = Solver(worker_path, manager_path, device, env_name=env_name)
    env = solver.env

    # Without this line a blind manager's results read exactly like a sighted
    # one's, and the [MANAGER] row below would look state-conditional when it
    # is really a single fixed schedule replayed on every puzzle.
    if solver.manager_net.blind:
        print("Manager is BLIND -- one fixed ordering on every puzzle:")
        print(f"  {blind_ordering(solver.manager_net, env.mask_dim, device)}\n")

    # Loaded once and shared: building tables per worker would cost a minute
    # each and, worse, is unnecessary -- they are the same tables.
    pdb = None
    if any(kind != "net" for kind in worker_kinds):
        pdb = load_or_build_pdb(
            env, pdb_path, pdb_max_mask_size, pdb_full_path, pdb_store_path
        )

    if test_set:
        cases = load_test_cases(test_set, env)
        # The set decides how many puzzles a run faces; leaving the default
        # --num-cubes of 100 in the denominator would divide by the wrong
        # number the moment a set holds any other size.
        num_cubes = len(cases)
        print(f"Loaded {num_cubes} frozen test cases from {test_set}\n")
    else:
        cases = generate_test_cases(env, num_cubes, scramble_length, seed)

    header = (
        f"env={type(env).__name__}  cubes={num_cubes}  "
        + (
            f"test_set={test_set}"
            if test_set
            else f"scramble={scramble_length}  seed={seed}"
        )
    )

    by_worker: dict[str, dict] = {}
    records: list[SolveRecord] = []
    descriptions: dict[str, str] = {}

    for kind in worker_kinds:
        # Every solve in a run -- the manager's, the baselines', and the direct
        # one -- goes through this single agent, so the comparison between rows
        # is not confounded by which worker each happened to use.
        solver.worker = build_worker(
            kind, solver, pdb, max_expansions, search_lambda, search_batch_size
        )
        descriptions[kind] = solver.worker.description
        print(f"\nWorker [{kind}]: {solver.worker.description}")

        worker_records = evaluate_worker(
            solver,
            cases,
            backtrack,
            hybrid,
            static,
            kind,
            baselines=not manager_only,
        )
        records.extend(worker_records)
        by_worker[kind] = summarize(worker_records, num_cubes)
        print_results(by_worker[kind], num_cubes, f"worker={kind}  {header}")

    if len(by_worker) > 1:
        print_comparison(by_worker, num_cubes, header)

    if save_path is not None:
        metadata = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": git_commit(),
            "env": type(env).__name__,
            # What the per-step records need to be read without the
            # environment: how many pieces a schedule covers, and the
            # notation the step paths are written in.
            "mask_dim": env.mask_dim,
            "move_names": list(env.move_names),
            "static_schedule": human_schedule(env),
            "device": str(device),
            "num_cubes": num_cubes,
            # Both are properties of the loaded set rather than of this run,
            # so they are written as such -- a scramble ceiling that was never
            # used would mislabel the results as its own.
            "scramble_length": scramble_length if not test_set else None,
            "seed": seed,
            "test_set": test_set,
            "max_expansions": max_expansions,
            # BWAS parameters in DeepCubeA's notation. An exact database ignores
            # both (greedy descent, see build_worker); its description says so.
            "search_lambda": search_lambda,
            "search_batch_size": search_batch_size,
            "worker_kinds": worker_kinds,
            "worker_descriptions": descriptions,
            "conditions": {
                "backtrack": backtrack,
                "hybrid": hybrid,
                "static": static,
                # False for a --manager-only run: static, random and no_hrl
                # were left out and live in the run made with the first manager.
                "baselines": not manager_only,
            },
            "worker_model": worker_path,
            "manager_model": manager_path,
            "manager_blind": bool(solver.manager_net.blind),
            # A blind manager replays one fixed schedule on every puzzle, so that
            # schedule *is* the result and belongs in the record.
            "blind_ordering": (
                blind_ordering(solver.manager_net, env.mask_dim, device)
                if solver.manager_net.blind
                else None
            ),
            "pdb": {
                "store": pdb_store_path,
                "file": pdb_path,
                "full_table": pdb_full_path,
                "max_mask_size": pdb_max_mask_size,
            },
        }
        save_results(save_path, metadata, cases, records, by_worker)

    return by_worker


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Manager against baselines.")
    parser.add_argument(
        "--worker-model", type=str, required=True, help="Path to worker checkpoint"
    )
    parser.add_argument(
        "--manager-model",
        type=str,
        default="",
        help="Path to trained manager checkpoint (leave empty for untrained)",
    )
    parser.add_argument("--num-cubes", type=int, default=100)
    parser.add_argument("--scramble", type=int, default=14)
    parser.add_argument(
        "--env",
        type=str,
        default=None,
        help="Environment name (e.g. PancakePuzzleBatch). If not provided, inferred from model configs.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run every evaluation this harness offers for the environment: all "
        "three workers against the same puzzles, with backtracking, hybrid and "
        "static schedules enabled. Overrides --worker and the three flags below.",
    )
    parser.add_argument(
        "--manager-only",
        action="store_true",
        help="Evaluate only the plain manager condition: no backtracking, hybrid, "
        "static, random or direct solves. With --all, still on all three workers.",
    )
    parser.add_argument(
        "--backtrack",
        action="store_true",
        help="Evaluate the backtracking version of the manager alongside the baseline.",
    )
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Evaluate the hybrid manager (half the pieces in order, then one full shot).",
    )
    parser.add_argument(
        "--static",
        action="store_true",
        help="Evaluate a static hybrid ordering (the first half of the pieces, then a full shot).",
    )
    parser.add_argument(
        "--worker",
        choices=WORKER_KINDS,
        default="net",
        help="Which worker performs the subgoal solves: the learned network, an "
        "exact pattern database, or the database for the subgoals it covers and "
        "the network above that.",
    )
    parser.add_argument(
        "--pdb",
        type=str,
        default=None,
        help="Pattern database file. Loaded if it exists, otherwise built and "
        "saved there. Ignored when no selected worker needs one.",
    )
    parser.add_argument(
        "--pdb-store",
        type=str,
        default=None,
        help="Directory written by PDB.build_all, holding one fingerprint table "
        "per subgoal. Supersedes --pdb and --pdb-full: with every subgoal "
        "covered there is nothing left for the sub-subset bound to answer.",
    )
    parser.add_argument(
        "--pdb-full",
        type=str,
        default=None,
        help="A separately built FingerprintTable to attach, normally the "
        "complete table for the full mask. That subgoal is then answered "
        "exactly instead of by the sub-subset bound, which saturates on deep "
        "states. Build it with FingerprintTable.build.",
    )
    parser.add_argument(
        "--pdb-max-mask-size",
        type=int,
        default=4,
        help="Largest subgoal to build tables for when the database has to be "
        "built. 4 is about a minute and 1.2 GB.",
    )
    parser.add_argument(
        "--max-expansions",
        type=int,
        default=10_000,
        help="Search budget per subgoal before a solve counts as failed.",
    )
    parser.add_argument(
        "--lambda",
        dest="search_lambda",
        type=float,
        default=1.0,
        help="BWAS path-cost weight lambda in (0, 1], DeepCubeA's notation: OPEN "
        "is ordered by lambda * g + h. 1 is plain A*; DeepCubeA used 0.6 (Rubik's "
        "cube) and 0.8 (15-puzzle). Not applied to an exact pattern database.",
    )
    parser.add_argument(
        "--search-batch-size",
        type=int,
        default=100,
        help="BWAS batch size N: nodes expanded per search iteration. DeepCubeA "
        "used 10,000 (Rubik's cube) and 20,000 (15-puzzle). Not applied to an "
        "exact pattern database.",
    )
    parser.add_argument(
        "--save-file",
        type=str,
        default=None,
        help="Write the run to this JSON path: metadata, the test cases, one "
        "record per attempt and the summary. A directory gets a timestamped "
        "filename; an existing file is never overwritten.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for the scrambles and the random-ordering baseline, so a run "
        "is reproducible and two runs are comparable. Ignored with --test-set.",
    )
    parser.add_argument(
        "--test-set",
        type=str,
        default=None,
        help="Frozen test set to evaluate, written by generate_test_set.py: a "
        "directory of length_*/cases.json folders or a single JSON file. "
        "Replaces generation; --num-cubes, --scramble and --seed are ignored.",
    )
    args = parser.parse_args()

    run_evaluation(
        manager_path=args.manager_model,
        worker_path=args.worker_model,
        num_cubes=args.num_cubes,
        scramble_length=args.scramble,
        backtrack=args.backtrack,
        hybrid=args.hybrid,
        static=args.static,
        env_name=args.env,
        worker_kind=args.worker,
        pdb_path=args.pdb,
        pdb_full_path=args.pdb_full,
        pdb_store_path=args.pdb_store,
        pdb_max_mask_size=args.pdb_max_mask_size,
        max_expansions=args.max_expansions,
        search_lambda=args.search_lambda,
        search_batch_size=args.search_batch_size,
        seed=args.seed,
        test_set=args.test_set,
        run_all=args.all,
        manager_only=args.manager_only,
        save_file=args.save_file,
    )
