"""Reading evaluation runs back out of the JSON that ``evaluate.py`` writes.

This is the only module that knows the file schema. Everything downstream works
on :class:`Run` and the query helpers here, so a change to the saved format is a
change to one file.

Nothing here imports ``hrl_cube`` beyond this package: a figure is reproducible
from a results file alone, with no environment, no model and no GPU. That is
what makes it reproducible at all -- a figure that needs a checkpoint to be
redrawn cannot be redrawn once the checkpoint is gone.
"""

from __future__ import annotations

import glob
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

# Report order, matching ``evaluate.CONDITIONS``. Duplicated rather than imported
# so that reading a results file never pulls in torch.
CONDITIONS = (
    "manager",
    "static",
    "random",
    "no_hrl",
    "manager_backtrack",
    "manager_hybrid",
    "static_hybrid",
)

REQUIRED_KEYS = ("metadata", "cases", "records", "summary")


@dataclass(frozen=True)
class Record:
    """One attempt: one worker, one condition, one puzzle."""

    worker: str
    condition: str
    case: int
    success: bool
    moves: int
    expansions: int
    # Defaulted so results written before per-solve timing still load.
    time: float = 0.0
    reason: str = ""
    tries: int | None = None
    # Per-subgoal entries (see ``evaluate.make_step``); empty in results
    # written before they were recorded.
    steps: tuple = field(default=(), compare=False)


@dataclass(frozen=True)
class Case:
    """One puzzle of the frozen test set."""

    case: int
    scramble_length: int
    ordering: list[int]


@dataclass
class Run:
    """One evaluation run: its parameters, its test set and every attempt."""

    path: Path
    metadata: dict
    cases: list[Case]
    records: list[Record]
    summary: dict

    # -- identity ---------------------------------------------------------
    @property
    def env(self) -> str:
        return self.metadata.get("env", "unknown")

    @property
    def seed(self) -> int | None:
        return self.metadata.get("seed")

    @property
    def num_cubes(self) -> int:
        return self.metadata.get("num_cubes", len(self.cases))

    @property
    def workers(self) -> list[str]:
        """Worker kinds present, in the order the run evaluated them."""
        return list(self.summary)

    @property
    def conditions(self) -> list[str]:
        """Conditions present, in report order."""
        present = {r.condition for r in self.records}
        return [c for c in CONDITIONS if c in present]

    def __repr__(self) -> str:
        return (
            f"Run({self.path.name}, env={self.env}, n={self.num_cubes}, "
            f"seed={self.seed}, workers={self.workers})"
        )


def load_run(path: str | Path) -> Run:
    """Read one results file.

    Raises:
        ValueError: if the file is missing a top-level section, which almost
            always means it predates a schema change rather than being corrupt.
    """
    path = Path(path)
    payload = json.loads(path.read_text())

    missing = [k for k in REQUIRED_KEYS if k not in payload]
    if missing:
        raise ValueError(f"{path} is missing {missing}; written by an older evaluate.py?")

    return Run(
        path=path,
        metadata=payload["metadata"],
        cases=[Case(**c) for c in payload["cases"]],
        records=[
            Record(**{**r, "steps": tuple(r.get("steps", ()))})
            for r in payload["records"]
        ],
        summary=payload["summary"],
    )


def load_runs(patterns: str | list[str]) -> list[Run]:
    """Read every file matching one or more globs, newest last.

    Raises:
        FileNotFoundError: if nothing matched. A figure silently drawn from zero
            runs is worse than one that fails.
    """
    if isinstance(patterns, str):
        patterns = [patterns]

    paths: list[Path] = []
    for pattern in patterns:
        if Path(pattern).is_dir():
            pattern = str(Path(pattern) / "*.json")
        paths.extend(Path(p) for p in sorted(glob.glob(pattern)))

    if not paths:
        raise FileNotFoundError(f"no results files matched {patterns}")

    return [load_run(p) for p in sorted(set(paths), key=lambda p: p.stat().st_mtime)]


def latest_run(patterns: str | list[str] = "results/*.json") -> Run:
    """The most recently written run matching the pattern."""
    return load_runs(patterns)[-1]


# -- querying ------------------------------------------------------------------


def select(
    run: Run,
    worker: str | None = None,
    condition: str | None = None,
    success: bool | None = None,
) -> list[Record]:
    """Records matching every supplied filter."""
    return [
        r
        for r in run.records
        if (worker is None or r.worker == worker)
        and (condition is None or r.condition == condition)
        and (success is None or r.success == success)
    ]


def solve_rate(run: Run, worker: str, condition: str) -> tuple[int, int]:
    """``(successes, attempts)`` -- the counts, not the ratio.

    Returned as counts because the interval below needs both, and because a rate
    on its own hides how many puzzles it was measured on.
    """
    rows = select(run, worker=worker, condition=condition)
    return sum(1 for r in rows if r.success), len(rows)


def wilson_interval(successes: int, attempts: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion.

    Wilson rather than the normal approximation because solve rates live near 0
    and 1, where the normal interval runs past the ends of the scale and is
    badly wrong for small ``n`` -- which is exactly the regime of a 100-puzzle
    test set at a 95% solve rate.

    Returns:
        ``(low, high)``, both in ``[0, 1]``. An empty sample gives ``(0, 1)``:
        no information, rather than a false point estimate.
    """
    if attempts == 0:
        return 0.0, 1.0

    p = successes / attempts
    denom = 1 + z**2 / attempts
    center = (p + z**2 / (2 * attempts)) / denom
    margin = z * math.sqrt(p * (1 - p) / attempts + z**2 / (4 * attempts**2)) / denom
    low = max(0.0, center - margin)
    high = min(1.0, center + margin)

    # The interval provably brackets p -- it is the set of p0 the observation is
    # consistent with, and p is always consistent with itself. Floating point can
    # still land a bound a few ulps the wrong side of it at p = 0 or p = 1: at
    # 100/100 the upper bound comes out 0.9999999999999999, which makes an error
    # magnitude like ``high - p`` negative and breaks every consumer that expects
    # a distance. Re-imposing the property repairs that and changes nothing else.
    return min(low, p), max(high, p)


def paired(run: Run, worker_a: str, worker_b: str, condition: str) -> list[tuple[Record, Record]]:
    """Attempts on the same puzzle by two workers, matched on ``case``.

    The frozen test set is what makes this possible, and it is the only honest
    way to compare: averaging two workers over the puzzles each happened to
    finish compares them on different problems.
    """
    by_case_a = {r.case: r for r in select(run, worker=worker_a, condition=condition)}
    by_case_b = {r.case: r for r in select(run, worker=worker_b, condition=condition)}
    return [
        (by_case_a[c], by_case_b[c]) for c in sorted(by_case_a.keys() & by_case_b.keys())
    ]


def common_cases(run: Run, workers: list[str], condition: str) -> set[int]:
    """Puzzles that *every* listed worker solved under ``condition``.

    A cost distribution taken over each worker's own successes compares them on
    different puzzles: a worker that solves 62 of 100 is measured on the 62 it
    found easy, which flatters it against one measured on all 100. Restricting
    to the shared subset is what makes a cost comparison mean anything, and it
    is only possible because the test set is frozen.
    """
    sets = [
        {r.case for r in select(run, worker=w, condition=condition, success=True)}
        for w in workers
    ]
    return set.intersection(*sets) if sets else set()


def values(
    run: Run,
    worker: str,
    condition: str,
    field: str = "expansions",
    success_only: bool = True,
    cases: set[int] | None = None,
) -> list[int]:
    """One field's values, optionally restricted to a set of puzzles.

    ``success_only`` defaults to true because a failed attempt's cost is
    censored: the search stopped at a budget rather than at an answer, so the
    number is a lower bound on what solving would have cost, not a measurement
    of it. Mixing the two plots the budget, not the algorithm.
    """
    rows = select(run, worker=worker, condition=condition,
                  success=True if success_only else None)
    if cases is not None:
        rows = [r for r in rows if r.case in cases]
    return [getattr(r, field) for r in rows]


def failures_by_step(run: Run, worker: str, condition: str) -> dict[int, int]:
    """How many failures stopped at each step of the schedule.

    Reads the ``reason`` string the solvers write, which names the step a solve
    gave up on. This is the localisation that turns "70% solved" into "every
    failure was the seventh subgoal".
    """
    counts: dict[int, int] = {}
    for r in select(run, worker=worker, condition=condition, success=False):
        # "Worker failed to solve piece 6 at step 7"
        if " at step " not in r.reason:
            continue
        try:
            step = int(r.reason.rsplit(" at step ", 1)[1].strip(" ."))
        except ValueError:
            continue
        counts[step] = counts.get(step, 0) + 1
    return dict(sorted(counts.items()))


def scramble_lengths(run: Run) -> dict[int, int]:
    """``case -> scramble_length``, for conditioning a figure on difficulty.

    ``--scramble`` is a ceiling, not a setting: the environment samples a length
    uniformly in ``[0, max_len]`` per puzzle, so an unconditioned mean mixes
    near-solved puzzles with hard ones.
    """
    return {c.case: c.scramble_length for c in run.cases}


def by_scramble_length(run: Run, records: list[Record]) -> dict[int, list[Record]]:
    """Records binned by the scramble length of the puzzle each belongs to.

    Keyed by every length the test set holds, with an empty list where a length
    saw no attempts -- so a figure over all lengths keeps its gaps visible
    instead of silently collapsing to the lengths that happen to have data.
    """
    lengths = scramble_lengths(run)
    bins: dict[int, list[Record]] = {length: [] for length in lengths.values()}
    for r in records:
        bins.setdefault(lengths.get(r.case, r.case), []).append(r)
    return dict(sorted(bins.items()))
