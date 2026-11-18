"""Score an evaluation run on the thesis' four interpretability criteria.

``evaluate.py`` records, for every attempt, the subgoals it reached and the
moves the worker spent on each. This reads those steps back and scores every
(worker, condition) pair on the criteria of the thesis (Zielsetzung):

Zieltransparenz      how many subgoals a solve is cut into, and how many
                     pieces each one places.
Konsistenz           the share of solves that follow the most common subgoal
                     order, and how far the others deviate from it (Spearman
                     footrule against that order: mean and standard deviation).
Kognitiver Horizont  the share of subgoals reached in at most ``--horizon``
                     moves, and the share of solves where every subgoal was.
Makro-Repertoire     the subgoals that needed more than ``--horizon`` moves,
                     i.e. the ones not reachable by intuition: how many distinct
                     move sequences they used, and how few cover half and 90%
                     of them.

Everything is computed over the *solved* attempts, so every score describes
a complete solve, and all conditions are scored on the same frozen test set
the run used. Two caveats belong next to any number this prints: a sequence
is identified by its literal moves, so two sequences that differ only by a
symmetry of the puzzle count as two; and a condition whose schedule is fixed
by construction (``static``, ``static_hybrid``, a blind manager) is consistent
by construction too.

Usage:
    python -m hrl_cube.scripts.evaluation.criteria results/run.json
    python -m hrl_cube.scripts.evaluation.criteria results/run.json --horizon 5 --save results/run_criteria.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from hrl_cube.scripts.evaluation.plots.load import Record, Run, load_run, select

DEFAULT_HORIZON = 5


def schedule_of(steps: list[dict] | tuple[dict, ...]) -> tuple[tuple[int, ...], ...]:
    """The order a solve placed its pieces in, as a sequence of piece groups."""
    return tuple(tuple(step["pieces"]) for step in steps)


def placement(schedule: tuple[tuple[int, ...], ...], num_pieces: int) -> list[int]:
    """``out[p]`` is the step at which piece ``p`` was placed, -1 if never.

    Pieces placed together share a step, so a grouped schedule compares with a
    one-piece-per-step schedule without any special case.
    """
    out = [-1] * num_pieces
    for step, group in enumerate(schedule):
        for piece in group:
            out[piece] = step
    return out


def footrule(
    a: tuple[tuple[int, ...], ...], b: tuple[tuple[int, ...], ...], num_pieces: int
) -> int:
    """Spearman footrule: how far, in steps, the pieces moved between two orders.

    Zero means the same order. It compares *when* each piece was placed, not
    which label sits at each step, so it does not depend on how the pieces are
    numbered.
    """
    pa, pb = placement(a, num_pieces), placement(b, num_pieces)
    return sum(abs(x - y) for x, y in zip(pa, pb))


def transparency(records: list[Record]) -> dict:
    """How finely the solves are cut into subgoals."""
    subgoals = [len(r.steps) for r in records]
    sizes = [len(step["pieces"]) for r in records for step in r.steps]
    return {
        "mean_subgoals": statistics.fmean(subgoals),
        "mean_pieces_per_subgoal": statistics.fmean(sizes),
        "max_pieces_per_subgoal": max(sizes),
    }


def consistency(records: list[Record], num_pieces: int) -> dict:
    """How often the solves follow one order, and how far the rest stray."""
    schedules = [schedule_of(r.steps) for r in records]
    counts = Counter(schedules)
    modal, modal_count = counts.most_common(1)[0]
    distances = [footrule(s, modal, num_pieces) for s in schedules]
    return {
        "distinct_orders": len(counts),
        "modal_order": [list(group) for group in modal],
        "modal_share": modal_count / len(schedules),
        "footrule_mean": statistics.fmean(distances),
        "footrule_std": statistics.pstdev(distances),
    }


def horizon(records: list[Record], limit: int) -> dict:
    """How many subgoals stay within the human planning horizon.

    Subgoals the worker reached in zero moves -- the piece was already in place
    -- are trivially within it, so the share is also given without them.
    """
    moves = [step["moves"] for r in records for step in r.steps]
    nontrivial = [m for m in moves if m > 0]
    return {
        "subgoals": len(moves),
        "share_within": sum(m <= limit for m in moves) / len(moves),
        "share_within_nontrivial": (
            sum(m <= limit for m in nontrivial) / len(nontrivial) if nontrivial else 1.0
        ),
        "share_solves_all_within": sum(
            all(step["moves"] <= limit for step in r.steps) for r in records
        )
        / len(records),
        "mean_moves": statistics.fmean(moves),
        "median_moves": statistics.median(moves),
        "max_moves": max(moves),
    }


def coverage_count(counts: Counter, share: float) -> int:
    """How many of the most frequent sequences it takes to cover ``share`` of all uses."""
    total = sum(counts.values())
    covered = 0
    for needed, (_, count) in enumerate(counts.most_common(), start=1):
        covered += count
        if covered >= share * total:
            return needed
    return len(counts)


def macros(records: list[Record], limit: int, top: int) -> dict:
    """The move sequences of the subgoals that are beyond the horizon."""
    paths = Counter(
        step["path"] for r in records for step in r.steps if step["moves"] > limit
    )
    uses = sum(paths.values())
    return {
        "subgoals_beyond_horizon": uses,
        "distinct_sequences": len(paths),
        "sequences_for_50pct": coverage_count(paths, 0.5) if uses else 0,
        "sequences_for_90pct": coverage_count(paths, 0.9) if uses else 0,
        "top": [{"path": path, "uses": count} for path, count in paths.most_common(top)],
    }


def score(records: list[Record], num_pieces: int, limit: int, top: int) -> dict | None:
    """All four criteria for one (worker, condition), or ``None`` without solves."""
    solved = [r for r in records if r.success and r.steps]
    if not solved:
        return None
    return {
        "solves": len(solved),
        "attempts": len(records),
        "transparency": transparency(solved),
        "consistency": consistency(solved, num_pieces),
        "horizon": horizon(solved, limit),
        "macros": macros(solved, limit, top),
    }


def num_pieces_of(run: Run) -> int:
    """Pieces per puzzle, from the metadata or, for older runs, from the steps."""
    if "mask_dim" in run.metadata:
        return int(run.metadata["mask_dim"])
    return 1 + max(p for r in run.records for step in r.steps for p in step["pieces"])


def score_run(run: Run, limit: int = DEFAULT_HORIZON, top: int = 5) -> dict:
    """``worker -> condition -> criteria`` for every pair the run evaluated."""
    if not any(r.steps for r in run.records):
        raise ValueError(
            f"{run.path} has no per-subgoal steps; it was written before "
            "evaluate.py recorded them -- rerun the evaluation"
        )
    num_pieces = num_pieces_of(run)
    scores: dict[str, dict] = {}
    for worker in run.workers:
        for condition in run.conditions:
            rows = select(run, worker=worker, condition=condition)
            if rows:
                scores.setdefault(worker, {})[condition] = score(
                    rows, num_pieces, limit, top
                )
    return scores


def print_scores(scores: dict, run: Run, limit: int) -> None:
    print("=" * 96)
    print(f"  INTERPRETABILITY CRITERIA   env={run.env}  n={run.num_cubes}  horizon={limit}")
    print(f"  {run.path}")
    print("=" * 96)
    header = (
        f"  {'condition':<18}{'solved':>8}{'subgoals':>9}{'pcs/sg':>8}"
        f"{'modal':>8}{'footrule':>14}{'<=H':>7}{'<=H*':>7}{'all<=H':>8}"
        f"{'macros':>8}{'for 90%':>9}"
    )
    for worker, by_condition in scores.items():
        print(f"\n[worker={worker}]")
        print(header)
        for condition, s in by_condition.items():
            if s is None:
                print(f"  {condition:<18}{'0':>8}   (no solves)")
                continue
            t, c, h, m = s["transparency"], s["consistency"], s["horizon"], s["macros"]
            print(
                f"  {condition:<18}{s['solves']:>8}"
                f"{t['mean_subgoals']:>9.1f}{t['mean_pieces_per_subgoal']:>8.2f}"
                f"{c['modal_share'] * 100:>7.1f}%"
                f"{c['footrule_mean']:>7.1f}±{c['footrule_std']:<6.1f}"
                f"{h['share_within'] * 100:>6.1f}%{h['share_within_nontrivial'] * 100:>6.1f}%"
                f"{h['share_solves_all_within'] * 100:>7.1f}%"
                f"{m['distinct_sequences']:>8}{m['sequences_for_90pct']:>9}"
            )
    print(
        "\n  modal: share of solves in the most common order;  footrule: distance to it"
        " (mean ± std)\n  <=H: subgoals within the horizon;  <=H*: the same without"
        " zero-move subgoals;\n  all<=H: solves with every subgoal within it;  macros:"
        " distinct sequences beyond it;\n  for 90%: how many of them cover 90% of their uses\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", help="Results file written by evaluate.py --save-file")
    parser.add_argument(
        "--horizon",
        type=int,
        default=DEFAULT_HORIZON,
        help="Most moves a subgoal may take to count as intuitive (default 5).",
    )
    parser.add_argument(
        "--top", type=int, default=5, help="Most frequent macros to keep per condition."
    )
    parser.add_argument(
        "--save", type=str, default=None, help="Write the scores to this JSON file."
    )
    args = parser.parse_args()

    run = load_run(args.results)
    scores = score_run(run, args.horizon, args.top)
    print_scores(scores, run, args.horizon)

    if args.save:
        payload = {
            "results": str(run.path),
            "horizon": args.horizon,
            "metadata": run.metadata,
            "scores": scores,
        }
        Path(args.save).write_text(json.dumps(payload, indent=2))
        print(f"Wrote {args.save}")


if __name__ == "__main__":
    main()
