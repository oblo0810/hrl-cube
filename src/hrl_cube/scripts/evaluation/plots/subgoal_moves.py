"""Züge je Teilziel: Mittelwert und Anteil über der intuitiven Grenze.

For every puzzle, worker and manager, and for every subgoal position, counts
how often the worker reached that subgoal, the mean number of moves it took and
how many of those subgoals needed more than ``--limit`` moves (five by default,
the "intuitive" bound of @sec:objective). An ``all`` row per manager pools every
position.

Every *reached* subgoal counts, including those of solves that failed later:
the moves of a reached subgoal are valid whatever happens after it. A failed
subgoal has no moves and is not counted.

Run it::

    uv run python -m hrl_cube.scripts.evaluation.plots.subgoal_moves \\
        --run results/env_all_2026-11-19_22-35-13.json \\
              results/env_all_2026-11-20_07-37-55.json \\
              results/env_all_2026-11-26_07-46-00.json \\
        --blind results/env_all_manager_2026-11-23_10-31-05.json \\
                results/env_all_manager_2026-11-23_11-08-39.json \\
                results/env_all_manager_2026-11-23_12-22-15.json \\
        --pdb-trained results/env_all_manager_2026-11-27_13-27-52.json

The thesis table uses the hard test set (random states)::

    uv run python -m hrl_cube.scripts.evaluation.plots.subgoal_moves \\
        --run results/cube2_random_net_2026-12-14.json \\
              results/cube2_random_pdb_2026-12-15.json \\
              results/cube2_random_pdb_variants_2026-12-17.json \\
              results/fifteen_random_net_2026-12-14.json \\
              results/pancake_random_net.json \\
        --blind results/cube2_random_blind_net_2026-12-17.json \\
                results/cube2_random_blind_pdb_2026-12-17.json \\
                results/fifteen_random_blind_2026-12-17.json \\
                results/pancake_random_blind_2026-12-17.json \\
        --pdb-trained results/cube2_random_spdb_manager_2026-12-15.json \\
                      results/cube2_random_pdb_spdb_manager_2026-12-17.json \\
        --out <thesis>/data/subgoal_moves_hard.csv

Several runs of one puzzle (e.g. one per worker) are combined. If two runs
hold the same manager and worker, the one given first is used.

Besides the CSV with every position it writes the pooled ``all`` rows of the
DNN and SPDB workers as a Typst table for the thesis
(``tables/subgoal_moves.typ``).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from hrl_cube.scripts.evaluation.plots import load, style

ENVS = {
    "Cube2x2Batch": "2x2x2 Rubik's Cube",
    "FifteenPuzzleBatch": "15-Puzzle",
    "PancakePuzzleBatch": "Pancake-Puzzle",
}

# (source, condition, name, environments it is shown for), as in the thesis.
APPROACHES = (
    ("run", "no_hrl", "One-Shot", None),
    ("run", "static", "Statisch", None),
    ("run", "random", "Random", None),
    ("run", "manager", "DNN-Manager", None),
    ("run", "manager_backtrack", "DNN-Manager + Backtracking", None),
    ("run", "manager_hybrid", "DNN-Manager, hybrid", {"Cube2x2Batch"}),
    ("blind", "manager", "Blinder Manager", None),
    ("pdb_trained", "manager", "SPDB-trainierter Manager", {"Cube2x2Batch"}),
)


def rows_for(run: load.Run, worker: str, condition: str, limit: int) -> list[dict]:
    """One row per subgoal position plus an ``all`` row, or none if absent."""
    records = load.select(run, worker=worker, condition=condition)
    if not records:
        return []
    by_position: dict[int, list[int]] = {}
    for record in records:
        for position, step in enumerate(record.steps, start=1):
            by_position.setdefault(position, []).append(step["moves"])

    def row(subgoal: str, moves: list[int]) -> dict:
        moves_arr = np.asarray(moves)
        over = int((moves_arr > limit).sum())
        return {
            "subgoal": subgoal,
            "reached": len(moves),
            "mean_moves": round(float(moves_arr.mean()), 2) if len(moves) else None,
            "over_limit": over,
            "share_over_limit": round(over / len(moves), 4) if len(moves) else None,
        }

    out = [row(str(p), by_position[p]) for p in sorted(by_position)]
    out.append(row("all", [m for p in sorted(by_position) for m in by_position[p]]))
    return out


# Workers in the thesis table, with their column group labels.
TABLE_WORKERS = {"net": '#gls("dnn")-_Worker_', "pdb": '#gls("spdb")-_Worker_'}

# Table labels of the approaches, in the thesis' wording.
TABLE_LABELS = {
    "One-Shot": "One-Shot-_Manager_",
    "Statisch": "Statischer _Manager_",
    "Random": "Random-_Manager_",
    "DNN-Manager": '#gls("dnn")-_Manager_',
    "DNN-Manager + Backtracking": '#gls("dnn")-_Manager_ + Backtracking',
    "DNN-Manager, hybrid": '#gls("dnn")-_Manager_, hybrid',
    "Blinder Manager": "Blinder _Manager_",
    "SPDB-trainierter Manager": '#gls("spdb")-trainierter _Manager_',
}

# Labels that differ for one puzzle, keyed by (approach, puzzle). On the cube
# the static manager solves the last layer in one subgoal, like CLL.
LABEL_OVERRIDES = {
    ("Statisch", "2x2x2 Rubik's Cube"): "Statischer _Manager_ (CLL-artig)",
}


def _decimal(value: float, places: int) -> str:
    """German number format: comma decimals."""
    return f"{value:.{places}f}".replace(".", ",")


def build_table(table: list[dict], sources: list[str]) -> str:
    """Typst table: per puzzle and manager, mean moves and share above the limit."""
    pooled = {
        (r["puzzle"], r["manager"], r["worker"]): r for r in table if r["subgoal"] == "all"
    }
    lines = [
        "// Generated by hrl_cube.scripts.evaluation.plots.subgoal_moves -- do not edit by hand.",
        "// Sources:",
        *(f"//   {s}" for s in sources),
        '#import "../lib/thesis.typ": gls',
        "#text(size: 0.9em, table(",
        "  columns: (1fr, auto, auto, auto, auto),",
        "  align: (left, right, right, right, right),",
        "  stroke: none,",
        "  inset: (x: 0.45em, y: 0.32em),",
        "  table.hline(stroke: 0.8pt),",
        "  table.header(",
        "    table.cell(rowspan: 2, align: left + bottom)[*Manager*],",
        *(f"    table.cell(colspan: 2, align: center)[*{w}*]," for w in TABLE_WORKERS.values()),
        "    table.hline(start: 1, stroke: 0.4pt),",
        "    " + ", ".join(["[*Ø Züge*], [*> 5 Züge*]"] * len(TABLE_WORKERS)) + ",",
        "  ),",
        "  table.hline(stroke: 0.5pt),",
    ]
    for i, puzzle in enumerate(ENVS.values()):
        managers = [m for (p, m, w) in pooled if p == puzzle and w == "net"]
        if not managers:
            continue
        if i:
            lines.append("  table.hline(stroke: 0.5pt),")
        lines.append(f"  table.cell(colspan: 5)[_{puzzle}_],")
        for manager in managers:
            cells = []
            for worker in TABLE_WORKERS:
                r = pooled.get((puzzle, manager, worker))
                if r is None:
                    cells += ["--", "--"]
                else:
                    cells += [
                        _decimal(float(r["mean_moves"]), 1),
                        _decimal(float(r["share_over_limit"]) * 100, 1) + " %",
                    ]
            label = LABEL_OVERRIDES.get((manager, puzzle), TABLE_LABELS[manager])
            lines.append(f"  [{label}], " + ", ".join(f"[{c}]" for c in cells) + ",")
    lines += ["  table.hline(stroke: 0.8pt),", "))", ""]
    return "\n".join(lines)


def by_env(paths: list[str]) -> dict[str, list[load.Run]]:
    """Runs per environment; one puzzle may have several (e.g. one per worker)."""
    out: dict[str, list[load.Run]] = {}
    for path in paths:
        run = load.load_run(path)
        out.setdefault(run.env, []).append(run)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", nargs="+", required=True, help="evaluate.py --all results.")
    parser.add_argument("--blind", nargs="*", default=[], help="Blind manager runs.")
    parser.add_argument("--pdb-trained", nargs="*", default=[], help="SPDB-trained manager runs.")
    parser.add_argument("--limit", type=int, default=5, help="Moves per subgoal still intuitive.")
    parser.add_argument(
        "--out",
        default=None,
        help="CSV to write. Defaults to data/subgoal_moves.csv in the thesis directory.",
    )
    parser.add_argument(
        "--table",
        default=None,
        help="Typst table to write. Defaults to tables/subgoal_moves.typ in the thesis directory.",
    )
    args = parser.parse_args()

    sources = {
        "run": by_env(args.run),
        "blind": by_env(args.blind),
        "pdb_trained": by_env(args.pdb_trained),
    }

    table = []
    for env, puzzle in ENVS.items():
        for source, condition, name, only in APPROACHES:
            if only is not None and env not in only:
                continue
            taken: set[str] = set()  # workers already filled for this manager
            for run in sources[source].get(env, []):
                for worker in run.workers:
                    if worker in taken:
                        # A later run repeating a condition is skipped: the
                        # first run given on the command line wins.
                        continue
                    rows = rows_for(run, worker, condition, args.limit)
                    if rows:
                        taken.add(worker)
                    for r in rows:
                        table.append({"puzzle": puzzle, "worker": worker, "manager": name, **r})

    out = Path(args.out or style.DEFAULT_PAPER_DIR / "data" / "subgoal_moves.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f"Wrote {len(table)} rows to {out}")

    source_paths = [*args.run, *args.blind, *args.pdb_trained]
    table_out = Path(args.table or style.DEFAULT_PAPER_DIR / "tables" / "subgoal_moves.typ")
    table_out.parent.mkdir(parents=True, exist_ok=True)
    table_out.write_text(build_table(table, source_paths))
    print(f"Wrote {table_out}")


if __name__ == "__main__":
    main()
