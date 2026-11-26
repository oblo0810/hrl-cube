"""Grid search over DeepCubeA's BWAS lambda and the per-subgoal expansion budget M.

Every grid point is one ``run_evaluation`` call on the same frozen test set,
written to its own JSON file named after the point. A point whose file already
exists is skipped, so an interrupted sweep resumes where it stopped instead of
starting over.

After the sweep, ``summary.csv`` holds one row per (lambda, M, condition) with
the solve rate, average moves and average expansions -- the table the
hyperparameters are picked from.
"""

import argparse
import csv
import json
from pathlib import Path

from hrl_cube.scripts.evaluation.evaluate import run_evaluation


def point_path(out: Path, search_lambda: float, max_expansions: int) -> Path:
    return out / f"lambda_{search_lambda:g}_M{max_expansions}.json"


def write_summary(out: Path, lambdas: list[float], budgets: list[int]) -> Path:
    """Collect every finished grid point into one flat CSV."""
    rows = []
    for search_lambda in lambdas:
        for max_expansions in budgets:
            path = point_path(out, search_lambda, max_expansions)
            if not path.exists():
                continue
            with open(path) as f:
                summary = json.load(f)["summary"]
            for worker, conditions in summary.items():
                for condition, data in conditions.items():
                    rows.append(
                        {
                            "lambda": search_lambda,
                            "M": max_expansions,
                            "worker": worker,
                            "condition": condition,
                            "solve_rate": round(data["solve_rate"], 4),
                            "successes": data["successes"],
                            "attempts": data["attempts"],
                            "avg_moves": round(data["avg_moves"], 2),
                            "avg_expansions": round(data["avg_expansions"], 1),
                        }
                    )

    summary_path = out / "summary.csv"
    if rows:
        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Grid search over BWAS lambda and max expansions M."
    )
    parser.add_argument("--worker-model", type=str, required=True)
    parser.add_argument("--manager-model", type=str, required=True)
    parser.add_argument("--test-set", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--lambdas", type=str, default="0.4,0.6,0.8,1.0")
    parser.add_argument("--budgets", type=str, default="100,1000,10000")
    parser.add_argument("--search-batch-size", type=int, default=100)
    parser.add_argument(
        "--no-extra",
        action="store_true",
        help="Skip the backtracking, hybrid and static-hybrid conditions.",
    )
    args = parser.parse_args()

    lambdas = [float(x) for x in args.lambdas.split(",")]
    budgets = [int(x) for x in args.budgets.split(",")]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Cheapest budgets first, so the bulk of the grid is in before the
    # expensive points start.
    for max_expansions in budgets:
        for search_lambda in lambdas:
            path = point_path(out, search_lambda, max_expansions)
            if path.exists():
                print(f"Skipping lambda={search_lambda:g} M={max_expansions}: {path} exists")
                continue

            print(f"\n### lambda={search_lambda:g}  M={max_expansions}", flush=True)
            run_evaluation(
                manager_path=args.manager_model,
                worker_path=args.worker_model,
                backtrack=not args.no_extra,
                hybrid=not args.no_extra,
                static=not args.no_extra,
                worker_kind="net",
                max_expansions=max_expansions,
                search_lambda=search_lambda,
                search_batch_size=args.search_batch_size,
                test_set=args.test_set,
                save_file=str(path),
            )
            write_summary(out, lambdas, budgets)

    print(f"\nSummary written to {write_summary(out, lambdas, budgets)}")


if __name__ == "__main__":
    main()
