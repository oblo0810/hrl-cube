"""A*-Expansionen: how much search each approach needed.

A box per worker within each condition, on a symmetric-log axis.

Three decisions shape this figure, and each of them changes what it claims.

*Distributions, not means.* Search cost is heavily skewed -- most puzzles are
easy and a few are not -- so a mean sits above the great majority of the data
and describes none of it. The box shows the median and quartiles, the whiskers
1.5 IQR, and the outliers stay visible because the expensive puzzles are the
interesting ones.

*Only solved puzzles, and only those every worker solved.* A failed attempt's
cost is censored -- the search stopped at a budget, not at an answer -- so its
number is a lower bound and not comparable. But dropping failures alone would
measure each worker on the puzzles it personally found easy, so by default the
comparison is restricted to the puzzles all shown workers solved. The remaining
``n`` is printed under each condition, since it differs between them.

*No budget line.* ``--max-expansions`` caps each *subgoal* search, not the
puzzle, so a puzzle solved in eight subgoals can legitimately cost more than the
budget -- ``split`` reaches 10,891 against a 10,000 cap. A line drawn there
would read as a limit that was breached.

Run it::

    uv run python -m hrl_cube.scripts.evaluation.plots.expansions \\
        --run results/Cube2x2Batch_all_2026-10-06_13-47-14.json
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt

from hrl_cube.scripts.evaluation.plots import load, output, style

MODULE = "hrl_cube.scripts.evaluation.plots.expansions"


def plot_expansions(
    run: load.Run,
    conditions: list[str] | None = None,
    workers: list[str] | None = None,
    shared_cases: bool = True,
    short_labels: bool = True,
):
    """Box plots of per-puzzle expansion counts, grouped by condition.

    Args:
        run: The run to draw.
        conditions: Conditions to show. Defaults to all, in report order.
        workers: Worker kinds to show. Defaults to all.
        shared_cases: Restrict each condition to the puzzles every shown worker
            solved. Turning this off compares workers on different puzzles.
        short_labels: Use the abbreviated condition names.

    Returns:
        The ``Figure``, not yet saved.
    """
    conditions = conditions or run.conditions
    workers = workers or run.workers
    if not conditions or not workers:
        raise ValueError(f"{run.path} holds no matching conditions or workers")

    fig, ax = plt.subplots(figsize=style.figure_size(aspect=0.58))

    width = 0.8 / len(workers)
    offsets = [(i - (len(workers) - 1) / 2) * width for i in range(len(workers))]
    counts: list[int] = []

    for position, condition in enumerate(conditions):
        cases = load.common_cases(run, workers, condition) if shared_cases else None
        counts.append(len(cases) if cases is not None else -1)

        for worker, offset in zip(workers, offsets):
            data = load.values(run, worker, condition, "expansions", cases=cases)
            if not data:
                continue

            color = style.worker_color(worker)
            ax.boxplot(
                [data],
                positions=[position + offset],
                widths=width * 0.85,
                patch_artist=True,
                showfliers=True,
                boxprops={"facecolor": color, "edgecolor": color, "linewidth": 0.6},
                medianprops={"color": "white", "linewidth": 1.0},
                whiskerprops={"color": color, "linewidth": 0.6},
                capprops={"color": color, "linewidth": 0.6},
                # Outliers are the expensive puzzles, so they are drawn small and
                # semi-transparent rather than hidden.
                flierprops={
                    "marker": "o",
                    "markersize": 1.8,
                    "markerfacecolor": color,
                    "markeredgecolor": "none",
                    "alpha": 0.5,
                },
            )

    # Symlog rather than log: an already-solved puzzle costs 0 expansions, which
    # a log axis cannot place. Below 1 the scale is linear, so those rows sit on
    # the baseline instead of being dropped or silently clipped to 1.
    # ``linscale`` keeps the linear band narrow. Left at its default the stretch
    # between 0 and 1 takes a quarter of the figure's height to show a single
    # decade's worth of nothing, and squashes the boxes that carry the result.
    ax.set_yscale("symlog", linthresh=1, linscale=0.25)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("A*-Expansionen je Rätsel")

    labels = []
    for condition, n in zip(conditions, counts):
        label = style.condition_label(condition, short=short_labels)
        labels.append(f"{label}\n(n = {n})" if n >= 0 else label)
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.5, len(conditions) - 0.5)
    ax.grid(axis="x", visible=False)

    # boxplot draws no legend of its own, so the worker key is built by hand.
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=style.worker_color(w), edgecolor="none")
        for w in workers
    ]
    ax.legend(
        handles,
        [style.worker_label(w) for w in workers],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncols=min(len(workers), 3),
        borderaxespad=0.0,
    )

    if shared_cases:
        # Below the ticks rather than beside the legend: the legend spans the
        # full width, so anything right-aligned on that line lands on top of it.
        ax.set_xlabel(
            "nur Rätsel, die alle Worker gelöst haben",
            fontsize=style.SMALL_SIZE_PT,
            color=style.NEUTRAL,
        )

    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--run",
        default="results/*.json",
        help="Results file, or a glob; the most recent match is used.",
    )
    parser.add_argument(
        "--plots-root", default=str(output.PLOTS_ROOT), help="Root for figure output."
    )
    parser.add_argument(
        "--name", default="expansionen", help="Filename stem, without an extension."
    )
    parser.add_argument(
        "--conditions",
        default=None,
        help="Comma-separated subset, e.g. manager,random,no_hrl.",
    )
    parser.add_argument(
        "--workers", default=None, help="Comma-separated subset, e.g. net,pdb."
    )
    parser.add_argument(
        "--all-cases",
        action="store_true",
        help="Use every solved puzzle per worker instead of only "
        "those all shown workers solved. Faster to read, but "
        "the workers are then measured on different puzzles.",
    )
    parser.add_argument(
        "--full-labels", action="store_true", help="Use the long condition names."
    )
    args = parser.parse_args()

    run = load.latest_run(args.run)
    print(f"Drawing {run}")

    style.apply()
    fig = plot_expansions(
        run,
        conditions=args.conditions.split(",") if args.conditions else None,
        workers=args.workers.split(",") if args.workers else None,
        shared_cases=not args.all_cases,
        short_labels=not args.full_labels,
    )

    files, manifest = output.save_figure(
        fig,
        run,
        args.name,
        module=MODULE,
        options={
            "conditions": args.conditions,
            "workers": args.workers,
            "shared_cases": not args.all_cases,
            "full_labels": args.full_labels,
        },
        root=args.plots_root,
    )
    for path in files:
        print(f"Wrote {path}")
    print(f"Manifest {manifest}")


if __name__ == "__main__":
    main()
