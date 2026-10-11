"""Zeit je Scramble-Länge: how long the attempts took at each difficulty.

One worker, one condition, one bar per scramble length: the mean wall-clock
time over *all* attempts at that length, failures included.

Failures included, unlike the moves figure. A failed attempt's ``moves`` is
``-1``, a sentinel rather than a measurement, and cannot be averaged; its
``time`` is different -- the search genuinely spent that time, most of a
budget-limited failure being the budget being burned. Dropping failures
would measure each length on the puzzles the worker personally found quick,
which is exactly the lengths where the bar should be at its highest. The
``n`` under each tick is the attempt count the mean was taken over.

Worth keeping in mind when reading the bars: time measures the *search*, so
a bar rises with expansions, not with optimal solution length -- an exact
worker that descends straight to the goal is fast for a different reason
than a lucky puzzle is.

Run it::

    uv run python -m hrl_cube.scripts.evaluation.plots.time_by_length \\\\
        --run results/env_all_2026-10-09_16-03-10.json \\\\
        --worker net --condition manager

The figure lands in ``plots/<results file stem>/`` beside a manifest naming the
data it was drawn from.
"""

from __future__ import annotations

import argparse

from matplotlib.ticker import FuncFormatter

import matplotlib.pyplot as plt

from hrl_cube.scripts.evaluation.plots import load, output, style

MODULE = "hrl_cube.scripts.evaluation.plots.time_by_length"


def plot_time_by_length(
    run: load.Run,
    worker: str,
    condition: str,
    show_n: bool = True,
):
    """Bars of mean attempt time, one per scramble length.

    Args:
        run: The run to draw.
        worker: The single worker kind to show.
        condition: The single condition to show.
        show_n: Note each bar's attempt count under its tick.

    Returns:
        The ``Figure``, not yet saved.
    """
    rows = load.select(run, worker=worker, condition=condition)
    if not rows:
        raise ValueError(
            f"{run.path} holds no records for worker {worker!r} under "
            f"condition {condition!r}"
        )
    if not any(r.time > 0 for r in rows):
        # Times were only written once per-solve timing landed in evaluate.py;
        # a zero everywhere means an older file, whose bars would all be drawn
        # at height zero and read as "instant" rather than "unmeasured".
        raise ValueError(
            f"{run.path} predates per-solve timing -- every record for worker "
            f"{worker!r} under condition {condition!r} has time 0.0"
        )

    # Every length the test set holds, so a length without attempts keeps its
    # place as a gap rather than the axis collapsing around the easy lengths.
    bins = load.by_scramble_length(run, rows)
    lengths = sorted(bins)

    fig, ax = plt.subplots(figsize=style.figure_size(aspect=0.52))

    for position, length in enumerate(lengths):
        bin_rows = bins[length]
        if not bin_rows:
            continue

        mean_time = sum(r.time for r in bin_rows) / len(bin_rows)
        ax.bar(
            position,
            mean_time,
            width=0.8,
            color=style.worker_color(worker),
        )

    labels = []
    for length in lengths:
        label = str(length)
        if show_n and bins[length]:
            label += f"\n(n = {len(bins[length])})"
        labels.append(label)

    ax.set_xticks(range(len(lengths)))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Scramble-Länge")
    ax.set_ylabel("Mittlere Zeit je Versuch in s")
    ax.grid(axis="x", visible=False)
    # German decimal separators with adaptive precision rather than fixed
    # places: the means span from milliseconds to the seconds a burned budget
    # costs, and fixed places would round one end of that into noise.
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _pos: f"{value:g}".replace(".", ","))
    )

    # No legend: one worker and one condition, both named by the manifest and
    # the figure's Typst caption.

    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--run",
        default="results/*.json",
        help="Results file, or a glob; the most recent match is used.",
    )
    parser.add_argument(
        "--plots-root",
        default=str(output.PLOTS_ROOT),
        help="Root for figure output. The figure goes in a subdirectory named "
        "after the results file, together with every other figure drawn from it.",
    )
    parser.add_argument(
        "--name",
        default="zeit_nach_laenge",
        help="Filename stem, without an extension.",
    )
    parser.add_argument(
        "--worker",
        required=True,
        choices=("net", "pdb", "split"),
        help="The single worker kind whose attempt times are drawn.",
    )
    parser.add_argument(
        "--condition",
        required=True,
        choices=load.CONDITIONS,
        help="The single condition whose attempt times are drawn.",
    )
    parser.add_argument(
        "--hide-n",
        action="store_true",
        help="Drop the per-length attempt counts under the ticks.",
    )
    args = parser.parse_args()

    run = load.latest_run(args.run)
    print(f"Drawing {run}")

    style.apply()
    fig = plot_time_by_length(
        run,
        worker=args.worker,
        condition=args.condition,
        show_n=not args.hide_n,
    )

    files, manifest = output.save_figure(
        fig,
        run,
        args.name,
        module=MODULE,
        # The worker and condition are recorded so the figure cannot later be
        # mistaken for one drawn from another pair.
        options={
            "worker": args.worker,
            "condition": args.condition,
            "hide_n": args.hide_n,
        },
        root=args.plots_root,
    )
    for path in files:
        print(f"Wrote {path}")
    print(f"Manifest {manifest}")


if __name__ == "__main__":
    main()
