"""Zeit je Scramble-Länge: how long the attempts took at each difficulty.

Several pieces -- one bar series per (worker, condition) pair -- with the bars
of one scramble length standing side by side, so the figure shows which
approach pays what cost at which difficulty. Each bar is the mean wall-clock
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
        --worker net,pdb --condition manager

Equal-length ``--worker`` and ``--condition`` lists zip into pieces; a single
value on either side applies to every entry of the other.

The figure lands in ``plots/<results file stem>/`` beside a manifest naming the
data it was drawn from.
"""

from __future__ import annotations

import argparse
import math

from matplotlib.ticker import FuncFormatter

import matplotlib.pyplot as plt

from hrl_cube.scripts.evaluation.plots import load, output, style
from hrl_cube.scripts.evaluation.plots.pieces import (
    legend_labels,
    pairs_from,
    piece_colors,
    split_list,
)

MODULE = "hrl_cube.scripts.evaluation.plots.time_by_length"


def plot_time_by_length(
    run: load.Run,
    pieces: list[tuple[str, str]],
    show_n: bool = True,
):
    """Bars of mean attempt time, one group per scramble length.

    Args:
        run: The run to draw.
        pieces: One bar series per (worker, condition) pair, in the order
            given. The bars of one length stand side by side in that order.
        show_n: Note each bar's attempt count under its tick -- which only one
            piece can have, because with several, every bar at a length has
            its own ``n`` and a single number under a shared tick would name
            none of them.

    Returns:
        The ``Figure``, not yet saved.
    """
    if not pieces:
        raise ValueError("no (worker, condition) pieces to draw")

    # Every length the test set holds, so a length without attempts keeps its
    # place as a gap rather than the axis collapsing around the easy lengths.
    lengths = sorted(set(load.scramble_lengths(run).values()))

    binnings = []
    for worker, condition in pieces:
        rows = load.select(run, worker=worker, condition=condition)
        if not rows:
            raise ValueError(
                f"{run.path} holds no records for worker {worker!r} under "
                f"condition {condition!r}"
            )
        if not any(r.time > 0 for r in rows):
            # Times were only written once per-solve timing landed in
            # evaluate.py; a zero everywhere means an older file, whose bars
            # would all be drawn at height zero and read as "instant" rather
            # than "unmeasured".
            raise ValueError(
                f"{run.path} predates per-solve timing -- every record for "
                f"worker {worker!r} under condition {condition!r} has time 0.0"
            )
        binnings.append(load.by_scramble_length(run, rows))

    fig, ax = plt.subplots(figsize=style.figure_size(aspect=0.52))

    # The group's bars fill 80% of its slot, so neighbouring lengths stay
    # separated however many pieces there are.
    width = 0.8 / len(pieces)
    offsets = [(i - (len(pieces) - 1) / 2) * width for i in range(len(pieces))]

    for bins, offset, color, label in zip(
        binnings, offsets, piece_colors(pieces), legend_labels(pieces)
    ):
        for position, length in enumerate(lengths):
            bin_rows = bins[length]
            if not bin_rows:
                continue

            mean_time = sum(r.time for r in bin_rows) / len(bin_rows)
            ax.bar(
                position + offset,
                mean_time,
                width=width,
                label=label if position == 0 else None,
                color=color,
                edgecolor="white",
                linewidth=0.8,
            )

    labels = []
    for length in lengths:
        label = str(length)
        if show_n and len(pieces) == 1 and binnings[0][length]:
            label += f"\n(n = {len(binnings[0][length])})"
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

    if len(pieces) > 1:
        # Legend above the axes: inside it would sit on top of the tallest
        # bar, which is exactly the hard lengths this figure is about.
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.01),
            ncols=len(pieces) if len(pieces) <= 3 else math.ceil(len(pieces) / 2),
            borderaxespad=0.0,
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
        type=split_list,
        help="Worker kind(s) whose attempt times are drawn, comma-separated, "
        "e.g. net or net,pdb,split.",
    )
    parser.add_argument(
        "--condition",
        required=True,
        type=split_list,
        help="Condition(s) whose attempt times are drawn, comma-separated, "
        "e.g. manager or manager,random. Paired with the workers: "
        "equal-length lists zip into pieces, a single value applies to every "
        "worker.",
    )
    parser.add_argument(
        "--hide-n",
        action="store_true",
        help="Drop the per-length attempt counts under the ticks.",
    )
    args = parser.parse_args()

    pieces = pairs_from(args.worker, args.condition)

    run = load.latest_run(args.run)
    print(f"Drawing {run}")

    style.apply()
    fig = plot_time_by_length(
        run,
        pieces,
        show_n=not args.hide_n,
    )

    files, manifest = output.save_figure(
        fig,
        run,
        args.name,
        module=MODULE,
        # The pieces are recorded so the figure cannot later be mistaken for
        # one drawn from another set of pairs.
        options={
            "pieces": [[worker, condition] for worker, condition in pieces],
            "hide_n": args.hide_n,
        },
        root=args.plots_root,
    )
    for path in files:
        print(f"Wrote {path}")
    print(f"Manifest {manifest}")


if __name__ == "__main__":
    main()
