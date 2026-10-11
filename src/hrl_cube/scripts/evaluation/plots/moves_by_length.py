"""Züge je Scramble-Länge: how the move count grows with difficulty.

One worker, one condition, one bar per scramble length: the mean number of
moves over the puzzles solved at that length.

Means, not boxes, because the question is the *trend* -- does the approach
take more moves as the scramble gets longer -- and fourteen medians with
their quartiles drawn beside each other hide the slope under their own
detail. The distribution itself is the expansions figure's job.

Only solved puzzles, and each bar's ``n`` is printed under its tick. A failed
attempt writes ``moves: -1``, a sentinel rather than a measurement, so it
cannot be averaged; but excluding failures alone would measure a length on
the puzzles the worker personally found easy, which flatters exactly the
lengths where it struggled. The ``n`` is what keeps that visible.

Run it::

    uv run python -m hrl_cube.scripts.evaluation.plots.moves_by_length \\\\
        --run results/Cube2x2Batch_all_2026-10-06_13-47-14.json \\\\
        --worker pdb --condition manager

The figure lands in ``plots/<results file stem>/`` beside a manifest naming the
data it was drawn from.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt

from hrl_cube.scripts.evaluation.plots import load, output, style

MODULE = "hrl_cube.scripts.evaluation.plots.moves_by_length"


def plot_moves_by_length(
    run: load.Run,
    worker: str,
    condition: str,
    show_n: bool = True,
):
    """Bars of mean move counts, one per scramble length.

    Args:
        run: The run to draw.
        worker: The single worker kind to show.
        condition: The single condition to show.
        show_n: Note each bar's solved count under its tick. It is the count
            the mean was taken over, and it shrinks exactly where the worker
            struggles -- which is the length a reader must not misread.

    Returns:
        The ``Figure``, not yet saved.
    """
    rows = load.select(run, worker=worker, condition=condition)
    if not rows:
        raise ValueError(
            f"{run.path} holds no records for worker {worker!r} under "
            f"condition {condition!r}"
        )

    # Every length the test set holds, so a length without solved puzzles
    # keeps its place as a gap rather than the axis collapsing around the
    # lengths that went well.
    bins = load.by_scramble_length(run, rows)
    lengths = sorted(bins)

    fig, ax = plt.subplots(figsize=style.figure_size(aspect=0.52))

    for position, length in enumerate(lengths):
        solved = [r for r in bins[length] if r.success]
        if not solved:
            continue

        mean_moves = sum(r.moves for r in solved) / len(solved)
        ax.bar(
            position,
            mean_moves,
            width=0.8,
            color=style.worker_color(worker),
        )

    labels = []
    for length in lengths:
        label = str(length)
        if show_n:
            n_solved = sum(1 for r in bins[length] if r.success)
            if bins[length]:
                label += f"\n(n = {n_solved})"
        labels.append(label)

    ax.set_xticks(range(len(lengths)))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Scramble-Länge")
    ax.set_ylabel("Mittlere Zugzahl je gelöstem Rätsel")
    ax.grid(axis="x", visible=False)
    # 11pt labels with the German decimal separator, matching the prose the
    # figure will sit in.
    style.decimal_comma(ax, axis="y", places=0)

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
        default="zuege_nach_laenge",
        help="Filename stem, without an extension.",
    )
    parser.add_argument(
        "--worker",
        required=True,
        choices=("net", "pdb", "split"),
        help="The single worker kind whose move counts are drawn.",
    )
    parser.add_argument(
        "--condition",
        required=True,
        choices=load.CONDITIONS,
        help="The single condition whose move counts are drawn.",
    )
    parser.add_argument(
        "--hide-n",
        action="store_true",
        help="Drop the per-length solved counts under the ticks.",
    )
    args = parser.parse_args()

    run = load.latest_run(args.run)
    print(f"Drawing {run}")

    style.apply()
    fig = plot_moves_by_length(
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
