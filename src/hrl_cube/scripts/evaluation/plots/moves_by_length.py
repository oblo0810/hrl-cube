"""Züge je Scramble-Länge: how the move count grows with difficulty.

Several pieces -- one bar series per (worker, condition) pair -- with the bars
of one scramble length standing side by side, so the trends can be read
against each other. Each bar is the mean number of moves over the puzzles
solved at that length.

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
        --worker net,pdb --condition manager

Equal-length ``--worker`` and ``--condition`` lists zip into pieces; a single
value on either side applies to every entry of the other.

The figure lands in ``plots/<results file stem>/`` beside a manifest naming the
data it was drawn from.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt

from hrl_cube.scripts.evaluation.plots import load, output, style
from hrl_cube.scripts.evaluation.plots.pieces import legend_labels, pairs_from, split_list

MODULE = "hrl_cube.scripts.evaluation.plots.moves_by_length"


def plot_moves_by_length(
    run: load.Run,
    pieces: list[tuple[str, str]],
    show_n: bool = True,
):
    """Bars of mean move counts, one group per scramble length.

    Args:
        run: The run to draw.
        pieces: One bar series per (worker, condition) pair, in the order
            given. The bars of one length stand side by side in that order.
        show_n: Note each bar's solved count under its tick -- which only one
            piece can have, because with several, every bar at a length has
            its own ``n`` and a single number under a shared tick would name
            none of them. It is the count the mean was taken over, and it
            shrinks exactly where the worker struggles -- which is the length
            a reader must not misread.

    Returns:
        The ``Figure``, not yet saved.
    """
    if not pieces:
        raise ValueError("no (worker, condition) pieces to draw")

    # Every length the test set holds, so a length without solved puzzles
    # keeps its place as a gap rather than the axis collapsing around the
    # lengths that went well.
    lengths = sorted(set(load.scramble_lengths(run).values()))

    binnings = []
    for worker, condition in pieces:
        rows = load.select(run, worker=worker, condition=condition)
        if not rows:
            raise ValueError(
                f"{run.path} holds no records for worker {worker!r} under "
                f"condition {condition!r}"
            )
        binnings.append(load.by_scramble_length(run, rows))

    fig, ax = plt.subplots(figsize=style.figure_size(aspect=0.52))

    # The group's bars fill 80% of its slot, so neighbouring lengths stay
    # separated however many pieces there are.
    width = 0.8 / len(pieces)
    offsets = [(i - (len(pieces) - 1) / 2) * width for i in range(len(pieces))]

    for bins, offset, (worker, _condition), label in zip(
        binnings, offsets, pieces, legend_labels(pieces)
    ):
        for position, length in enumerate(lengths):
            solved = [r for r in bins[length] if r.success]
            if not solved:
                continue

            mean_moves = sum(r.moves for r in solved) / len(solved)
            ax.bar(
                position + offset,
                mean_moves,
                width=width,
                label=label if position == 0 else None,
                color=style.worker_color(worker),
            )

    labels = []
    for length in lengths:
        label = str(length)
        if show_n and len(pieces) == 1 and binnings[0][length]:
            n_solved = sum(1 for r in binnings[0][length] if r.success)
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

    if len(pieces) > 1:
        # Legend above the axes: inside it would sit on top of the tallest
        # bar, which is exactly the hard lengths this figure is about.
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.01),
            ncols=min(len(pieces), 3),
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
        default="zuege_nach_laenge",
        help="Filename stem, without an extension.",
    )
    parser.add_argument(
        "--worker",
        required=True,
        type=split_list,
        help="Worker kind(s) whose move counts are drawn, comma-separated, "
        "e.g. net or net,pdb,split.",
    )
    parser.add_argument(
        "--condition",
        required=True,
        type=split_list,
        help="Condition(s) whose move counts are drawn, comma-separated, e.g. "
        "manager or manager,random. Paired with the workers: equal-length "
        "lists zip into pieces, a single value applies to every worker.",
    )
    parser.add_argument(
        "--hide-n",
        action="store_true",
        help="Drop the per-length solved counts under the ticks.",
    )
    args = parser.parse_args()

    pieces = pairs_from(args.worker, args.condition)

    run = load.latest_run(args.run)
    print(f"Drawing {run}")

    style.apply()
    fig = plot_moves_by_length(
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
