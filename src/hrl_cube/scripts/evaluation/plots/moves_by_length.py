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

With several pieces the flattery becomes a bug: a piece that solves fewer
puzzles is measured on the short ones it found easy, and its mean drops for
reasons that have nothing to do with speed. Each length's bars are therefore
restricted to the puzzles *every* piece solved, and the ``n`` under the tick
is that shared count -- the same for every bar at the length, by
construction. ``--all-cases`` turns the restriction off and compares each
piece on its own solved puzzles again.

A stroke across each group marks a reference: by default the pattern database
searching the full puzzle without the hierarchy, which on the 2x2x2 is exact
and so gives the optimal move count (``--reference-label Optimal`` names it
so). It is averaged over the same puzzles as the bars, so a bar's height above
the stroke is the detour the hierarchy costs. The reference joins the shared
restriction like a piece; ``--reference none`` drops it.

Run it::

    uv run python -m hrl_cube.scripts.evaluation.plots.moves_by_length \\\\
        --run results/Cube2x2Batch_all_2026-10-06_13-47-14.json \\\\
        --worker net,pdb --condition manager

Equal-length ``--worker`` and ``--condition`` lists zip into pieces; a single
value on either side applies to every entry of the other. ``--reference``
takes ``worker:condition``, a bare condition for the pieces' one worker, or
``none``.

The figure lands in ``plots/<results file stem>/`` beside a manifest naming the
data it was drawn from.
"""

from __future__ import annotations

import argparse
import math

import matplotlib.pyplot as plt

from hrl_cube.scripts.evaluation.plots import load, output, style
from hrl_cube.scripts.evaluation.plots.pieces import (
    draw_reference,
    legend_labels,
    pairs_from,
    parse_reference,
    piece_colors,
    reference_label,
    split_list,
)

MODULE = "hrl_cube.scripts.evaluation.plots.moves_by_length"


def plot_moves_by_length(
    run: load.Run,
    pieces: list[tuple[str, str]],
    reference: tuple[str, str] | None = None,
    reference_name: str | None = None,
    show_n: bool = True,
    shared_cases: bool = True,
):
    """Bars of mean move counts, one group per scramble length.

    Args:
        run: The run to draw.
        pieces: One bar series per (worker, condition) pair, in the order
            given. The bars of one length stand side by side in that order.
        reference: The (worker, condition) pair drawn as a stroke across each
            group, or None for no stroke.
        reference_name: Legend entry for the stroke; defaults to naming the
            pair.
        show_n: Note the solved count under each tick. With one piece it is
            that piece's own count; with several it is the number of puzzles
            every piece solved at that length -- the count the means were
            taken over, and it shrinks exactly where some piece struggles,
            which is the length a reader must not misread.
        shared_cases: With several pieces, restrict each length to the
            puzzles every piece solved. Turning this off compares the pieces
            on different puzzles, and a piece that solves fewer of them gets
            a shorter mean for reasons that are not speed.

    Returns:
        The ``Figure``, not yet saved.
    """
    if not pieces:
        raise ValueError("no (worker, condition) pieces to draw")

    # Every length the test set holds, so a length without solved puzzles
    # keeps its place as a gap rather than the axis collapsing around the
    # lengths that went well.
    lengths = sorted(set(load.scramble_lengths(run).values()))

    # The reference is binned and restricted like any piece; it is only drawn
    # differently.
    series = pieces + ([reference] if reference else [])

    binnings = []
    for worker, condition in series:
        rows = load.select(run, worker=worker, condition=condition)
        if not rows:
            raise ValueError(
                f"{run.path} holds no records for worker {worker!r} under "
                f"condition {condition!r}"
            )
        binnings.append(load.by_scramble_length(run, rows))

    # The shared puzzle set, taken over the whole run and intersected with each
    # length's cases by the binning below. Solving is not length-dependent for
    # a single piece, so with one piece this stays None and changes nothing.
    shared = None
    if shared_cases and len(series) > 1:
        solved_sets = [
            {r.case for r in load.select(run, worker=w, condition=c, success=True)}
            for w, c in series
        ]
        shared = set.intersection(*solved_sets)
        if not shared:
            raise ValueError(
                f"no puzzle was solved by all of {series}; there is nothing "
                "left to compare on"
            )

    fig, ax = plt.subplots(figsize=style.figure_size(aspect=0.52))

    # The group's bars fill 80% of its slot, so neighbouring lengths stay
    # separated however many pieces there are.
    width = 0.8 / len(pieces)
    offsets = [(i - (len(pieces) - 1) / 2) * width for i in range(len(pieces))]

    for bins, offset, color, label in zip(
        binnings, offsets, piece_colors(pieces), legend_labels(pieces)
    ):
        for position, length in enumerate(lengths):
            solved = [
                r
                for r in bins[length]
                if r.success and (shared is None or r.case in shared)
            ]
            if not solved:
                continue

            mean_moves = sum(r.moves for r in solved) / len(solved)
            ax.bar(
                position + offset,
                mean_moves,
                width=width,
                label=label if position == 0 else None,
                color=color,
                edgecolor="white",
                linewidth=0.8,
            )

    if reference:
        positions, heights = [], []
        for position, length in enumerate(lengths):
            solved = [
                r
                for r in binnings[-1][length]
                if r.success and (shared is None or r.case in shared)
            ]
            if solved:
                positions.append(position)
                heights.append(sum(r.moves for r in solved) / len(solved))
        draw_reference(
            ax, positions, heights, reference_name or reference_label(reference, pieces)
        )

    # The count under a tick is the same for every bar at that length: with
    # several pieces it is the shared solved count the means were taken over,
    # so it is read off any one binning.
    labels = []
    for length in lengths:
        label = str(length)
        if show_n:
            n_solved = sum(
                1
                for r in binnings[0][length]
                if r.success and (shared is None or r.case in shared)
            )
            if n_solved:
                label += f"\n{n_solved}"
        labels.append(label)

    ax.set_xticks(range(len(lengths)))
    ax.set_xticklabels(labels)
    ax.set_xlabel(
        "Scramble-Länge (darunter: Anzahl gelöster Rätsel n)"
        if any("\n" in label for label in labels)
        else "Scramble-Länge"
    )
    ax.set_ylabel("Mittlere Zugzahl je gelöstem Rätsel")
    ax.grid(axis="x", visible=False)
    # 11pt labels with the German decimal separator, matching the prose the
    # figure will sit in.
    style.decimal_comma(ax, axis="y", places=0)

    entries = len(pieces) + (1 if reference else 0)
    if entries > 1:
        # Legend above the axes: inside it would sit on top of the tallest
        # bar, which is exactly the hard lengths this figure is about.
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.01),
            ncols=entries if entries <= 3 else math.ceil(entries / 2),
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
        "--reference",
        default="pdb:no_hrl",
        help="Series drawn as a stroke across each length: worker:condition, "
        "a bare condition for the pieces' single worker, or none. Defaults to "
        "the pattern database without the hierarchy, the optimal move count "
        "where its table is exact.",
    )
    parser.add_argument(
        "--reference-label",
        default=None,
        help="Legend entry for the reference stroke, e.g. Optimal.",
    )
    parser.add_argument(
        "--hide-n",
        action="store_true",
        help="Drop the per-length solved counts under the ticks.",
    )
    parser.add_argument(
        "--all-cases",
        action="store_true",
        help="Compare each piece on its own solved puzzles instead of only "
        "those every piece solved. A piece that solves fewer puzzles then "
        "gets a shorter mean for reasons that are not speed.",
    )
    args = parser.parse_args()

    pieces = pairs_from(args.worker, args.condition)
    reference = parse_reference(args.reference, pieces)

    run = load.latest_run(args.run)
    print(f"Drawing {run}")

    style.apply()
    fig = plot_moves_by_length(
        run,
        pieces,
        reference=reference,
        reference_name=args.reference_label,
        show_n=not args.hide_n,
        shared_cases=not args.all_cases,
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
            "reference": list(reference) if reference else None,
            "reference_label": args.reference_label,
            "hide_n": args.hide_n,
            "shared_cases": not args.all_cases,
        },
        root=args.plots_root,
    )
    for path in files:
        print(f"Wrote {path}")
    print(f"Manifest {manifest}")


if __name__ == "__main__":
    main()
