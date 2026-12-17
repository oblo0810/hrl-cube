"""Expansionen je Scramble-Länge: how much search each difficulty costs.

Several pieces -- one bar series per (worker, condition) pair -- with the bars
of one scramble length standing side by side, and a reference stroke across
each group: by default the same worker searching the full puzzle without the
hierarchy, so every bar reads directly as cheaper or dearer than doing without
the manager. Each bar is the median expansion count, its whisker the
interquartile range.

Medians, not means. Search cost is heavily skewed -- at one length the median
puzzle may cost fifteen expansions and the mean six hundred, carried by a few
puzzles that burned through most of the budget. A mean bar would sit above
nearly every puzzle it summarises; the quartiles keep the expensive tail
visible without letting it stand in for the typical case.

Only solved puzzles, and only those every piece *and the reference* solved,
for the reasons ``expansions.py`` gives: a failed attempt's count is a lower
bound where the budget stopped the search, and each piece's own successes are
the puzzles it found easy. The ``n`` under each tick is that shared count.
``--all-cases`` compares each series on its own solved puzzles instead.

Run it::

    uv run python -m hrl_cube.scripts.evaluation.plots.expansions_by_length \\
        --run results/env_all_2026-11-19_22-35-13.json \\
        --worker net --condition random,manager,manager_backtrack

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
import statistics

import matplotlib.pyplot as plt

from hrl_cube.scripts.evaluation.plots import load, output, style
from hrl_cube.scripts.evaluation.plots.pieces import (
    EXTRA,
    draw_extra_separator,
    draw_reference,
    group_positions,
    legend_labels,
    pairs_from,
    parse_reference,
    piece_colors,
    reference_label,
    split_list,
)

MODULE = "hrl_cube.scripts.evaluation.plots.expansions_by_length"


def _quartiles(values: list[int]) -> tuple[float, float, float]:
    """``(q1, median, q3)``; a single value is its own spread."""
    if len(values) == 1:
        return values[0], values[0], values[0]
    q1, median, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return q1, median, q3


def plot_expansions_by_length(
    run: load.Run,
    pieces: list[tuple[str, str]],
    reference: tuple[str, str] | None = None,
    reference_name: str | None = None,
    show_n: bool = True,
    shared_cases: bool = True,
    show_spread: bool = True,
    extra: load.Run | None = None,
    extra_label: str = "zufällig",
):
    """Bars of median expansion counts, one group per scramble length.

    Args:
        run: The run to draw.
        pieces: One bar series per (worker, condition) pair, in the order
            given. The bars of one length stand side by side in that order.
        reference: The (worker, condition) pair drawn as a stroke across each
            group, or None for no stroke.
        reference_name: Legend entry for the stroke; defaults to naming the
            pair.
        show_n: Note the shared solved count under each tick -- with
            ``shared_cases`` the number every bar and the stroke at that
            length were taken over.
        shared_cases: Restrict each length to the puzzles every piece and the
            reference solved. Turning this off compares each series on its
            own successes, which flatters whichever solves fewest.
        show_spread: Draw each bar's interquartile range as a whisker. Off
            leaves the bars and the stroke exactly as they are.
        extra: A second run, e.g. the hard test set of random states, drawn
            as one more group after the lengths, pooled over all its puzzles
            and set apart by a dashed rule. None for no extra group.
        extra_label: Tick label of the extra group.

    Returns:
        The ``Figure``, not yet saved.
    """
    if not pieces:
        raise ValueError("no (worker, condition) pieces to draw")

    # The reference is binned and restricted like any piece; it is only drawn
    # differently.
    series = pieces + ([reference] if reference else [])

    # Every length the test set holds, so a length without solved puzzles
    # keeps its place as a gap rather than the axis collapsing around the
    # lengths that went well.
    lengths = sorted(set(load.scramble_lengths(run).values()))
    positions = group_positions(lengths, extra is not None)
    keys = list(positions)

    binnings = []
    for worker, condition in series:
        rows = load.select(run, worker=worker, condition=condition)
        if not rows:
            raise ValueError(
                f"{run.path} holds no records for worker {worker!r} under "
                f"condition {condition!r}"
            )
        bins = load.by_scramble_length(run, rows)
        if extra is not None:
            bins[EXTRA] = load.select(extra, worker=worker, condition=condition)
            if not bins[EXTRA]:
                raise ValueError(
                    f"{extra.path} holds no records for worker {worker!r} under "
                    f"condition {condition!r}"
                )
        binnings.append(bins)

    def shared_solved(source: load.Run) -> set | None:
        if not (shared_cases and len(series) > 1):
            return None
        solved_sets = [
            {r.case for r in load.select(source, worker=w, condition=c, success=True)}
            for w, c in series
        ]
        both = set.intersection(*solved_sets)
        if not both:
            raise ValueError(
                f"no puzzle was solved by all of {series}; there is nothing "
                "left to compare on"
            )
        return both

    # Case ids are per run, so the extra run gets its own shared set.
    shared = shared_solved(run)
    shared_extra = shared_solved(extra) if extra is not None else None

    def solved_counts(bins, length) -> list[int]:
        restrict = shared_extra if length == EXTRA else shared
        return [
            r.expansions
            for r in bins[length]
            if r.success and (restrict is None or r.case in restrict)
        ]

    fig, ax = plt.subplots(figsize=style.figure_size(aspect=0.52))

    # The group's bars fill 80% of its slot, so neighbouring lengths stay
    # separated however many pieces there are.
    width = 0.8 / len(pieces)
    offsets = [(i - (len(pieces) - 1) / 2) * width for i in range(len(pieces))]

    for bins, offset, color, label in zip(
        binnings, offsets, piece_colors(pieces), legend_labels(pieces)
    ):
        centers, heights, lows, highs = [], [], [], []
        for length in keys:
            position = positions[length]
            counts = solved_counts(bins, length)
            if not counts:
                continue
            q1, median, q3 = _quartiles(counts)
            centers.append(position + offset)
            heights.append(median)
            lows.append(median - q1)
            highs.append(q3 - median)

        ax.bar(
            centers,
            heights,
            width=width,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            yerr=[lows, highs] if show_spread else None,
            error_kw={
                "ecolor": style.INK,
                "elinewidth": 0.7,
                "capsize": 2.0,
                "capthick": 0.7,
            },
        )

    if reference:
        ref_positions, heights = [], []
        for length in keys:
            counts = solved_counts(binnings[-1], length)
            if counts:
                ref_positions.append(positions[length])
                heights.append(statistics.median(counts))
        draw_reference(
            ax, ref_positions, heights, reference_name or reference_label(reference, pieces)
        )

    labels = []
    for length in keys:
        label = extra_label if length == EXTRA else str(length)
        # With shared cases every series has the same count at a length; with
        # several pieces and no restriction there is no one count to print.
        if show_n and (shared is not None or len(series) == 1):
            n_solved = len(solved_counts(binnings[0], length))
            if n_solved:
                label += f"\n{n_solved}"
        labels.append(label)

    ax.set_xticks([positions[k] for k in keys])
    ax.set_xticklabels(labels)
    # The extra group's word label is wider than a length's number; a little
    # more room on the right keeps it inside the figure.
    ax.set_xlim(-0.5, max(positions.values()) + (0.75 if extra is not None else 0.5))
    if extra is not None:
        draw_extra_separator(ax, lengths)
    ax.set_xlabel(
        "Scramble-Länge (darunter: Anzahl gelöster Rätsel n)"
        if any("\n" in label for label in labels)
        else "Scramble-Länge"
    )
    ax.set_ylabel("Median der Expansionen")
    # Symlog for the same reason as ``expansions.py``: the cost spans four
    # decades, and a puzzle already solved costs 0, which a log axis cannot
    # place.
    ax.set_yscale("symlog", linthresh=1, linscale=0.25)
    ax.set_ylim(bottom=0)
    if not show_spread:
        # Without whiskers the autoscaled top sits right on the tallest bar;
        # the next full decade gives it headroom and ends the axis on a tick.
        tallest = max((p.get_height() for p in ax.patches), default=0)
        if tallest > 1:
            ax.set_ylim(top=10 ** math.ceil(math.log10(tallest)))
    ax.grid(axis="x", visible=False)

    # Legend above the axes: inside it would sit on top of the tallest bar,
    # which is exactly the hard lengths this figure is about.
    entries = len(pieces) + (1 if reference else 0)
    if entries > 1:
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
        default="expansionen_nach_laenge",
        help="Filename stem, without an extension.",
    )
    parser.add_argument(
        "--worker",
        required=True,
        type=split_list,
        help="Worker kind(s) whose expansions are drawn, comma-separated, "
        "e.g. net or net,pdb,split.",
    )
    parser.add_argument(
        "--condition",
        required=True,
        type=split_list,
        help="Condition(s) whose expansions are drawn, comma-separated, e.g. "
        "manager or manager,random. Paired with the workers: equal-length "
        "lists zip into pieces, a single value applies to every worker.",
    )
    parser.add_argument(
        "--reference",
        default="no_hrl",
        help="Series drawn as a stroke across each length: worker:condition, "
        "a bare condition for the pieces' single worker, or none. Defaults to "
        "the worker searching without the hierarchy.",
    )
    parser.add_argument(
        "--reference-label",
        default=None,
        help="Legend entry for the reference stroke.",
    )
    parser.add_argument(
        "--hide-n",
        action="store_true",
        help="Drop the per-length solved counts under the ticks.",
    )
    parser.add_argument(
        "--all-cases",
        action="store_true",
        help="Compare each series on its own solved puzzles instead of only "
        "those every series solved.",
    )
    parser.add_argument(
        "--extra-run",
        default=None,
        help="Second results file, e.g. the hard test set of random states, "
        "drawn as one more bar group after the scramble lengths.",
    )
    parser.add_argument(
        "--extra-label",
        default="zufällig",
        help="Tick label of the --extra-run group.",
    )
    parser.add_argument(
        "--hide-spread",
        action="store_true",
        help="Drop the interquartile range whiskers on the bars.",
    )
    args = parser.parse_args()

    pieces = pairs_from(args.worker, args.condition)
    reference = parse_reference(args.reference, pieces)

    run = load.latest_run(args.run)
    print(f"Drawing {run}")

    style.apply()
    fig = plot_expansions_by_length(
        run,
        pieces,
        reference=reference,
        reference_name=args.reference_label,
        show_n=not args.hide_n,
        shared_cases=not args.all_cases,
        show_spread=not args.hide_spread,
        extra=load.load_run(args.extra_run) if args.extra_run else None,
        extra_label=args.extra_label,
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
            "hide_spread": args.hide_spread,
            "extra_run": args.extra_run,
            "extra_label": args.extra_label if args.extra_run else None,
        },
        root=args.plots_root,
    )
    for path in files:
        print(f"Wrote {path}")
    print(f"Manifest {manifest}")


if __name__ == "__main__":
    main()
