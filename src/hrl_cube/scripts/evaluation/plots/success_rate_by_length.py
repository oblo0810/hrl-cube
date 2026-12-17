"""Erfolgsquote je Scramble-Länge: how difficulty moves the solve rate.

Several pieces -- one bar series per (worker, condition) pair -- with the bars
of one scramble length standing side by side, so the figure answers the
comparative question directly: *which* approach starts failing at which
difficulty. A single piece still works and is what the old fixed-pair figure
drew. Each bar carries a 95% Wilson interval.

The intervals matter more here than in the pooled figure, because each bar
is measured on a slice of the test set rather than all of it. At 100 puzzles
per length a bar is still a real estimate; at a handful it is barely one,
and the interval is what says so.

Run it::

    uv run python -m hrl_cube.scripts.evaluation.plots.success_rate_by_length \\\\
        --run results/Cube2x2Batch_all_2026-10-06_13-47-14.json \\\\
        --worker net,pdb --condition manager

Equal-length ``--worker`` and ``--condition`` lists zip into pieces; a single
value on either side applies to every entry of the other. ``--reference``
adds a stroke across each length at the rate of one further series -- the
worker searching without the hierarchy, say -- in the style of
``expansions_by_length``.

The figure lands in ``plots/<results file stem>/`` beside a manifest naming the
data it was drawn from.
"""

from __future__ import annotations

import argparse
import math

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

MODULE = "hrl_cube.scripts.evaluation.plots.success_rate_by_length"


def plot_success_rate_by_length(
    run: load.Run,
    pieces: list[tuple[str, str]],
    show_n: bool = True,
    reference: tuple[str, str] | None = None,
    reference_name: str | None = None,
    show_intervals: bool = True,
    extra: load.Run | None = None,
    extra_label: str = "zufällig",
):
    """Bars with Wilson intervals, one group per scramble length.

    Args:
        run: The run to draw.
        pieces: One bar series per (worker, condition) pair, in the order
            given. The bars of one length stand side by side in that order.
        show_n: Note each bar's attempt count under its tick -- which only one
            piece can have, because with several, every bar at a length has
            its own ``n`` and a single number under a shared tick would name
            none of them. A rate measured on a slice of the set is not
            interpretable without its ``n``, and the slices differ once a
            worker skips or fails out of a length.
        reference: The (worker, condition) pair drawn as a stroke across each
            length's bars at its solve rate, or None for no stroke.
        reference_name: Legend entry for the stroke; defaults to naming the
            reference's condition.
        show_intervals: Draw each bar's 95% Wilson interval as a whisker.
            Off leaves the bars and the stroke exactly as they are.
        extra: A second run, e.g. the hard test set of random states, drawn
            as one more group after the lengths, pooled over all its puzzles
            and set apart by a dashed rule. None for no extra group.
        extra_label: Tick label of the extra group.

    Returns:
        The ``Figure``, not yet saved.
    """
    if not pieces:
        raise ValueError("no (worker, condition) pieces to draw")

    # Every length the test set holds, so a length without attempts keeps its
    # place as a gap rather than the figure collapsing onto the easy lengths.
    lengths = sorted(set(load.scramble_lengths(run).values()))
    positions = group_positions(lengths, extra is not None)
    keys = list(positions)

    # One binning per piece. The keys are the test set's lengths, not what each
    # piece attempted, so every binning holds every length and a piece without
    # attempts at a length keeps its gap.
    binnings = []
    for worker, condition in pieces:
        rows = load.select(run, worker=worker, condition=condition)
        if not rows:
            raise ValueError(
                f"{run.path} holds no records for worker {worker!r} under "
                f"condition {condition!r}"
            )
        bins = load.by_scramble_length(run, rows)
        if extra is not None:
            bins[EXTRA] = _extra_rows(extra, worker, condition)
        binnings.append(bins)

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
            bin_rows = bins[length]
            if not bin_rows:
                continue  # leave a gap: never attempted, not never solved

            successes, attempts = sum(1 for r in bin_rows if r.success), len(bin_rows)
            rate = successes / attempts
            low, high = load.wilson_interval(successes, attempts)
            centers.append(position + offset)
            heights.append(rate * 100)
            lows.append((rate - low) * 100)
            highs.append((high - rate) * 100)

        # One call per piece with every bar of that piece, rather than one call
        # per bar, so ``yerr`` is a (2, n) array of asymmetric intervals like
        # the pooled figure passes.
        ax.bar(
            centers,
            heights,
            width=width,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            # Asymmetric near 0 and 1, which is exactly where these bars live.
            yerr=[lows, highs] if show_intervals else None,
            error_kw={
                "ecolor": style.INK,
                "elinewidth": 0.7,
                "capsize": 2.0,
                "capthick": 0.7,
            },
        )

    if reference:
        worker, condition = reference
        rows = load.select(run, worker=worker, condition=condition)
        if not rows:
            raise ValueError(
                f"{run.path} holds no records for the reference {worker!r} "
                f"under condition {condition!r}"
            )
        bins = load.by_scramble_length(run, rows)
        if extra is not None:
            bins[EXTRA] = _extra_rows(extra, worker, condition)
        ref_positions, heights = [], []
        for length in keys:
            if bins[length]:
                ref_positions.append(positions[length])
                heights.append(100 * sum(r.success for r in bins[length]) / len(bins[length]))
        draw_reference(
            ax, ref_positions, heights, reference_name or reference_label(reference, pieces)
        )

    labels = []
    for length in keys:
        label = extra_label if length == EXTRA else str(length)
        if show_n and len(pieces) == 1 and binnings[0][length]:
            label += f"\n(n = {len(binnings[0][length])})"
        labels.append(label)

    ax.set_xticks([positions[k] for k in keys])
    ax.set_xticklabels(labels)
    if extra is not None:
        draw_extra_separator(ax, lengths)
    ax.set_xlabel("Scramble-Länge")
    ax.set_ylabel("Erfolgsquote in %")
    # A little headroom above 100: a full bar's Wilson upper bound is exactly
    # 1, and at ylim 100 its cap is drawn half outside the axes.
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="x", visible=False)  # vertical gridlines add nothing to bars

    entries = len(pieces) + (1 if reference else 0)
    if entries > 1:
        # Legend above the axes: inside it would sit on top of a 100% bar,
        # which is exactly the case this evaluation produces most often.
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.01),
            ncols=entries if entries <= 3 else math.ceil(entries / 2),
            borderaxespad=0.0,
        )

    return fig


def _extra_rows(extra: load.Run, worker: str, condition: str) -> list:
    rows = load.select(extra, worker=worker, condition=condition)
    if not rows:
        raise ValueError(
            f"{extra.path} holds no records for worker {worker!r} under "
            f"condition {condition!r}"
        )
    return rows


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
        default="erfolgsquote_nach_laenge",
        help="Filename stem, without an extension.",
    )
    parser.add_argument(
        "--worker",
        required=True,
        type=split_list,
        help="Worker kind(s) whose solve rates are drawn, comma-separated, "
        "e.g. net or net,pdb,split.",
    )
    parser.add_argument(
        "--condition",
        required=True,
        type=split_list,
        help="Condition(s) whose solve rates are drawn, comma-separated, e.g. "
        "manager or manager,random. Paired with the workers: equal-length "
        "lists zip into pieces, a single value applies to every worker.",
    )
    parser.add_argument(
        "--reference",
        default="none",
        help="Series drawn as a stroke across each length: worker:condition, "
        "a bare condition for the pieces' single worker, e.g. no_hrl, or none "
        "(the default).",
    )
    parser.add_argument(
        "--reference-label",
        default=None,
        help="Legend entry for the reference stroke.",
    )
    parser.add_argument(
        "--hide-n",
        action="store_true",
        help="Drop the per-length attempt counts under the ticks.",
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
        "--hide-intervals",
        action="store_true",
        help="Drop the Wilson interval whiskers on the bars.",
    )
    args = parser.parse_args()

    pieces = pairs_from(args.worker, args.condition)
    reference = parse_reference(args.reference, pieces)

    run = load.latest_run(args.run)
    print(f"Drawing {run}")

    style.apply()
    fig = plot_success_rate_by_length(
        run,
        pieces,
        show_n=not args.hide_n,
        reference=reference,
        reference_name=args.reference_label,
        show_intervals=not args.hide_intervals,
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
            "hide_intervals": args.hide_intervals,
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
