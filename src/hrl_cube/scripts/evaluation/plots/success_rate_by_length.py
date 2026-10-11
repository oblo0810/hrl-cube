"""Erfolgsquote je Scramble-Länge: how difficulty moves the solve rate.

One worker, one condition, one bar per scramble length, with 95% Wilson
intervals. A single figure is fixed to one (worker, condition) pair on
purpose: the question it answers is *where on the difficulty scale an
approach starts to fail*, and grouping several workers or conditions into
one set of bars would turn that into a comparison figure with 42 bars and
no readable axis.

The intervals matter more here than in the pooled figure, because each bar
is measured on a slice of the test set rather than all of it. At 100 puzzles
per length a bar is still a real estimate; at a handful it is barely one,
and the interval is what says so.

Run it::

    uv run python -m hrl_cube.scripts.evaluation.plots.success_rate_by_length \\\\
        --run results/Cube2x2Batch_all_2026-10-06_13-47-14.json \\\\
        --worker net --condition manager

The figure lands in ``plots/<results file stem>/`` beside a manifest naming the
data it was drawn from.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt

from hrl_cube.scripts.evaluation.plots import load, output, style

MODULE = "hrl_cube.scripts.evaluation.plots.success_rate_by_length"


def plot_success_rate_by_length(
    run: load.Run,
    worker: str,
    condition: str,
    show_n: bool = True,
):
    """Bars with Wilson intervals, one per scramble length.

    Args:
        run: The run to draw.
        worker: The single worker kind to show.
        condition: The single condition to show.
        show_n: Note each bar's attempt count under its tick. A rate measured
            on a slice of the set is not interpretable without its ``n``, and
            the slices differ once a worker skips or fails out of a length.

    Returns:
        The ``Figure``, not yet saved.
    """
    rows = load.select(run, worker=worker, condition=condition)
    if not rows:
        raise ValueError(
            f"{run.path} holds no records for worker {worker!r} under "
            f"condition {condition!r}"
        )

    # Every length the test set holds, so a length without attempts keeps its
    # place as a gap rather than the figure collapsing onto the easy lengths.
    bins = load.by_scramble_length(run, rows)
    lengths = sorted(bins)

    fig, ax = plt.subplots(figsize=style.figure_size(aspect=0.52))

    centers, heights, lows, highs = [], [], [], []
    for position, length in enumerate(lengths):
        bin_rows = bins[length]
        if not bin_rows:
            continue  # leave a gap: never attempted, not never solved

        successes, attempts = sum(1 for r in bin_rows if r.success), len(bin_rows)
        rate = successes / attempts
        low, high = load.wilson_interval(successes, attempts)
        centers.append(position)
        heights.append(rate * 100)
        lows.append((rate - low) * 100)
        highs.append((high - rate) * 100)

    # One call with every bar, rather than one call per bar, so ``yerr`` is a
    # (2, n) array of asymmetric intervals like the pooled figure passes.
    ax.bar(
        centers,
        heights,
        width=0.8,
        color=style.worker_color(worker),
        yerr=[lows, highs],
        # Asymmetric near 0 and 1, which is exactly where these bars live.
        error_kw={
            "ecolor": style.INK,
            "elinewidth": 0.7,
            "capsize": 2.0,
            "capthick": 0.7,
        },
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
    ax.set_ylabel("Erfolgsquote in %")
    # A little headroom above 100: a full bar's Wilson upper bound is exactly
    # 1, and at ylim 100 its cap is drawn half outside the axes.
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="x", visible=False)  # vertical gridlines add nothing to bars

    # No legend: one worker and one condition, both named by the manifest and
    # the figure's Typst caption. A key with a single entry would be clutter.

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
        default="erfolgsquote_nach_laenge",
        help="Filename stem, without an extension.",
    )
    parser.add_argument(
        "--worker",
        required=True,
        choices=("net", "pdb", "split"),
        help="The single worker kind whose solve rates are drawn.",
    )
    parser.add_argument(
        "--condition",
        required=True,
        choices=load.CONDITIONS,
        help="The single condition whose solve rates are drawn.",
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
    fig = plot_success_rate_by_length(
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
