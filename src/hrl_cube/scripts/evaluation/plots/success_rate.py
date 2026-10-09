"""Erfolgsquote: how often each approach solved the puzzle.

One grouped bar per condition, one bar per worker, with 95% Wilson intervals.

The intervals are the point of the figure rather than decoration. A solve rate
read off a 100-puzzle test set is an estimate, and two bars whose intervals
overlap heavily are not evidence of a difference however far apart their tops
are. Drawing them stops the figure from claiming more than the run measured.

Run it::

    uv run python -m hrl_cube.scripts.evaluation.plots.success_rate \\
        --run results/Cube2x2Batch_all_2026-10-06_13-37-22.json

The figure lands in ``plots/<results file stem>/`` beside a manifest naming the
data it was drawn from.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt

from hrl_cube.scripts.evaluation.plots import load, output, style


MODULE = "hrl_cube.scripts.evaluation.plots.success_rate"


def plot_success_rate(
    run: load.Run,
    conditions: list[str] | None = None,
    workers: list[str] | None = None,
    short_labels: bool = True,
    show_n: bool = True,
):
    """Grouped bars with Wilson intervals.

    Args:
        run: The run to draw.
        conditions: Conditions to show, in the order given. Defaults to every
            condition the run holds, in report order.
        workers: Worker kinds to show. Defaults to all of them.
        short_labels: Use the abbreviated condition names, which is what fits
            once there are more than three or four groups.
        show_n: Note the test-set size on the figure. A solve rate without its
            ``n`` is not interpretable, and the caption is written by hand.

    Returns:
        The ``Figure``, not yet saved.
    """
    conditions = conditions or run.conditions
    workers = workers or run.workers
    if not conditions or not workers:
        raise ValueError(f"{run.path} holds no matching conditions or workers")

    fig, ax = plt.subplots(figsize=style.figure_size(aspect=0.52))

    # Bars fill 80% of each group's slot, so neighbouring groups stay separated.
    width = 0.8 / len(workers)
    offsets = [(i - (len(workers) - 1) / 2) * width for i in range(len(workers))]

    for worker, offset in zip(workers, offsets):
        centers, heights, lows, highs = [], [], [], []
        for position, condition in enumerate(conditions):
            successes, attempts = load.solve_rate(run, worker, condition)
            if attempts == 0:
                # The worker did not run this condition; leave a gap rather than
                # a zero bar, which would read as "never solved".
                continue
            rate = successes / attempts
            low, high = load.wilson_interval(successes, attempts)
            centers.append(position + offset)
            heights.append(rate * 100)
            lows.append((rate - low) * 100)
            highs.append((high - rate) * 100)

        ax.bar(
            centers,
            heights,
            width=width,
            label=style.worker_label(worker),
            color=style.worker_color(worker),
            yerr=[lows, highs],
            # The interval is asymmetric near 0 and 1, which is where solve rates
            # live, so the two directions are passed separately.
            error_kw={"ecolor": style.INK, "elinewidth": 0.7, "capsize": 2.0,
                      "capthick": 0.7},
        )

    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels(
        [style.condition_label(c, short=short_labels) for c in conditions]
    )
    ax.set_ylabel("Erfolgsquote in %")
    # A little headroom above 100: a worker that solves everything has a Wilson
    # upper bound of exactly 1, and at ylim 100 its cap is drawn half outside the
    # axes and reads as a clipped bar rather than a complete interval.
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="x", visible=False)  # vertical gridlines add nothing to bars

    # Legend above the axes: inside it would sit on top of a 100% bar, which is
    # exactly the case this evaluation produces most often.
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncols=min(len(workers), 3),
        borderaxespad=0.0,
    )

    if show_n:
        ax.text(
            1.0,
            1.01,
            f"n = {run.num_cubes}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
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
        "--plots-root",
        default=str(output.PLOTS_ROOT),
        help="Root for figure output. The figure goes in a subdirectory named "
        "after the results file, together with every other figure drawn from it.",
    )
    parser.add_argument(
        "--name",
        default="erfolgsquote",
        help="Filename stem, without an extension.",
    )
    parser.add_argument(
        "--conditions",
        default=None,
        help="Comma-separated subset, e.g. manager,random,no_hrl.",
    )
    parser.add_argument(
        "--workers",
        default=None,
        help="Comma-separated subset, e.g. net,pdb.",
    )
    parser.add_argument(
        "--full-labels",
        action="store_true",
        help="Use the long condition names instead of the abbreviations.",
    )
    args = parser.parse_args()

    run = load.latest_run(args.run)
    print(f"Drawing {run}")

    style.apply()
    fig = plot_success_rate(
        run,
        conditions=args.conditions.split(",") if args.conditions else None,
        workers=args.workers.split(",") if args.workers else None,
        short_labels=not args.full_labels,
    )

    files, manifest = output.save_figure(
        fig,
        run,
        args.name,
        module=__name__ if __name__ != "__main__" else MODULE,
        # The arguments are recorded so a figure that was drawn from a subset of
        # the conditions cannot later be mistaken for one drawn from all of them.
        options={
            "conditions": args.conditions,
            "workers": args.workers,
            "full_labels": args.full_labels,
        },
        root=args.plots_root,
    )
    for path in files:
        print(f"Wrote {path}")
    print(f"Manifest {manifest}")


if __name__ == "__main__":
    main()
