"""Pieces: the (worker, condition) bar series a by-length figure is made of.

A by-length figure started fixed to a single pair, on the theory that grouping
several would bury the axis. The question it actually answers is comparative --
*which* approach starts failing at which difficulty -- and that needs the pairs
beside each other: one piece is one bar series, one worker under one
condition, drawn at every scramble length, and the bars of one length stand
side by side in the order the pieces were given.

The pairing rule for the CLI lists: equally long lists zip (``net,pdb`` with
``manager,random`` is two pieces, net under manager and pdb under random), and
a single value on one side broadcasts (``net,pdb`` with ``manager`` is both
workers under the one condition). Anything else is a mistake about what is
being asked for and is rejected rather than silently paired.
"""

from __future__ import annotations

from hrl_cube.scripts.evaluation.plots import style

Piece = tuple[str, str]


def split_list(value: str) -> list[str]:
    """Argparse ``type``: one comma-separated CLI value into its tokens."""
    return [token.strip() for token in value.split(",") if token.strip()]


def pairs_from(workers: list[str], conditions: list[str]) -> list[Piece]:
    """Pair the worker and condition lists into pieces, in the order given.

    Raises:
        ValueError: if a side is empty, or the lengths are neither equal nor
            one, which means the caller asked for a pairing that does not
            exist -- better to stop than to guess which worker went where.
    """
    if not workers or not conditions:
        raise ValueError("at least one worker and one condition are needed")
    if len(workers) == len(conditions):
        return list(zip(workers, conditions))
    if len(workers) == 1:
        return [(workers[0], c) for c in conditions]
    if len(conditions) == 1:
        return [(w, conditions[0]) for w in workers]
    raise ValueError(
        f"cannot pair workers {workers} with conditions {conditions}: the "
        "lists must be equally long, or one side must hold a single value "
        "that applies to all of the other"
    )


def legend_labels(pieces: list[Piece]) -> list[str]:
    """One legend entry per piece, naming only what separates the pieces.

    Whatever is the same for every piece -- the worker, the condition -- belongs
    in the Typst caption; repeating it on every entry would bury the one thing
    that separates the bars.
    """
    workers = {w for w, _ in pieces}
    conditions = {c for _, c in pieces}
    if len(conditions) == 1:
        return [style.worker_label(worker) for worker, _ in pieces]
    if len(workers) == 1:
        return [style.condition_label(condition) for _, condition in pieces]
    return [
        f"{style.worker_label(worker)} "
        f"({style.condition_label(condition, short=True)})"
        for worker, condition in pieces
    ]


def piece_colors(pieces: list[Piece]) -> list[str]:
    """One bar colour per piece, taken from whichever side tells the pieces apart.

    Workers keep their thesis-wide colour when they are what varies; a single
    worker under several conditions is coloured by condition instead, since
    one worker colour would paint every series alike. When both vary, the
    workers keep their colours if no two pieces share a worker, and the
    conditions carry the colour otherwise.
    """
    workers = [w for w, _ in pieces]
    conditions = [c for _, c in pieces]
    if len(set(workers)) == 1 and len(set(conditions)) > 1:
        return [style.condition_color(c) for c in conditions]
    if len(set(workers)) == len(workers):
        return [style.worker_color(w) for w in workers]
    return [style.condition_color(c) for c in conditions]


def parse_reference(value: str, pieces: list[Piece]) -> Piece | None:
    """Argparse value for ``--reference`` into the reference piece, or None.

    ``worker:condition`` names it outright; a bare condition takes the worker
    of the pieces, which must then be a single one -- a reference drawn for
    one of several workers would be read as the reference for all of them.
    ``none`` drops the line.
    """
    if value.strip().lower() == "none":
        return None
    if ":" in value:
        worker, condition = (part.strip() for part in value.split(":", 1))
        return worker, condition
    workers = {w for w, _ in pieces}
    if len(workers) != 1:
        raise ValueError(
            f"reference {value!r} names no worker and the pieces have several "
            f"({sorted(workers)}); pass it as worker:condition"
        )
    return workers.pop(), value.strip()


def reference_label(reference: Piece, pieces: list[Piece]) -> str:
    """Default legend entry for a reference line: what produced it.

    The worker is named only when it is not the one every piece shares --
    the same rule the piece labels follow.
    """
    worker, condition = reference
    if {w for w, _ in pieces} == {worker}:
        return style.condition_label(condition)
    return f"{style.condition_label(condition)} ({style.worker_label(worker)})"


def draw_reference(ax, positions: list[int], heights: list[float], label: str):
    """One flat stroke across each length's bar group, at the reference value.

    A stroke per group rather than a line through the groups: the lengths are
    categories with bars between them, and a line joining them would invent
    values between scramble lengths that do not exist. Drawn in ink, not a
    condition colour, so it reads as a yardstick rather than a further series.
    """
    xs, ys = [], []
    for position, height in zip(positions, heights):
        # NaN breaks the line between groups, so it stays one legend entry.
        xs += [position - 0.45, position + 0.45, float("nan")]
        ys += [height, height, float("nan")]
    ax.plot(xs, ys, color=style.INK, linewidth=1.4, zorder=3, label=label)


# Bin key of the extra group: a second run, e.g. the hard test set of random
# states, drawn as one more bar group after the scramble lengths.
EXTRA = "extra"


def group_positions(lengths: list[int], extra: bool) -> dict:
    """x position per bin key: the lengths side by side, the extra group set
    apart by half a slot so it is not read as one more scramble length."""
    positions: dict = {length: float(i) for i, length in enumerate(lengths)}
    if extra:
        positions[EXTRA] = len(lengths) + 0.5
    return positions


def draw_extra_separator(ax, lengths: list[int]):
    """Dashed rule in the gap between the last length and the extra group."""
    ax.axvline(
        len(lengths) - 0.25,
        color=style.INK,
        linewidth=0.7,
        linestyle=(0, (3, 3)),
        alpha=0.6,
        zorder=0,
    )
