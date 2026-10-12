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
    """One legend entry per piece: the worker, plus the condition when it varies.

    A condition that is the same for every piece belongs in the Typst caption;
    repeating it on every entry would bury the one thing that separates the
    bars, which is the worker.
    """
    conditions = {c for _, c in pieces}
    return [
        style.worker_label(worker)
        if len(conditions) == 1
        else f"{style.worker_label(worker)} "
             f"({style.condition_label(condition, short=True)})"
        for worker, condition in pieces
    ]
