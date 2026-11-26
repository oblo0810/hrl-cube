"""Kendall's W: how far the manager's subgoal orderings agree across puzzles.

Each solved puzzle is one rater ranking the pieces by the step it placed them
at. W compares the spread of the pieces' rank sums with the spread they would
have if every rater agreed: 1 means one ordering on every puzzle, 0 means the
rank sums are as flat as unrelated orderings make them. Unlike the share of the
most common ordering it does not drop to zero the moment two puzzles swap a
single pair, and it is comparable between puzzles with different numbers of
pieces.

A step that places several pieces at once -- the one-shot rest of a static or
hybrid schedule -- ranks them equal, at the mean of the places they occupy, and
W carries the standard tie correction. Without it a schedule that never
varies would score below 1 for no reason but its last step.

Plain numpy, like the rest of this package, so the measure can be computed from
a results file without loading a model.
"""

from __future__ import annotations

import numpy as np


def ranks_from_groups(groups: list[list[int]], num_pieces: int) -> np.ndarray:
    """Rank of each piece in one solve, from the pieces each subgoal added.

    Pieces added by the same subgoal share the mean of the ranks they span.
    """
    ranks = np.full(num_pieces, np.nan)
    position = 0
    for group in groups:
        ranks[list(group)] = position + (len(group) - 1) / 2
        position += len(group)
    if np.isnan(ranks).any():
        raise ValueError(f"groups {groups} do not place all {num_pieces} pieces")
    return ranks


def kendall_w(rankings: np.ndarray) -> float:
    """Kendall's W with tie correction over an ``(m, n)`` array of rankings.

    Returns:
        W in ``[0, 1]``, or NaN below two rankings or two pieces, where
        agreement is not defined.
    """
    rankings = np.asarray(rankings, dtype=float)
    m, n = rankings.shape
    if m < 2 or n < 2:
        return float("nan")

    rank_sums = rankings.sum(axis=0)
    spread = float(((rank_sums - rank_sums.mean()) ** 2).sum())

    # Sum over raters of t^3 - t for each group of t tied pieces.
    ties = 0.0
    for row in rankings:
        _, counts = np.unique(row, return_counts=True)
        ties += float((counts**3 - counts).sum())

    denominator = m**2 * (n**3 - n) - m * ties
    if denominator == 0:
        return float("nan")  # every rater tied every piece: nothing to agree on
    return 12 * spread / denominator
