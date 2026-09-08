"""The ``MaskedHeuristic`` interface and the heuristics that need no extra data.

A heuristic estimates the number of moves left to reach a *piece-mask subgoal*:
the nearest state in which every piece selected by ``piece_mask`` sits in its
solved slot. Because ``Environment.check_if_solved`` looks at nothing but those
pieces, the subgoal -- not just the state -- is part of the heuristic's input,
which is why every heuristic here is a two-argument callable rather than a
plain value function.

Search agents only ever see this interface, so a learned value network, a
pattern database and a hand-written bound are interchangeable at the call site.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal, Sequence

import torch


class MaskedHeuristic(ABC):
    """Estimates the distance from a state to a piece-mask subgoal.

    Subclasses set the two flags below honestly: search agents read them to
    decide what they are allowed to do. ``is_admissible`` (never overestimates)
    is what makes weighted A* with ``weight = 1`` optimal; ``is_exact`` is the
    stronger promise that the value *is* the true distance, which lets an agent
    skip search entirely and walk down the gradient.
    """

    is_exact: bool = False
    is_admissible: bool = False

    @abstractmethod
    def __call__(
        self, states: torch.Tensor, piece_masks: torch.Tensor
    ) -> torch.Tensor:
        """Estimate the cost-to-go for a batch of states.

        Args:
            states: ``[N, state_dim]`` integer tensor of states.
            piece_masks: ``[mask_dim]`` (one subgoal shared by the whole batch)
                or ``[N, mask_dim]`` (one subgoal per state).

        Returns:
            A ``[N]`` float tensor of estimated moves to the subgoal.
        """

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"{type(self).__name__}(exact={self.is_exact}, admissible={self.is_admissible})"


class ZeroHeuristic(MaskedHeuristic):
    """Returns zero everywhere, turning weighted A* into Dijkstra.

    Admissible but uninformed. This is the honest form of what
    ``HeuristicAgent`` used to hardcode, and it is the default so that an agent
    built without a heuristic still searches correctly -- just slowly.
    """

    is_admissible = True

    def __call__(
        self, states: torch.Tensor, piece_masks: torch.Tensor
    ) -> torch.Tensor:
        return torch.zeros(states.shape[0], device=states.device)


class CompositeHeuristic(MaskedHeuristic):
    """Combines several heuristics into one, by ``max`` or by ``sum``.

    ``max`` is the safe combinator: it keeps admissibility, and if any part is
    exact while the rest are admissible the maximum is exact too. ``sum`` is
    only a lower bound when the parts were built over a disjoint cost
    partition, which this class cannot verify, so a summed composite always
    reports itself as inadmissible.

    Args:
        heuristics: The heuristics to combine. Must be non-empty.
        mode: ``"max"`` (default) or ``"sum"``.
    """

    def __init__(
        self,
        heuristics: Sequence[MaskedHeuristic],
        mode: Literal["max", "sum"] = "max",
    ) -> None:
        if not heuristics:
            raise ValueError("CompositeHeuristic needs at least one heuristic")
        if mode not in ("max", "sum"):
            raise ValueError(f"mode must be 'max' or 'sum', got {mode!r}")

        self.heuristics = list(heuristics)
        self.mode = mode

        all_admissible = all(h.is_admissible for h in self.heuristics)
        self.is_admissible = all_admissible if mode == "max" else False
        self.is_exact = (
            mode == "max" and all_admissible and any(h.is_exact for h in self.heuristics)
        )

    def __call__(
        self, states: torch.Tensor, piece_masks: torch.Tensor
    ) -> torch.Tensor:
        values = torch.stack([h(states, piece_masks) for h in self.heuristics])
        if self.mode == "max":
            return values.amax(dim=0)
        return values.sum(dim=0)
