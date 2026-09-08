"""``LearnedHeuristic`` -- a trained value network behind the heuristic interface."""

from __future__ import annotations

import torch

from hrl_cube.environments.environment import Environment
from hrl_cube.heuristics.base import MaskedHeuristic
from hrl_cube.models.model import ResNetModel


class LearnedHeuristic(MaskedHeuristic):
    """Wraps a DAVI-trained value network (the HRL *worker*).

    The network never sees the subgoal directly: ``env.get_masked_states``
    hides every piece outside the mask, so the value it predicts is already
    conditioned on the subgoal. This class is exactly the ``_heuristic`` method
    ``WorkerAgent`` used to own, lifted out so that search and heuristic can
    vary independently.

    A bootstrapped value function carries no guarantee in either direction, so
    both flags stay ``False`` and agents treat it as a plain estimate.

    Args:
        model: Trained value network.
        env: Environment supplying the masking/one-hot encoding the model was
            trained with.
    """

    def __init__(self, model: ResNetModel, env: Environment) -> None:
        self.model = model
        self.env = env

    @torch.no_grad()
    def __call__(
        self, states: torch.Tensor, piece_masks: torch.Tensor
    ) -> torch.Tensor:
        masked = self.env.get_masked_states(states, piece_masks)
        self.model.eval()
        return self.model(masked).squeeze(-1)
