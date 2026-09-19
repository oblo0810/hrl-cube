"""Pattern databases over piece-mask subgoals.

The whole construction rests on one property. ``check_if_solved`` looks at
nothing but the pieces named by the mask, so the map

    state -> the colours of the stickers belonging to the pieces in S

is a *homomorphic abstraction*: applying a move to two states that share an
abstract key always yields two states that again share an abstract key. That
means distance-to-subgoal is a well-defined function of the key alone, so a
table indexed by the key is not merely an admissible bound -- it is the exact
number of moves to the nearest state in which every piece of S is home.

This module currently holds the key function, which is the only thing a table
needs in order to exist. The BFS builder and the ``MaskedHeuristic`` wrapper go
here too as they land.

Named ``pattern_db`` rather than ``pdb`` so it cannot be confused with the
standard library debugger.
"""

from __future__ import annotations

import torch

from hrl_cube.environments.cube2 import Cube2x2Batch, get_sticker_mask_from_piece_mask

# Stand-in colour for a sticker outside the subgoal. Any value outside the
# environment's own range works; it must not be 0, because 0 is a real colour
# and reusing it would make "hidden" indistinguishable from "white" in the key.
#
# On the 2x2 that ambiguity happens to be unreachable -- each slot owns a
# disjoint triple of sticker positions and no corner carries three white
# stickers, so simply zeroing hidden stickers is already injective there. It is
# not on the other environments, where piece id 0 is an ordinary maskable value, so the sentinel is what lets this key function move to them unchanged.
HIDDEN = 99


def masked_state(states: torch.Tensor, piece_masks: torch.Tensor) -> torch.Tensor:
    """Blank out every sticker that does not belong to the subgoal.

    Args:
        states: ``[N, state_dim]`` integer tensor of states.
        piece_masks: ``[mask_dim]`` (one subgoal for the whole batch) or
            ``[N, mask_dim]`` bool/int tensor selecting the subgoal pieces.

    Returns:
        ``[N, state_dim]`` integer tensor: the state's own colours where the
        sticker belongs to a selected piece, ``HIDDEN`` everywhere else.
    """
    if states.dim() != 2:
        raise ValueError(f"states must be [N, state_dim], got {tuple(states.shape)}")

    # The visibility mask is recomputed from the state, so it tracks the pieces
    # as they move rather than staying pinned to their home slots. That is what
    # makes the result depend only on where the subgoal pieces are.
    visible = get_sticker_mask_from_piece_mask(states, piece_masks).bool()
    return torch.where(visible, states, torch.full_like(states, HIDDEN))


def abstract_keys(states: torch.Tensor, piece_masks: torch.Tensor) -> list[bytes]:
    """Hashable abstract keys for a batch of states -- the pattern database index.

    One ``bytes`` of length ``state_dim`` per state. ``bytes`` rather than a
    tuple of ints because a table holds millions of these and a 24-int tuple
    costs roughly four times as much memory as the equivalent byte string.

    Reading keys forces a host synchronisation, so build tables and evaluate
    lookups in large batches rather than per state.

    Args:
        states: ``[N, state_dim]`` integer tensor of states.
        piece_masks: ``[mask_dim]`` or ``[N, mask_dim]``, as for ``masked_state``.

    Returns:
        A list of ``N`` keys. Two states share a key exactly when their subgoal
        pieces sit in the same slots with the same orientation.
    """
    packed = masked_state(states, piece_masks).to(torch.uint8).cpu().numpy()
    return [row.tobytes() for row in packed]


class PDB:
    def __init__(self) -> None:
        self.database = {}

    def add(
        self,
        states: torch.Tensor,
        piece_masks: torch.Tensor,
        values: torch.Tensor,
    ):
        values_list = values.tolist()
        keys = abstract_keys(states=states, piece_masks=piece_masks)
        for i, key in enumerate(keys):
            self.database[key] = values_list[i]

    def get(
        self,
        states: torch.Tensor,
        piece_masks: torch.Tensor,
    ) -> torch.Tensor:
        output = torch.Tensor(states.shape[0])
        keys = abstract_keys(states=states, piece_masks=piece_masks)
        for i, key in enumerate(keys):
            output[i] = self.database[key]
        return output


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    e = Cube2x2Batch(2, device=device)
    pdb = PDB()
    mask = torch.tensor([[1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0]])
    print(masked_state(e.state, mask))
    print(abstract_keys(e.state, mask))
    pdb.add(states=e.state, piece_masks=mask, values=torch.ones(e.state.shape[0]))
    print(pdb.database)
