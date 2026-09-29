"""Pattern databases over piece-mask subgoals.

The whole construction rests on one property. ``check_if_solved`` looks at
nothing but the pieces named by the mask, so the map

    state -> the colours of the stickers belonging to the pieces in S

is a *homomorphic abstraction*: applying a move to two states that share an
abstract key always yields two states that again share an abstract key. That
means distance-to-subgoal is a well-defined function of the key alone, so a
table indexed by the key is not merely an admissible bound -- it is the exact
number of moves to the nearest state in which every piece of S is home.

The module holds the abstract key function, ``PDB`` -- the tables plus the
breadth-first search that fills them -- and ``PdbHeuristic``, which hands the
result to any agent in ``hrl_cube.agents``.

Named ``pattern_db`` rather than ``pdb`` so it cannot be confused with the
standard library debugger.
"""

from __future__ import annotations
from collections import defaultdict

import torch
from tqdm import tqdm

from hrl_cube.environments.cube2 import Cube2x2Batch, get_sticker_mask_from_piece_mask
from hrl_cube.environments.environment import Environment
from hrl_cube.heuristics.base import MaskedHeuristic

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
    return torch.where(visible, states, HIDDEN)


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


UNBUILT = 0
BUILDING = 1
COMPLETE = 2


def _as_batched_masks(piece_masks: torch.Tensor, batch: int) -> torch.Tensor:
    """Expand a shared ``[mask_dim]`` subgoal to ``[batch, mask_dim]``.

    The key functions accept either form, but the database needs the batched one
    so that exactly one table index comes back per row.
    """
    if piece_masks.dim() == 1:
        return piece_masks.expand(batch, -1)
    return piece_masks


class PdbDict:
    """One subgoal's table: abstract key -> exact distance to that subgoal."""

    def __init__(self) -> None:
        self.database: dict[bytes, int] = {}
        self.status = UNBUILT

    def __getitem__(self, key: bytes) -> int:
        return self.database[key]

    def __setitem__(self, key: bytes, value: int) -> None:
        self.database[key] = value

    def __delitem__(self, key: bytes) -> None:
        del self.database[key]

    def __contains__(self, key: bytes) -> bool:
        # The BFS builder tests membership once per generated child, so this has
        # to exist: without it ``in`` falls back to integer indexing and raises.
        return key in self.database

    def __len__(self) -> int:
        return len(self.database)


def get_index_from_mask(piece_masks: torch.Tensor) -> torch.Tensor:
    """Read a piece mask as binary digits -- piece 0 is the *most* significant bit.

    Args:
        piece_masks: ``[..., mask_dim]`` bool/int/float mask.

    Returns:
        ``[...]`` int64 tensor of table indices.
    """
    # Integer arithmetic (a float mask loses exactness past 2**24 pieces),
    # and built on the mask's own device so this works on CUDA.
    bits = 2 ** torch.arange(
        piece_masks.size(-1) - 1, -1, -1, device=piece_masks.device
    )
    return (piece_masks.long() * bits).sum(dim=-1)


def get_mask_from_index(
    indexes: torch.Tensor,
    mask_dim: int,
) -> torch.Tensor:
    """Inverse of get_index_from_mask: decode table indices back into masks.

    Args:
        indexes: ``[...]`` int64 tensor of table indices.
        mask_dim: number of pieces the mask should have.

    Returns:
        ``[..., mask_dim]`` bool tensor.
    """
    # Bit positions from most significant (piece 0) to least significant.
    shifts = torch.arange(mask_dim - 1, -1, -1, device=indexes.device)
    return (indexes.unsqueeze(-1) >> shifts) & 1


class PDB:
    """Pattern databases for every subgoal, indexed by the piece mask's bits."""

    def __init__(self) -> None:
        # Only a handful of the 2**mask_dim subgoals are usually touched, so
        # tables are created on first write rather than all allocated up front.
        self.databases: defaultdict[int, PdbDict] = defaultdict(PdbDict)
        self.searched_mask_size = 0

    def add(
        self,
        states: torch.Tensor,
        piece_masks: torch.Tensor,
        values: torch.Tensor,
    ) -> torch.Tensor:
        """Record ``values`` as the distances for ``states`` under ``piece_masks``.

        Args:
            states: ``[N, state_dim]`` integer tensor of states.
            piece_masks: ``[mask_dim]`` or ``[N, mask_dim]``; rows may name
                different subgoals, in which case they are routed to different
                tables.
            values: ``[N]`` distances to store.

        Returns:
            new: ``[N]`` bool tensor of which states where not yet in the pdb.
        """
        piece_masks = _as_batched_masks(piece_masks, states.shape[0])

        # One device-to-host transfer per tensor rather than one per row. A
        # per-row ``int(...)`` on a CUDA tensor costs a full sync each time,
        # which dominates everything else this method does.
        keys = abstract_keys(states, piece_masks)
        indices = get_index_from_mask(piece_masks).tolist()

        # Accumulate in a plain list and build the tensor once at the end.
        # Assigning ``new[i]`` per row syncs with the device on every duplicate,
        # which costs seconds per BFS level instead of milliseconds.
        new: list[bool] = []
        for key, index, value in zip(keys, indices, values.tolist()):
            table = self.databases[index]
            is_new = key not in table
            if is_new:
                table[key] = value
            new.append(is_new)

        return torch.tensor(new, dtype=torch.bool, device=states.device)

    def get(
        self,
        states: torch.Tensor,
        piece_masks: torch.Tensor,
    ) -> torch.Tensor:
        """Look up the stored distance for each state under its subgoal.

        Raises:
            KeyError: if a state's key is absent. A complete table holds every
                reachable state, so a miss means the table is unbuilt or the key
                function changed -- both worth hearing about rather than
                silently substituting a value.

        Returns:
            ``[N]`` float tensor on ``states.device``.
        """
        piece_masks = _as_batched_masks(piece_masks, states.shape[0])
        keys = abstract_keys(states, piece_masks)
        indices = get_index_from_mask(piece_masks).tolist()

        values = []
        for key, index in zip(keys, indices):
            table = self.databases.get(index)
            if table is None:
                raise KeyError(f"no table built for subgoal index {index}")
            if key not in table:
                raise KeyError(f"key missing from subgoal {index}'s table")
            values.append(table[key])

        return torch.tensor(values, dtype=torch.float32, device=states.device)

    def change_status(
        self,
        mask_idx: int,
        status: int = UNBUILT,
    ):
        self.databases[mask_idx].status = status

    def search(
        self,
        env: Environment,
        max_mask_size: int = 4,
        max_depth: int = 14,
    ) -> None:
        """Fill the tables by breadth-first search outward from the solved state.

        Every move has its inverse in the move set, so a search that starts *at*
        the goal yields distances *to* the goal -- no goal set has to be
        enumerated. The frontier carries concrete states while the bookkeeping
        happens on abstract keys: the abstraction is homomorphic, so whichever
        state happens to carry a key produces the right successor keys, and the
        table doubles as the visited set.

        Args:
            env: Supplies the solved state and ``expand``; its ``mask_dim``
                decides how many subgoals there are.
            max_mask_size: Build only subgoals selecting at most this many
                pieces. 4 is roughly 1.2 GB of RAM and about a minute; 5 and
                above grow steeply (91M entries and up).
            max_depth: Safety limit only. The search stops on its own once a
                level produces nothing new, which happens well before this.
        """
        solved = env.reset()

        for mask_idx in tqdm(range(2**env.mask_dim)):
            mask = get_mask_from_index(
                torch.tensor([mask_idx], device=env.device),
                mask_dim=env.mask_dim,
            ).flatten()

            if mask.count_nonzero() > max_mask_size:
                continue

            self.change_status(mask_idx, BUILDING)

            # Every subgoal is its own search, so the frontier restarts from the
            # solved state. Carrying it over still enumerates the whole abstract
            # space -- the entry count looks right -- while measuring every
            # distance from the wrong origin.
            frontier_states = solved

            # Seed the goal itself at depth 0. Moves that touch no subgoal piece
            # regenerate this key at depth 1, so without the seed it is stored as
            # 1 and ``h == 0`` stops meaning "solved".
            self.add(
                frontier_states,
                mask,
                torch.zeros(frontier_states.shape[0], device=env.device),
            )

            for depth in range(1, max_depth + 1):
                flattened = env.expand(frontier_states).flatten(0, 1)

                new = self.add(
                    flattened,
                    mask,
                    torch.ones(flattened.shape[0], device=env.device) * depth,
                )

                # Only first-seen keys continue. Without this filter the frontier
                # grows as 12**depth and a key ends up holding whichever depth
                # touched it last rather than the shortest one.
                if not new.any():
                    break

                frontier_states = flattened[new]

            self.change_status(mask_idx, COMPLETE)

        self.searched_mask_size = max(self.searched_mask_size, max_mask_size)


class PdbHeuristic(MaskedHeuristic):
    # heuristic is not exact, as it does not build a full pdb
    is_admissible = True

    def __init__(
        self,
        env: Environment,
        pdb: PDB | None = None,
        max_mask_size: int = 4,
        max_depth: int = 14,
    ) -> None:
        self.env = env
        if pdb is None:
            pdb = PDB()
            pdb.search(env, max_mask_size=max_mask_size, max_depth=max_depth)
        self.pdb = pdb

    def __call__(self, states: torch.Tensor, piece_masks: torch.Tensor) -> torch.Tensor:
        values = self.pdb.get(states=states, piece_masks=piece_masks)
        return values


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = Cube2x2Batch(1, device=device)

    pdb = PDB()
    pdb.search(env, max_mask_size=4)

    built = [t for t in pdb.databases.values() if len(t)]
    print(f"{len(built)} tables, {sum(len(t) for t in built):,} entries")
