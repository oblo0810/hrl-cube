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
from pathlib import Path

import numpy as np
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

# Bumped whenever the saved layout or the key encoding changes, so an old file
# is refused rather than silently misread.
PDB_FORMAT_VERSION = 1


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


def _env_fingerprint(env: Environment) -> dict:
    """Identity a saved table has to match to be safe to reuse.

    ``move_names`` is in here because a table is distances *in a metric*: the
    same puzzle with half-turns added would make every stored value wrong while
    every shape still lined up.
    """
    return {
        "env": type(env).__name__,
        "state_dim": env.state_dim,
        "mask_dim": env.mask_dim,
        "moves": list(env.move_names),
    }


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
        # Set by ``search``; saved alongside the tables so a reload can refuse
        # to hand cube tables to a puzzle that would read them as nonsense.
        self.built_for: dict | None = None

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

    def save(self, path: str | Path) -> None:
        """Write every built table to ``path``.

        The tables live in memory as ``dict[bytes, float]`` at roughly 124 bytes
        an entry; on disk an entry is just its ``state_dim``-byte key plus a
        one-byte depth, so a cap-4 build is about 250 MB rather than 1.2 GB.
        Tables are concatenated into two flat tensors with per-table offsets
        rather than saved one tensor each, so the file is a handful of objects
        however many subgoals it holds.
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        indices, sizes, statuses = [], [], []
        key_blocks, depth_blocks = [], []

        for index in sorted(self.databases):
            table = self.databases[index]
            if not len(table):
                continue

            # One join and one reshape rather than a tensor per key.
            packed = np.frombuffer(b"".join(table.database), dtype=np.uint8)
            key_blocks.append(torch.from_numpy(packed.reshape(len(table), -1).copy()))
            depth_blocks.append(
                torch.tensor(list(table.database.values()), dtype=torch.uint8)
            )
            indices.append(index)
            sizes.append(len(table))
            statuses.append(table.status)

        torch.save(
            {
                "format": PDB_FORMAT_VERSION,
                "hidden": HIDDEN,
                "built_for": self.built_for,
                "searched_mask_size": self.searched_mask_size,
                "indices": indices,
                "sizes": sizes,
                "statuses": statuses,
                "keys": torch.cat(key_blocks)
                if key_blocks
                else torch.empty(0, 0, dtype=torch.uint8),
                "depths": torch.cat(depth_blocks)
                if depth_blocks
                else torch.empty(0, dtype=torch.uint8),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, env: Environment | None = None) -> "PDB":
        """Rebuild a ``PDB`` written by ``save``.

        Args:
            path: File written by ``save``.
            env: If given, the environment the tables are about to be used with.
                A mismatch against what they were built for raises rather than
                producing a heuristic that is quietly wrong.

        Raises:
            ValueError: on a format, sentinel, or environment mismatch.
        """
        payload = torch.load(path, weights_only=False)

        if payload.get("format") != PDB_FORMAT_VERSION:
            raise ValueError(
                f"{path} is format {payload.get('format')}, expected {PDB_FORMAT_VERSION}"
            )
        if payload.get("hidden") != HIDDEN:
            raise ValueError(
                f"{path} was keyed with HIDDEN={payload.get('hidden')}, this build uses {HIDDEN}"
            )
        if env is not None and payload["built_for"] != _env_fingerprint(env):
            raise ValueError(
                f"{path} holds tables for {payload['built_for']}, "
                f"not {_env_fingerprint(env)}"
            )

        pdb = cls()
        pdb.searched_mask_size = payload["searched_mask_size"]
        pdb.built_for = payload["built_for"]

        keys = payload["keys"].numpy()
        depths = payload["depths"].tolist()

        at = 0
        for index, size, status in zip(
            payload["indices"], payload["sizes"], payload["statuses"]
        ):
            table = pdb.databases[index]
            # Depths come back as ints rather than the floats ``search`` stored.
            # Equal under ``==``, and CPython shares small ints, so the dict is
            # a few hundred MB lighter at cap 4.
            table.database = {
                row.tobytes(): depth
                for row, depth in zip(keys[at : at + size], depths[at : at + size])
            }
            table.status = status
            at += size

        return pdb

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
        self.built_for = _env_fingerprint(env)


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
        self.device = env.device
        if pdb is None:
            pdb = PDB()
            pdb.search(env, max_mask_size=max_mask_size, max_depth=max_depth)
        self.pdb = pdb
        self.max_mask_size = self.pdb.searched_mask_size
        self.submask_indeces = self.precompute_submask_indeces()

    def precompute_submask_indeces(self):
        all_mask_indeces = torch.arange(
            2**self.env.mask_dim - 1, -1, -1, device=self.device
        )
        all_masks = get_mask_from_index(all_mask_indeces, self.env.mask_dim)
        all_mask_sizes = torch.count_nonzero(all_masks, dim=-1)
        max_pdb_masks = all_masks[all_mask_sizes == self.max_mask_size]  # [S, 8]
        not_in_pdb = all_mask_sizes > self.max_mask_size

        masks_not_in_pdb = all_masks[not_in_pdb]  # [R, 8]
        masks_not_in_pdb_indeces = get_index_from_mask(masks_not_in_pdb)  # [R]

        submasks_in_pdb_indeces = (
            masks_not_in_pdb.unsqueeze(1) & max_pdb_masks.unsqueeze(0)
            == max_pdb_masks.unsqueeze(0)
        ).all(-1)  # [R, S]

        submask_indeces = {}
        for i, mask_idx in enumerate(masks_not_in_pdb_indeces.tolist()):
            submask_indeces[mask_idx] = max_pdb_masks[submasks_in_pdb_indeces[i]]

        return submask_indeces

    def __call__(self, states: torch.Tensor, piece_masks: torch.Tensor) -> torch.Tensor:
        """Exact distance where a table exists, an admissible bound where it does not.

        A subgoal larger than the built cap has no table, so it falls back to
        ``max over T subset S, |T| == cap`` of ``PDB_T``. Every S-solved state is
        also T-solved, hence each sub-table is a lower bound on the distance to
        S and the largest of them is the tightest one available.

        Both kinds of row go through a *single* ``PDB.get``, so one batch of
        keys is built and one device synchronisation is paid no matter how many
        sub-subgoals are involved. The alternative -- one call per sub-subgoal --
        would sync up to ``C(8, 4) = 70`` times per evaluation.

        Args:
            states: ``[N, state_dim]`` integer tensor of states.
            piece_masks: ``[mask_dim]`` or ``[N, mask_dim]``; rows may name
                different subgoals, including a mix of covered and uncovered.

        Returns:
            ``[N]`` float tensor on ``states.device``.
        """
        if states.shape[0] == 0:
            return torch.empty(0, dtype=torch.float32, device=states.device)

        # One dtype throughout: the two branches below are concatenated, and a
        # float caller mask next to the integer precomputed submasks would not
        # concatenate at all.
        piece_masks = _as_batched_masks(piece_masks, states.shape[0]).long()
        indices = get_index_from_mask(piece_masks).tolist()

        rows_by_subgoal: defaultdict[int, list[int]] = defaultdict(list)
        for row, index in enumerate(indices):
            rows_by_subgoal[index].append(row)

        # A flat work list of (row, mask) pairs. A row whose subgoal has a table
        # appears once; an uncovered one appears once per sub-subgoal and the
        # duplicates are reduced away by the max below.
        lookup_rows: list[torch.Tensor] = []
        lookup_masks: list[torch.Tensor] = []

        for index, rows in rows_by_subgoal.items():
            row_index = torch.tensor(rows, device=states.device)
            submasks = self.submask_indeces.get(index)

            if submasks is None:
                # At or below the cap, so the table is exact. A subgoal above the
                # cap always has a precomputed entry, so reaching ``PDB.get``
                # with no table raises there rather than being papered over.
                lookup_rows.append(row_index)
                lookup_masks.append(piece_masks[row_index])
            else:
                # Tiled so that entry ``i`` is submask ``i // len(rows)`` applied
                # to row ``i % len(rows)``.
                lookup_rows.append(row_index.repeat(submasks.shape[0]))
                lookup_masks.append(submasks.repeat_interleave(len(rows), dim=0))

        flat_rows = torch.cat(lookup_rows)
        values = self.pdb.get(states[flat_rows], torch.cat(lookup_masks))

        out = torch.zeros(states.shape[0], dtype=values.dtype, device=values.device)
        return out.scatter_reduce_(
            0, flat_rows, values, reduce="amax", include_self=False
        )


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = Cube2x2Batch(1, device=device)
    # saved_models/ is gitignored; a cap-4 file is ~250 MB.
    path = "saved_models/cube2_pdb.pt"

    if Path(path).exists():
        pdb = PDB.load(path, env=env)
    else:
        pdb = PDB()
        pdb.search(env, max_mask_size=4)
        pdb.save(path)

    built = [t for t in pdb.databases.values() if len(t)]
    print(f"{len(built)} tables, {sum(len(t) for t in built):,} entries")
