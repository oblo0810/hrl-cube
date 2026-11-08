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
import json
from collections import defaultdict
from collections.abc import Iterable
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from hrl_cube.environments.cube2 import Cube2x2Batch
from hrl_cube.environments.environment import Environment
from hrl_cube.heuristics.base import MaskedHeuristic
from hrl_cube.heuristics.fingerprint_table import FingerprintTable
from hrl_cube.heuristics.keys import (
    HIDDEN,
    abstract_keys,
    env_fingerprint,
    make_multiplier,
)

# Bumped whenever the saved layout or the key encoding changes, so an old file
# is refused rather than silently misread.
PDB_FORMAT_VERSION = 1

# Default seed for the fingerprint multiplier. Fixed so two databases built from
# the same tables compact identically; override per database if a collision check
# ever fails.
PDB_FINGERPRINT_SEED = 0x5CA1AB1E

# Layout version for a directory store, bumped when its manifest or file naming
# changes so a stale store is refused rather than half-read.
PDB_STORE_VERSION = 1

# Peak memory the fallback precompute may spend on one broadcast, in bytes.
# Its subset test materialises ``[rows, parts, mask_dim]`` int64, which for the
# fifteen puzzle is 63k x 1820 x 16 x 8 B = 13.7 GiB in one piece -- more than
# the GPU the tables already occupy. Blocking the rows keeps the intermediate
# inside this budget on any puzzle; each row's test is independent, so the
# result is the same either way.
FALLBACK_BLOCK_BYTES = 512 << 20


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


def _subgoal_indices(mask_dim: int, sizes: Iterable[int]) -> list[int]:
    """Table indices for every subgoal naming one of ``sizes`` pieces.

    Sizes rather than a cap, because a useful set is not always contiguous: on
    the 2x2 the 7-corner subgoals are answered by the full table, so a complete
    database is built for sizes 0-6 and 8.

    Piece 0 is the most significant bit, matching ``get_index_from_mask``.
    """
    indices = []
    for size in sorted({s for s in sizes if 0 <= s <= mask_dim}):
        for pieces in combinations(range(mask_dim), size):
            indices.append(sum(1 << (mask_dim - 1 - piece) for piece in pieces))
    return sorted(indices)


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

    def __init__(
        self, env: Environment, fingerprint_seed: int = PDB_FINGERPRINT_SEED
    ) -> None:
        # Computing a key needs the environment (``visible_elements`` is the one
        # part of it that varies), so a database is tied to one from the start
        # rather than borrowing it per call.
        self.env = env
        # Only a handful of the 2**mask_dim subgoals are usually touched, so
        # tables are created on first write rather than all allocated up front.
        self.databases: defaultdict[int, PdbDict] = defaultdict(PdbDict)
        self.searched_mask_size = 0
        # Saved alongside the tables so a reload can refuse to hand cube tables
        # to a puzzle that would read them as nonsense.
        self.built_for = env_fingerprint(env)
        # Tables compacted by ``compact``; consulted ahead of ``databases`` in
        # ``get``, where they answer a whole subgoal in one vectorized lookup.
        self.fingerprint_tables: dict[int, FingerprintTable] = {}
        self.fingerprint_seed = fingerprint_seed
        self.multiplier = make_multiplier(env.state_dim, fingerprint_seed, env.device)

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
        keys = abstract_keys(self.env, states, piece_masks)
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

        Rows are grouped by subgoal first, so a subgoal backed by a
        ``FingerprintTable`` is answered with one vectorized lookup instead of a
        python iteration -- which is the whole point of compacting it. Rows on
        dict-backed subgoals take the ``bytes`` path as before.

        Raises:
            KeyError: if a state's key is absent. A complete table holds every
                reachable state, so a miss means the table is unbuilt or the key
                function changed -- both worth hearing about rather than
                silently substituting a value.

        Returns:
            ``[N]`` float tensor on ``states.device``.
        """
        # A subgoal whose closure is wider has the same goal set, so the wider
        # table holds its distances -- and keys them by the wider mask, which is
        # why the mask is replaced rather than just the index.
        piece_masks = self.env.closed_piece_mask(
            _as_batched_masks(piece_masks, states.shape[0])
        )
        indices = get_index_from_mask(piece_masks).tolist()

        # Nothing compacted is the common case, and it needs no partitioning:
        # one key computation for the whole batch, as before.
        if not self.fingerprint_tables:
            keys = abstract_keys(self.env, states, piece_masks)
            return self._resolve_dict_rows(keys, indices, states.device)

        # Otherwise split the batch once. Grouping *every* subgoal instead would
        # mean one ``abstract_keys`` call -- and one device sync -- per group,
        # which costs far more than it saves across many dict-backed subgoals.
        compacted_rows: defaultdict[int, list[int]] = defaultdict(list)
        dict_rows: list[int] = []
        for row, index in enumerate(indices):
            if index in self.fingerprint_tables:
                compacted_rows[index].append(row)
            else:
                dict_rows.append(row)

        values = torch.empty(
            states.shape[0], dtype=torch.float32, device=states.device
        )

        for index, rows in compacted_rows.items():
            row_index = torch.tensor(rows, device=states.device)
            found_values, found = self.fingerprint_tables[index].lookup(
                self.env, states[row_index], piece_masks[row_index]
            )
            if not bool(found.all()):
                raise KeyError(
                    f"{int((~found).sum())} keys missing from subgoal "
                    f"{index}'s fingerprint table"
                )
            values[row_index] = found_values

        if dict_rows:
            row_index = torch.tensor(dict_rows, device=states.device)
            keys = abstract_keys(self.env, states[row_index], piece_masks[row_index])
            values[row_index] = self._resolve_dict_rows(
                keys, [indices[row] for row in dict_rows], states.device
            )

        return values

    def _resolve_dict_rows(
        self, keys: list[bytes], indices: list[int], device: torch.device
    ) -> torch.Tensor:
        """Look ``keys`` up in their dict tables, one tensor write at the end."""
        values = []
        for key, index in zip(keys, indices):
            table = self.databases.get(index)
            if table is None:
                raise KeyError(f"no table built for subgoal index {index}")
            if key not in table:
                raise KeyError(f"key missing from subgoal {index}'s table")
            values.append(table[key])

        return torch.tensor(values, dtype=torch.float32, device=device)

    def complete_mask_size(self) -> int:
        """Largest subgoal size usable as a part of the sub-subset fallback.

        Two conditions, and the second is easy to miss: every subgoal of that
        size must be answerable, *and* the size must be below every size that
        is not. A part has to be a subset of what it bounds, so a completely
        covered size above a gap -- the full mask, when the 6-piece subgoals are
        missing -- cannot serve.
        """
        covered = self.covered_indices()

        for size in range(self.env.mask_dim + 1):
            indices = _subgoal_indices(self.env.mask_dim, [size])
            masks = get_mask_from_index(
                torch.tensor(indices, device=self.env.device),
                mask_dim=self.env.mask_dim,
            )
            closed = get_index_from_mask(self.env.closed_piece_mask(masks)).tolist()
            if not all(c in covered for c in closed):
                return size - 1

        return self.env.mask_dim

    def covered_indices(self) -> set[int]:
        """Subgoals this database can answer exactly, by either backend."""
        return {i for i, t in self.databases.items() if len(t)} | set(
            self.fingerprint_tables
        )

    def attach(self, table: FingerprintTable) -> int:
        """Adopt a table built elsewhere -- notably one too large to build inline.

        The subgoal is taken from the table rather than passed in, so a file
        cannot be filed under the wrong mask. Each table keys with its own
        multiplier, so it need not match this database's.

        Returns:
            The subgoal index it was filed under.
        """
        if table.piece_mask is None:
            raise ValueError("table carries no piece_mask, so its subgoal is unknown")
        if table.built_for is not None and table.built_for != env_fingerprint(self.env):
            raise ValueError(
                f"table was built for {table.built_for}, "
                f"not {env_fingerprint(self.env)}"
            )

        index = int(get_index_from_mask(table.piece_mask.to(self.env.device)))
        self.fingerprint_tables[index] = table.to(self.env.device)
        self.databases.pop(index, None)
        return index

    def build_all(
        self,
        *,
        mask_sizes: Iterable[int] | None = None,
        store: str | Path | None = None,
        hold: bool = True,
        chunk_size: int = 250_000,
        max_depth: int = 64,
        device: torch.device | None = None,
    ) -> None:
        """Build every subgoal as a ``FingerprintTable``.

        The dict builder cannot do this: a single ``|S| = 8`` table is 88 million
        entries, which is roughly 10 GB of python objects. The tensor builder
        handles any size, so this is the path to a database that covers a puzzle
        completely rather than up to a cap.

        Size it before starting. For the 2x2 the complete set is 1.31 billion
        entries, about 11.8 GB at 9 bytes each, and it is wildly uneven: the
        163 subgoals of size <= 4 are 0.09 GB between them while the eight of
        size 7 are 6.35 GB.

        Args:
            mask_sizes: Subgoal sizes to build. ``None`` builds every size.
                Need not be contiguous: a size whose subgoals are all answered
                by their closure can be left out entirely.
            store: Directory to write each table to as it finishes. Tables
                already present are loaded instead of rebuilt, so an interrupted
                build resumes where it stopped.
            hold: Keep the tables in memory. Set ``False`` with a ``store`` to
                build an artifact larger than RAM; load it back selectively
                afterwards with ``load_store``.
            chunk_size: Passed to ``FingerprintTable.build``. Lower it first if
                a large subgoal runs out of memory.
            max_depth: Safety limit per subgoal.
            device: Where to keep the finished tables. Defaults to the
                environment's device when ``hold``, otherwise they go to CPU on
                their way to disk.
        """
        if store is not None:
            store = Path(store)
            store.mkdir(parents=True, exist_ok=True)

        # Size 0 is always included: the empty subgoal is a single entry, every
        # state satisfies it, and leaving it out makes coverage start at a gap.
        sizes = sorted(
            {0} | set(range(self.env.mask_dim + 1) if mask_sizes is None else mask_sizes)
        )
        indices = _subgoal_indices(self.env.mask_dim, sizes)
        keep_on = (device or self.env.device) if hold else torch.device("cpu")

        # A subgoal whose closure is wider is answered by the wider table, so
        # building it would store distances that already exist elsewhere. On the
        # 2x2 that skips the eight 7-corner tables -- 6.35 of the 11.8 GB a
        # complete database would otherwise take.
        masks = get_mask_from_index(
            torch.tensor(indices, device=self.env.device), mask_dim=self.env.mask_dim
        )
        closed = get_index_from_mask(self.env.closed_piece_mask(masks)).tolist()
        indices = [i for i, c in zip(indices, closed) if c == i]

        for index in tqdm(indices, desc="Building subgoals"):
            path = None if store is None else store / self._store_filename(index)

            if path is not None and path.exists():
                table = FingerprintTable.load(path, device=keep_on if hold else None)
            else:
                mask = get_mask_from_index(
                    torch.tensor([index], device=self.env.device),
                    mask_dim=self.env.mask_dim,
                ).flatten()
                table = FingerprintTable.build(
                    self.env,
                    mask,
                    self.multiplier,
                    chunk_size=chunk_size,
                    max_depth=max_depth,
                    progress=False,
                )
                if path is not None:
                    table.save(path)

            if hold:
                self.fingerprint_tables[index] = table.to(keep_on)
                self.databases.pop(index, None)
            else:
                del table

        self.searched_mask_size = max(self.searched_mask_size, max(sizes))
        if store is not None:
            self._write_store_manifest(store, indices, list(sizes))

    def _store_filename(self, index: int) -> str:
        width = len(str(2**self.env.mask_dim - 1))
        return f"subgoal_{index:0{width}d}.pt"

    def _write_store_manifest(
        self, store: Path, indices: list[int], mask_sizes: list[int]
    ) -> None:
        (store / "manifest.json").write_text(
            json.dumps(
                {
                    "format": PDB_STORE_VERSION,
                    "built_for": self.built_for,
                    "mask_dim": self.env.mask_dim,
                    "mask_sizes": sorted(mask_sizes),
                    "subgoals": sorted(indices),
                },
                indent=2,
            )
        )

    @classmethod
    def load_store(
        cls,
        store: str | Path,
        env: Environment,
        *,
        indices: list[int] | None = None,
        device: torch.device | None = None,
    ) -> "PDB":
        """Load a database written by ``build_all``.

        Args:
            store: Directory holding the tables and their manifest.
            env: Environment the tables will be queried with; checked against
                what they were built for.
            indices: Subgoals to load. ``None`` loads every one the manifest
                lists, which for a complete 2x2 store is 11.8 GB -- pass a
                subset when only part of it is needed.
            device: Where to put them. Defaults to the environment's device.

        Raises:
            ValueError: on a store format or environment mismatch, or if a
                requested subgoal is not in the store.
        """
        store = Path(store)
        manifest = json.loads((store / "manifest.json").read_text())

        if manifest.get("format") != PDB_STORE_VERSION:
            raise ValueError(
                f"{store} is store format {manifest.get('format')}, "
                f"expected {PDB_STORE_VERSION}"
            )
        if manifest["built_for"] != env_fingerprint(env):
            raise ValueError(
                f"{store} holds tables for {manifest['built_for']}, "
                f"not {env_fingerprint(env)}"
            )

        pdb = cls(env)
        available = set(manifest["subgoals"])
        wanted = sorted(available) if indices is None else sorted(set(indices))

        missing = [i for i in wanted if i not in available]
        if missing:
            raise ValueError(f"{store} does not hold subgoals {missing[:8]}")

        for index in tqdm(wanted, desc="Loading subgoals"):
            table = FingerprintTable.load(
                store / pdb._store_filename(index), device=device or env.device
            )
            pdb.fingerprint_tables[index] = table

        pdb.searched_mask_size = max(manifest["mask_sizes"])
        return pdb

    def compact(self, indices: list[int] | None = None) -> None:
        """Replace dict tables with fingerprint tables, in place.

        Roughly fourteen times smaller and looked up without leaving the device.
        The dict form is kept for building -- it is what a BFS needs for O(1)
        membership -- so this is the step that turns a finished database into one
        you would ship.

        Args:
            indices: Subgoals to compact. Defaults to every non-empty one.
        """
        if indices is None:
            indices = [i for i, t in self.databases.items() if len(t)]

        for index in indices:
            table = self.databases[index]
            self.fingerprint_tables[index] = FingerprintTable.from_dict_table(
                table,
                self.multiplier,
                piece_mask=get_mask_from_index(
                    torch.tensor([index], device=self.env.device),
                    mask_dim=self.env.mask_dim,
                ).flatten(),
                built_for=self.built_for,
                device=self.env.device,
            )
            del self.databases[index]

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
        if self.fingerprint_tables:
            raise ValueError(
                f"{len(self.fingerprint_tables)} subgoals are compacted and this "
                "format only stores dict tables; save them with "
                "FingerprintTable.save, or compact after saving"
            )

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
    def load(cls, path: str | Path, env: Environment) -> "PDB":
        """Rebuild a ``PDB`` written by ``save``.

        Args:
            path: File written by ``save``.
            env: The environment the tables will be queried with. Required
                because keys cannot be computed without it, and checked against
                what the tables were built for rather than assumed to match.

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
        if payload["built_for"] != env_fingerprint(env):
            raise ValueError(
                f"{path} holds tables for {payload['built_for']}, "
                f"not {env_fingerprint(env)}"
            )

        pdb = cls(env)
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
        max_mask_size: int = 4,
        max_depth: int = 64,
    ) -> None:
        """Fill the tables by breadth-first search outward from the solved state.

        Every move has its inverse in the move set, so a search that starts *at*
        the goal yields distances *to* the goal. It starts from every masked
        goal state at once (``Environment.goal_states``) -- one on the cube and
        the pancakes, one per free blank cell on the 15-puzzle, whose blank is
        visible without being part of the subgoal. The frontier carries concrete
        states while the bookkeeping
        happens on abstract keys: the abstraction is homomorphic, so whichever
        state happens to carry a key produces the right successor keys, and the
        table doubles as the visited set.

        Args:
            max_mask_size: Build only subgoals selecting at most this many
                pieces. 4 is roughly 1.2 GB of RAM and about a minute; 5 and
                above grow steeply (91M entries and up).
            max_depth: Safety limit. The search stops on its own once a level
                produces nothing new; reaching this instead means the table
                would be incomplete, so it raises rather than returning one.
                Note how far from puzzle-specific the real depths are: a 2-piece
                cube subgoal needs 5, the same on the 15-puzzle needs 33.

        Raises:
            RuntimeError: if a subgoal does not finish within ``max_depth``.
        """
        # Enumerate the subgoals that will actually be built rather than walking
        # all 2**mask_dim and discarding most: at mask_dim=16 that is 65,536
        # iterations to produce 17 tables, and it only gets worse for the 3x3.
        for mask_idx in tqdm(_subgoal_indices(self.env.mask_dim, range(max_mask_size + 1))):
            mask = get_mask_from_index(
                torch.tensor([mask_idx], device=self.env.device),
                mask_dim=self.env.mask_dim,
            ).flatten()

            self.change_status(mask_idx, BUILDING)

            # Every subgoal is its own search, so the frontier restarts from its
            # goal states. Carrying it over still enumerates the whole abstract
            # space -- the entry count looks right -- while measuring every
            # distance from the wrong origin. So does seeding the solved state
            # alone where the goal is several keys: on the 15-puzzle that stored
            # 1 for a board one blank move from solved that already met the
            # subgoal.
            frontier_states = self.env.goal_states(mask)

            # Seed the goal itself at depth 0. Moves that touch no subgoal piece
            # regenerate these keys at depth 1, so without the seed they are
            # stored as 1 and ``h == 0`` stops meaning "solved".
            self.add(
                frontier_states,
                mask,
                torch.zeros(frontier_states.shape[0], device=self.env.device),
            )

            for depth in range(1, max_depth + 1):
                flattened = self.env.expand(frontier_states).flatten(0, 1)

                new = self.add(
                    flattened,
                    mask,
                    torch.ones(flattened.shape[0], device=self.env.device) * depth,
                )

                # Only first-seen keys continue. Without this filter the frontier
                # grows as 12**depth and a key ends up holding whichever depth
                # touched it last rather than the shortest one.
                if not new.any():
                    break

                frontier_states = flattened[new]
            else:
                # Falling out of the loop means the frontier never emptied, so
                # the table is missing everything deeper. Silently returning it
                # produced tables 13% complete on the 15-puzzle.
                raise RuntimeError(
                    f"subgoal {mask_idx} did not finish within max_depth="
                    f"{max_depth}; {len(self.databases[mask_idx]):,} entries so far"
                )

            self.change_status(mask_idx, COMPLETE)

        self.searched_mask_size = max(self.searched_mask_size, max_mask_size)


class PdbHeuristic(MaskedHeuristic):
    """Exact where the database has a table, an admissible bound elsewhere.

    Which subgoals are exact is a property of the database, not of a size
    threshold: a table attached after the fact -- the full ``|S| = 8`` one, say,
    which is far too large to build alongside the others -- is used directly
    rather than approximated, simply by being present.

    ``is_exact`` is therefore decided per instance: it is true exactly when no
    subgoal is left needing the fallback.
    """

    is_admissible = True

    def __init__(
        self,
        env: Environment,
        pdb: PDB | None = None,
        max_mask_size: int = 4,
        max_depth: int = 64,
    ) -> None:
        self.env = env
        self.device = env.device
        if pdb is None:
            pdb = PDB(env)
            pdb.search(max_mask_size=max_mask_size, max_depth=max_depth)
        self.pdb = pdb
        self.max_mask_size = self.pdb.complete_mask_size()
        self.submask_indeces = self.precompute_submask_indeces()
        # Every subgoal answerable from a table means every value is a distance,
        # not a bound -- which is what lets greedy descent solve optimally.
        self.is_exact = not self.submask_indeces

    def needs_fallback(self, index: int) -> bool:
        """Whether subgoal ``index`` is answered by a bound rather than a table."""
        return index in self.submask_indeces

    def precompute_submask_indeces(self):
        """Sub-subgoals to take the max over, for subgoals with no table.

        Keyed on what the database actually covers rather than on
        ``max_mask_size``, so attaching a table removes that subgoal from the
        fallback entirely.

        The subset test runs in row blocks bounded by ``FALLBACK_BLOCK_BYTES``:
        in one pass it materialises an ``[R, S, mask_dim]`` int64 intermediate,
        which for the fifteen puzzle is 13.7 GiB -- more than the GPU the
        tables themselves already occupy. Rows are independent, so blocking
        changes only the peak, not the result.
        """
        covered = self.pdb.covered_indices()

        all_mask_indeces = torch.arange(
            2**self.env.mask_dim - 1, -1, -1, device=self.device
        )
        all_masks = get_mask_from_index(all_mask_indeces, self.env.mask_dim)
        all_mask_sizes = torch.count_nonzero(all_masks, dim=-1)
        # A subgoal counts as covered when its *closure* has a table.
        closed_indeces = get_index_from_mask(
            self.env.closed_piece_mask(all_masks)
        ).tolist()
        all_indeces = get_index_from_mask(all_masks).tolist()

        # Only cap-sized subgoals that really have tables may serve as the
        # fallback's parts; a smaller one is dominated by any cap-sized subset
        # containing it, so it could never tighten the max.
        is_candidate = torch.tensor(
            [
                size == self.max_mask_size and closed in covered
                for size, closed in zip(all_mask_sizes.tolist(), closed_indeces)
            ],
            device=self.device,
        )
        max_pdb_masks = all_masks[is_candidate]  # [S, mask_dim]

        uncovered = torch.tensor(
            [closed not in covered for closed in closed_indeces], device=self.device
        )
        masks_not_in_pdb = all_masks[uncovered]  # [R, mask_dim]
        masks_not_in_pdb_indeces = get_index_from_mask(masks_not_in_pdb).tolist()

        # One row-block at a time. The subset test broadcasts to
        # ``[rows, parts, mask_dim]`` int64, sized by FALLBACK_BLOCK_BYTES --
        # see the constant for why the whole thing cannot go at once.
        part_bytes = max(1, max_pdb_masks.shape[0] * self.env.mask_dim * 8)
        block_rows = max(1, FALLBACK_BLOCK_BYTES // part_bytes)

        submask_indeces = {}
        for start in range(0, masks_not_in_pdb.shape[0], block_rows):
            rows = masks_not_in_pdb[start : start + block_rows]
            submasks_in_pdb_indeces = (
                rows.unsqueeze(1) & max_pdb_masks.unsqueeze(0)
                == max_pdb_masks.unsqueeze(0)
            ).all(-1)  # [rows, S]

            for i in range(rows.shape[0]):
                mask_idx = masks_not_in_pdb_indeces[start + i]
                parts = max_pdb_masks[submasks_in_pdb_indeces[i]]
                if parts.shape[0] == 0:
                    raise ValueError(
                        f"subgoal {mask_idx} has neither a table nor any covered "
                        f"sub-subgoal of size {self.max_mask_size}; the database is "
                        "too sparse to answer it even as a bound"
                    )
                submask_indeces[mask_idx] = parts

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
        pdb = PDB(env)
        pdb.search(max_mask_size=4)
        pdb.save(path)

    built = [t for t in pdb.databases.values() if len(t)]
    print(f"{len(built)} tables, {sum(len(t) for t in built):,} entries")
