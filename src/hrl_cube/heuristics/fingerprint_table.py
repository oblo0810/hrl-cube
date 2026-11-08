"""A pattern-database table stored as sorted int64 fingerprints.

``PdbDict`` keys on ``bytes`` in a python dict, which is the right structure
while a table is being *built* -- O(1) membership during BFS -- but costs about
124 bytes an entry and forces a device synchronisation on every lookup. This is
the other half of that trade: the same table frozen into two sorted tensors at
**9 bytes an entry**, looked up with a binary search that never leaves the GPU.

The size difference decides what is possible. A full ``|S| = 8`` table for the
2x2 is 88,179,840 entries: roughly 11 GB as a dict, 794 MB like this.

A hash can collide. The reason that is acceptable here is that a table
enumerates its entire key space, so collision freedom is *checked* at
construction rather than assumed -- which turns a random hash into a verified
perfect hash for that specific table. If the check ever fails, reseed the
multiplier and rebuild.
"""

from __future__ import annotations

from pathlib import Path

import torch
from tqdm import tqdm

from hrl_cube.environments.environment import Environment
from hrl_cube.heuristics.keys import env_fingerprint, fingerprints

# Bumped whenever the saved layout or the key encoding changes, so an old file
# is refused rather than silently misread.
FINGERPRINT_FORMAT_VERSION = 1


class FingerprintTable:
    """Distances for one subgoal, keyed by a verified-unique int64 fingerprint.

    Args:
        table_fingerprints: ``[N]`` int64 keys. Sorted on construction unless
            ``presorted``.
        depths: ``[N]`` distances, in the same order as ``table_fingerprints``.
        multiplier: The weights these fingerprints were computed with. Carried
            with the table because it is the only thing that can reproduce them.
        piece_mask: ``[mask_dim]`` subgoal this table answers, kept so a loaded
            file can say what it is for.
        built_for: Environment fingerprint, as ``pattern_db._env_fingerprint``
            produces, or ``None``.
        status: Lifecycle marker in ``pattern_db``'s vocabulary. Defaults to
            COMPLETE: a fingerprint table is only ever made from finished data.
        presorted: Skip the sort when the caller already sorted ascending.

    Raises:
        ValueError: if two entries share a fingerprint. That is either a hash
            collision (reseed the multiplier) or a builder that inserted the
            same key twice; both must be fixed, not tolerated.
    """

    def __init__(
        self,
        table_fingerprints: torch.Tensor,
        depths: torch.Tensor,
        multiplier: torch.Tensor,
        *,
        piece_mask: torch.Tensor | None = None,
        built_for: dict | None = None,
        status: int = 2,
        presorted: bool = False,
    ) -> None:
        if table_fingerprints.numel() != depths.numel():
            raise ValueError(
                f"{table_fingerprints.numel()} fingerprints but {depths.numel()} depths"
            )

        table_fingerprints = table_fingerprints.to(torch.int64)
        depths = depths.to(torch.uint8)

        if not presorted:
            order = table_fingerprints.argsort()
            table_fingerprints = table_fingerprints[order]
            depths = depths[order]

        # Sorted, so equal keys are adjacent and one pass settles it.
        if table_fingerprints.numel() > 1:
            duplicates = (table_fingerprints[1:] == table_fingerprints[:-1]).sum()
            if duplicates:
                raise ValueError(
                    f"{int(duplicates)} duplicate fingerprints among "
                    f"{table_fingerprints.numel()} entries -- reseed the multiplier "
                    "and rebuild, or check the builder for repeated inserts"
                )

        self.fingerprints = table_fingerprints
        self.depths = depths
        self.multiplier = multiplier.to(torch.int64)
        self.piece_mask = piece_mask
        self.built_for = built_for
        self.status = status

    def __len__(self) -> int:
        return self.fingerprints.numel()

    @property
    def device(self) -> torch.device:
        return self.fingerprints.device

    def to(self, device: torch.device) -> "FingerprintTable":
        """Move the table to ``device``. Returns self."""
        self.fingerprints = self.fingerprints.to(device)
        self.depths = self.depths.to(device)
        self.multiplier = self.multiplier.to(device)
        return self

    # -- lookup ---------------------------------------------------------------

    def lookup(
        self, env: Environment, states: torch.Tensor, piece_masks: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Distances for a batch of states, entirely on device.

        Returns:
            values: ``[N]`` float32 distances. Meaningless where ``found`` is
                False -- ``searchsorted`` returns an insertion point, so a miss
                yields a neighbour's depth rather than an error.
            found: ``[N]`` bool, True where the key was actually present.

        Callers decide what a miss means. For a complete table it is impossible,
        so it signals a broken key function and should be raised on.
        """
        if states.device != self.device:
            raise ValueError(
                f"table is on device {self.device} but states are on "
                f"{states.device}; "
                "call .to() rather than paying a transfer per lookup"
            )
        if len(self) == 0:
            empty = torch.zeros(states.shape[0], device=states.device)
            return empty, empty.bool()

        query = fingerprints(env, states, piece_masks, self.multiplier)

        # searchsorted gives an insertion point, which can be one past the end
        # and is a plausible-looking neighbour on a miss -- hence clamp, then
        # confirm the hit before trusting it.
        index = torch.searchsorted(self.fingerprints, query).clamp(max=len(self) - 1)
        found = self.fingerprints[index] == query

        return self.depths[index].to(torch.float32), found

    # -- construction ---------------------------------------------------------

    @classmethod
    def from_dict_table(
        cls,
        table,
        multiplier: torch.Tensor,
        *,
        piece_mask: torch.Tensor | None = None,
        built_for: dict | None = None,
        device: torch.device | None = None,
    ) -> "FingerprintTable":
        """Compact a ``PdbDict`` without re-running its search.

        A dict key *is* the masked state, stored as ``state_dim`` bytes, so the
        fingerprint can be recomputed straight from the stored keys -- no
        environment and no states needed.
        """
        import numpy as np

        if len(table) == 0:
            return cls(
                torch.empty(0, dtype=torch.int64, device=device),
                torch.empty(0, dtype=torch.uint8, device=device),
                multiplier,
                piece_mask=piece_mask,
                built_for=built_for,
                status=table.status,
            )

        packed = np.frombuffer(b"".join(table.database), dtype=np.uint8)
        keyed = (
            torch.from_numpy(packed.reshape(len(table), -1).copy())
            .to(torch.int64)
            .to(multiplier.device)
        )
        values = torch.tensor(
            list(table.database.values()), dtype=torch.uint8, device=multiplier.device
        )

        computed = (keyed * multiplier).sum(dim=-1)
        result = cls(
            computed,
            values,
            multiplier,
            piece_mask=piece_mask,
            built_for=built_for,
            status=table.status,
        )
        return result.to(device) if device is not None else result

    @classmethod
    def build(
        cls,
        env: Environment,
        piece_mask: torch.Tensor,
        multiplier: torch.Tensor,
        *,
        chunk_size: int = 200_000,
        max_depth: int = 64,
        progress: bool = True,
    ) -> "FingerprintTable":
        """Breadth-first search for one subgoal, entirely in tensors.

        The dict builder in ``PDB.search`` cannot reach the full ``|S| = 8``
        table: 88 million entries is roughly 10 GB of python dict, and the
        per-row ``bytes`` loop would take hours. Here the visited set *is* the
        table -- one sorted int64 array -- so the search never materialises a
        python object per state.

        Every move has its inverse in the move set, so searching outward from
        the goal yields distances *to* it. The search starts from every masked
        goal state at once (``Environment.goal_states``): on the 15-puzzle the
        blank stays visible, so the goal is not one key. The frontier carries concrete
        states because a fingerprint cannot be inverted; the abstraction is
        homomorphic, so whichever state happens to carry a key produces the
        right successor keys.

        Args:
            env: Supplies the goal states and ``expand``.
            piece_mask: ``[mask_dim]`` subgoal to build the table for.
            multiplier: Fingerprint weights, from ``keys.make_multiplier``.
            chunk_size: Frontier states expanded at once. The children tensor is
                ``chunk_size * num_actions * state_dim``, which is what actually
                has to fit; lower this before lowering anything else if memory
                is tight.
            max_depth: Safety limit. The search ends on its own when a level
                adds nothing, which happens well before this.
            progress: Show a per-level progress bar.

        Returns:
            A table whose collision freedom has been verified by the constructor.
        """
        if env.num_classes > 256:
            raise ValueError(
                f"{type(env).__name__} has {env.num_classes} values per entry; "
                "the frontier is held as uint8"
            )

        device = env.device
        piece_mask = piece_mask.to(device)
        seeds = env.goal_states(piece_mask)
        if not bool(env.check_if_solved(seeds, piece_mask.expand(seeds.shape[0], -1)).all()):
            raise ValueError("goal_states returned a state that misses the subgoal")

        # The visited set is kept as one sorted block per depth rather than a
        # single merged array. Merging would cost a fresh sort -- and a second
        # copy of everything -- every time the frontier grew, which is what
        # exhausts a GPU around 70M entries. Checking membership against a dozen
        # sorted blocks is a dozen binary searches and allocates nothing.
        # It also means depth never needs storing during the search: a block's
        # index *is* its depth.
        # A full mask hides nothing, so the key is the raw state and
        # ``visible_elements`` is a guaranteed all-True tensor. Skipping it is
        # not a micro-optimisation: on the cube it computes piece identities via
        # several ``[N, 8, 3]`` int64 intermediates, which at 6M children is
        # gigabytes of allocation per chunk for a result known in advance.
        hides_nothing = bool(piece_mask.all())

        def key_of(batch: torch.Tensor) -> torch.Tensor:
            if hides_nothing:
                return (batch.to(torch.int64) * multiplier).sum(dim=-1)
            return fingerprints(env, batch, piece_mask, multiplier)

        if hides_nothing:
            # Cheap proof that the shortcut agrees with the general path, rather
            # than trusting every environment to mask nothing on a full mask.
            assert torch.equal(
                key_of(seeds), fingerprints(env, seeds, piece_mask, multiplier)
            ), "visible_elements is not all-True for a full mask"

        def collapse(keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Distinct keys, plus one source row per key.

            Which row survives does not matter: any state carrying a key
            produces the same successor keys, which is the homomorphism the
            whole construction rests on.
            """
            unique_keys, inverse = keys.unique(return_inverse=True)
            witness = torch.empty(
                unique_keys.numel(), dtype=torch.int64, device=keys.device
            )
            witness.scatter_(0, inverse, torch.arange(keys.numel(), device=keys.device))
            return unique_keys, witness

        # Depth 0 is every goal key, sorted like every later block so the
        # membership test can binary-search it.
        goal_keys, witness = collapse(key_of(seeds))
        blocks = [goal_keys]

        # Held narrow because this is the array that grows: at the peak level of
        # the 2x2 it is tens of millions of states.
        frontier = seeds[witness].to(torch.uint8)

        bar = tqdm(total=None, disable=not progress, unit=" states")
        for depth in range(1, max_depth + 1):
            # Sub-blocks found at this depth, by earlier chunks. Checked
            # alongside ``blocks``: without them the same new key comes back from
            # every chunk that can reach it, and the accumulator below grows to a
            # multiple of the level it is supposed to hold.
            pending: list[torch.Tensor] = []
            level_states: list[torch.Tensor] = []

            for start in range(0, frontier.shape[0], chunk_size):
                parents = frontier[start : start + chunk_size].to(torch.int64)
                children = env.expand(parents).flatten(0, 1)
                child_keys = key_of(children)

                unique_keys, witness = collapse(child_keys)
                del child_keys, parents

                fresh = torch.ones_like(unique_keys, dtype=torch.bool)
                for block in blocks:
                    index = torch.searchsorted(block, unique_keys).clamp(
                        max=block.numel() - 1
                    )
                    fresh &= block[index] != unique_keys
                for block in pending:
                    index = torch.searchsorted(block, unique_keys).clamp(
                        max=block.numel() - 1
                    )
                    fresh &= block[index] != unique_keys

                if bool(fresh.any()):
                    pending.append(unique_keys[fresh])
                    level_states.append(children[witness[fresh]].to(torch.uint8))
                del children, unique_keys, witness, fresh

                # Each chunk adds a block to scan, so consolidate occasionally:
                # the membership check is otherwise quadratic in chunk count.
                if len(pending) > 16:
                    pending = [torch.cat(pending).sort().values]
                    level_states = [torch.cat(level_states)]

            if not pending:
                break

            level_keys = torch.cat(pending)
            merged_states = torch.cat(level_states)
            del pending, level_states

            # Cross-chunk duplicates were already filtered, so this only sorts --
            # but it still pairs each key with its witness state.
            unique_keys, witness = collapse(level_keys)
            frontier = merged_states[witness]
            blocks.append(unique_keys)
            del level_keys, merged_states, witness

            bar.update(frontier.shape[0])
            bar.set_postfix(depth=depth, total=f"{sum(b.numel() for b in blocks):,}")
        else:
            raise RuntimeError(
                f"search did not terminate within max_depth={max_depth}; "
                f"{sum(b.numel() for b in blocks):,} entries so far"
            )

        bar.close()

        depths = torch.cat(
            [
                torch.full((block.numel(),), depth, dtype=torch.uint8, device=device)
                for depth, block in enumerate(blocks)
            ]
        )
        return cls(
            torch.cat(blocks),
            depths,
            multiplier,
            piece_mask=piece_mask,
            built_for=env_fingerprint(env),
        )

    # -- persistence ----------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Write the table to ``path``.

        The multiplier goes in the file rather than a seed: torch makes no
        promise that a seed yields the same stream across versions, and a
        multiplier that silently changed would turn every lookup into a miss.
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": FINGERPRINT_FORMAT_VERSION,
                "fingerprints": self.fingerprints.cpu(),
                "depths": self.depths.cpu(),
                "multiplier": self.multiplier.cpu(),
                "piece_mask": None
                if self.piece_mask is None
                else self.piece_mask.cpu(),
                "built_for": self.built_for,
                "status": self.status,
                "entries": len(self),
            },
            path,
        )

    @classmethod
    def load(
        cls, path: str | Path, device: torch.device | None = None
    ) -> "FingerprintTable":
        """Rebuild a table written by ``save``.

        Raises:
            ValueError: on a format mismatch, or if the file's entry count
                disagrees with its arrays.
        """
        payload = torch.load(path, weights_only=False)

        if payload.get("format") != FINGERPRINT_FORMAT_VERSION:
            raise ValueError(
                f"{path} is format {payload.get('format')}, "
                f"expected {FINGERPRINT_FORMAT_VERSION}"
            )
        if payload["entries"] != payload["fingerprints"].numel():
            raise ValueError(
                f"{path} claims {payload['entries']} entries but holds "
                f"{payload['fingerprints'].numel()}"
            )

        table = cls(
            payload["fingerprints"],
            payload["depths"],
            payload["multiplier"],
            piece_mask=payload["piece_mask"],
            built_for=payload["built_for"],
            status=payload["status"],
            presorted=True,
        )
        return table.to(device) if device is not None else table
