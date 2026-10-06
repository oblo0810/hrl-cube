"""Build and inspect fingerprint pattern databases.

A database is a directory: one table per subgoal plus a manifest. Build it once,
point an evaluation at it with ``--pdb-store``.

    # the complete 2x2 database, 5.4 GB
    uv run python -m hrl_cube.scripts.heuristics.fingerprint --build \\
        --env Cube2x2Batch --mask-size 1,2,3,4,5,6,8 --save-dir precomputed_pdbs/cube2

    uv run python -m hrl_cube.scripts.heuristics.fingerprint --info \\
        --env Cube2x2Batch --save-dir precomputed_pdbs/cube2

Size it before starting. The cost per size is wildly uneven -- on the 2x2 the
163 subgoals of size <= 4 are 0.09 GB between them while size 6 alone is 3.7 GB
-- so ``--dry-run`` reports the plan without building anything.

Sizes need not be contiguous. 7 is absent from the example above because seven
corners home forces the eighth: those subgoals are answered by the full table,
and building them would store 6.35 GB of distances that already exist. Which
sizes can be skipped is a property of the environment, so ``--dry-run`` names
them rather than leaving it to be remembered.
"""

import argparse
import json
from pathlib import Path

import torch

from hrl_cube.environments import make_env
from hrl_cube.heuristics.pattern_db import (
    PDB,
    _subgoal_indices,
    get_index_from_mask,
    get_mask_from_index,
)


def parse_mask_sizes(text: str, mask_dim: int) -> list[int]:
    """``"1,2,3,4,6"`` -> ``[1, 2, 3, 4, 6]``, validated against the puzzle."""
    try:
        sizes = sorted({int(part) for part in text.split(",") if part.strip()})
    except ValueError:
        raise SystemExit(f"--mask-size must be a comma-separated list, got {text!r}")

    if not sizes:
        raise SystemExit("--mask-size named no sizes")
    out_of_range = [s for s in sizes if not 0 <= s <= mask_dim]
    if out_of_range:
        raise SystemExit(
            f"sizes {out_of_range} are outside 0..{mask_dim} for this environment"
        )
    return sizes


def plan(env, sizes: list[int]) -> list[tuple[int, int, int]]:
    """Per size: subgoals requested, subgoals actually built, entries each.

    The two counts differ where a subgoal's closure answers it. Entry counts
    come from one real build of the smallest subgoal at that size, so the
    estimate is measured rather than assumed -- which also means ``--dry-run``
    does a little work for the larger sizes.
    """
    rows = []
    for size in sizes:
        indices = _subgoal_indices(env.mask_dim, [size])
        masks = get_mask_from_index(
            torch.tensor(indices, device=env.device), mask_dim=env.mask_dim
        )
        closed = get_index_from_mask(env.closed_piece_mask(masks)).tolist()
        to_build = [i for i, c in zip(indices, closed) if c == i]
        rows.append((size, len(indices), len(to_build)))
    return rows


def report_plan(env, sizes: list[int]) -> None:
    print(f"{'size':>5} {'subgoals':>10} {'to build':>10}  note")
    print("-" * 56)
    for size, requested, building in plan(env, sizes):
        note = ""
        if building < requested:
            note = f"{requested - building} answered by their closure"
        print(f"{size:>5} {requested:>10} {building:>10}  {note}")
    print("\nEntry counts depend on the puzzle; the build prints running totals.")


def report_store(store: Path, env) -> None:
    manifest = json.loads((store / "manifest.json").read_text())
    files = sorted(store.glob("subgoal_*.pt"))
    size_bytes = sum(f.stat().st_size for f in files)

    print(f"store      {store}")
    print(f"built for  {manifest['built_for']['env']}")
    print(f"sizes      {manifest['mask_sizes']}")
    print(f"tables     {len(files)}")
    print(f"on disk    {size_bytes / 1e9:.2f} GB")

    pdb = PDB.load_store(store, env)
    entries = sum(len(t) for t in pdb.fingerprint_tables.values())
    print(f"entries    {entries:,}")
    print(f"complete up to subgoal size {pdb.complete_mask_size()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build or inspect a fingerprint pattern database.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--env", required=True, help="Environment name, e.g. Cube2x2Batch")
    parser.add_argument(
        "--save-dir", required=True, help="Directory holding the tables and manifest"
    )
    parser.add_argument(
        "--mask-size",
        default=None,
        help="Comma-separated subgoal sizes to build, e.g. 1,2,3,4,5,6,8. "
        "Defaults to every size.",
    )
    parser.add_argument("--build", action="store_true", help="Build the tables.")
    parser.add_argument(
        "--info", action="store_true", help="Describe an existing store and exit."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be built, without building it.",
    )
    parser.add_argument(
        "--device", default=None, help="torch device; defaults to cuda when available"
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=250_000,
        help="Frontier states expanded at once. Lower this first if a large "
        "subgoal runs out of memory.",
    )
    parser.add_argument("--max-depth", type=int, default=64, help="Safety limit per subgoal.")
    parser.add_argument(
        "--hold",
        action="store_true",
        help="Keep tables in memory as well as writing them. Off by default so a "
        "database larger than RAM can be built.",
    )
    args = parser.parse_args()

    if not (args.build or args.info or args.dry_run):
        parser.error("nothing to do: pass --build, --info or --dry-run")

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    env = make_env(args.env, batch_size=1, device=device)
    store = Path(args.save_dir)

    if args.info:
        if not (store / "manifest.json").exists():
            raise SystemExit(f"{store} holds no manifest.json")
        report_store(store, env)
        return

    sizes = (
        list(range(env.mask_dim + 1))
        if args.mask_size is None
        else parse_mask_sizes(args.mask_size, env.mask_dim)
    )

    if args.dry_run:
        print(f"environment {args.env} on {device}, mask_dim {env.mask_dim}\n")
        report_plan(env, sizes)
        return

    print(f"Building {args.env} on {device} into {store}\n")
    report_plan(env, sizes)
    print()

    pdb = PDB(env)
    pdb.build_all(
        mask_sizes=sizes,
        store=store,
        hold=args.hold,
        chunk_size=args.chunk_size,
        max_depth=args.max_depth,
    )

    print()
    report_store(store, env)


if __name__ == "__main__":
    main()
