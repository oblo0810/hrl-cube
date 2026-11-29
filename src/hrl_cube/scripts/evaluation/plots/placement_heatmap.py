"""Placement heatmap data: which piece each subgoal adds, step by step.

For one worker and condition of a results file, counts how often every piece
is added at every subgoal step over the solved puzzles. The thesis draws the
counts itself (``lib/placement-heatmap.typ``), so the piece labels come out in
the same style as the puzzle figures -- corner names for the cube, tiles for the
15-puzzle, slabs for the pancake puzzle. This script only writes the counts as
JSON for Typst's ``json()`` to read.

Only solved puzzles count: a failed solve stops part way, and its missing steps
would read as "this piece is rarely placed late" rather than "never reached".
A step that adds several pieces at once -- the one-shot rest of a static or
hybrid schedule -- counts every one of them at that step.

Run it::

    uv run python -m hrl_cube.scripts.evaluation.plots.placement_heatmap \\
        --run results/env_all_2026-11-19_22-35-13.json \\
        --worker net --condition manager
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hrl_cube.scripts.evaluation.plots import load, style

MODULE = "hrl_cube.scripts.evaluation.plots.placement_heatmap"

# File name prefixes, matching the figure names of the other plots.
ENV_PREFIXES = {
    "Cube2x2Batch": "cube2",
    "FifteenPuzzleBatch": "fifteen",
    "PancakePuzzleBatch": "pancake",
}


def parse_lengths(value: str | None) -> set[int] | None:
    """``"11-14"`` or ``"2,4,6"`` to a set of scramble lengths; None keeps all."""
    if not value:
        return None
    lengths: set[int] = set()
    for part in value.split(","):
        if "-" in part:
            low, high = part.split("-")
            lengths.update(range(int(low), int(high) + 1))
        else:
            lengths.add(int(part))
    return lengths


def placement_counts(
    run: load.Run, worker: str, condition: str, lengths: set[int] | None = None
) -> dict:
    """Counts of piece ``p`` added at step ``t``, over the solved puzzles."""
    case_lengths = load.scramble_lengths(run)
    records = [
        r
        for r in load.select(run, worker=worker, condition=condition)
        if lengths is None or case_lengths[r.case] in lengths
    ]
    if not records:
        raise ValueError(f"no {worker}/{condition} attempts in {run.path}")
    solved = [r for r in records if r.success]
    if any(not r.steps for r in solved):
        raise ValueError(f"{run.path} has no per-step records; re-run evaluate.py")

    num_pieces = run.metadata["mask_dim"]
    num_steps = max((len(r.steps) for r in solved), default=0)
    counts = [[0] * num_steps for _ in range(num_pieces)]
    for r in solved:
        for t, step in enumerate(r.steps):
            for piece in step["pieces"]:
                counts[piece][t] += 1

    return {
        "generated-by": MODULE,
        "source": str(run.path),
        "env": run.env,
        "worker": worker,
        "condition": condition,
        "blind": bool(run.metadata.get("manager_blind")),
        "lengths": sorted(lengths) if lengths else sorted(set(case_lengths.values())),
        "attempts": len(records),
        "solved": len(solved),
        "pieces": num_pieces,
        "steps": num_steps,
        # counts[piece][step]
        "counts": counts,
    }


def default_name(data: dict, lengths: str | None) -> str:
    parts = [ENV_PREFIXES.get(data["env"], data["env"]), data["worker"], data["condition"]]
    if data["blind"]:
        parts.append("blind")
    if lengths:
        parts.append("len" + lengths.replace(",", "_"))
    return "_".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="evaluate.py results file.")
    parser.add_argument("--worker", default="net", help="Worker kind: net, pdb or split.")
    parser.add_argument("--condition", default="manager", help="Condition, e.g. manager or static.")
    parser.add_argument(
        "--lengths",
        default=None,
        help='Scramble lengths to keep, e.g. "11-14" or "2,4,6". Default: all.',
    )
    parser.add_argument("--name", default=None, help="File name without extension.")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Directory to write to. Defaults to data/placement in the thesis directory.",
    )
    args = parser.parse_args()

    run = load.load_run(args.run)
    data = placement_counts(run, args.worker, args.condition, parse_lengths(args.lengths))
    out_dir = Path(args.out_dir or style.DEFAULT_PAPER_DIR / "data" / "placement")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.name or default_name(data, args.lengths)}.json"
    out.write_text(json.dumps(data, indent=1) + "\n")
    print(f"Wrote {out} ({data['solved']}/{data['attempts']} solved)")


if __name__ == "__main__":
    main()
