"""Where figures are written, and what they record about where they came from.

Every figure drawn from one evaluation run lands in one directory named after
that run, next to a manifest naming the results file it was built from. The
point is that a figure in the thesis can be traced back to its data without
relying on anyone's memory: the manifest carries the file's path *and* its
SHA-256, so a results file that was renamed, moved or regenerated no longer
matches, and the mismatch is visible rather than silent.

Layout::

    plots/
    └── Cube2x2Batch_all_2026-10-06_13-37-22/
        ├── MANIFEST.json
        ├── erfolgsquote.svg
        └── erfolgsquote.pdf
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from hrl_cube.scripts.evaluation.plots import load

PLOTS_ROOT = Path("plots")
MANIFEST_NAME = "MANIFEST.json"


def git_commit() -> str | None:
    """The commit the *plotting* code was at, which is not the run's commit.

    A figure can be redrawn from an old results file with newer code, so both
    are worth recording: the run's commit lives in its own metadata, this one
    goes beside the figure it produced.
    """
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return None


def file_digest(path: Path) -> str:
    """SHA-256 of a results file, so a figure's source can be *verified*."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def plot_dir(run: load.Run, root: Path | str = PLOTS_ROOT) -> Path:
    """The directory for everything drawn from ``run``.

    Named after the results file, which already carries the run's timestamp. One
    directory per dataset rather than per plotting session: redrawing a figure
    updates it in place instead of leaving a trail of near-identical folders
    that have to be opened to tell apart.
    """
    return Path(root) / run.path.stem


def write_manifest(
    run: load.Run,
    directory: Path,
    name: str,
    files: list[Path],
    module: str,
    options: dict | None = None,
) -> Path:
    """Record one figure in the directory's manifest, keeping the others.

    Merges rather than overwrites, because figures are drawn one module at a
    time and a fresh manifest per module would leave only the last one.

    Raises:
        ValueError: if the manifest already describes a *different* source file
            than the run being drawn, which means two datasets are being mixed
            in one directory.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / MANIFEST_NAME

    source = {
        "path": str(run.path),
        "sha256": file_digest(run.path),
        "bytes": run.path.stat().st_size,
    }

    manifest = {"source": source, "run": {}, "figures": {}}
    if path.exists():
        existing = json.loads(path.read_text())
        previous = existing.get("source", {})
        if previous.get("sha256") not in (None, source["sha256"]):
            raise ValueError(
                f"{path} was built from {previous.get('path')} "
                f"(sha256 {previous.get('sha256', '')[:12]}...), but this figure "
                f"comes from {source['path']} (sha256 {source['sha256'][:12]}...). "
                "Two different datasets would end up in one directory."
            )
        manifest = {**existing, "source": source}
        manifest.setdefault("figures", {})

    # Copied out of the run so the manifest answers "what is this?" on its own.
    manifest["run"] = {
        "env": run.env,
        "seed": run.seed,
        "num_cubes": run.num_cubes,
        "scramble_length": run.metadata.get("scramble_length"),
        "workers": run.workers,
        "conditions": run.conditions,
        "evaluated_utc": run.metadata.get("timestamp_utc"),
        "evaluation_git_commit": run.metadata.get("git_commit"),
    }
    manifest["figures"][name] = {
        "files": sorted(f.name for f in files),
        "module": module,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "plotting_git_commit": git_commit(),
        "options": options or {},
    }

    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return path


def save_figure(
    fig,
    run: load.Run,
    name: str,
    module: str,
    options: dict | None = None,
    root: Path | str = PLOTS_ROOT,
    formats: tuple[str, ...] = ("svg", "pdf"),
) -> tuple[list[Path], Path]:
    """Write a figure into its run's directory and record it in the manifest.

    Returns:
        ``(figure_files, manifest_path)``.
    """
    # Imported here so that ``output`` stays usable for bookkeeping without
    # pulling in matplotlib's font setup.
    from hrl_cube.scripts.evaluation.plots import style

    directory = plot_dir(run, root)
    files = style.save(fig, directory / name, formats=formats)
    manifest = write_manifest(run, directory, name, files, module, options)
    return files, manifest
