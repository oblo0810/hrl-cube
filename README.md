# HRL Cube

This Repo contains the code for my bachelor thesis "generating human-interpretable solutions for logic puzzles"

A Manager-Net divides a Puzzle (2x2 Rubik's Cube, 15-Puzzle, Pancake-Puzzle) in subgoals. These are solved sequentially by a Worker using Batch Weighted A*.

![HRL architecture](assets/dnn_architecture.svg)

## Setup

Uses Pyhton ≥ 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Evaluation

```bash
uv run python -m hrl_cube.scripts.evaluation.evaluate \
    --worker-model pretrained_models/cube2_worker/2026-06-19_20-16-19/model_final.pt \
    --manager-model pretrained_models/cube2_manager/2026-06-21_14-01-04/model_final.pt
```

Pretrained models are in `pretrained_models/`, test sets in  `test_sets/`, the (slightly unorganized) results are in `results/`.
