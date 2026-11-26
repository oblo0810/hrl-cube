#!/usr/bin/env bash
# Waits for the running 15-Puzzle evaluation (PID 13314), then builds the
# pancake PDB (if missing) and runs the same --all evaluation on the pancake set.
set -euo pipefail
cd /home/oleboelling/Documents/Programming/hrl-cube

echo "[$(date)] waiting for 15-Puzzle evaluation (PID 13314) to finish"
while kill -0 13314 2>/dev/null; do sleep 60; done
echo "[$(date)] 15-Puzzle evaluation finished"

if [ -f precomputed_pdbs/pancake/manifest.json ]; then
    echo "[$(date)] pancake PDB already present, skipping build"
else
    echo "[$(date)] building pancake PDB (subgoal sizes 0-4)"
    uv run python -m hrl_cube.scripts.heuristics.fingerprint --build \
        --env PancakePuzzleBatch --mask-size 0,1,2,3,4 --save-dir precomputed_pdbs/pancake
fi

echo "[$(date)] starting pancake evaluation"
uv run src/hrl_cube/scripts/evaluation/evaluate.py --all \
    --test-set test_sets/pancake_puzzle \
    --worker-model pretrained_models/pancake_worker/2026-07-24_17-54-07/model_final.pt \
    --manager-model pretrained_models/pancake_manager/2026-08-09_18-00-04/model_final.pt \
    --pdb-store precomputed_pdbs/pancake \
    --save-file results/
echo "[$(date)] pancake evaluation done"
