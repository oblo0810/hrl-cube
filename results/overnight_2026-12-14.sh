#!/usr/bin/env bash
# Overnight chain, 2026-12-14. Runs strictly one after another (one GPU):
#   1. cube2   --all eval on test_sets/cube2x2 with the new solve-rate manager   (~5.5 h)
#   2. 15-puzzle manager training, train_manager_solve_rate --env FifteenPuzzleBatch (~6 h)
#   3. 15-puzzle --all eval on test_sets/fifteen_puzzle with that new manager     (~4 h)
#   4. hard sets (1000/1001 scrambles), net worker only, cube2 and 15-puzzle    (~2 h)
# Every step writes its own JSON + log to results/; a failed step is logged and
# the chain goes on wherever the next step does not depend on it.
set -uo pipefail
cd /home/oleboelling/Documents/Programming/hrl-cube

TAG=2026-12-14
CUBE_WORKER=pretrained_models/cube2_worker/2026-06-19_20-16-19/model_final.pt
CUBE_MANAGER=saved_manager_models/2026-12-14_15-37-14/model_final.pt
FIFTEEN_WORKER=pretrained_models/fifteen_worker/2026-08-17_20-38-29/model_final.pt

log() { echo "[$(date '+%F %T')] $*"; }

evaluate() {  # evaluate <name> <args...>
    local name=$1; shift
    log "start $name"
    if uv run python -m hrl_cube.scripts.evaluation.evaluate "$@" \
        --max-expansions 10000 --search-batch-size 100 \
        --save-file "results/${name}_${TAG}.json" > "results/${name}_${TAG}.log" 2>&1; then
        log "done  $name -> results/${name}_${TAG}.json"
    else
        log "FAILED $name (see results/${name}_${TAG}.log)"
    fi
}

# --- 1. cube2, full evaluation --------------------------------------------
evaluate cube2_all --all \
    --test-set test_sets/cube2x2 \
    --worker-model "$CUBE_WORKER" --manager-model "$CUBE_MANAGER" \
    --pdb-store precomputed_pdbs/cube2 --lambda 0.6

# --- 2. 15-puzzle manager training ----------------------------------------
before=$(ls -1d saved_manager_models/*/ | sort | tail -1)
log "start fifteen manager training"
uv run python -m hrl_cube.scripts.training.train_manager_solve_rate --env FifteenPuzzleBatch \
    > "results/fifteen_manager_train_${TAG}.log" 2>&1
log "training exited with status $?"
after=$(ls -1d saved_manager_models/*/ | sort | tail -1)

if [ "$after" = "$before" ] || ! grep -q '"FifteenPuzzleBatch"' "${after}manager_model_config.json" \
        || grep -q '"blind": true' "${after}manager_model_config.json"; then
    log "no new sighted 15-puzzle manager in saved_manager_models; skipping the 15-puzzle evals"
    FIFTEEN_MANAGER=""
else
    FIFTEEN_MANAGER="${after}model_final.pt"
    log "new 15-puzzle manager: $FIFTEEN_MANAGER"
fi

# --- 3. 15-puzzle, full evaluation ----------------------------------------
if [ -n "$FIFTEEN_MANAGER" ]; then
    evaluate fifteen_all --all \
        --test-set test_sets/fifteen_puzzle \
        --worker-model "$FIFTEEN_WORKER" --manager-model "$FIFTEEN_MANAGER" \
        --pdb-store precomputed_pdbs/fifteen --lambda 0.8
fi

# --- 4. hard test sets, net worker only -----------------------------------
evaluate cube2_random_net --worker net --backtrack --hybrid --static \
    --test-set test_sets/cube2x2_random \
    --worker-model "$CUBE_WORKER" --manager-model "$CUBE_MANAGER" --lambda 0.6

if [ -n "$FIFTEEN_MANAGER" ]; then
    evaluate fifteen_random_net --worker net --backtrack --hybrid --static \
        --test-set test_sets/fifteen_puzzle_random \
        --worker-model "$FIFTEEN_WORKER" --manager-model "$FIFTEEN_MANAGER" --lambda 0.8
fi

log "chain finished"
