# EXPERIMENTAL -- trained against a pattern database, not the learned worker

`run_config.json` has `worker_kind: "pdb"`: this manager's subgoals were scored
by the exact PDB in `precomputed_pdbs/cube2`, not by a learned heuristic worker.
Do not use it as a baseline and do not compare its numbers against managers
trained against `pretrained_models/cube2_worker/*`.

Trained by `train_manager_heuristic_rloo.py` (RLOO baseline, default reward
shaping), 40 000 epochs. See `../../README.md` for results and context.
