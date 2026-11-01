# Experimental models

Checkpoints kept for the record but deliberately **not** promoted to
`pretrained_models/`, because something about how they were trained puts them
outside the setting this repo is about. They are not baselines, and evaluation
scripts should not default to them.

Each subdirectory is named `<env>_<role>_<what makes it experimental>`.

---

## `cube2_manager_pdb_worker/2026-10-12_20-43-28`

A Cube2x2 manager trained with `train_manager_heuristic_rloo.py` (RLOO
leave-one-out baseline, default heuristic reward shaping): 40 000 epochs,
batch 4096, lr 1e-4, entropy 0.01, gamma 0.99, curriculum ramping the scramble
1 -> 20 over the first 200 epochs.

**Why it is experimental:** `worker_kind: "pdb"`. Its subgoals were handed to the
exact pattern database in `precomputed_pdbs/cube2` rather than to the learned
heuristic worker. The manager was therefore shaped against a worker that is
exact wherever the PDB covers the subgoal, which is not the learned-worker
setting the rest of the repo studies. Its numbers are not comparable to managers
trained against `pretrained_models/cube2_worker/*`.

**Measured results** (`results/env_all_2026-10-13_08-21-59.json`, n=1400 on
`test_sets/cube2x2`, evaluation commit `4c50322`):

| worker | solve rate | avg moves |
| ------ | ---------- | --------- |
| pdb    | 1.000      | 10.67     |
| split  | 0.911      |  9.05     |
| net    | 0.790      |  7.25     |

For reference, `pretrained_models/cube2_manager/2026-06-16_18-21-08` scores
1.000 / 17.52 on the pdb worker over the same 1400 cases
(`results/env_all_2026-10-10_07-56-46.json`), so this checkpoint does find
substantially shorter orderings -- it just earns them in the wrong setting.

**Note:** `results/env_all_2026-10-13_08-21-59.json` records this checkpoint
under its old path, `saved_manager_models/2026-10-12_20-43-28/model_final.pt`.
That metadata is left as written so the provenance record stays faithful to the
run; the files now live here.
