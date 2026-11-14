"""Solve-rate variant of ``train_manager_heuristic_rloo``.

Same RLOO training loop, run separately so the configs next door stay as they
are. What differs is the reward balance and the scramble schedule, both from
measurements on the 15-puzzle:

* ``move_cost_coeff=0.1``. At the default 1.0 an episode's move cost (~30) dwarfs
  the completion bonus (20), and a failed episode keeps whatever moves it had not
  yet spent. Measured on 1024 puzzles at scramble 100, that made ascending 0..15
  -- which solves 88.7% -- score *worse* (-17.90) than a learned ordering solving
  only 83.7% (-13.66), because the learned one front-loaded its risky subgoals and
  failed at step 6.7 instead of 12.8. Shrinking the move term removes the reward
  for giving up early; what is left is "finish the puzzle", with move count as a
  tie-breaker.
* ``failure_penalty=-20``, matching ``completion_bonus``, so finishing and failing
  sit either side of a single wide gap instead of being separated mostly by
  accumulated move costs.
* ``gamma=1.0``. Every episode is exactly ``mask_dim`` decisions long, so
  discounting only adds a mild preference for failing *late* -- an artefact, not
  something worth optimising.
* No curriculum. A sweep at fixed scramble 100 reached 97.9% completion in 150
  epochs with these hyperparameters, against 88.1% for row-major ordering, while
  a 1000-epoch run that ramped 5 -> 100 barely moved off a uniform policy.

Everything else -- lr, batch size, entropy coefficient, group size -- is what the
sweep's best row used, which was the original configuration unchanged.

The cube2 entry reuses that reward balance rather than re-deriving it: the
argument for it is about the shape of the objective, not about the 15-puzzle.
The one thing it does inherit untested is dropping the curriculum, since no
equivalent sweep has been run on the cube.

Usage:
    python -m hrl_cube.scripts.training.train_manager_solve_rate --env FifteenPuzzleBatchBlind
    python -m hrl_cube.scripts.training.train_manager_solve_rate --env Cube2x2BatchBlind
    python -m hrl_cube.scripts.training.train_manager_solve_rate --env Cube2x2Batch
"""

import argparse

from hrl_cube.models.model_manager import ManagerModelConfig
from hrl_cube.scripts.utils import save_final_model
from hrl_cube.scripts.training.train_manager_heuristic_rloo import (
    RunConfig,
    train_heuristic_hrl_rloo,
)

FIFTEEN_WORKER = "pretrained_models/fifteen_worker/2026-08-17_20-38-29/model_final.pt"
CUBE2_WORKER = "pretrained_models/cube2_worker/2026-06-19_20-16-19/model_final.pt"
PANCAKE_WORKER = "pretrained_models/pancake_worker/2026-07-24_17-54-07/model_final.pt"

# The parts of the objective that are not about a particular puzzle: finishing is
# what is being optimised and moves only break ties between orderings that both
# finish. See the module docstring for the measurements behind these.
_SOLVE_RATE = dict(
    epochs=10_000,
    batch_size=8192,
    lr=1e-4,
    entropy_coeff=0.05,
    group_size=8,
    # Train at the length you care about rather than ramping up to it.
    curriculum_epochs=0,
    move_cost_coeff=0.1,
    failure_penalty=-20.0,
    completion_bonus=20.0,
    gamma=1.0,
)

# Per-puzzle: which worker to hand subgoals to, how hard the puzzles are and how
# long a single subgoal is allowed to take.
_FIFTEEN = dict(
    **_SOLVE_RATE,
    env_name="FifteenPuzzleBatch",
    worker_model_path=FIFTEEN_WORKER,
    min_scramble_length=100,
    max_scramble_length=100,
    worker_max_steps=50,
)

# 20 random quarter turns is past the 2x2's diameter, so the states are uniform
# and there is nothing further to ramp to; it is also what the existing cube2
# runs use, which keeps the numbers comparable. A whole solution fits in ~14
# moves, so 20 per subgoal is already slack.
_CUBE2 = dict(
    **_SOLVE_RATE,
    env_name="Cube2x2Batch",
    worker_model_path=CUBE2_WORKER,
    pdb_store_path="precomputed_pdbs/cube2",
    min_scramble_length=20,
    max_scramble_length=20,
    worker_max_steps=20,
)

_PANCAKE = dict(
    **_SOLVE_RATE,
    env_name="PancakePuzzleBatch",
    worker_model_path=PANCAKE_WORKER,
    min_scramble_length=20,
    max_scramble_length=20,
    worker_max_steps=20,
)

FIFTEEN_BLIND_RUN_CONFIG = RunConfig(**_FIFTEEN)

FIFTEEN_BLIND_MANAGER_MODEL_CONFIG = ManagerModelConfig(
    env_name="FifteenPuzzleBatch",
    mask_dim=16,
    hidden_dim=256,
    num_resnet_blocks=2,
    blind=True,
)

FIFTEEN_RUN_CONFIG = RunConfig(**_FIFTEEN)

FIFTEEN_MANAGER_MODEL_CONFIG = ManagerModelConfig(
    env_name="FifteenPuzzleBatch",
    state_dim=16,
    one_hot_depth=16,
    mask_dim=16,
    hidden_dim=1024,
    num_resnet_blocks=3,
)

CUBE2_BLIND_RUN_CONFIG = RunConfig(**_CUBE2)

# Half the pieces of the 15-puzzle and a far smaller space of orderings: 8! is
# 40320 against 16!, and blindness leaves only the 8-bit mask as input. 1024x3
# would be spending most of its capacity on a mapping that a fraction of it
# represents exactly.
CUBE2_BLIND_MANAGER_MODEL_CONFIG = ManagerModelConfig(
    env_name="Cube2x2Batch",
    mask_dim=8,
    hidden_dim=128,
    num_resnet_blocks=1,
    blind=True,
)

CUBE2_RUN_CONFIG = RunConfig(**_CUBE2)

# The sighted counterpart, matching the managers in
# pretrained_models/cube2_manager so a solve-rate run is directly comparable to
# them: same state encoding and the same 1024x3 trunk. The blind config above is
# deliberately small because blindness leaves it only the 8-bit mask; this one
# sees the cube and needs the capacity.
CUBE2_MANAGER_MODEL_CONFIG = ManagerModelConfig(
    env_name="Cube2x2Batch",
    state_dim=24,
    one_hot_depth=6,
    mask_dim=8,
    hidden_dim=1024,
    num_resnet_blocks=3,
)

PANCAKE_RUN_CONFIG = RunConfig(**_PANCAKE)

PANCAKE_PUZZLE_MANAGER_MODEL_CONFIG = ManagerModelConfig(
    env_name="PancakePuzzleBatch",
    state_dim=16,
    one_hot_depth=16,
    mask_dim=16,
    hidden_dim=1024,
    num_resnet_blocks=3,
)

CONFIGS = {
    "FifteenPuzzleBatchBlind": (
        FIFTEEN_BLIND_RUN_CONFIG,
        FIFTEEN_BLIND_MANAGER_MODEL_CONFIG,
    ),
    "FifteenPuzzleBatch": (FIFTEEN_RUN_CONFIG, FIFTEEN_MANAGER_MODEL_CONFIG),
    "Cube2x2BatchBlind": (
        CUBE2_BLIND_RUN_CONFIG,
        CUBE2_BLIND_MANAGER_MODEL_CONFIG,
    ),
    "Cube2x2Batch": (CUBE2_RUN_CONFIG, CUBE2_MANAGER_MODEL_CONFIG),
    "PancakePuzzleBatch": (PANCAKE_RUN_CONFIG, PANCAKE_PUZZLE_MANAGER_MODEL_CONFIG),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train an HRL manager for solve rate, with an RLOO baseline"
    )
    parser.add_argument(
        "--env",
        type=str,
        default="FifteenPuzzleBatchBlind",
        help=f"Which config to run. Available: {list(CONFIGS)}",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override the worker checkpoint set in the run config",
    )
    parser.add_argument(
        "--worker-kind",
        type=str,
        default=None,
        choices=("net", "pdb"),
        help="Hand subgoals to the trained worker checkpoint (net, default) or "
        "to the precomputed pattern database (pdb) instead.",
    )
    parser.add_argument(
        "--pdb-store",
        type=str,
        default=None,
        help="PDB store directory for --worker-kind pdb, e.g. precomputed_pdbs/cube2",
    )
    parser.add_argument(
        "--blind",
        action="store_true",
        help="Hide the puzzle state; the manager can only learn a fixed ordering",
    )
    args = parser.parse_args()

    if args.env not in CONFIGS:
        raise ValueError(f"Unknown env '{args.env}'. Available: {list(CONFIGS)}")

    run_config, model_config = CONFIGS[args.env]
    if args.model is not None:
        run_config.worker_model_path = args.model
    if args.worker_kind is not None:
        run_config.worker_kind = args.worker_kind
    if args.pdb_store is not None:
        run_config.pdb_store_path = args.pdb_store
    # The flag can only force blindness on; a config that already asks for it
    # must not be silently turned sighted by its absence.
    model_config.blind = model_config.blind or args.blind

    model_manager = train_heuristic_hrl_rloo(run_config, model_config)

    save_dir = save_final_model(model_manager, base_dir="saved_manager_models")
    run_config.save(save_dir)
    model_config.save(save_dir)
