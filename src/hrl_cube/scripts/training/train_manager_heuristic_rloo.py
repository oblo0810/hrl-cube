"""RLOO variant of ``train_manager_heuristic``.

Identical to that script except for how the advantage baseline is built. There,
an episode is scored against other episodes at the same timestep -- but those are
*different scrambled puzzles*, so the advantage mixes "was this piece choice good"
with "was this puzzle easy". Since ``scramble`` draws a fresh length per episode,
the second term is large and it drowns the ~1-move gap between two candidate
orderings.

Here ``group_size`` episodes share one scramble and are scored against each other
(REINFORCE leave-one-out). Difficulty is then a constant inside the group and
cancels in the subtraction, leaving only what the ordering contributed.

The trade is coverage: an epoch sees ``batch_size / group_size`` distinct puzzles
instead of ``batch_size``, for the same compute.

Pass ``--blind`` to hide the puzzle state from the manager (see
``ManagerModelConfig.blind``). It then has nothing to condition on but the mask of
already-solved pieces, so the best it can do is a single fixed ordering -- which
makes it the natural baseline for asking whether state-dependent ordering helps at
all. RLOO matters more in that setting, not less: groupmates share a scramble and
differ only by sampling noise, which is exactly the comparison the leave-one-out
baseline is built on.
"""

import argparse
from dataclasses import dataclass

import torch
from tqdm import tqdm

from hrl_cube.models.model_manager import ManagerAgent, ManagerModelConfig
from hrl_cube.scripts.utils import save_final_model
from hrl_cube.scripts.training.train_manager_heuristic import (
    RunConfig as HeuristicRunConfig,
    build_env_and_agents,
)


@dataclass
class RunConfig(HeuristicRunConfig):
    """``train_manager_heuristic``'s config plus the one knob RLOO adds.

    Carrying ``group_size`` here rather than in a side file means a saved
    ``run_config.json`` is enough to tell which baseline produced a checkpoint.
    """

    # Episodes per RLOO group. Members share one scramble and are scored against
    # each other, so puzzle difficulty cancels. Must divide batch_size. Use 1 for
    # the per-timestep batch baseline of the non-RLOO trainer.
    group_size: int = 8


def train_heuristic_hrl_rloo(
    run_config: RunConfig,
    model_config: ManagerModelConfig,
):
    """Train the manager with REINFORCE and an RLOO (leave-one-out) baseline.

    ``group_size`` episodes share one scrambled puzzle, and each is scored against
    the mean return of its groupmates. Because the group shares a scramble, puzzle
    difficulty is a constant within it and cancels in the subtraction -- what is
    left is attributable to the ordering alone. Set ``group_size=1`` to fall back
    to the per-timestep batch baseline.
    """
    batch_size = run_config.batch_size
    group_size = run_config.group_size

    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    if batch_size % group_size != 0:
        raise ValueError(
            f"batch_size ({batch_size}) must be divisible by group_size ({group_size})"
        )
    num_groups = batch_size // group_size

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env, worker_agent, manager_model = build_env_and_agents(
        run_config, model_config, device
    )

    optimizer = torch.optim.Adam(manager_model.parameters(), lr=run_config.lr)

    h_steps = (
        (env.mask_dim // 2)
        if run_config.hybrid_steps is None
        else run_config.hybrid_steps
    )
    max_steps = (h_steps + 1) if run_config.hybrid else env.mask_dim

    try:
        variant = "Heuristic RLOO, blind" if model_config.blind else "Heuristic RLOO"
        pbar = tqdm(
            range(run_config.epochs),
            desc=f"Training HRL Manager ({variant}, {run_config.env_name}, {device})",
        )
        for epoch in pbar:
            if epoch < run_config.curriculum_epochs:
                scramble_len = run_config.min_scramble_length + int(
                    (run_config.max_scramble_length - run_config.min_scramble_length)
                    * (epoch / run_config.curriculum_epochs)
                )
            else:
                scramble_len = run_config.max_scramble_length

            env.reset()
            env.scramble(max_len=scramble_len)
            # Take num_groups distinct scrambles and attempt each group_size times.
            # repeat_interleave lays them out as [g0, g0, ..., g1, g1, ...] so a later
            # .view(T, num_groups, group_size) lines the groups up on the last axis.
            # It also copies, so `state` no longer aliases env.state and the in-place
            # update below cannot reach back into the environment.
            state = env.state[:num_groups].repeat_interleave(group_size, dim=0)

            current_mask = torch.zeros(batch_size, env.mask_dim, device=device)
            active_mask = torch.ones(batch_size, dtype=torch.bool, device=device)

            saved_log_probs = []
            saved_entropies = []
            rewards = []
            valid_masks = []
            worker_moves = torch.zeros(batch_size, device=device)

            for step in range(max_steps):
                if not active_mask.any():
                    break

                valid_masks.append(active_mask.clone())

                if run_config.hybrid and step == h_steps:
                    # Final shot: No Manager, just set next_mask to full ones
                    next_mask = torch.ones(batch_size, env.mask_dim, device=device)
                    dist = None
                    selected_piece = None
                else:
                    # 1. Manager forward pass
                    selected_piece, next_mask, dist = ManagerAgent(
                        model=manager_model
                    ).sample_subgoal(
                        state=state,
                        current_mask=current_mask.detach(),
                    )

                # 2. Hand off to Worker (Greedy Rollout)
                active_indices = active_mask.nonzero(as_tuple=True)[0]
                steps_taken = torch.zeros(batch_size, dtype=torch.long, device=device)
                success = torch.zeros(batch_size, dtype=torch.bool, device=device)

                if len(active_indices) > 0:
                    worker_steps, worker_success, solved_states = (
                        worker_agent.greedy_solve_batch(
                            state[active_indices],
                            piece_masks=next_mask[active_indices],
                            max_steps=run_config.worker_max_steps,
                        )
                    )
                    steps_taken[active_indices] = worker_steps
                    success[active_indices] = worker_success

                    # UPDATE STATE: Manager and Worker now step forward!
                    successful_local_indices = worker_success.nonzero(as_tuple=True)[0]
                    if len(successful_local_indices) > 0:
                        successful_global_indices = active_indices[
                            successful_local_indices
                        ]
                        state[successful_global_indices] = solved_states[
                            successful_local_indices
                        ]

                # 3. Calculate Reward
                acted = active_mask
                succeeded = acted & success
                worker_moves += steps_taken.float() * succeeded.float()
                failed = acted & ~success

                step_reward = torch.zeros(batch_size, device=device)
                step_reward = torch.where(
                    succeeded,
                    -steps_taken.float() * run_config.move_cost_coeff,
                    step_reward,
                )
                step_reward = torch.where(
                    failed, run_config.failure_penalty, step_reward
                )

                current_mask = torch.where(
                    succeeded.unsqueeze(1), next_mask.detach(), current_mask
                )

                completed = succeeded & (current_mask.sum(dim=1) == env.mask_dim)
                step_reward = (
                    step_reward + completed.float() * run_config.completion_bonus
                )

                # An episode ends on worker failure or once every piece is placed.
                active_mask = succeeded & ~completed

                # 4. Store log probabilities, entropies, and rewards
                if dist is not None:
                    saved_log_probs.append(dist.log_prob(selected_piece))
                    saved_entropies.append(dist.entropy())
                rewards.append(step_reward)

            # --- Policy Gradient Update ---
            if not saved_log_probs:
                continue

            returns = []
            G = torch.zeros(batch_size, device=device)
            for r in reversed(rewards):
                G = r + run_config.gamma * G
                returns.insert(0, G.clone())

            returns = torch.stack(returns)
            log_probs = torch.stack(saved_log_probs)
            entropies = torch.stack(saved_entropies)
            valid_masks = torch.stack(valid_masks)

            # Truncate returns and valid_masks to match the number of manager actions
            num_manager_actions = len(saved_log_probs)
            returns = returns[:num_manager_actions]
            valid_masks = valid_masks[:num_manager_actions]

            num_valid = valid_masks.sum()

            valid_f = valid_masks.float()
            num_steps = returns.shape[0]

            if group_size > 1:
                # RLOO: score each episode against its groupmates, who faced the very
                # same scramble. Puzzle difficulty is then a shared constant that
                # cancels, leaving only what the ordering itself contributed. The
                # batch-wide baseline below cannot do this -- it compares an episode
                # against other episodes on *different* puzzles, so easy-scramble luck
                # swamps the ~1-move gap between two candidate orderings.
                r = returns.view(num_steps, num_groups, group_size)
                v = valid_f.view(num_steps, num_groups, group_size)

                group_sum = (r * v).sum(dim=2, keepdim=True)
                peer_count = v.sum(dim=2, keepdim=True) - v
                peer_sum = group_sum - r * v
                loo_baseline = peer_sum / peer_count.clamp(min=1.0)

                # An episode whose groupmates have all died has nothing to compare
                # against; its advantage must be 0 rather than the raw return.
                advantages = ((r - loo_baseline) * v * (peer_count > 0)).view(
                    num_steps, batch_size
                )
            else:
                # Per-timestep baseline: subtract the mean return of the *other
                # episodes at the same step*. A single pooled mean makes the advantage
                # mostly encode which timestep an action came from, which gets worse
                # the longer the episode (16 subgoals for pancakes vs 8 for the cube).
                step_counts = valid_f.sum(dim=1, keepdim=True)
                step_baseline = (returns * valid_f).sum(
                    dim=1, keepdim=True
                ) / step_counts.clamp(min=1.0)
                advantages = (returns - step_baseline) * valid_f

            # Steps with a single surviving episode carry no comparison, so their
            # baseline is the return itself and the advantage is already 0.
            if num_valid > 1:
                advantages = advantages / (advantages[valid_masks].std() + 1e-8)

            policy_loss = (
                -(log_probs * advantages * valid_masks.float()).sum() / num_valid
            )
            entropy_bonus = -(entropies * valid_masks.float()).sum() / num_valid

            loss = policy_loss + run_config.entropy_coeff * entropy_bonus

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                manager_model.parameters(), run_config.max_grad_norm
            )
            optimizer.step()

            # Metrics
            fully_solved_mask = current_mask.sum(dim=1) == env.mask_dim
            fully_solved = fully_solved_mask.sum().item()
            avg_pieces = current_mask.sum(dim=1).float().mean().item()

            # RLOO only learns from disagreement inside a group. If the policy goes
            # deterministic the groupmates take identical paths, every advantage is 0
            # and training silently stalls -- watch this go to 0 to catch that.
            if group_size > 1:
                group_spread = (
                    returns[0].view(num_groups, group_size).std(dim=1).mean().item()
                )

            if fully_solved > 0:
                avg_moves = worker_moves[fully_solved_mask].mean().item()
            else:
                avg_moves = 0.0

            postfix = {
                "Loss": f"{loss.item():.3f}",
                "Solved": f"{fully_solved}/{batch_size}",
                "Avg Pieces": f"{avg_pieces:.2f}",
                "Avg Moves": f"{avg_moves:.2f}",
                "Scramble": scramble_len,
            }
            if group_size > 1:
                postfix["Grp Spread"] = f"{group_spread:.3f}"
            pbar.set_postfix(postfix)

    except KeyboardInterrupt:
        # The bar is closed by then, so this is safe to print.
        print("\nTraining interrupted by user! Saving current model progress...")

    return manager_model


CUBE2_RUN_CONFIG = RunConfig(
    env_name="Cube2x2Batch",
    worker_model_path="pretrained_models/cube2_worker/2026-06-19_20-16-19/model_final.pt",
    pdb_store_path="precomputed_pdbs/cube2",
    epochs=10_000,
    batch_size=2048,
    min_scramble_length=1,
    max_scramble_length=20,
    curriculum_epochs=200,
    group_size=8,
)

CUBE2_MANAGER_MODEL_CONFIG = ManagerModelConfig(
    env_name="Cube2x2Batch",
    state_dim=24,
    one_hot_depth=6,
    mask_dim=8,
    hidden_dim=1024,
    num_resnet_blocks=3,
)


PANCAKE_PUZZLE_RUN_CONFIG = RunConfig(
    env_name="PancakePuzzleBatch",
    worker_model_path="pretrained_models/pancake_worker/2026-07-24_17-54-07/model_final.pt",
    epochs=5_000,
    batch_size=8192,
    min_scramble_length=1,
    max_scramble_length=20,
    curriculum_epochs=200,
    group_size=8,
)

PANCAKE_PUZZLE_MANAGER_MODEL_CONFIG = ManagerModelConfig(
    env_name="PancakePuzzleBatch",
    state_dim=16,
    one_hot_depth=16,
    mask_dim=16,
    hidden_dim=1024,
    num_resnet_blocks=3,
)


# No pretrained manager exists for this puzzle yet; the scramble bounds follow
# the worker's DAVI curriculum and the batch size is kept small because a
# 15-puzzle worker rollout is the most expensive of the three. 1024 (not 1028)
# so that group_size divides it.
FIFTEEN_PUZZLE_RUN_CONFIG = RunConfig(
    env_name="FifteenPuzzleBatch",
    worker_model_path="pretrained_models/fifteen_worker/2026-08-17_20-38-29/model_final.pt",
    epochs=10_000,
    batch_size=8192,
    min_scramble_length=5,
    max_scramble_length=100,
    curriculum_epochs=200,
    worker_max_steps=50,
    group_size=8,
)

FIFTEEN_PUZZLE_MANAGER_MODEL_CONFIG = ManagerModelConfig(
    env_name="FifteenPuzzleBatch",
    state_dim=16,
    one_hot_depth=16,
    mask_dim=16,
    hidden_dim=1024,
    num_resnet_blocks=3,
)


# Blind counterpart to the pair above: no state input, so a much smaller net is
# enough to map "which pieces are solved" to a piece choice, and the entropy
# bonus is raised because sampling noise is the only thing keeping RLOO's
# groupmates from agreeing. See ``ManagerModelConfig.blind``.
FIFTEEN_PUZZLE_BLIND_RUN_CONFIG = RunConfig(
    env_name="FifteenPuzzleBatch",
    worker_model_path="pretrained_models/fifteen_worker/2026-08-17_20-38-29/model_final.pt",
    epochs=1_000,
    batch_size=8192,
    min_scramble_length=5,
    max_scramble_length=100,
    curriculum_epochs=200,
    worker_max_steps=50,
    group_size=8,
    entropy_coeff=0.05,
)

FIFTEEN_PUZZLE_BLIND_MANAGER_MODEL_CONFIG = ManagerModelConfig(
    env_name="FifteenPuzzleBatch",
    mask_dim=16,
    hidden_dim=256,
    num_resnet_blocks=2,
    blind=True,
)


CONFIGS = {
    "Cube2x2Batch": (CUBE2_RUN_CONFIG, CUBE2_MANAGER_MODEL_CONFIG),
    "PancakePuzzleBatch": (
        PANCAKE_PUZZLE_RUN_CONFIG,
        PANCAKE_PUZZLE_MANAGER_MODEL_CONFIG,
    ),
    "FifteenPuzzleBatch": (
        FIFTEEN_PUZZLE_RUN_CONFIG,
        FIFTEEN_PUZZLE_MANAGER_MODEL_CONFIG,
    ),
    "FifteenPuzzleBatchBlind": (
        FIFTEEN_PUZZLE_BLIND_RUN_CONFIG,
        FIFTEEN_PUZZLE_BLIND_MANAGER_MODEL_CONFIG,
    ),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train HRL Manager using Heuristic Rewards and an RLOO baseline"
    )
    parser.add_argument(
        "--env",
        type=str,
        default="Cube2x2Batch",
        help="Environment name",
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
        help="PDB store directory for --worker-kind pdb, e.g. "
        "precomputed_pdbs/cube2",
    )
    parser.add_argument(
        "--blind",
        action="store_true",
        help="Hide the puzzle state; the manager can only learn a fixed ordering",
    )
    args = parser.parse_args()

    if args.env not in CONFIGS:
        raise ValueError(f"Unknown env '{args.env}'. Available: {list(CONFIGS.keys())}")

    run_config, model_config = CONFIGS[args.env]
    if args.model is not None:
        run_config.worker_model_path = args.model
    if args.worker_kind is not None:
        run_config.worker_kind = args.worker_kind
    if args.pdb_store is not None:
        run_config.pdb_store_path = args.pdb_store
    # The flag can only force blindness on; a config that already asks for it
    # (FifteenPuzzleBatchBlind) must not be silently turned sighted by its absence.
    model_config.blind = model_config.blind or args.blind

    model_manager = train_heuristic_hrl_rloo(run_config, model_config)

    save_dir = save_final_model(model_manager, base_dir="saved_manager_models")
    run_config.save(save_dir)
    model_config.save(save_dir)
