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
"""

import argparse
import json
import os
import torch
from tqdm import tqdm

from hrl_cube.environments import make_env
from hrl_cube.models.model import WorkerAgent
from hrl_cube.models.model_manager import ManagerAgent, ManagerModel, ManagerModelConfig
from hrl_cube.scripts.utils import load_model, save_final_model
from hrl_cube.scripts.training.train_manager import RunConfig


def train_heuristic_hrl_rloo(
    manager_model,
    worker_agent,
    env,
    epochs,
    entropy_coeff=0.01,
    gamma=0.99,
    max_grad_norm=1.0,
    curriculum_epochs=200,
    min_scramble=1,
    max_scramble=20,
    hybrid=False,
    hybrid_steps=None,
    group_size=8,
):
    """Train the manager with REINFORCE and an RLOO (leave-one-out) baseline.

    ``group_size`` episodes share one scrambled puzzle, and each is scored against
    the mean return of its groupmates. Because the group shares a scramble, puzzle
    difficulty is a constant within it and cancels in the subtraction -- what is
    left is attributable to the ordering alone. Set ``group_size=1`` to fall back
    to the per-timestep batch baseline.
    """
    device = env.device
    batch_size = env.batch_size

    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    if batch_size % group_size != 0:
        raise ValueError(
            f"batch_size ({batch_size}) must be divisible by group_size ({group_size})"
        )
    num_groups = batch_size // group_size

    optimizer = torch.optim.Adam(manager_model.parameters(), lr=1e-4)

    pbar = tqdm(range(epochs), desc="Training HRL Manager (Heuristic)")
    for epoch in pbar:
        if epoch < curriculum_epochs:
            scramble_len = min_scramble + int(
                (max_scramble - min_scramble) * (epoch / curriculum_epochs)
            )
        else:
            scramble_len = max_scramble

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
        manager_steps = torch.zeros(batch_size, device=device)

        h_steps = (env.mask_dim // 2) if hybrid_steps is None else hybrid_steps
        max_steps = (h_steps + 1) if hybrid else env.mask_dim

        for step in range(max_steps):
            if not active_mask.any():
                break

            manager_steps[active_mask] += 1
            valid_masks.append(active_mask.clone())

            if hybrid and step == h_steps:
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
                        max_steps=20,
                    )
                )
                steps_taken[active_indices] = worker_steps
                success[active_indices] = worker_success

                # UPDATE STATE: Manager and Worker now step forward!
                successful_local_indices = worker_success.nonzero(as_tuple=True)[0]
                if len(successful_local_indices) > 0:
                    successful_global_indices = active_indices[successful_local_indices]
                    state[successful_global_indices] = solved_states[
                        successful_local_indices
                    ]

            # 3. Calculate Reward
            acted = active_mask
            succeeded = acted & success
            failed = acted & ~success

            step_reward = torch.zeros(batch_size, device=device)
            step_reward = torch.where(succeeded, -steps_taken.float(), step_reward)
            step_reward = torch.where(failed, -5.0, step_reward)

            current_mask = torch.where(
                succeeded.unsqueeze(1), next_mask.detach(), current_mask
            )

            completed = succeeded & (current_mask.sum(dim=1) == env.mask_dim)
            step_reward = step_reward + completed.float() * 20.0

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
            G = r + gamma * G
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

        policy_loss = -(log_probs * advantages * valid_masks.float()).sum() / num_valid
        entropy_bonus = -(entropies * valid_masks.float()).sum() / num_valid

        loss = policy_loss + entropy_coeff * entropy_bonus

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(manager_model.parameters(), max_grad_norm)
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
            avg_steps = manager_steps[fully_solved_mask].mean().item()
        else:
            avg_steps = 0.0

        postfix = {
            "Loss": f"{loss.item():.3f}",
            "Solved": f"{fully_solved}/{batch_size}",
            "Avg Pieces": f"{avg_pieces:.2f}",
            "Avg Steps": f"{avg_steps:.2f}",
            "Scramble": scramble_len,
        }
        if group_size > 1:
            postfix["Grp Spread"] = f"{group_spread:.3f}"
        pbar.set_postfix(postfix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train HRL Manager using Heuristic Rewards and an RLOO baseline"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to saved worker model checkpoint",
    )
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Train the manager to only predict up to hybrid_steps pieces before one-shotting.",
    )
    parser.add_argument(
        "--hybrid-steps",
        type=int,
        default=None,
        help="How many piece subgoals the manager suggests before one-shotting the rest in hybrid mode.",
    )
    parser.add_argument(
        "--env",
        type=str,
        default="Cube2x2Batch",
        help="Environment name",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=8,
        help=(
            "Episodes per RLOO group. Members share one scramble and are scored "
            "against each other, so puzzle difficulty cancels. Must divide "
            "batch_size. Use 1 for the old per-timestep batch baseline."
        ),
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = RunConfig(epochs=5_000, batch_size=8192)
    config.env_name = args.env

    env = make_env(args.env, batch_size=config.batch_size, device=device)
    model_worker = load_model(args.model, device)
    manager_config = ManagerModelConfig(
        env_name=args.env,
        state_dim=env.state_dim,
        one_hot_depth=env.num_classes,
        mask_dim=env.mask_dim,
        is_hybrid=args.hybrid,
    )
    model_manager = ManagerModel(
        state_dim=manager_config.state_dim,
        one_hot_depth=manager_config.one_hot_depth,
        mask_dim=manager_config.mask_dim,
        hidden_dim=manager_config.hidden_dim,
        num_resnet_blocks=manager_config.num_resnet_blocks,
    ).to(device)

    worker_agent = WorkerAgent(
        heuristic_model=model_worker,
        env=env,
        max_expansions=1,  # We don't actually run search
        weight=1.0,
        batch_size=4096,
    )

    print(
        f"Starting Heuristic HRL Training (RLOO, group_size={args.group_size}) "
        f"on {device}..."
    )
    try:
        train_heuristic_hrl_rloo(
            manager_model=model_manager,
            worker_agent=worker_agent,
            env=env,
            epochs=config.epochs,
            hybrid=args.hybrid,
            hybrid_steps=args.hybrid_steps,
            group_size=args.group_size,
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted by user! Saving current model progress...")

    save_dir = save_final_model(model_manager, base_dir="saved_manager_models")
    config.save(save_dir)
    manager_config.save(save_dir)

    # RunConfig is shared with the non-RLOO trainers and has no group_size field,
    # so record it separately -- otherwise a checkpoint gives no way to tell which
    # baseline produced it.
    with open(os.path.join(save_dir, "rloo_config.json"), "w") as f:
        json.dump({"baseline": "rloo", "group_size": args.group_size}, f, indent=4)
