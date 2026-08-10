import pytest
import torch
import torch.nn.functional as F

from hrl_cube.environments.pancake_puzzle import (
    PancakePuzzleBatch,
    PUZZLE_SIZE,
    resolve_piece_mask,
)
from hrl_cube.environments import make_env, Environment


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def env(device):
    return PancakePuzzleBatch(batch_size=4, device=device)


# ---------------------------------------------------------------------------
# 1. Construction & Properties
# ---------------------------------------------------------------------------

class TestProperties:
    def test_environment_properties(self, env):
        assert env.state_dim == 16
        assert env.num_classes == 16
        assert env.mask_dim == 16
        # The identity move (flipping a prefix of length 1) is not an action.
        assert env.num_actions == 15
        assert env.num_pieces == 16
        assert isinstance(env, Environment)

    def test_make_env_factory(self, device):
        pancake = make_env("PancakePuzzleBatch", batch_size=2, device=device)
        assert isinstance(pancake, PancakePuzzleBatch)
        assert isinstance(pancake, Environment)

    def test_solved_state_is_identity(self, env):
        expected = torch.arange(PUZZLE_SIZE, device=env.device)
        assert torch.equal(env._solved_state, expected)

    def test_move_names(self, env):
        """Names are the last flipped index, so they run 1..15."""
        assert len(env.move_names) == 15
        assert env.move_names[0] == "1"
        assert env.move_names[14] == "15"


# ---------------------------------------------------------------------------
# 2. Reset
# ---------------------------------------------------------------------------

class TestReset:
    def test_reset_returns_solved(self, env):
        state = env.reset()
        assert state.shape == (4, 16)
        expected = torch.arange(16, device=env.device).unsqueeze(0).expand(4, -1)
        assert torch.equal(state, expected)

    def test_reset_restores_full_mask(self, env):
        env.scramble(max_len=5)
        env.reset()
        assert env.mask.all()
        assert env.mask.shape == (4, 16)

    def test_reset_after_scramble_is_solved(self, env):
        env.scramble(max_len=10)
        env.reset()
        assert env.check_if_solved(env.state).all()


# ---------------------------------------------------------------------------
# 3. Expand
# ---------------------------------------------------------------------------

class TestExpand:
    def test_expand_shape(self, env):
        env.reset()
        children = env.expand(env.state)
        assert children.shape == (4, 15, 16)

    def test_no_action_is_the_identity(self, env):
        """Every action must change the state -- the no-op move was removed."""
        env.reset()
        env.scramble(max_len=5)
        children = env.expand(env.state)
        same_as_parent = children.eq(env.state.unsqueeze(1)).all(dim=-1)
        assert not same_as_parent.any()

    def test_action_0_swaps_first_two(self, env):
        """The shortest remaining move flips a prefix of length 2."""
        env.reset()
        children = env.expand(env.state)
        for b in range(env.batch_size):
            expected = env.state[b].clone()
            expected[:2] = expected[:2].flip(0)
            assert torch.equal(children[b, 0], expected)

    def test_action_k_reverses_prefix_of_length_k_plus_2(self, env):
        """Action k reverses the first k+2 elements of the state."""
        env.reset()
        env.scramble(max_len=5)
        children = env.expand(env.state)
        for k in [2, 5, 10, 14]:
            for b in range(env.batch_size):
                expected = env.state[b].clone()
                expected[: k + 2] = expected[: k + 2].flip(0)
                assert torch.equal(children[b, k], expected), (
                    f"Action {k} failed for batch {b}: got {children[b, k]} expected {expected}"
                )

    def test_last_action_reverses_entire_sequence(self, env):
        env.reset()
        children = env.expand(env.state)
        for b in range(env.batch_size):
            expected = env.state[b].flip(0)
            assert torch.equal(children[b, env.num_actions - 1], expected)

    def test_expand_on_scrambled_state(self, env):
        """Expand should work correctly on non-identity states."""
        env.reset()
        env.scramble(max_len=10)
        children = env.expand(env.state)
        assert children.shape == (4, 15, 16)
        # Every child is still a valid permutation of 0..15
        sorted_children, _ = children.sort(dim=-1)
        expected = torch.arange(16, device=env.device).expand_as(sorted_children)
        assert torch.equal(sorted_children, expected)

    def test_flip_is_self_inverse(self, env):
        """Applying the same flip twice should return to the original state."""
        env.reset()
        env.scramble(max_len=5)
        original = env.state.clone()
        children = env.expand(env.state)  # [B, 15, 16]
        for k in [0, 3, 7, 14]:
            flipped_once = children[:, k, :]  # [B, 16]
            flipped_twice = env.expand(flipped_once)[:, k, :]  # [B, 16]
            assert torch.equal(flipped_twice, original), (
                f"Double flip at k={k} did not return to original"
            )


# ---------------------------------------------------------------------------
# 4. Scramble
# ---------------------------------------------------------------------------

class TestScramble:
    def test_scramble_changes_state(self, env):
        env.reset()
        solved = env.state.clone()
        env.scramble(max_len=20)
        # At least some states should differ (with high probability for max_len=20)
        assert not torch.equal(env.state, solved)

    def test_scramble_zero_length_is_noop(self, env):
        env.reset()
        solved = env.state.clone()
        env.scramble(max_len=0)
        assert torch.equal(env.state, solved)

    def test_scramble_states_are_valid_permutations(self, env):
        """Every scrambled state must be a valid permutation of 0..15."""
        env.reset()
        env.scramble(max_len=20)
        for b in range(env.batch_size):
            sorted_state, _ = env.state[b].sort()
            expected = torch.arange(16, device=env.device)
            assert torch.equal(sorted_state, expected), (
                f"Batch {b} state is not a valid permutation: {env.state[b]}"
            )

    def test_scramble_with_k_values_sets_mask(self, env):
        """k_values should control how many positions are visible."""
        env.reset()
        k_values = torch.tensor([4, 8, 12, 16], device=env.device)
        env.scramble(max_len=5, k_values=k_values)
        for b in range(env.batch_size):
            assert env.mask[b].sum().item() == k_values[b].item(), (
                f"Batch {b}: expected {k_values[b].item()} visible, got {env.mask[b].sum().item()}"
            )

    def test_scramble_return_action_ids_shape(self, env):
        env.reset()
        lengths, action_ids = env.scramble(max_len=5, return_action_ids=True)
        assert lengths.shape == (4,)
        assert action_ids.dim() == 2
        assert action_ids.shape[0] <= 5
        assert action_ids.shape[1] == 4

    def test_scramble_return_action_ids_zero_length(self, env):
        env.reset()
        lengths, action_ids = env.scramble(max_len=0, return_action_ids=True)
        assert (lengths == 0).all()
        assert action_ids.shape[0] == 0

    def test_scramble_mask_consistency(self, env):
        """Mask should remain a valid boolean tensor after scrambling."""
        env.reset()
        k_values = torch.tensor([6, 10, 14, 16], device=env.device)
        env.scramble(max_len=10, k_values=k_values)
        assert env.mask.dtype == torch.bool
        assert env.mask.shape == (4, 16)
        for b in range(env.batch_size):
            assert env.mask[b].sum().item() == k_values[b].item()


# ---------------------------------------------------------------------------
# 5. check_if_solved
# ---------------------------------------------------------------------------

class TestCheckIfSolved:
    def test_solved_state_is_detected(self, env):
        env.reset()
        assert env.check_if_solved(env.state).all()

    def test_unsolved_state_is_detected(self, env):
        env.reset()
        # Flip first 3 elements: [2,1,0,3,...,15] is not solved
        unsolved = env.state.clone()
        unsolved[:, :3] = unsolved[:, :3].flip(1)
        result = env.check_if_solved(unsolved)
        assert not result.any()

    def test_partial_mask_allows_partial_solve(self, env):
        """If the mask only covers the first 4 positions, then only those need to match."""
        env.reset()
        state = env.state.clone()
        # Scramble positions 4+ but keep 0-3 intact
        state[:, 4:] = state[:, 4:].flip(1)
        mask = torch.zeros(4, 16, dtype=torch.bool, device=env.device)
        mask[:, :4] = True  # Only care about first 4
        result = env.check_if_solved(state, mask)
        assert result.all()

    def test_partial_mask_detects_failure(self, env):
        """If a masked pancake is away from home, it should detect failure."""
        env.reset()
        state = env.state.clone()
        # Swap pancakes 0 and 15 -- still a valid permutation, but 0 is not home
        state[:, 0], state[:, 15] = state[:, 15].clone(), state[:, 0].clone()
        mask = torch.zeros(4, 16, dtype=torch.bool, device=env.device)
        mask[:, 0] = True  # We care about pancake 0
        result = env.check_if_solved(state, mask)
        assert not result.any()

    def test_mask_follows_the_pancake_not_the_slot(self, env):
        """A subgoal names a pancake; it stays attached as that pancake moves.

        This is the convention the heuristic is trained under (davi.py masks
        before scrambling), and what WorkerAgent relies on when it holds a
        static mask fixed across a rollout.
        """
        env.reset()
        state = env.state.clone()
        # Move pancake 3 to slot 9 and pancake 9 to slot 3.
        state[:, 3], state[:, 9] = state[:, 9].clone(), state[:, 3].clone()

        mask = torch.zeros(4, 16, dtype=torch.bool, device=env.device)
        mask[:, 3] = True

        # Slot 3 holds the *right value for a different pancake*; the subgoal is
        # about pancake 3, which is at slot 9 -> not solved.
        assert not env.check_if_solved(state, mask).any()

        # The heuristic input must show pancake 3 where it actually is (slot 9),
        # otherwise the network is blind to what it has to move.
        masked = env.get_masked_states(state, mask)
        visible = (masked.sum(-1) > 0)
        assert visible[:, 9].all(), "pancake 3's true slot must be visible"
        assert not visible[:, 3].any(), "the empty home slot must not be visible"
        assert visible.sum(-1).eq(1).all(), "exactly one pancake is in the subgoal"

    def test_empty_mask_always_solved(self, env):
        """Zero mask means we don't care about any position -> always solved."""
        env.reset()
        env.scramble(max_len=10)
        mask = torch.zeros(4, 16, dtype=torch.bool, device=env.device)
        result = env.check_if_solved(env.state, mask)
        assert result.all()

    def test_3d_states_with_2d_mask(self, env):
        """check_if_solved should handle [B, num_actions, state_dim] states with [B, mask_dim] mask."""
        env.reset()
        children = env.expand(env.state)  # [4, 15, 16]
        mask = torch.ones(4, 16, dtype=torch.bool, device=env.device)
        result = env.check_if_solved(children, mask)
        assert result.shape == (4, 15)
        # Every move disturbs a solved state, and there is no no-op to fall back on.
        assert not result.any()

    def test_3d_states_without_mask(self, env):
        env.reset()
        children = env.expand(env.state)  # [4, 15, 16]
        result = env.check_if_solved(children)
        assert result.shape == (4, 15)
        assert not result.any()

    def test_3d_states_one_move_from_solved(self, env):
        """The move that undoes a flip is the one child reported as solved."""
        env.reset()
        solved = env.state.clone()
        for k in [0, 4, 14]:
            env.state = env.expand(solved)[:, k, :].contiguous()
            result = env.check_if_solved(env.expand(env.state))
            assert result[:, k].all(), f"undoing action {k} should be solved"
            assert result.sum(dim=-1).eq(1).all(), "only the inverse move solves it"


# ---------------------------------------------------------------------------
# 6. get_masked_states
# ---------------------------------------------------------------------------

class TestGetMaskedStates:
    def test_output_shape(self, env):
        env.reset()
        mask = torch.ones(4, 16, device=env.device)
        masked = env.get_masked_states(env.state, mask)
        assert masked.shape == (4, 16, 16)

    def test_full_mask_preserves_one_hot(self, env):
        """With all-ones mask, output should equal plain one-hot encoding."""
        env.reset()
        mask = torch.ones(4, 16, device=env.device)
        masked = env.get_masked_states(env.state, mask)
        one_hot = F.one_hot(env.state.long(), num_classes=16).float()
        assert torch.equal(masked, one_hot)

    def test_zero_mask_zeros_everything(self, env):
        env.reset()
        env.scramble(max_len=5)
        mask = torch.zeros(4, 16, device=env.device)
        masked = env.get_masked_states(env.state, mask)
        assert (masked == 0).all()

    def test_partial_mask_zeros_hidden_positions(self, env):
        """Positions where mask=0 should have all-zero one-hot vectors."""
        env.reset()
        mask = torch.zeros(4, 16, device=env.device)
        mask[:, :8] = 1.0  # Only first 8 visible
        masked = env.get_masked_states(env.state, mask)
        # Hidden positions (8-15) should be zero
        assert (masked[:, 8:, :] == 0).all()
        # Visible positions (0-7) should be non-zero
        assert masked[:, :8, :].sum() > 0


# ---------------------------------------------------------------------------
# 7. get_next_states & get_next_states_and_masks
# ---------------------------------------------------------------------------

class TestGetNextStates:
    def test_get_next_states_shape(self, env):
        env.reset()
        next_states = env.get_next_states()
        assert next_states.shape == (4, 15, 16)

    def test_get_next_states_matches_expand(self, env):
        env.reset()
        env.scramble(max_len=5)
        assert torch.equal(env.get_next_states(), env.expand(env.state))

    def test_get_next_states_and_masks_shapes(self, env):
        env.reset()
        env.scramble(max_len=5, k_values=torch.tensor([4, 8, 12, 16], device=env.device))
        next_states, next_masks = env.get_next_states_and_masks()
        assert next_states.shape == (4, 15, 16)
        assert next_masks.shape == (4, 15, 16)

    def test_masks_carry_over_and_resolve_correctly(self, env):
        """Masks are identity-indexed, so a flip leaves them unchanged.

        The *resolved* position mask still permutes with the state, which is the
        invariant DAVI actually depends on.
        """
        env.reset()
        k_values = torch.tensor([6, 10, 12, 16], device=env.device)
        env.scramble(max_len=5, k_values=k_values)

        next_states, next_masks = env.get_next_states_and_masks()

        # Action a flips a prefix of length a + 2 (the identity move was removed).
        for action_k in range(env.num_actions):
            span = action_k + 2
            for b in range(env.batch_size):
                expected_state = env.state[b].clone()
                expected_state[:span] = expected_state[:span].flip(0)

                assert torch.equal(next_states[b, action_k], expected_state), (
                    f"State mismatch: action={action_k}, batch={b}"
                )
                assert torch.equal(next_masks[b, action_k], env.mask[b]), (
                    f"Identity mask should be unchanged: action={action_k}, batch={b}"
                )

                # Resolved masks still follow the pancakes through the flip.
                parent_resolved = resolve_piece_mask(env.state, env.mask)[b]
                expected_resolved = parent_resolved.clone()
                expected_resolved[:span] = expected_resolved[:span].flip(0)
                child_resolved = resolve_piece_mask(
                    next_states[b, action_k].unsqueeze(0),
                    next_masks[b, action_k].unsqueeze(0),
                )[0]
                assert torch.equal(child_resolved, expected_resolved), (
                    f"Resolved mask mismatch: action={action_k}, batch={b}"
                )


# ---------------------------------------------------------------------------
# 8. set_mask & apply_piece_mask
# ---------------------------------------------------------------------------

class TestMaskMethods:
    def test_set_mask(self, env):
        env.reset()
        custom = torch.zeros(4, 16, device=env.device)
        custom[:, :8] = 1.0
        result = env.set_mask(custom)
        assert result.dtype == torch.bool
        assert result[:, :8].all()
        assert not result[:, 8:].any()

    def test_set_mask_wrong_shape_raises(self, env):
        with pytest.raises(ValueError):
            env.set_mask(torch.zeros(2, 16, device=env.device))

    def test_apply_piece_mask(self, env):
        env.reset()
        piece_mask = torch.zeros(4, 16, dtype=torch.bool, device=env.device)
        piece_mask[:, [0, 3, 7, 15]] = True
        result = env.apply_piece_mask(piece_mask)
        assert torch.equal(result, piece_mask)
        assert torch.equal(env.mask, piece_mask)


# ---------------------------------------------------------------------------
# 9. Integration: full training-loop-like rollout
# ---------------------------------------------------------------------------

class TestIntegration:
    def test_davi_style_iteration(self, env):
        """Simulate one DAVI training iteration to verify all methods compose."""
        env.reset()
        k_values = torch.randint(1, 17, (env.batch_size,), device=env.device)
        env.scramble(max_len=10, k_values=k_values)

        # get_next_states_and_masks
        raw_states, raw_masks = env.get_next_states_and_masks()
        num_actions = raw_states.shape[1]
        assert num_actions == 15

        flat_states = raw_states.reshape(-1, env.state_dim)
        flat_masks = raw_masks.reshape(-1, raw_masks.shape[-1])

        # get_masked_states
        masked_flat = env.get_masked_states(flat_states, flat_masks)
        assert masked_flat.shape == (env.batch_size * 15, 16, 16)

        masked_current = env.get_masked_states(env.state, env.mask)
        assert masked_current.shape == (env.batch_size, 16, 16)

        # check_if_solved on expanded states
        is_solved = env.check_if_solved(raw_states, raw_masks)
        assert is_solved.shape == (env.batch_size, 15)

        # check_if_solved on current state
        is_current_solved = env.check_if_solved(env.state, env.mask)
        assert is_current_solved.shape == (env.batch_size,)

    def test_worker_style_expand_and_check(self, env):
        """Simulate WorkerAgent._expand and goal check flow."""
        env.reset()
        env.scramble(max_len=5)

        # WorkerAgent._expand calls env.expand
        children = env.expand(env.state)  # [B, 15, 16]
        assert children.shape == (env.batch_size, env.num_actions, 16)

        # Goal check with piece mask — WorkerAgent uses [B, mask_dim] mask
        # against 3D children [B, num_actions, state_dim]
        piece_mask = torch.ones(env.batch_size, 16, device=env.device)
        solved_matrix = env.check_if_solved(children, piece_mask)
        assert solved_matrix.shape == (env.batch_size, env.num_actions)

    def test_manager_style_subgoal_loop(self, env):
        """Simulate the manager episode loop structure."""
        env.reset()
        env.scramble(max_len=3)

        current_mask = torch.zeros(env.batch_size, env.mask_dim, device=env.device)
        active_mask = torch.ones(env.batch_size, dtype=torch.bool, device=env.device)

        for step in range(env.mask_dim):
            if not active_mask.any():
                break

            # Simulate manager picking a piece
            available = (current_mask == 0).float()
            piece_idx = available.argmax(dim=1)

            next_mask = current_mask.clone()
            for b in range(env.batch_size):
                if active_mask[b]:
                    next_mask[b, piece_idx[b]] = 1.0

            # check_if_solved with the subgoal mask
            solved = env.check_if_solved(env.state, next_mask)
            assert solved.shape == (env.batch_size,)

            current_mask = next_mask
            if current_mask.sum(dim=1).min().item() == env.mask_dim:
                break
