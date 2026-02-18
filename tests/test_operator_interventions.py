"""Tests for operator intervention trajectory generator.

Tests cover:
- Event rate matches configuration
- Action moves stay bounded
- Output shapes are correct
- Deterministic with same seed
"""

import numpy as np
import pytest

from jax_distillation.env.base_env import DistillationColumnEnv
from jax_distillation.data_generation.operator_interventions import (
    InterventionConfig,
    generate_operator_trajectory,
)


@pytest.fixture
def env():
    """Create a test environment."""
    return DistillationColumnEnv(max_episode_steps=2000)


class TestEventRate:
    """Test that intervention frequency matches configuration."""

    def test_intervention_rate_approximate(self, env):
        """Number of interventions should roughly match Poisson rate."""
        config = InterventionConfig(poisson_rate=1.0 / 100.0, seed=42)
        n_steps = 5000

        dataset = generate_operator_trajectory(env, n_steps, config)

        n_interventions = np.sum(dataset["intervention_markers"])
        expected = n_steps * config.poisson_rate
        # Allow ±50% tolerance for Poisson variance
        assert n_interventions > expected * 0.5
        assert n_interventions < expected * 1.5

    def test_zero_rate_no_interventions(self, env):
        """Rate of 0 should produce no interventions."""
        config = InterventionConfig(poisson_rate=0.0, seed=42)
        dataset = generate_operator_trajectory(env, 100, config)

        assert np.sum(dataset["intervention_markers"]) == 0

    def test_intervention_times_match_markers(self, env):
        """Intervention times list should match marker array."""
        config = InterventionConfig(poisson_rate=1.0 / 50.0, seed=42)
        dataset = generate_operator_trajectory(env, 500, config)

        times = dataset["intervention_times"]
        markers = dataset["intervention_markers"]

        # Every time in the list should be marked
        for t in times:
            assert markers[t]

        # Number should match
        assert len(times) == np.sum(markers)


class TestActionBounds:
    """Test that actions stay within bounds."""

    def test_actions_within_bounds(self, env):
        """All actions should be within action space bounds."""
        config = InterventionConfig(
            poisson_rate=1.0 / 20.0, move_std=0.3, seed=42
        )
        dataset = generate_operator_trajectory(env, 500, config)

        actions = dataset["actions"]
        assert np.all(actions >= env.action_space.low)
        assert np.all(actions <= env.action_space.high)

    def test_actions_change_at_interventions(self, env):
        """Actions should change at intervention points."""
        config = InterventionConfig(
            poisson_rate=1.0 / 20.0, move_std=0.2, seed=42
        )
        dataset = generate_operator_trajectory(env, 500, config)

        actions = dataset["actions"]
        markers = dataset["intervention_markers"]

        # Find intervention points after the first step
        intervention_steps = np.where(markers)[0]
        if len(intervention_steps) > 1:
            # At least some interventions should change actions
            changes = 0
            for t in intervention_steps[1:]:
                if not np.allclose(actions[t], actions[t - 1]):
                    changes += 1
            # Most interventions should change at least one dim
            assert changes > len(intervention_steps) * 0.5


class TestOutputShapes:
    """Test that output shapes are correct."""

    def test_shapes(self, env):
        """All output arrays should have correct shapes."""
        n_steps = 200
        dataset = generate_operator_trajectory(
            env, n_steps, InterventionConfig(seed=42)
        )

        obs_dim = env.observation_space.shape[0]
        act_dim = env.action_space.shape[0]

        assert dataset["observations"].shape == (n_steps, obs_dim)
        assert dataset["actions"].shape == (n_steps, act_dim)
        assert dataset["rewards"].shape == (n_steps,)
        assert dataset["dones"].shape == (n_steps,)
        assert dataset["intervention_markers"].shape == (n_steps,)

    def test_dtypes(self, env):
        """Arrays should have expected dtypes."""
        dataset = generate_operator_trajectory(
            env, 100, InterventionConfig(seed=42)
        )

        assert dataset["observations"].dtype == np.float32
        assert dataset["actions"].dtype == np.float32
        assert dataset["rewards"].dtype == np.float32
        assert dataset["dones"].dtype == bool
        assert dataset["intervention_markers"].dtype == bool


class TestDeterminism:
    """Test reproducibility with same seed."""

    def test_same_seed_same_result(self, env):
        """Two runs with the same seed should produce identical results."""
        config = InterventionConfig(poisson_rate=1.0 / 50.0, seed=123)

        d1 = generate_operator_trajectory(env, 100, config)
        d2 = generate_operator_trajectory(env, 100, config)

        np.testing.assert_array_equal(d1["actions"], d2["actions"])
        np.testing.assert_array_equal(
            d1["intervention_markers"], d2["intervention_markers"]
        )

    def test_different_seed_different_result(self, env):
        """Different seeds should produce different results."""
        d1 = generate_operator_trajectory(
            env, 200, InterventionConfig(poisson_rate=1.0 / 20.0, seed=1)
        )
        d2 = generate_operator_trajectory(
            env, 200, InterventionConfig(poisson_rate=1.0 / 20.0, seed=2)
        )

        # Interventions should differ (with high probability)
        assert not np.array_equal(
            d1["intervention_markers"], d2["intervention_markers"]
        )


class TestWithControlSystem:
    """Test operator interventions with controlled environment."""

    def test_with_control_config(self):
        """Should work with control system enabled."""
        from jax_distillation.control.config import default_industrial_config

        config = default_industrial_config()
        env = DistillationColumnEnv(control_config=config, max_episode_steps=500)

        intervention_config = InterventionConfig(
            poisson_rate=1.0 / 50.0, seed=42
        )
        dataset = generate_operator_trajectory(env, 200, intervention_config)

        # Action dim should match control action spec
        assert dataset["actions"].shape[1] == env.action_spec.n_dims
        assert np.all(dataset["actions"] >= env.action_space.low)
        assert np.all(dataset["actions"] <= env.action_space.high)
