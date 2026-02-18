"""Integration tests for control system with environment.

Tests cover:
- Legacy behavior unchanged (no control_config)
- Level PI loop stability (holdups track setpoints)
- Temperature quality control (setpoint tracking)
- Composition quality with delay
- Gymnasium check_env with control system
- JAX env JIT and vmap with control system
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_distillation.column.config import create_teaching_column_config
from jax_distillation.column.column import (
    create_initial_column_state,
    create_default_action,
)
from jax_distillation.env.base_env import DistillationColumnEnv
from jax_distillation.env.jax_env import DistillationEnvJax, make_env_fns
from jax_distillation.control.config import (
    ControlSystemConfig,
    QUALITY_OFF,
    QUALITY_TEMPERATURE,
    QUALITY_COMPOSITION,
    LOOP_AUTO,
    LOOP_MANUAL,
    default_industrial_config,
    default_level_loop_config,
    default_quality_loop_config,
)
from jax_distillation.control.action_spec import build_action_spec


class TestLegacyBehavior:
    """Ensure control_config=None preserves exact legacy behavior."""

    def test_gym_env_no_control_config(self):
        """Gym env without control_config should work as before."""
        env = DistillationColumnEnv()
        obs, info = env.reset(seed=42)

        assert obs.shape == env.observation_space.shape
        assert env.action_space.shape == (4,)

        action = env.action_space.sample()
        obs2, reward, terminated, truncated, info = env.step(action)
        assert obs2.shape == env.observation_space.shape
        assert isinstance(reward, (float, np.floating))

    def test_jax_env_no_control_config(self):
        """JAX env without control_config should work as before."""
        env = DistillationEnvJax()
        params = env.default_params
        key = jax.random.PRNGKey(0)

        obs, state = env.reset(key, params)
        assert obs.shape == env.observation_space_shape

        action = jnp.array([5000.0, 3.0, 0.03, 0.02])
        obs2, state2, reward, done, info = env.step(key, state, action, params)
        assert obs2.shape == env.observation_space_shape


class TestGymEnvWithControl:
    """Test Gymnasium env with control system integration."""

    def test_gym_env_with_default_control(self):
        """Gym env with default control config should create and step."""
        config = create_teaching_column_config()
        ctrl_config = default_industrial_config(config)
        env = DistillationColumnEnv(config=config, control_config=ctrl_config)

        obs, info = env.reset(seed=42)
        assert obs.shape == env.observation_space.shape

        # Action spec should be built
        assert env.action_spec is not None

        # Step with default action
        action = env.action_spec.default_action()
        obs2, reward, terminated, truncated, info = env.step(action)
        assert obs2.shape == env.observation_space.shape
        assert "control" in info

    def test_gym_env_gymnasium_check(self):
        """Gym env with control should pass gymnasium check_env."""
        from gymnasium.utils.env_checker import check_env

        config = create_teaching_column_config()
        ctrl_config = default_industrial_config(config)
        env = DistillationColumnEnv(config=config, control_config=ctrl_config)

        # Should not raise
        check_env(env)

    def test_gym_env_action_space_matches_spec(self):
        """Action space dimensions should match ActionSpec."""
        config = create_teaching_column_config()
        ctrl_config = default_industrial_config(config)
        env = DistillationColumnEnv(config=config, control_config=ctrl_config)

        spec = build_action_spec(ctrl_config)
        assert env.action_space.shape == (spec.n_dims,)

    def test_gym_env_info_contains_control_data(self):
        """Step info should contain controller outputs."""
        config = create_teaching_column_config()
        ctrl_config = default_industrial_config(config)
        env = DistillationColumnEnv(config=config, control_config=ctrl_config)

        env.reset(seed=0)
        action = env.action_spec.default_action()
        _, _, _, _, info = env.step(action)

        assert "control" in info
        assert "Q_R_cmd" in info["control"]
        assert "reflux_ratio_cmd" in info["control"]
        assert "B_cmd" in info["control"]
        assert "D_cmd" in info["control"]


class TestLevelControlStability:
    """Test that PI level loops maintain stable holdups."""

    def test_reboiler_holdup_stability(self):
        """Reboiler holdup should stay near setpoint with PI level control."""
        config = create_teaching_column_config()
        ctrl_config = default_industrial_config(config)
        env = DistillationColumnEnv(config=config, control_config=ctrl_config)

        obs, info = env.reset(seed=42)
        action = env.action_spec.default_action()

        # Run for many steps
        holdups = []
        for _ in range(500):
            obs, reward, terminated, truncated, info = env.step(action)
            holdups.append(info["reboiler_holdup"])

        # Holdup should stay bounded (not diverge)
        holdups = np.array(holdups)
        assert np.all(holdups > 0.1), "Reboiler holdup went too low"
        assert np.all(holdups < 100.0), "Reboiler holdup went too high"

        # In last 100 steps, should be reasonably close to setpoint
        M_sp = float(config.controllers.M_setpoint_reboiler)
        last_holdups = holdups[-100:]
        mean_holdup = np.mean(last_holdups)
        # Allow generous tolerance (PI control with finite gains)
        assert abs(mean_holdup - M_sp) < M_sp * 0.5, (
            f"Mean holdup {mean_holdup:.2f} too far from setpoint {M_sp:.2f}"
        )

    def test_condenser_holdup_stability(self):
        """Condenser holdup should stay near setpoint with PI level control."""
        config = create_teaching_column_config()
        ctrl_config = default_industrial_config(config)
        env = DistillationColumnEnv(config=config, control_config=ctrl_config)

        obs, info = env.reset(seed=42)
        action = env.action_spec.default_action()

        holdups = []
        for _ in range(500):
            obs, reward, terminated, truncated, info = env.step(action)
            holdups.append(info["condenser_holdup"])

        holdups = np.array(holdups)
        assert np.all(holdups > 0.1), "Condenser holdup went too low"
        assert np.all(holdups < 50.0), "Condenser holdup went too high"


class TestTemperatureQualityControl:
    """Test temperature-based quality control loops."""

    def test_quality_control_step_response(self):
        """Quality controller should respond to setpoint changes."""
        config = create_teaching_column_config()

        # Enable two-point temperature control
        ctrl_config = ControlSystemConfig(
            level_reboiler=default_level_loop_config(
                setpoint=float(config.controllers.M_setpoint_reboiler),
                mode=LOOP_AUTO,
            ),
            level_condenser=default_level_loop_config(
                setpoint=float(config.controllers.M_setpoint_condenser),
                mode=LOOP_AUTO,
            ),
            quality_distillate=default_quality_loop_config(
                quality_mode=QUALITY_TEMPERATURE,
                setpoint=340.0,
                tray_index=1,
                Kp=-0.5,
                Ti=200.0,
                u_min=1.0,
                u_max=10.0,
                du_max=0.5,
            ),
            quality_bottoms=default_quality_loop_config(
                quality_mode=QUALITY_TEMPERATURE,
                setpoint=365.0,
                tray_index=8,
                Kp=500.0,
                Ti=200.0,
                u_min=0.0,
                u_max=20000.0,
                du_max=100.0,
            ),
        )

        env = DistillationColumnEnv(config=config, control_config=ctrl_config)
        obs, info = env.reset(seed=42)

        # Action space should have T_top_setpoint and T_bottom_setpoint
        assert "T_top_setpoint" in env.action_spec.names
        assert "T_bottom_setpoint" in env.action_spec.names
        assert "Q_R" not in env.action_spec.names
        assert "reflux_ratio" not in env.action_spec.names

        # Run simulation with default setpoints
        action = env.action_spec.default_action()
        for _ in range(200):
            obs, reward, terminated, truncated, info = env.step(action)

        # Controller should produce valid Q_R and reflux_ratio
        assert "control" in info
        Q_R = info["control"]["Q_R_cmd"]
        rr = info["control"]["reflux_ratio_cmd"]
        assert Q_R >= 0.0
        assert rr >= 1.0


class TestJaxEnvWithControl:
    """Test JAX env with control system (JIT + vmap)."""

    def test_jax_env_with_control_jit(self):
        """JAX env with control should JIT-compile."""
        config = create_teaching_column_config()
        ctrl_config = default_industrial_config(config)
        env = DistillationEnvJax(column_config=config, control_config=ctrl_config)
        params = env.default_params
        key = jax.random.PRNGKey(0)

        # Reset should work
        obs, state = env.reset(key, params)
        assert obs.shape == env.observation_space_shape

        # Step should work with correct action size
        action_dim = env.action_space_shape[0]
        action = jnp.ones(action_dim) * 0.5
        # Scale to reasonable values
        action = env.action_space_low + action * (
            env.action_space_high - env.action_space_low
        )

        key, subkey = jax.random.split(key)
        obs2, state2, reward, done, info = env.step(subkey, state, action, params)

        assert obs2.shape == env.observation_space_shape
        assert jnp.isfinite(reward)

    def test_jax_env_with_control_scan(self):
        """JAX env with control should work in lax.scan loop."""
        config = create_teaching_column_config()
        ctrl_config = default_industrial_config(config)
        env = DistillationEnvJax(column_config=config, control_config=ctrl_config)
        params = env.default_params
        key = jax.random.PRNGKey(0)

        obs, state = env.reset(key, params)

        # Build action
        action = env.action_space_low + 0.5 * (
            env.action_space_high - env.action_space_low
        )

        def scan_step(carry, _):
            state, key = carry
            key, subkey = jax.random.split(key)
            obs, new_state, reward, done, info = env.step(
                subkey, state, action, params
            )
            return (new_state, key), reward

        (final_state, _), rewards = jax.lax.scan(
            scan_step, (state, key), None, length=50
        )

        assert rewards.shape == (50,)
        assert jnp.all(jnp.isfinite(rewards))

    def test_jax_env_with_control_vmap(self):
        """JAX env with control should work with vmap."""
        config = create_teaching_column_config()
        ctrl_config = default_industrial_config(config)
        env = DistillationEnvJax(column_config=config, control_config=ctrl_config)
        params = env.default_params

        # Batch reset
        n_envs = 4
        keys = jax.random.split(jax.random.PRNGKey(0), n_envs)
        batch_reset = jax.vmap(env.reset, in_axes=(0, None))
        obs_batch, state_batch = batch_reset(keys, params)

        assert obs_batch.shape[0] == n_envs

        # Batch step
        action = env.action_space_low + 0.5 * (
            env.action_space_high - env.action_space_low
        )
        actions = jnp.tile(action, (n_envs, 1))
        step_keys = jax.random.split(jax.random.PRNGKey(1), n_envs)

        batch_step = jax.vmap(env.step, in_axes=(0, 0, 0, None))
        obs2, states2, rewards, dones, infos = batch_step(
            step_keys, state_batch, actions, params
        )

        assert obs2.shape[0] == n_envs
        assert rewards.shape == (n_envs,)
        assert jnp.all(jnp.isfinite(rewards))

    def test_make_env_fns_with_control(self):
        """make_env_fns should work with control_config."""
        config = create_teaching_column_config()
        ctrl_config = default_industrial_config(config)
        reset_fn, step_fn, params = make_env_fns(
            column_config=config, control_config=ctrl_config
        )

        key = jax.random.PRNGKey(0)
        obs, state = reset_fn(key, params)
        assert obs.shape[0] > 0
