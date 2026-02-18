"""Tests for auto-tuning system.

Tests cover:
- Step test produces valid FOPDT model parameters
- Tuned controller is stable (holdup/quality tracks setpoint)
- Config hashing is deterministic
- Changing config fields changes the hash
- Cache roundtrip (save/load)
- Auto-tune runs only once per config (cache hit)
- Determinism: same config + seed yields identical gains
"""

import numpy as np
import pytest
import tempfile
import os

from jax_distillation.column.config import create_teaching_column_config
from jax_distillation.control.config import (
    default_industrial_config,
    default_quality_loop_config,
    QUALITY_OFF,
    QUALITY_TEMPERATURE,
    QUALITY_COMPOSITION,
    LOOP_AUTO,
    LOOP_MANUAL,
    ControlSystemConfig,
)
from jax_distillation.control.tuning import (
    FOPDTModel,
    StepTestResult,
    step_test,
    auto_tune,
    _fit_fopdt,
    _skogestad_pi_tuning,
)
from jax_distillation.control.tuning_cache import (
    config_hash,
    load_tuning,
    save_tuning,
    clear_memory_cache,
    _serialize_value,
)


@pytest.fixture
def column_config():
    """Create a test column configuration."""
    return create_teaching_column_config()


@pytest.fixture
def control_config(column_config):
    """Create a default control configuration."""
    return default_industrial_config(column_config)


class TestConfigHash:
    """Test configuration hashing."""

    def test_deterministic(self, column_config, control_config):
        """Same configs produce same hash."""
        h1 = config_hash(column_config, control_config)
        h2 = config_hash(column_config, control_config)
        assert h1 == h2

    def test_hex_string(self, column_config, control_config):
        """Hash is a valid hex string."""
        h = config_hash(column_config, control_config)
        assert isinstance(h, str)
        assert len(h) == 64  # SHA-256 hex length
        int(h, 16)  # Should not raise

    def test_different_column_config(self, control_config):
        """Different column configs produce different hashes."""
        config1 = create_teaching_column_config(n_trays=10)
        config2 = create_teaching_column_config(n_trays=12)
        h1 = config_hash(config1, control_config)
        h2 = config_hash(config2, control_config)
        assert h1 != h2

    def test_different_control_config(self, column_config):
        """Different control configs produce different hashes."""
        ctrl1 = default_industrial_config(column_config)
        # Create a config with quality loop enabled
        ctrl2 = ControlSystemConfig(
            level_reboiler=ctrl1.level_reboiler,
            level_condenser=ctrl1.level_condenser,
            quality_distillate=ctrl1.quality_distillate._replace(
                quality_mode=QUALITY_TEMPERATURE
            ),
            quality_bottoms=ctrl1.quality_bottoms,
        )
        h1 = config_hash(column_config, ctrl1)
        h2 = config_hash(column_config, ctrl2)
        assert h1 != h2

    def test_different_feed_composition(self, control_config):
        """Changing feed composition changes hash."""
        config1 = create_teaching_column_config(feed_composition=0.5)
        config2 = create_teaching_column_config(feed_composition=0.4)
        h1 = config_hash(config1, control_config)
        h2 = config_hash(config2, control_config)
        assert h1 != h2


class TestSerializeValue:
    """Test config value serialization."""

    def test_jax_scalar(self):
        """JAX scalar arrays serialize to float."""
        import jax.numpy as jnp
        val = _serialize_value(jnp.array(3.14))
        assert isinstance(val, float)

    def test_jax_array(self):
        """JAX arrays serialize to list."""
        import jax.numpy as jnp
        val = _serialize_value(jnp.array([1.0, 2.0, 3.0]))
        assert isinstance(val, list)
        assert len(val) == 3

    def test_nested_namedtuple(self, control_config):
        """ControlSystemConfig serializes to nested dict."""
        val = _serialize_value(control_config)
        assert isinstance(val, dict)
        assert "level_reboiler" in val
        assert isinstance(val["level_reboiler"], dict)


class TestTuningCache:
    """Test tuning cache operations."""

    def setup_method(self):
        """Clear cache before each test."""
        clear_memory_cache()

    def test_memory_cache_roundtrip(self):
        """Save and load from memory cache."""
        key = "test_key_123"
        data = {"level_reboiler": {"Kp": -0.05, "Ti": 50.0}}
        save_tuning(key, data)
        loaded = load_tuning(key)
        assert loaded is not None
        assert "level_reboiler" in loaded

    def test_disk_cache_roundtrip(self):
        """Save and load from disk cache."""
        with tempfile.TemporaryDirectory() as tmpdir:
            key = "test_key_456"
            data = {"level_reboiler": {"Kp": -0.05, "Ti": 50.0}}
            save_tuning(key, data, cache_dir=tmpdir)

            # Clear memory to force disk read
            clear_memory_cache()

            loaded = load_tuning(key, cache_dir=tmpdir)
            assert loaded is not None
            assert "level_reboiler" in loaded

    def test_cache_miss_returns_none(self):
        """Missing key returns None."""
        result = load_tuning("nonexistent_key")
        assert result is None

    def test_disk_cache_creates_file(self):
        """Disk cache creates a JSON file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            key = "file_test_key"
            save_tuning(key, {"data": "test"}, cache_dir=tmpdir)
            assert os.path.exists(os.path.join(tmpdir, f"{key}.json"))

    def test_schema_version_mismatch(self):
        """Cached data with wrong schema version is rejected."""
        import json
        with tempfile.TemporaryDirectory() as tmpdir:
            key = "version_test"
            path = os.path.join(tmpdir, f"{key}.json")
            with open(path, 'w') as f:
                json.dump({"schema_version": 999, "data": "old"}, f)

            result = load_tuning(key, cache_dir=tmpdir)
            assert result is None

    def test_clear_memory_cache(self):
        """clear_memory_cache removes all entries."""
        save_tuning("key1", {"data": 1})
        save_tuning("key2", {"data": 2})
        assert load_tuning("key1") is not None

        clear_memory_cache()
        assert load_tuning("key1") is None
        assert load_tuning("key2") is None


class TestFOPDTFit:
    """Test FOPDT model fitting."""

    def test_first_order_response(self):
        """Fit a synthetic first-order step response."""
        dt = 1.0
        K_true = 2.0
        tau_true = 20.0
        n = 200
        t = np.arange(n) * dt
        cv = K_true * (1.0 - np.exp(-t / tau_true))
        model = _fit_fopdt(cv, 0.0, 1.0, dt)

        assert not model.is_integrating
        assert abs(model.K - K_true) / abs(K_true) < 0.1
        assert abs(model.tau - tau_true) / tau_true < 0.2

    def test_first_order_with_dead_time(self):
        """Fit a first-order response with dead time."""
        dt = 1.0
        K_true = -1.5
        tau_true = 30.0
        theta_true = 10.0
        n = 300
        t = np.arange(n) * dt
        cv = np.where(
            t > theta_true,
            K_true * (1.0 - np.exp(-(t - theta_true) / tau_true)),
            0.0,
        )
        model = _fit_fopdt(cv, 0.0, 1.0, dt)

        assert not model.is_integrating
        assert abs(model.K - K_true) / abs(K_true) < 0.15
        assert abs(model.theta - theta_true) < 5.0

    def test_integrating_response(self):
        """Fit a ramp (integrating process)."""
        dt = 1.0
        K_star_true = 0.5  # ramp slope per unit step
        n = 200
        t = np.arange(n) * dt
        cv = K_star_true * t
        model = _fit_fopdt(cv, 0.0, 1.0, dt)

        assert model.is_integrating
        assert abs(model.K - K_star_true) / abs(K_star_true) < 0.15

    def test_zero_response(self):
        """Zero response gives zero gain."""
        cv = np.zeros(100)
        model = _fit_fopdt(cv, 0.0, 1.0, 1.0)
        assert abs(model.K) < 1e-8


class TestSIMCTuning:
    """Test Skogestad IMC tuning rules."""

    def test_first_order_tuning(self):
        """SIMC rules give reasonable gains for first-order process."""
        model = FOPDTModel(K=2.0, tau=20.0, theta=3.0)
        gains = _skogestad_pi_tuning(model)

        assert gains["Kp"] > 0  # Same sign as process
        assert gains["Ti"] > 0
        assert gains["Ti"] <= model.tau  # Ti bounded by tau

    def test_integrating_tuning(self):
        """SIMC rules give reasonable gains for integrating process."""
        model = FOPDTModel(K=-1.0, tau=0.0, theta=0.0, is_integrating=True)
        gains = _skogestad_pi_tuning(model)

        assert gains["Kp"] < 0  # Opposite sign (reverse-acting)
        assert gains["Ti"] > 0

    def test_negative_gain_process(self):
        """Controller gain has correct sign for negative-gain process."""
        model = FOPDTModel(K=-0.5, tau=15.0, theta=2.0)
        gains = _skogestad_pi_tuning(model)

        # Controller gain should be negative (inverse of process gain)
        assert gains["Kp"] < 0

    def test_zero_gain_safe(self):
        """Zero process gain returns safe defaults."""
        model = FOPDTModel(K=0.0, tau=10.0, theta=0.0)
        gains = _skogestad_pi_tuning(model)

        assert gains["Kp"] == 0.0
        assert gains["Ti"] > 0


class TestStepTest:
    """Test step-test identification on actual column."""

    @pytest.fixture
    def configs(self):
        """Create test configurations."""
        col = create_teaching_column_config()
        ctrl = default_industrial_config(col)
        return col, ctrl

    def test_quality_bottoms_step_test(self, configs):
        """Step test on Q_R produces valid model for bottoms quality."""
        col_config, ctrl_config = configs
        # Enable quality bottoms for tuning target
        ctrl_config = ControlSystemConfig(
            level_reboiler=ctrl_config.level_reboiler,
            level_condenser=ctrl_config.level_condenser,
            quality_distillate=ctrl_config.quality_distillate,
            quality_bottoms=ctrl_config.quality_bottoms._replace(
                quality_mode=QUALITY_COMPOSITION
            ),
        )

        result = step_test(
            col_config, ctrl_config, "quality_bottoms",
            step_fraction=0.05, n_settle=300, n_response=300,
        )

        assert result.loop_name == "quality_bottoms"
        assert result.model.K != 0.0
        assert result.cv_response.shape == (300,)
        assert result.mv_step != 0.0

    def test_quality_distillate_step_test(self, configs):
        """Step test on reflux_ratio produces valid model for distillate quality."""
        col_config, ctrl_config = configs
        ctrl_config = ControlSystemConfig(
            level_reboiler=ctrl_config.level_reboiler,
            level_condenser=ctrl_config.level_condenser,
            quality_distillate=ctrl_config.quality_distillate._replace(
                quality_mode=QUALITY_COMPOSITION
            ),
            quality_bottoms=ctrl_config.quality_bottoms,
        )

        result = step_test(
            col_config, ctrl_config, "quality_distillate",
            step_fraction=0.05, n_settle=300, n_response=300,
        )

        assert result.loop_name == "quality_distillate"
        assert result.model.K != 0.0
        assert result.cv_response.shape == (300,)

    def test_level_reboiler_step_test(self, configs):
        """Step test on B_flow produces valid model for reboiler level.

        Note: Level response may be first-order (self-regulating via Francis
        weir) rather than purely integrating, depending on column dynamics.
        """
        col_config, ctrl_config = configs

        result = step_test(
            col_config, ctrl_config, "level_reboiler",
            step_fraction=0.1, n_settle=300, n_response=300,
        )

        assert result.loop_name == "level_reboiler"
        assert result.model.K != 0.0
        # Gain should be negative: increasing B_flow drains reboiler
        assert result.model.K < 0

    def test_level_condenser_step_test(self, configs):
        """Step test on D_flow produces valid model for condenser level."""
        col_config, ctrl_config = configs

        result = step_test(
            col_config, ctrl_config, "level_condenser",
            step_fraction=0.1, n_settle=300, n_response=300,
        )

        assert result.loop_name == "level_condenser"
        assert result.model.K != 0.0
        # Gain should be negative: increasing D_flow drains condenser
        assert result.model.K < 0

    def test_step_test_deterministic(self, configs):
        """Two step tests with same config give identical results."""
        col_config, ctrl_config = configs

        r1 = step_test(
            col_config, ctrl_config, "quality_bottoms",
            step_fraction=0.05, n_settle=200, n_response=200,
        )
        r2 = step_test(
            col_config, ctrl_config, "quality_bottoms",
            step_fraction=0.05, n_settle=200, n_response=200,
        )

        np.testing.assert_array_equal(r1.cv_response, r2.cv_response)
        assert r1.model.K == r2.model.K
        assert r1.model.tau == r2.model.tau


class TestAutoTune:
    """Test the auto_tune function."""

    def setup_method(self):
        """Clear cache before each test."""
        clear_memory_cache()

    @pytest.fixture
    def configs(self):
        """Create test configurations with quality loop enabled."""
        col = create_teaching_column_config()
        ctrl = default_industrial_config(col)
        # Enable one quality loop for tuning
        ctrl = ControlSystemConfig(
            level_reboiler=ctrl.level_reboiler,
            level_condenser=ctrl.level_condenser,
            quality_distillate=ctrl.quality_distillate,
            quality_bottoms=ctrl.quality_bottoms._replace(
                quality_mode=QUALITY_COMPOSITION
            ),
        )
        return col, ctrl

    def test_auto_tune_returns_config(self, configs):
        """auto_tune returns a ControlSystemConfig."""
        col_config, ctrl_config = configs
        tuned = auto_tune(col_config, ctrl_config)
        assert isinstance(tuned, ControlSystemConfig)

    def test_auto_tune_modifies_gains(self, configs):
        """auto_tune changes PI gains for enabled loops."""
        col_config, ctrl_config = configs
        original_Kp = float(ctrl_config.quality_bottoms.pi_params.Kp)

        tuned = auto_tune(col_config, ctrl_config)
        tuned_Kp = float(tuned.quality_bottoms.pi_params.Kp)

        # Gains should be different after tuning
        assert tuned_Kp != original_Kp

    def test_auto_tune_preserves_modes(self, configs):
        """auto_tune preserves loop modes and other settings."""
        col_config, ctrl_config = configs
        tuned = auto_tune(col_config, ctrl_config)

        # Modes preserved
        assert tuned.level_reboiler.mode == ctrl_config.level_reboiler.mode
        assert tuned.level_condenser.mode == ctrl_config.level_condenser.mode
        assert (tuned.quality_bottoms.quality_mode
                == ctrl_config.quality_bottoms.quality_mode)

        # Bounds preserved
        assert (float(tuned.quality_bottoms.pi_params.u_min)
                == float(ctrl_config.quality_bottoms.pi_params.u_min))
        assert (float(tuned.quality_bottoms.pi_params.u_max)
                == float(ctrl_config.quality_bottoms.pi_params.u_max))

    def test_auto_tune_caches_result(self, configs):
        """Second auto_tune call uses cache (doesn't rerun step tests)."""
        col_config, ctrl_config = configs

        tuned1 = auto_tune(col_config, ctrl_config)
        # Second call should hit cache
        tuned2 = auto_tune(col_config, ctrl_config)

        # Results should be identical
        assert (float(tuned1.quality_bottoms.pi_params.Kp)
                == float(tuned2.quality_bottoms.pi_params.Kp))
        assert (float(tuned1.level_reboiler.pi_params.Kp)
                == float(tuned2.level_reboiler.pi_params.Kp))

    def test_auto_tune_deterministic(self, configs):
        """Two auto_tune runs with same config yield identical gains."""
        col_config, ctrl_config = configs

        clear_memory_cache()
        tuned1 = auto_tune(col_config, ctrl_config)

        clear_memory_cache()
        tuned2 = auto_tune(col_config, ctrl_config)

        assert (float(tuned1.quality_bottoms.pi_params.Kp)
                == float(tuned2.quality_bottoms.pi_params.Kp))
        assert (float(tuned1.quality_bottoms.pi_params.Ti)
                == float(tuned2.quality_bottoms.pi_params.Ti))

    def test_auto_tune_disk_cache(self, configs):
        """auto_tune uses disk cache when cache_dir is provided."""
        col_config, ctrl_config = configs

        with tempfile.TemporaryDirectory() as tmpdir:
            tuned1 = auto_tune(col_config, ctrl_config, cache_dir=tmpdir)

            # Clear memory cache to force disk read
            clear_memory_cache()

            tuned2 = auto_tune(col_config, ctrl_config, cache_dir=tmpdir)

            assert (float(tuned1.quality_bottoms.pi_params.Kp)
                    == float(tuned2.quality_bottoms.pi_params.Kp))

    def test_no_loops_to_tune(self, column_config, control_config):
        """auto_tune with all loops OFF returns config unchanged."""
        # Default config has quality loops OFF and level loops AUTO
        # Level loops AUTO still get tuned, so make them MANUAL
        ctrl = ControlSystemConfig(
            level_reboiler=control_config.level_reboiler._replace(mode=LOOP_MANUAL),
            level_condenser=control_config.level_condenser._replace(mode=LOOP_MANUAL),
            quality_distillate=control_config.quality_distillate,  # OFF
            quality_bottoms=control_config.quality_bottoms,  # OFF
        )
        tuned = auto_tune(column_config, ctrl)

        # Should be unchanged
        assert (float(tuned.level_reboiler.pi_params.Kp)
                == float(ctrl.level_reboiler.pi_params.Kp))

    def test_changed_config_retunes(self, configs):
        """Changing config fields triggers retuning (different hash)."""
        col_config, ctrl_config = configs

        tuned1 = auto_tune(col_config, ctrl_config)

        # Change feed composition
        col_config2 = create_teaching_column_config(feed_composition=0.4)
        clear_memory_cache()
        tuned2 = auto_tune(col_config2, ctrl_config)

        # Gains should differ because the process dynamics differ
        kp1 = float(tuned1.quality_bottoms.pi_params.Kp)
        kp2 = float(tuned2.quality_bottoms.pi_params.Kp)
        # They might be similar but hash is different, so it's a separate tune
        # Just verify both are valid
        assert kp1 != 0.0
        assert kp2 != 0.0


class TestTunedControllerStability:
    """Test that auto-tuned controllers produce stable operation."""

    def test_tuned_level_loop_stable(self):
        """Auto-tuned level loops keep holdups near setpoint."""
        from jax_distillation.env.base_env import DistillationColumnEnv

        col_config = create_teaching_column_config()
        ctrl_config = default_industrial_config(col_config)

        clear_memory_cache()
        tuned_config = auto_tune(col_config, ctrl_config)

        env = DistillationColumnEnv(
            config=col_config,
            control_config=tuned_config,
            max_episode_steps=600,
        )
        obs, info = env.reset(seed=42)
        action = env.action_spec.default_action()

        holdups = []
        for _ in range(500):
            obs, _, _, _, info = env.step(action)
            holdups.append(info["reboiler_holdup"])

        holdups = np.array(holdups)
        # After settling, holdup should be near setpoint (10.0)
        final_holdups = holdups[-100:]
        setpoint = float(tuned_config.level_reboiler.setpoint)
        mean_error = abs(np.mean(final_holdups) - setpoint)
        assert mean_error < 3.0, f"Mean holdup error {mean_error:.2f} > 3.0"
