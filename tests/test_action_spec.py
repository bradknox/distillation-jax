"""Tests for action specification system.

Tests cover:
- Default config produces legacy-compatible 4D action space
- Level loops AUTO removes B/D from action space
- Quality loops swap MV for setpoint
- encode/decode roundtrip
- Box space validity
"""

import numpy as np
import pytest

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
from jax_distillation.control.action_spec import (
    ActionDim,
    ActionSpec,
    build_action_spec,
)


class TestDefaultConfig:
    """Test action spec from default industrial config."""

    def test_default_gives_2d_space(self):
        """Default config (level AUTO, quality OFF) gives Q_R + reflux_ratio."""
        config = default_industrial_config()
        spec = build_action_spec(config)

        # Level loops AUTO -> no B_flow or D_flow
        # Quality loops OFF -> Q_R and reflux_ratio
        assert spec.n_dims == 2
        assert "Q_R" in spec.names
        assert "reflux_ratio" in spec.names

    def test_default_box_space_shape(self):
        """Box space should have correct shape."""
        config = default_industrial_config()
        spec = build_action_spec(config)
        box = spec.box_space()

        assert box.shape == (2,)
        assert box.dtype == np.float32


class TestManualLevelLoops:
    """Test action spec with manual level control."""

    def test_manual_levels_adds_flows(self):
        """Manual level loops should add B_flow and D_flow to action space."""
        config = ControlSystemConfig(
            level_reboiler=default_level_loop_config(mode=LOOP_MANUAL),
            level_condenser=default_level_loop_config(mode=LOOP_MANUAL),
            quality_distillate=default_quality_loop_config(quality_mode=QUALITY_OFF),
            quality_bottoms=default_quality_loop_config(quality_mode=QUALITY_OFF),
        )
        spec = build_action_spec(config)

        # Should have Q_R, reflux_ratio, B_flow, D_flow
        assert spec.n_dims == 4
        assert "Q_R" in spec.names
        assert "reflux_ratio" in spec.names
        assert "B_flow" in spec.names
        assert "D_flow" in spec.names

    def test_one_manual_one_auto(self):
        """Mixed level modes: only manual loop adds to action space."""
        config = ControlSystemConfig(
            level_reboiler=default_level_loop_config(mode=LOOP_MANUAL),
            level_condenser=default_level_loop_config(mode=LOOP_AUTO),
            quality_distillate=default_quality_loop_config(quality_mode=QUALITY_OFF),
            quality_bottoms=default_quality_loop_config(quality_mode=QUALITY_OFF),
        )
        spec = build_action_spec(config)

        assert spec.n_dims == 3
        assert "B_flow" in spec.names
        assert "D_flow" not in spec.names


class TestQualityLoops:
    """Test action spec with quality control enabled."""

    def test_temperature_quality_swaps_mv_for_setpoint(self):
        """Temperature quality mode swaps reflux_ratio for T_top_setpoint."""
        config = ControlSystemConfig(
            level_reboiler=default_level_loop_config(mode=LOOP_AUTO),
            level_condenser=default_level_loop_config(mode=LOOP_AUTO),
            quality_distillate=default_quality_loop_config(
                quality_mode=QUALITY_TEMPERATURE,
                setpoint=340.0,
            ),
            quality_bottoms=default_quality_loop_config(quality_mode=QUALITY_OFF),
        )
        spec = build_action_spec(config)

        assert spec.n_dims == 2
        assert "T_top_setpoint" in spec.names
        assert "reflux_ratio" not in spec.names
        assert "Q_R" in spec.names

    def test_composition_quality_bottom(self):
        """Composition quality for bottoms swaps Q_R for x_B_setpoint."""
        config = ControlSystemConfig(
            level_reboiler=default_level_loop_config(mode=LOOP_AUTO),
            level_condenser=default_level_loop_config(mode=LOOP_AUTO),
            quality_distillate=default_quality_loop_config(quality_mode=QUALITY_OFF),
            quality_bottoms=default_quality_loop_config(
                quality_mode=QUALITY_COMPOSITION,
                setpoint=0.05,
            ),
        )
        spec = build_action_spec(config)

        assert spec.n_dims == 2
        assert "x_B_setpoint" in spec.names
        assert "Q_R" not in spec.names
        assert "reflux_ratio" in spec.names

    def test_two_point_temperature_control(self):
        """Both quality loops ON (temperature) gives two setpoints."""
        config = ControlSystemConfig(
            level_reboiler=default_level_loop_config(mode=LOOP_AUTO),
            level_condenser=default_level_loop_config(mode=LOOP_AUTO),
            quality_distillate=default_quality_loop_config(
                quality_mode=QUALITY_TEMPERATURE,
                setpoint=340.0,
            ),
            quality_bottoms=default_quality_loop_config(
                quality_mode=QUALITY_TEMPERATURE,
                setpoint=365.0,
            ),
        )
        spec = build_action_spec(config)

        assert spec.n_dims == 2
        assert "T_top_setpoint" in spec.names
        assert "T_bottom_setpoint" in spec.names
        assert "Q_R" not in spec.names
        assert "reflux_ratio" not in spec.names

    def test_full_manual_config(self):
        """Everything manual gives maximum action dimensions."""
        config = ControlSystemConfig(
            level_reboiler=default_level_loop_config(mode=LOOP_MANUAL),
            level_condenser=default_level_loop_config(mode=LOOP_MANUAL),
            quality_distillate=default_quality_loop_config(quality_mode=QUALITY_OFF),
            quality_bottoms=default_quality_loop_config(quality_mode=QUALITY_OFF),
        )
        spec = build_action_spec(config)

        assert spec.n_dims == 4
        names = spec.names
        assert "Q_R" in names
        assert "reflux_ratio" in names
        assert "B_flow" in names
        assert "D_flow" in names


class TestEncodeDecodeRoundtrip:
    """Test encode/decode are inverse operations."""

    def test_roundtrip(self):
        """encode(decode(action)) should give back the same action."""
        config = default_industrial_config()
        spec = build_action_spec(config)

        original = np.array([5000.0, 3.0], dtype=np.float32)
        named = spec.decode(original)
        reconstructed = spec.encode(named)

        np.testing.assert_allclose(reconstructed, original, rtol=1e-6)

    def test_encode_missing_key_uses_default(self):
        """Missing keys in encode should use default values."""
        config = default_industrial_config()
        spec = build_action_spec(config)

        action = spec.encode({"Q_R": 8000.0})
        named = spec.decode(action)

        assert named["Q_R"] == pytest.approx(8000.0, rel=1e-5)
        # reflux_ratio should be default
        rr_dim = [d for d in spec.dims if d.name == "reflux_ratio"][0]
        assert named["reflux_ratio"] == pytest.approx(rr_dim.default, rel=1e-5)

    def test_decode_correct_names(self):
        """Decoded dict should have the correct keys."""
        config = ControlSystemConfig(
            level_reboiler=default_level_loop_config(mode=LOOP_MANUAL),
            level_condenser=default_level_loop_config(mode=LOOP_AUTO),
            quality_distillate=default_quality_loop_config(
                quality_mode=QUALITY_TEMPERATURE
            ),
            quality_bottoms=default_quality_loop_config(quality_mode=QUALITY_OFF),
        )
        spec = build_action_spec(config)
        action = spec.default_action()
        named = spec.decode(action)

        assert set(named.keys()) == {"Q_R", "T_top_setpoint", "B_flow"}


class TestBoxSpaceValidity:
    """Test that generated Box spaces are valid."""

    def test_low_less_than_high(self):
        """All action dimensions should have low < high."""
        config = default_industrial_config()
        spec = build_action_spec(config)
        box = spec.box_space()

        assert np.all(box.low < box.high)

    def test_default_within_bounds(self):
        """Default action should be within bounds."""
        config = default_industrial_config()
        spec = build_action_spec(config)
        box = spec.box_space()
        default = spec.default_action()

        assert box.contains(default)

    def test_to_dicts_serializable(self):
        """to_dicts should produce serializable output."""
        config = default_industrial_config()
        spec = build_action_spec(config)
        dicts = spec.to_dicts()

        assert len(dicts) == spec.n_dims
        for d in dicts:
            assert "name" in d
            assert "low" in d
            assert "high" in d
            assert isinstance(d["name"], str)
            assert isinstance(d["low"], float)

    def test_all_configs_produce_valid_spaces(self):
        """Multiple config variations should all produce valid Box spaces."""
        configs = [
            default_industrial_config(),
            ControlSystemConfig(
                level_reboiler=default_level_loop_config(mode=LOOP_MANUAL),
                level_condenser=default_level_loop_config(mode=LOOP_MANUAL),
                quality_distillate=default_quality_loop_config(
                    quality_mode=QUALITY_TEMPERATURE
                ),
                quality_bottoms=default_quality_loop_config(
                    quality_mode=QUALITY_TEMPERATURE
                ),
            ),
            ControlSystemConfig(
                level_reboiler=default_level_loop_config(mode=LOOP_AUTO),
                level_condenser=default_level_loop_config(mode=LOOP_AUTO),
                quality_distillate=default_quality_loop_config(
                    quality_mode=QUALITY_COMPOSITION,
                    setpoint=0.95,
                ),
                quality_bottoms=default_quality_loop_config(
                    quality_mode=QUALITY_COMPOSITION,
                    setpoint=0.05,
                ),
            ),
        ]

        for cfg in configs:
            spec = build_action_spec(cfg)
            box = spec.box_space()
            assert box.shape[0] >= 2  # At least 2 dims always
            assert np.all(box.low < box.high)
            assert box.contains(spec.default_action())
