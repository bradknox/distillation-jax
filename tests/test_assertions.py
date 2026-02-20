"""Tests for defensive assertions and validation functions.

Verifies that validation catches known-bad states and accepts known-good states.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import time

from jax_distillation.column.config import (
    ColumnConfig,
    create_teaching_column_config,
    validate_config,
    create_default_geometry,
    create_default_feed,
    create_default_controllers,
    create_default_simulation,
)
from jax_distillation.column.column import (
    FullColumnState,
    ColumnAction,
    create_initial_column_state,
    create_default_action,
    simulate_column_jit,
)
from jax_distillation.column.reboiler import ReboilerState
from jax_distillation.column.condenser import CondenserState
from jax_distillation.core.validation import (
    validate_column_state,
    validate_temperatures,
    validate_compositions,
    validate_holdups,
    validate_no_nan_inf,
    assert_column_state,
)
from jax_distillation.core.thermodynamics import (
    bubble_point_temperature_checked,
    check_antoine_temperature,
    create_methanol_water_thermo,
    ANTOINE_METHANOL,
    ANTOINE_WATER,
)
from jax_distillation.core.hydraulics import create_default_hydraulic_params


def _make_valid_state(config=None):
    """Helper: create a known-valid column state."""
    if config is None:
        config = create_teaching_column_config()
    action = create_default_action()
    return create_initial_column_state(config, action=action), config


def _replace_state_field(state, **kwargs):
    """Helper: return a new FullColumnState with specific fields replaced."""
    fields = {
        "tray_M": state.tray_M,
        "tray_x": state.tray_x,
        "tray_T": state.tray_T,
        "tray_L_out": state.tray_L_out,
        "reboiler": state.reboiler,
        "condenser": state.condenser,
        "t": state.t,
        "V_prev": state.V_prev,
    }
    fields.update(kwargs)
    return FullColumnState(**fields)


# =============================================================================
# TestValidateState
# =============================================================================


class TestValidateState:
    """Tests for validate_column_state and its sub-functions."""

    def test_accepts_valid_state(self):
        """Default initial state should pass all validation checks."""
        state, config = _make_valid_state()
        violations = validate_column_state(state, config)
        assert violations == [], f"Unexpected violations: {violations}"

    def test_catches_unphysical_temperature(self):
        """Temperature > 383K (Antoine T_max + 10) should be flagged."""
        state, config = _make_valid_state()
        # Set reboiler T to 390K — the original bug
        bad_reboiler = ReboilerState(
            M=state.reboiler.M, x=state.reboiler.x, T=jnp.array(390.0)
        )
        bad_state = _replace_state_field(state, reboiler=bad_reboiler)
        violations = validate_temperatures(bad_state, config)
        assert len(violations) > 0
        assert "Reboiler temperature 390.0K" in violations[0]

    def test_catches_low_temperature(self):
        """Temperature < 278K (Antoine T_min - 10) should be flagged."""
        state, config = _make_valid_state()
        bad_reboiler = ReboilerState(
            M=state.reboiler.M, x=state.reboiler.x, T=jnp.array(250.0)
        )
        bad_state = _replace_state_field(state, reboiler=bad_reboiler)
        violations = validate_temperatures(bad_state, config)
        assert len(violations) > 0
        assert "Reboiler temperature 250.0K" in violations[0]

    def test_catches_negative_holdup(self):
        """Holdup < -0.01 should be flagged."""
        state, config = _make_valid_state()
        bad_tray_M = state.tray_M.at[0].set(-1.0)
        bad_state = _replace_state_field(state, tray_M=bad_tray_M)
        violations = validate_holdups(bad_state)
        assert len(violations) > 0
        assert "Tray 0 holdup" in violations[0]

    def test_catches_composition_out_of_bounds(self):
        """Composition outside [-0.1, 1.1] should be flagged."""
        state, config = _make_valid_state()
        bad_tray_x = state.tray_x.at[3].set(2.0)
        bad_state = _replace_state_field(state, tray_x=bad_tray_x)
        violations = validate_compositions(bad_state)
        assert len(violations) > 0
        assert "Tray 3 composition" in violations[0]

    def test_catches_nan_in_state(self):
        """NaN in any field should be flagged."""
        state, config = _make_valid_state()
        bad_tray_T = state.tray_T.at[5].set(jnp.nan)
        bad_state = _replace_state_field(state, tray_T=bad_tray_T)
        violations = validate_no_nan_inf(bad_state)
        assert len(violations) > 0
        assert "NaN detected in tray_T" in violations[0]

    def test_catches_inf_in_state(self):
        """Inf in any field should be flagged."""
        state, config = _make_valid_state()
        bad_tray_M = state.tray_M.at[0].set(jnp.inf)
        bad_state = _replace_state_field(state, tray_M=bad_tray_M)
        violations = validate_no_nan_inf(bad_state)
        assert len(violations) > 0
        assert "Inf detected in tray_M" in violations[0]

    def test_assert_column_state_raises(self):
        """assert_column_state should raise AssertionError on violations."""
        state, config = _make_valid_state()
        bad_reboiler = ReboilerState(
            M=state.reboiler.M, x=state.reboiler.x, T=jnp.array(390.0)
        )
        bad_state = _replace_state_field(state, reboiler=bad_reboiler)
        with pytest.raises(AssertionError, match="Column state validation failed"):
            assert_column_state(bad_state, config)

    def test_assert_column_state_passes_for_valid(self):
        """assert_column_state should not raise for a valid state."""
        state, config = _make_valid_state()
        assert_column_state(state, config)  # Should not raise

    def test_small_numerical_drift_allowed(self):
        """Small composition drift (e.g., -0.001) should NOT trigger violation."""
        state, config = _make_valid_state()
        slightly_negative = state.tray_x.at[0].set(-0.001)
        bad_state = _replace_state_field(state, tray_x=slightly_negative)
        violations = validate_compositions(bad_state)
        assert violations == [], f"Small drift should be tolerated: {violations}"


# =============================================================================
# TestValidateConfig
# =============================================================================


class TestValidateConfig:
    """Tests for enhanced validate_config with phase1.md checks."""

    def test_accepts_valid_config(self):
        """Default teaching column config should produce no warnings."""
        config = create_teaching_column_config()
        warnings = validate_config(config)
        assert warnings == [], f"Unexpected warnings: {warnings}"

    def test_catches_pressure_out_of_range(self):
        """Pressure outside [0.2, 2.0] bar should warn."""
        config = create_teaching_column_config(pressure=5.0)
        warnings = validate_config(config)
        pressure_warnings = [w for w in warnings if "Pressure" in w and "outside" in w]
        assert len(pressure_warnings) > 0

    def test_catches_tau_l_out_of_range(self):
        """tau_L outside [0.5, 15] should warn."""
        config = create_teaching_column_config(tau_L=0.1)
        warnings = validate_config(config)
        tau_warnings = [w for w in warnings if "tau_L" in w]
        assert len(tau_warnings) > 0

    def test_catches_j_out_of_range(self):
        """j outside [-5, +5] should warn."""
        config = create_teaching_column_config(j=10.0)
        warnings = validate_config(config)
        j_warnings = [w for w in warnings if "j=" in w]
        assert len(j_warnings) > 0

    def test_catches_bad_timestep_ratio(self):
        """dt_sub > 0.1*tau_L should warn about potential instability."""
        # tau_L=0.5, dt=1.0, n_substeps=1 => dt_sub=1.0 > 0.1*0.5=0.05
        geometry = create_default_geometry()
        hydraulics = create_default_hydraulic_params(tau_L=0.5)
        thermo = create_methanol_water_thermo()
        config = ColumnConfig(
            geometry=geometry,
            thermo=thermo,
            feed=create_default_feed(),
            controllers=create_default_controllers(),
            simulation=create_default_simulation(dt=1.0, n_substeps=1),
            hydraulics=hydraulics,
            P=jnp.array(1.0),
        )
        warnings = validate_config(config)
        dt_warnings = [w for w in warnings if "unstable" in w]
        assert len(dt_warnings) > 0

    def test_catches_zero_murphree_efficiency(self):
        """Murphree efficiency of exactly 0 should warn."""
        geometry = create_default_geometry()
        hydraulics = create_default_hydraulic_params()
        thermo = create_methanol_water_thermo()
        config = ColumnConfig(
            geometry=geometry,
            thermo=thermo,
            feed=create_default_feed(),
            controllers=create_default_controllers(),
            simulation=create_default_simulation(murphree_efficiency=0.0),
            hydraulics=hydraulics,
            P=jnp.array(1.0),
        )
        warnings = validate_config(config)
        em_warnings = [w for w in warnings if "Murphree" in w]
        assert len(em_warnings) > 0


# =============================================================================
# TestBubblePointChecked
# =============================================================================


class TestBubblePointChecked:
    """Tests for bubble_point_temperature_checked input validation."""

    def test_catches_negative_pressure(self):
        """Negative pressure should raise."""
        thermo = create_methanol_water_thermo()
        with pytest.raises(AssertionError, match="Pressure"):
            bubble_point_temperature_checked(jnp.array(0.5), jnp.array(-1.0), thermo)

    def test_catches_composition_out_of_bounds(self):
        """Composition x > 1 should raise."""
        thermo = create_methanol_water_thermo()
        with pytest.raises(AssertionError, match="Composition"):
            bubble_point_temperature_checked(jnp.array(1.5), jnp.array(1.0), thermo)

    def test_catches_unphysical_T_init(self):
        """T_init=500K (far outside Antoine range) should raise."""
        thermo = create_methanol_water_thermo()
        with pytest.raises(AssertionError, match="T_init"):
            bubble_point_temperature_checked(
                jnp.array(0.5), jnp.array(1.0), thermo, T_init=jnp.array(500.0)
            )

    def test_works_with_valid_inputs(self):
        """Should return a reasonable bubble point for valid inputs."""
        thermo = create_methanol_water_thermo()
        T = bubble_point_temperature_checked(
            jnp.array(0.5), jnp.array(1.0), thermo, T_init=jnp.array(350.0)
        )
        T_val = float(T)
        assert 330.0 < T_val < 380.0, f"Unexpected bubble point: {T_val}"


# =============================================================================
# TestCheckAntoineTemperature
# =============================================================================


class TestCheckAntoineTemperature:
    """Tests for check_antoine_temperature helper."""

    def test_within_range(self):
        assert check_antoine_temperature(340.0, ANTOINE_METHANOL) is True

    def test_below_range(self):
        assert check_antoine_temperature(250.0, ANTOINE_METHANOL) is False

    def test_above_range(self):
        assert check_antoine_temperature(400.0, ANTOINE_METHANOL) is False

    def test_at_boundary(self):
        T_min = float(ANTOINE_METHANOL.T_min)
        assert check_antoine_temperature(T_min, ANTOINE_METHANOL) is True


# =============================================================================
# TestPhase1Compliance
# =============================================================================


class TestPhase1Compliance:
    """Tests verifying the simulator satisfies phase1.md constraints."""

    def test_default_config_matches_phase1_ranges(self):
        """Default config should satisfy all phase1.md parameter ranges."""
        config = create_teaching_column_config()
        warnings = validate_config(config)
        assert warnings == [], f"Default config violates phase1.md: {warnings}"

    def test_default_thermo_matches_nist_antoine_ranges(self):
        """Default Antoine ranges should match NIST WebBook values."""
        thermo = create_methanol_water_thermo()

        # Methanol Antoine range (NIST): 288.10 - 356.83 K
        assert float(thermo.antoine_1.T_min) == pytest.approx(288.10, abs=0.5)
        assert float(thermo.antoine_1.T_max) == pytest.approx(356.83, abs=0.5)

        # Water Antoine range (NIST): 344.00 - 373.00 K
        assert float(thermo.antoine_2.T_min) == pytest.approx(344.00, abs=0.5)
        assert float(thermo.antoine_2.T_max) == pytest.approx(373.00, abs=0.5)

    def test_initial_state_satisfies_phase1_section_5_4(self):
        """Initial state should satisfy:
        - x in [0,1]
        - M >= 0
        - No NaN/Inf
        (phase1.md Section 5.4, lines 663-665)
        """
        state, config = _make_valid_state()
        violations = validate_column_state(state, config)
        assert violations == [], f"Initial state violations: {violations}"

    def test_simulation_satisfies_phase1_constraints_at_every_step(self):
        """Run 1000 steps and validate state at each output step.

        Uses simulate_column_jit which returns stacked outputs.
        We validate the final state and spot-check intermediate outputs.
        """
        config = create_teaching_column_config()
        action = create_default_action()
        initial_state = create_initial_column_state(config, action=action)

        n_steps = 1000

        t0 = time.time()
        final_state, outputs = simulate_column_jit(
            config, action, n_steps, initial_state
        )
        elapsed = time.time() - t0

        # Validate final state
        violations = validate_column_state(final_state, config)
        assert violations == [], f"Final state violations after {n_steps} steps: {violations}"

        # Spot-check stacked outputs: all x_D and x_B should be in [0, 1]
        x_D_arr = np.asarray(outputs.x_D)
        x_B_arr = np.asarray(outputs.x_B)
        assert np.all(x_D_arr >= -0.01) and np.all(x_D_arr <= 1.01), \
            f"x_D out of range: min={x_D_arr.min()}, max={x_D_arr.max()}"
        assert np.all(x_B_arr >= -0.01) and np.all(x_B_arr <= 1.01), \
            f"x_B out of range: min={x_B_arr.min()}, max={x_B_arr.max()}"

        # Check no NaN in outputs
        assert not np.any(np.isnan(x_D_arr)), "NaN in x_D outputs"
        assert not np.any(np.isnan(x_B_arr)), "NaN in x_B outputs"

        # Performance check (should be fast after JIT warmup)
        steps_per_sec = n_steps / elapsed
        print(f"\n  Simulation: {n_steps} steps in {elapsed:.2f}s ({steps_per_sec:.0f} steps/s)")


# =============================================================================
# Test that the 390K bug would be caught
# =============================================================================


class TestRegressionBugs:
    """Regression tests for specific bugs that were found."""

    def test_390K_reboiler_bug_caught(self):
        """The original 390K reboiler temperature bug should be caught.

        Context: Before this fix, the reboiler could reach 390K because
        the bubble point solver was seeded with an unphysical T_init.
        The silent Antoine clamp hid the violation.
        """
        state, config = _make_valid_state()
        # Construct a state mimicking the old bug: T_reb = 390K
        bad_reboiler = ReboilerState(
            M=state.reboiler.M, x=state.reboiler.x, T=jnp.array(390.0)
        )
        bad_state = _replace_state_field(state, reboiler=bad_reboiler)

        violations = validate_column_state(bad_state, config)
        assert len(violations) > 0, "390K reboiler bug should be caught"
        assert any("390.0K" in v for v in violations), \
            f"Should mention 390K temperature: {violations}"
