"""Tests verifying reboiler temperature stays within physical bounds.

These tests verify the fix for the bug where the Newton solver in
bubble_point_temperature could get trapped at unphysical temperatures
(>373K for methanol-water at 1 bar) due to the flat Antoine
extrapolation region.
"""

import jax
import jax.numpy as jnp
import pytest

from jax_distillation.column.config import create_teaching_column_config
from jax_distillation.column.column import (
    FullColumnState,
    ColumnAction,
    column_step,
    create_initial_column_state,
    create_default_action,
    simulate_column_jit,
)
from jax_distillation.core.thermodynamics import bubble_point_temperature


# Physical bounds for methanol-water at 1 bar
T_MIN_PHYSICAL = 337.0  # Pure methanol boiling point ~337.7K
T_MAX_PHYSICAL = 373.5  # Pure water boiling point ~373.15K, with small margin


def _get_config():
    """Create default teaching column config."""
    return create_teaching_column_config()


def _collect_temperatures(config, action, initial_state, n_steps):
    """Run simulation and collect reboiler/condenser/tray temperatures at each step.

    Uses jax.lax.scan for efficiency (no Python loop).
    Returns arrays of shape (n_steps,) for reboiler and condenser T,
    and (n_steps, n_trays) for tray T.
    """

    def step_fn(state, _):
        new_state, outputs = column_step(state, action, config)
        temps = {
            "reboiler_T": new_state.reboiler.T,
            "condenser_T": new_state.condenser.T,
            "tray_T": new_state.tray_T,
        }
        return new_state, temps

    final_state, temp_history = jax.lax.scan(
        step_fn, initial_state, None, length=n_steps
    )
    return final_state, temp_history


class TestPhysicalBounds:
    """Test 1: All temperatures within physical bounds after reset."""

    def test_initial_reboiler_temperature_in_bounds(self):
        """Reboiler temperature must be within [337K, 373K] at initialization."""
        config = _get_config()
        state = create_initial_column_state(config)

        T_reb = float(state.reboiler.T)
        assert T_reb >= T_MIN_PHYSICAL, (
            f"Reboiler T={T_reb:.1f}K below physical min {T_MIN_PHYSICAL}K"
        )
        assert T_reb <= T_MAX_PHYSICAL, (
            f"Reboiler T={T_reb:.1f}K above physical max {T_MAX_PHYSICAL}K"
        )

    def test_initial_condenser_temperature_in_bounds(self):
        """Condenser temperature must be within [337K, 373K] at initialization."""
        config = _get_config()
        state = create_initial_column_state(config)

        T_cond = float(state.condenser.T)
        assert T_cond >= T_MIN_PHYSICAL, (
            f"Condenser T={T_cond:.1f}K below physical min {T_MIN_PHYSICAL}K"
        )
        assert T_cond <= T_MAX_PHYSICAL, (
            f"Condenser T={T_cond:.1f}K above physical max {T_MAX_PHYSICAL}K"
        )

    def test_initial_tray_temperatures_in_bounds(self):
        """All tray temperatures must be within [337K, 373K] at initialization."""
        config = _get_config()
        state = create_initial_column_state(config)

        for i in range(config.geometry.n_trays):
            T_tray = float(state.tray_T[i])
            assert T_tray >= T_MIN_PHYSICAL, (
                f"Tray {i} T={T_tray:.1f}K below physical min {T_MIN_PHYSICAL}K"
            )
            assert T_tray <= T_MAX_PHYSICAL, (
                f"Tray {i} T={T_tray:.1f}K above physical max {T_MAX_PHYSICAL}K"
            )


class TestInitialConsistency:
    """Test 2: Initial reboiler T matches bubble_point_temperature(x_reb, P)."""

    def test_reboiler_temperature_matches_bubble_point(self):
        """Reboiler T should match bubble_point(x_reb) within 0.1K."""
        config = _get_config()
        state = create_initial_column_state(config)

        T_expected = float(bubble_point_temperature(
            state.reboiler.x, config.P, config.thermo, T_init=jnp.array(350.0)
        ))
        T_actual = float(state.reboiler.T)

        assert abs(T_actual - T_expected) < 0.1, (
            f"Reboiler T={T_actual:.2f}K doesn't match "
            f"bubble_point={T_expected:.2f}K (diff={abs(T_actual - T_expected):.3f}K)"
        )

    def test_condenser_temperature_matches_bubble_point(self):
        """Condenser T should match bubble_point(x_cond) within 0.1K."""
        config = _get_config()
        state = create_initial_column_state(config)

        T_expected = float(bubble_point_temperature(
            state.condenser.x, config.P, config.thermo, T_init=jnp.array(350.0)
        ))
        T_actual = float(state.condenser.T)

        assert abs(T_actual - T_expected) < 0.1, (
            f"Condenser T={T_actual:.2f}K doesn't match "
            f"bubble_point={T_expected:.2f}K (diff={abs(T_actual - T_expected):.3f}K)"
        )


class TestStepResponse:
    """Test 3: Step response — reduce Q_R and verify smooth, bounded response."""

    def test_qr_reduction_smooth_response(self):
        """Reducing Q_R should produce a smooth temperature decrease, not a jump."""
        config = _get_config()
        state = create_initial_column_state(config)
        action_default = create_default_action()

        # Run to steady state with default Q_R (500 steps)
        state, _ = _collect_temperatures(config, action_default, state, 500)

        # Reduce Q_R to minimum (1000W)
        action_low_qr = ColumnAction(
            Q_R=jnp.array(1000.0),
            reflux_ratio=action_default.reflux_ratio,
            B_setpoint=action_default.B_setpoint,
            D_setpoint=action_default.D_setpoint,
        )

        # Run with reduced Q_R and collect temperatures
        state, temps = _collect_temperatures(config, action_low_qr, state, 500)

        reb_T = temps["reboiler_T"]

        # Check all temperatures stay within physical bounds
        assert float(jnp.min(reb_T)) >= T_MIN_PHYSICAL - 1.0, (
            f"Reboiler T dropped to {float(jnp.min(reb_T)):.1f}K, "
            f"below physical min {T_MIN_PHYSICAL}K"
        )
        assert float(jnp.max(reb_T)) <= T_MAX_PHYSICAL, (
            f"Reboiler T reached {float(jnp.max(reb_T)):.1f}K, "
            f"above physical max {T_MAX_PHYSICAL}K"
        )

        # Check response is smooth (no jumps > 5K between consecutive steps)
        dT = jnp.diff(reb_T)
        max_jump = float(jnp.max(jnp.abs(dT)))
        assert max_jump < 5.0, (
            f"Reboiler T had a {max_jump:.1f}K jump between consecutive steps "
            f"(should be smooth, < 5K/step)"
        )

        # Check temperature decreased (correct direction: less heat → lower T)
        T_start = float(reb_T[0])
        T_end = float(reb_T[-1])
        assert T_end < T_start, (
            f"Reboiler T should decrease when Q_R drops: "
            f"T_start={T_start:.1f}K, T_end={T_end:.1f}K"
        )


class TestReversibility:
    """Test 4: After Q_R perturbation, temperature returns near original steady state."""

    def test_temperature_returns_after_qr_restored(self):
        """After reducing and restoring Q_R, temperature should return near original."""
        config = _get_config()
        state = create_initial_column_state(config)
        action_default = create_default_action()

        # Run to steady state (500 steps)
        state, temps_ss = _collect_temperatures(config, action_default, state, 500)
        T_ss = float(temps_ss["reboiler_T"][-1])

        # Reduce Q_R (500 steps)
        action_low_qr = ColumnAction(
            Q_R=jnp.array(1000.0),
            reflux_ratio=action_default.reflux_ratio,
            B_setpoint=action_default.B_setpoint,
            D_setpoint=action_default.D_setpoint,
        )
        state, _ = _collect_temperatures(config, action_low_qr, state, 500)

        # Restore Q_R (500 steps)
        state, temps_restored = _collect_temperatures(config, action_default, state, 500)
        T_restored = float(temps_restored["reboiler_T"][-1])

        # Temperature should return within 5K of original steady state
        assert abs(T_restored - T_ss) < 5.0, (
            f"Reboiler T didn't return to steady state after Q_R restored: "
            f"original={T_ss:.1f}K, restored={T_restored:.1f}K, "
            f"diff={abs(T_restored - T_ss):.1f}K"
        )

        # Both should be within physical bounds
        assert T_ss <= T_MAX_PHYSICAL, (
            f"Steady-state T={T_ss:.1f}K above physical max"
        )
        assert T_restored <= T_MAX_PHYSICAL, (
            f"Restored T={T_restored:.1f}K above physical max"
        )


class TestLongRunStability:
    """Test 5: Long-run simulation stays within physical bounds."""

    def test_10k_steps_bounded(self):
        """Run 10,000 steps and verify no temperature drift outside bounds."""
        config = _get_config()
        state = create_initial_column_state(config)
        action = create_default_action()

        # Run 10,000 steps collecting temperatures
        _, temps = _collect_temperatures(config, action, state, 10000)

        # Check reboiler
        reb_T = temps["reboiler_T"]
        assert float(jnp.min(reb_T)) >= T_MIN_PHYSICAL - 1.0, (
            f"Reboiler T dropped to {float(jnp.min(reb_T)):.1f}K during 10k run"
        )
        assert float(jnp.max(reb_T)) <= T_MAX_PHYSICAL, (
            f"Reboiler T reached {float(jnp.max(reb_T)):.1f}K during 10k run"
        )

        # Check condenser
        cond_T = temps["condenser_T"]
        assert float(jnp.min(cond_T)) >= T_MIN_PHYSICAL - 1.0, (
            f"Condenser T dropped to {float(jnp.min(cond_T)):.1f}K during 10k run"
        )
        assert float(jnp.max(cond_T)) <= T_MAX_PHYSICAL, (
            f"Condenser T reached {float(jnp.max(cond_T)):.1f}K during 10k run"
        )

        # Check all trays
        tray_T = temps["tray_T"]
        assert float(jnp.min(tray_T)) >= T_MIN_PHYSICAL - 1.0, (
            f"Tray T dropped to {float(jnp.min(tray_T)):.1f}K during 10k run"
        )
        assert float(jnp.max(tray_T)) <= T_MAX_PHYSICAL, (
            f"Tray T reached {float(jnp.max(tray_T)):.1f}K during 10k run"
        )
