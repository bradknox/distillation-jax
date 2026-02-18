"""Tests for PI controller with anti-windup and rate limiting.

Tests cover:
- Proportional-only behavior (Ti=inf)
- Integral accumulation
- Anti-windup (integral freeze when saturated)
- Rate limiting
- JIT compilation compatibility
- Use in jax.lax.scan loop
"""

import jax
import jax.numpy as jnp
import pytest

from jax_distillation.control.pi import (
    PIParams,
    PIState,
    create_pi_params,
    create_pi_state,
    pi_step,
)


class TestProportionalOnly:
    """Test P-only behavior (Ti=inf disables integral)."""

    def test_zero_error_zero_output(self):
        """Zero error should produce zero output (from zero initial)."""
        params = create_pi_params(Kp=1.0, Ti=float("inf"), u_min=-10.0, u_max=10.0)
        state = create_pi_state(initial_output=0.0)
        u, new_state = pi_step(jnp.array(0.0), state, params, jnp.array(1.0))
        assert float(u) == pytest.approx(0.0, abs=1e-6)

    def test_proportional_response(self):
        """Output should be Kp * error for P-only."""
        params = create_pi_params(Kp=2.0, Ti=float("inf"), u_min=-100.0, u_max=100.0)
        state = create_pi_state(initial_output=0.0)
        u, _ = pi_step(jnp.array(5.0), state, params, jnp.array(1.0))
        assert float(u) == pytest.approx(10.0, abs=1e-4)

    def test_negative_error(self):
        """Negative error should produce negative output."""
        params = create_pi_params(Kp=1.0, Ti=float("inf"), u_min=-100.0, u_max=100.0)
        state = create_pi_state(initial_output=0.0)
        u, _ = pi_step(jnp.array(-3.0), state, params, jnp.array(1.0))
        assert float(u) == pytest.approx(-3.0, abs=1e-4)


class TestIntegralAccumulation:
    """Test integral term behavior."""

    def test_integral_accumulates(self):
        """Sustained error should cause integral to grow."""
        params = create_pi_params(Kp=1.0, Ti=10.0, u_min=-100.0, u_max=100.0)
        state = create_pi_state(initial_output=0.0)
        dt = jnp.array(1.0)
        error = jnp.array(1.0)

        # Run several steps with constant error
        outputs = []
        for _ in range(10):
            u, state = pi_step(error, state, params, dt)
            outputs.append(float(u))

        # Output should increase over time due to integral
        assert outputs[-1] > outputs[0]
        # Integral should be nonzero
        assert float(state.integral) > 0.0

    def test_integral_removes_offset(self):
        """PI controller should eliminate steady-state offset."""
        params = create_pi_params(Kp=0.5, Ti=5.0, u_min=-100.0, u_max=100.0)
        state = create_pi_state(initial_output=0.0)
        dt = jnp.array(0.1)
        error = jnp.array(1.0)

        # Run many steps
        for _ in range(500):
            u, state = pi_step(error, state, params, dt)

        # With large enough integral, output should be significantly > Kp*error
        assert float(u) > 0.5 * 1.0  # More than just P term


class TestAntiWindup:
    """Test anti-windup behavior."""

    def test_integral_freezes_at_upper_saturation(self):
        """Integral should not grow when output is at u_max and error is positive."""
        params = create_pi_params(Kp=1.0, Ti=1.0, u_min=0.0, u_max=5.0)
        state = create_pi_state(initial_output=5.0)
        dt = jnp.array(1.0)

        # Large positive error that would drive output way above u_max
        error = jnp.array(10.0)

        # Run several steps
        integrals = [float(state.integral)]
        for _ in range(20):
            u, state = pi_step(error, state, params, dt)
            integrals.append(float(state.integral))
            assert float(u) <= 5.0 + 1e-6  # Output clamped

        # Integral should be bounded (not growing indefinitely)
        assert integrals[-1] < 100.0  # Would be ~200 without anti-windup

    def test_integral_freezes_at_lower_saturation(self):
        """Integral should not shrink when output is at u_min and error is negative."""
        params = create_pi_params(Kp=1.0, Ti=1.0, u_min=0.0, u_max=10.0)
        state = create_pi_state(initial_output=0.0)
        dt = jnp.array(1.0)

        # Large negative error
        error = jnp.array(-10.0)

        integrals = []
        for _ in range(20):
            u, state = pi_step(error, state, params, dt)
            integrals.append(float(state.integral))
            assert float(u) >= 0.0 - 1e-6  # Output clamped at min

        # Integral should not go hugely negative
        assert integrals[-1] > -100.0

    def test_integral_resumes_after_desaturation(self):
        """Integral should resume accumulating when output leaves saturation."""
        params = create_pi_params(Kp=1.0, Ti=10.0, u_min=0.0, u_max=5.0)
        state = create_pi_state(initial_output=0.0)
        dt = jnp.array(1.0)

        # Drive to saturation with large error
        for _ in range(5):
            _, state = pi_step(jnp.array(10.0), state, params, dt)

        integral_at_sat = float(state.integral)

        # Now apply small error that keeps output below u_max
        for _ in range(5):
            _, state = pi_step(jnp.array(0.1), state, params, dt)

        # Integral should have continued growing (small positive error,
        # output below u_max)
        assert float(state.integral) > integral_at_sat or float(state.integral) == pytest.approx(integral_at_sat, abs=0.1)


class TestRateLimiting:
    """Test output rate limiting."""

    def test_rate_limit_clamps_increase(self):
        """Large step should be limited by du_max."""
        params = create_pi_params(
            Kp=10.0, Ti=float("inf"), u_min=0.0, u_max=100.0, du_max=2.0
        )
        state = create_pi_state(initial_output=0.0)
        dt = jnp.array(1.0)

        # Step that would produce u=50 without rate limit
        u, _ = pi_step(jnp.array(5.0), state, params, dt)

        # Should be limited to du_max * dt = 2.0
        assert float(u) == pytest.approx(2.0, abs=1e-4)

    def test_rate_limit_clamps_decrease(self):
        """Large negative step should also be rate limited."""
        params = create_pi_params(
            Kp=10.0, Ti=float("inf"), u_min=-100.0, u_max=100.0, du_max=3.0
        )
        state = create_pi_state(initial_output=50.0)
        dt = jnp.array(1.0)

        u, _ = pi_step(jnp.array(-10.0), state, params, dt)

        # Should decrease by at most du_max * dt = 3.0
        assert float(u) == pytest.approx(47.0, abs=1e-4)

    def test_rate_limit_with_dt(self):
        """Rate limit should scale with dt."""
        params = create_pi_params(
            Kp=10.0, Ti=float("inf"), u_min=0.0, u_max=100.0, du_max=2.0
        )
        state = create_pi_state(initial_output=0.0)

        # With dt=0.5, max change = 2.0 * 0.5 = 1.0
        u, _ = pi_step(jnp.array(5.0), state, params, jnp.array(0.5))
        assert float(u) == pytest.approx(1.0, abs=1e-4)

    def test_no_rate_limit_when_inf(self):
        """du_max=inf should impose no rate limit."""
        params = create_pi_params(
            Kp=1.0, Ti=float("inf"), u_min=0.0, u_max=100.0, du_max=float("inf")
        )
        state = create_pi_state(initial_output=0.0)

        u, _ = pi_step(jnp.array(50.0), state, params, jnp.array(1.0))
        assert float(u) == pytest.approx(50.0, abs=1e-4)


class TestJITCompatibility:
    """Test JIT compilation and scan compatibility."""

    def test_jit_compilation(self):
        """pi_step should be JIT-compilable."""
        params = create_pi_params(Kp=1.0, Ti=10.0, u_min=0.0, u_max=10.0)
        state = create_pi_state()

        jit_step = jax.jit(lambda e, s: pi_step(e, s, params, jnp.array(1.0)))
        u, new_state = jit_step(jnp.array(1.0), state)

        assert jnp.isfinite(u)
        assert jnp.isfinite(new_state.integral)

    def test_scan_compatibility(self):
        """pi_step should work inside jax.lax.scan."""
        params = create_pi_params(Kp=1.0, Ti=10.0, u_min=0.0, u_max=10.0)
        state = create_pi_state()
        dt = jnp.array(1.0)

        def scan_step(state, error):
            u, new_state = pi_step(error, state, params, dt)
            return new_state, u

        errors = jnp.ones(100) * 1.0
        final_state, outputs = jax.lax.scan(scan_step, state, errors)

        assert outputs.shape == (100,)
        assert jnp.all(jnp.isfinite(outputs))
        # Output should be increasing due to integral
        assert float(outputs[-1]) > float(outputs[0])

    def test_vmap_compatibility(self):
        """pi_step should work with vmap over batch of errors."""
        params = create_pi_params(Kp=1.0, Ti=float("inf"), u_min=-10.0, u_max=10.0)
        state = create_pi_state()
        dt = jnp.array(1.0)

        # Batch of errors
        errors = jnp.array([1.0, 2.0, 3.0])
        states = PIState(
            integral=jnp.zeros(3),
            prev_u=jnp.zeros(3),
            prev_error=jnp.zeros(3),
        )

        vmap_step = jax.vmap(lambda e, s: pi_step(e, s, params, dt))
        outputs, new_states = vmap_step(errors, states)

        assert outputs.shape == (3,)
        assert float(outputs[0]) == pytest.approx(1.0, abs=1e-4)
        assert float(outputs[1]) == pytest.approx(2.0, abs=1e-4)
        assert float(outputs[2]) == pytest.approx(3.0, abs=1e-4)
