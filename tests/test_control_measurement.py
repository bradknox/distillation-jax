"""Tests for measurement models.

Tests cover:
- Noise injection
- EWMA filtering
- Sample-and-hold behavior
- Dead-time delay
- JIT compilation compatibility
"""

import jax
import jax.numpy as jnp
import pytest

from jax_distillation.control.measurement import (
    MeasurementParams,
    MeasurementState,
    create_measurement_params,
    create_measurement_state,
    measure_step,
)


class TestNoiseInjection:
    """Test Gaussian noise injection."""

    def test_noise_zero_std(self):
        """With noise_std=0, output should equal input (no filtering/delay)."""
        params = create_measurement_params(noise_std=0.0, filter_alpha=1.0)
        state = create_measurement_state(initial_value=0.0, n_dead_slots=1)
        key = jax.random.PRNGKey(0)

        value, _ = measure_step(jnp.array(5.0), state, params, jnp.array(1.0), key)
        assert float(value) == pytest.approx(5.0, abs=1e-6)

    def test_noise_nonzero_std(self):
        """With noise, output should differ from input."""
        params = create_measurement_params(noise_std=1.0, filter_alpha=1.0)
        state = create_measurement_state(initial_value=0.0, n_dead_slots=1)

        # Run many measurements and check variance
        values = []
        key = jax.random.PRNGKey(42)
        for _ in range(100):
            key, subkey = jax.random.split(key)
            value, state = measure_step(
                jnp.array(10.0), state, params, jnp.array(1.0), subkey
            )
            values.append(float(value))

        values_arr = jnp.array(values)
        # Mean should be close to 10.0
        assert float(jnp.mean(values_arr)) == pytest.approx(10.0, abs=1.0)
        # Std should be > 0
        assert float(jnp.std(values_arr)) > 0.1

    def test_different_keys_different_noise(self):
        """Different RNG keys should produce different noise."""
        params = create_measurement_params(noise_std=1.0, filter_alpha=1.0)
        state = create_measurement_state(initial_value=0.0, n_dead_slots=1)

        v1, _ = measure_step(
            jnp.array(5.0), state, params, jnp.array(1.0), jax.random.PRNGKey(0)
        )
        v2, _ = measure_step(
            jnp.array(5.0), state, params, jnp.array(1.0), jax.random.PRNGKey(1)
        )
        # Very unlikely to be exactly equal
        assert float(v1) != float(v2)


class TestEWMAFilter:
    """Test exponential weighted moving average filter."""

    def test_alpha_one_no_filter(self):
        """alpha=1.0 means no filtering (pass-through)."""
        params = create_measurement_params(noise_std=0.0, filter_alpha=1.0)
        state = create_measurement_state(initial_value=0.0, n_dead_slots=1)
        key = jax.random.PRNGKey(0)

        # Step change from 0 to 10
        value, _ = measure_step(jnp.array(10.0), state, params, jnp.array(1.0), key)
        assert float(value) == pytest.approx(10.0, abs=1e-6)

    def test_alpha_small_heavy_filter(self):
        """Small alpha should smooth the signal heavily."""
        params = create_measurement_params(noise_std=0.0, filter_alpha=0.1)
        state = create_measurement_state(initial_value=0.0, n_dead_slots=1)
        key = jax.random.PRNGKey(0)

        # Step change from 0 to 10
        value, new_state = measure_step(
            jnp.array(10.0), state, params, jnp.array(1.0), key
        )
        # First step: filtered = 0.1 * 10 + 0.9 * 0 = 1.0
        assert float(value) == pytest.approx(1.0, abs=1e-4)

        # Second step
        value2, _ = measure_step(
            jnp.array(10.0), new_state, params, jnp.array(1.0), key
        )
        # filtered = 0.1 * 10 + 0.9 * 1.0 = 1.9
        assert float(value2) == pytest.approx(1.9, abs=1e-4)

    def test_filter_converges(self):
        """Filter should converge to true value over many steps."""
        params = create_measurement_params(noise_std=0.0, filter_alpha=0.1)
        state = create_measurement_state(initial_value=0.0, n_dead_slots=1)
        key = jax.random.PRNGKey(0)

        for _ in range(200):
            value, state = measure_step(
                jnp.array(10.0), state, params, jnp.array(1.0), key
            )

        assert float(value) == pytest.approx(10.0, abs=0.01)


class TestSampleAndHold:
    """Test sample-and-hold behavior."""

    def test_continuous_sampling(self):
        """sample_period=0 should sample every step."""
        params = create_measurement_params(
            noise_std=0.0, filter_alpha=1.0, sample_period=0.0
        )
        state = create_measurement_state(initial_value=0.0, n_dead_slots=1)
        key = jax.random.PRNGKey(0)

        # Each step should update
        v1, state = measure_step(jnp.array(1.0), state, params, jnp.array(1.0), key)
        assert float(v1) == pytest.approx(1.0, abs=1e-6)

        v2, state = measure_step(jnp.array(2.0), state, params, jnp.array(1.0), key)
        assert float(v2) == pytest.approx(2.0, abs=1e-6)

    def test_periodic_sampling(self):
        """With sample_period > 0, value should hold between samples."""
        params = create_measurement_params(
            noise_std=0.0, filter_alpha=1.0, sample_period=3.0
        )
        state = create_measurement_state(initial_value=0.0, n_dead_slots=1)
        key = jax.random.PRNGKey(0)
        dt = jnp.array(1.0)

        # Step 1: time_since_sample=0 -> 1, sample_period=3 -> no sample yet
        # But initial time_since_sample=0.0, after adding dt=1.0, it's 1.0 < 3.0
        # Wait... the initial time_since_sample is 0.0. After step: 0+1=1 < 3 -> hold
        # Actually, at step 0 the time_since_sample starts at 0.0.
        # After adding dt (1.0), time_since_sample = 1.0 which is < 3.0.
        # So it should hold the initial value (0.0).

        v1, state = measure_step(jnp.array(10.0), state, params, dt, key)
        # time_since_sample = 0 + 1 = 1 < 3, should not sample, hold initial 0.0
        assert float(v1) == pytest.approx(0.0, abs=1e-6)

        v2, state = measure_step(jnp.array(10.0), state, params, dt, key)
        # time_since_sample = 1 + 1 = 2 < 3, should not sample
        assert float(v2) == pytest.approx(0.0, abs=1e-6)

        v3, state = measure_step(jnp.array(10.0), state, params, dt, key)
        # time_since_sample = 2 + 1 = 3 >= 3, should sample now
        assert float(v3) == pytest.approx(10.0, abs=1e-6)

        # After sampling, time resets. Next step should hold again.
        v4, state = measure_step(jnp.array(20.0), state, params, dt, key)
        # time_since_sample = 0 + 1 = 1 < 3, hold previous sample (10.0)
        assert float(v4) == pytest.approx(10.0, abs=1e-6)


class TestDeadTime:
    """Test dead-time delay via circular buffer."""

    def test_no_delay(self):
        """dead_time=0 should give immediate output."""
        params = create_measurement_params(
            noise_std=0.0, filter_alpha=1.0, dead_time=0.0, dt=1.0
        )
        state = create_measurement_state(initial_value=0.0, n_dead_slots=1)
        key = jax.random.PRNGKey(0)

        value, _ = measure_step(jnp.array(5.0), state, params, jnp.array(1.0), key)
        assert float(value) == pytest.approx(5.0, abs=1e-6)

    def test_delay_correct_steps(self):
        """Output should reflect input from dead_time ago."""
        dead_time = 3.0
        dt = 1.0
        params = create_measurement_params(
            noise_std=0.0, filter_alpha=1.0, dead_time=dead_time, dt=dt
        )
        n_slots = params.n_dead_slots  # Should be 3
        assert n_slots == 3

        state = create_measurement_state(initial_value=0.0, n_dead_slots=n_slots)
        key = jax.random.PRNGKey(0)
        dt_arr = jnp.array(dt)

        # Feed a step input: true value goes from 0 to 10 at step 0
        values = []
        for i in range(8):
            true_val = jnp.array(10.0)
            value, state = measure_step(true_val, state, params, dt_arr, key)
            values.append(float(value))

        # For first n_slots steps, output should still be from buffer init (0.0)
        # Then it should transition to 10.0
        # With 3 dead slots: steps 0,1,2 should show initial value
        # Step 3+ should show 10.0
        assert values[0] == pytest.approx(0.0, abs=1e-4)
        assert values[1] == pytest.approx(0.0, abs=1e-4)
        # By step 3 (0-indexed), the buffer has cycled
        assert values[3] == pytest.approx(10.0, abs=1e-4)
        assert values[5] == pytest.approx(10.0, abs=1e-4)


class TestJITCompatibility:
    """Test JIT compilation and scan compatibility."""

    def test_jit_compilation(self):
        """measure_step should be JIT-compilable."""
        params = create_measurement_params(noise_std=0.1, filter_alpha=0.9)
        state = create_measurement_state(initial_value=0.0, n_dead_slots=1)

        @jax.jit
        def step(val, st, key):
            return measure_step(val, st, params, jnp.array(1.0), key)

        value, new_state = step(jnp.array(5.0), state, jax.random.PRNGKey(0))
        assert jnp.isfinite(value)

    def test_scan_compatibility(self):
        """measure_step should work inside jax.lax.scan."""
        params = create_measurement_params(
            noise_std=0.0, filter_alpha=1.0, dead_time=2.0, dt=1.0
        )
        n_slots = params.n_dead_slots
        state = create_measurement_state(initial_value=0.0, n_dead_slots=n_slots)

        def scan_step(carry, x):
            st, key = carry
            key, subkey = jax.random.split(key)
            value, new_st = measure_step(x, st, params, jnp.array(1.0), subkey)
            return (new_st, key), value

        true_values = jnp.concatenate([jnp.zeros(5), jnp.ones(10) * 10.0])
        (final_state, _), outputs = jax.lax.scan(
            scan_step, (state, jax.random.PRNGKey(0)), true_values
        )

        assert outputs.shape == (15,)
        assert jnp.all(jnp.isfinite(outputs))
        # First few should be near 0 (dead time), later should be near 10
        assert float(outputs[0]) == pytest.approx(0.0, abs=1e-4)
        assert float(outputs[-1]) == pytest.approx(10.0, abs=1e-4)

    def test_deterministic_with_same_key(self):
        """Same RNG key should produce identical results."""
        params = create_measurement_params(noise_std=1.0, filter_alpha=1.0)
        state = create_measurement_state(initial_value=0.0, n_dead_slots=1)
        key = jax.random.PRNGKey(42)

        v1, _ = measure_step(jnp.array(5.0), state, params, jnp.array(1.0), key)
        v2, _ = measure_step(jnp.array(5.0), state, params, jnp.array(1.0), key)

        assert float(v1) == float(v2)
