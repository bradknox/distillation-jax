"""Measurement models for realistic sensor simulation.

Provides configurable measurement realism:
- Gaussian noise injection
- First-order exponential weighted moving average (EWMA) filter
- Sample-and-hold (mimics discrete analyzer sampling)
- Dead-time delay via fixed-size circular buffer

All operations are pure JAX for JIT compilation compatibility.
"""

import jax
import jax.numpy as jnp
from typing import NamedTuple


class MeasurementParams(NamedTuple):
    """Parameters for a measurement model.

    Attributes:
        noise_std: Standard deviation of Gaussian measurement noise.
            Set to 0 to disable noise.
        filter_alpha: EWMA filter coefficient in [0, 1].
            filtered = alpha * new + (1 - alpha) * old.
            Set to 1.0 for no filtering (pass-through).
            Set to 0 for no update (frozen).
        sample_period: Minimum time between samples [s].
            Set to 0 for continuous sampling.
        dead_time: Transport delay [s]. Set to 0 for no delay.
        n_dead_slots: Number of buffer slots for dead-time delay.
            This is a static int computed from dead_time / dt.
            Must be >= 1.
    """

    noise_std: jnp.ndarray
    filter_alpha: jnp.ndarray
    sample_period: jnp.ndarray
    dead_time: jnp.ndarray
    n_dead_slots: int


class MeasurementState(NamedTuple):
    """Internal state of a measurement model.

    Attributes:
        filtered_value: Current filtered measurement value.
        held_value: Current sample-and-hold output.
        time_since_sample: Time elapsed since last sample [s].
        dead_buffer: Circular buffer for dead-time delay, shape (n_dead_slots,).
        dead_index: Current write index in the circular buffer.
    """

    filtered_value: jnp.ndarray
    held_value: jnp.ndarray
    time_since_sample: jnp.ndarray
    dead_buffer: jnp.ndarray
    dead_index: jnp.ndarray


def create_measurement_params(
    noise_std: float = 0.0,
    filter_alpha: float = 1.0,
    sample_period: float = 0.0,
    dead_time: float = 0.0,
    dt: float = 1.0,
) -> MeasurementParams:
    """Create measurement model parameters.

    Args:
        noise_std: Gaussian noise standard deviation.
        filter_alpha: EWMA filter coefficient (1.0 = no filtering).
        sample_period: Minimum time between samples [s] (0 = continuous).
        dead_time: Transport delay [s] (0 = no delay).
        dt: Simulation time step [s], used to compute buffer size.

    Returns:
        MeasurementParams instance.
    """
    n_dead_slots = max(1, int(round(dead_time / dt))) if dead_time > 0 else 1
    return MeasurementParams(
        noise_std=jnp.array(noise_std),
        filter_alpha=jnp.array(filter_alpha),
        sample_period=jnp.array(sample_period),
        dead_time=jnp.array(dead_time),
        n_dead_slots=n_dead_slots,
    )


def create_measurement_state(
    initial_value: float = 0.0,
    n_dead_slots: int = 1,
) -> MeasurementState:
    """Create initial measurement model state.

    Args:
        initial_value: Initial measurement value (fills buffer).
        n_dead_slots: Buffer size for dead-time delay.

    Returns:
        MeasurementState with initialized buffer.
    """
    return MeasurementState(
        filtered_value=jnp.array(initial_value),
        held_value=jnp.array(initial_value),
        time_since_sample=jnp.array(0.0),
        dead_buffer=jnp.ones(n_dead_slots) * initial_value,
        dead_index=jnp.array(0, dtype=jnp.int32),
    )


def measure_step(
    true_value: jnp.ndarray,
    state: MeasurementState,
    params: MeasurementParams,
    dt: jnp.ndarray,
    rng_key: jnp.ndarray,
) -> tuple[jnp.ndarray, MeasurementState]:
    """Execute one measurement model step.

    Processing pipeline:
    1. Add Gaussian noise to true value
    2. Apply EWMA filter
    3. Write filtered value into dead-time buffer
    4. Read delayed value from buffer
    5. Apply sample-and-hold

    All operations use jnp.where for JIT-safe branching.

    Args:
        true_value: True process value to measure.
        state: Current measurement state.
        params: Measurement parameters.
        dt: Time step [s].
        rng_key: JAX random key for noise generation.

    Returns:
        Tuple of (measured_value, new MeasurementState).
    """
    # 1. Add noise
    noise = jax.random.normal(rng_key, shape=()) * params.noise_std
    noisy_value = true_value + noise

    # 2. EWMA filter
    filtered = (
        params.filter_alpha * noisy_value
        + (1.0 - params.filter_alpha) * state.filtered_value
    )

    # 3. Write filtered value into dead-time circular buffer
    n_slots = params.n_dead_slots
    write_idx = state.dead_index % n_slots
    new_buffer = state.dead_buffer.at[write_idx].set(filtered)

    # 4. Read delayed value (oldest entry in buffer)
    # The read index is one position ahead of write (the oldest value)
    read_idx = (state.dead_index + 1) % n_slots
    # When dead_time == 0 (n_slots == 1), read_idx == write_idx after write,
    # which gives us the just-written value (no delay). Correct.
    delayed_value = new_buffer[read_idx]

    # 5. Sample-and-hold
    new_time_since_sample = state.time_since_sample + dt
    # Sample when enough time has passed (or sample_period == 0 for continuous)
    should_sample = (new_time_since_sample >= params.sample_period) | (
        params.sample_period <= 0.0
    )
    new_held = jnp.where(should_sample, delayed_value, state.held_value)
    new_time_since_sample = jnp.where(should_sample, 0.0, new_time_since_sample)

    # Advance buffer index
    new_dead_index = (state.dead_index + 1) % n_slots

    new_state = MeasurementState(
        filtered_value=filtered,
        held_value=new_held,
        time_since_sample=new_time_since_sample,
        dead_buffer=new_buffer,
        dead_index=new_dead_index,
    )

    return new_held, new_state
