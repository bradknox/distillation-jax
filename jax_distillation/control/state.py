"""Control system state management.

Bundles PI controller states and measurement model states for all
control loops into a single ControlSystemState. All fields are
initialized (even for disabled loops) so the pytree shape is fixed,
which is required for JIT compilation.
"""

import jax.numpy as jnp
from typing import NamedTuple

from jax_distillation.control.pi import PIState, create_pi_state
from jax_distillation.control.measurement import (
    MeasurementState,
    create_measurement_state,
)
from jax_distillation.control.config import ControlSystemConfig


class LoopState(NamedTuple):
    """State for a single control loop (PI + measurement).

    Attributes:
        pi_state: PI controller internal state.
        meas_state: Measurement model internal state.
    """

    pi_state: PIState
    meas_state: MeasurementState


class ControlSystemState(NamedTuple):
    """Complete control system state for all loops.

    All fields are always present (even for disabled loops) to maintain
    a fixed pytree structure for JAX JIT compilation.

    Attributes:
        level_reboiler: Reboiler level loop state.
        level_condenser: Condenser level loop state.
        quality_distillate: Distillate quality loop state.
        quality_bottoms: Bottoms quality loop state.
    """

    level_reboiler: LoopState
    level_condenser: LoopState
    quality_distillate: LoopState
    quality_bottoms: LoopState


def create_loop_state(
    initial_output: float = 0.0,
    initial_measurement: float = 0.0,
    n_dead_slots: int = 1,
) -> LoopState:
    """Create initial state for a single control loop.

    Args:
        initial_output: Initial PI controller output.
        initial_measurement: Initial measurement value.
        n_dead_slots: Dead-time buffer size.

    Returns:
        LoopState with initialized sub-states.
    """
    return LoopState(
        pi_state=create_pi_state(initial_output=initial_output),
        meas_state=create_measurement_state(
            initial_value=initial_measurement,
            n_dead_slots=n_dead_slots,
        ),
    )


def create_control_state(config: ControlSystemConfig) -> ControlSystemState:
    """Create initial control system state from configuration.

    Initializes all loop states with appropriate defaults based on
    the control configuration. Disabled loops get zero-valued states
    but maintain the same pytree shape.

    Args:
        config: Control system configuration.

    Returns:
        ControlSystemState with all loops initialized.
    """
    # Level loops: initial output near typical flow values
    level_reb = create_loop_state(
        initial_output=0.03,  # Typical B flow
        initial_measurement=float(config.level_reboiler.setpoint),
        n_dead_slots=config.level_reboiler.meas_params.n_dead_slots,
    )

    level_cond = create_loop_state(
        initial_output=0.02,  # Typical D flow
        initial_measurement=float(config.level_condenser.setpoint),
        n_dead_slots=config.level_condenser.meas_params.n_dead_slots,
    )

    # Quality loops: initial output at mid-range
    q_dist_params = config.quality_distillate.pi_params
    q_dist_initial = 0.5 * (float(q_dist_params.u_min) + float(q_dist_params.u_max))
    quality_dist = create_loop_state(
        initial_output=q_dist_initial,
        initial_measurement=float(config.quality_distillate.setpoint),
        n_dead_slots=config.quality_distillate.meas_params.n_dead_slots,
    )

    q_bot_params = config.quality_bottoms.pi_params
    q_bot_initial = 0.5 * (float(q_bot_params.u_min) + float(q_bot_params.u_max))
    quality_bot = create_loop_state(
        initial_output=q_bot_initial,
        initial_measurement=float(config.quality_bottoms.setpoint),
        n_dead_slots=config.quality_bottoms.meas_params.n_dead_slots,
    )

    return ControlSystemState(
        level_reboiler=level_reb,
        level_condenser=level_cond,
        quality_distillate=quality_dist,
        quality_bottoms=quality_bot,
    )
