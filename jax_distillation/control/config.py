"""Control system configuration types.

Defines the control architecture: which loops are enabled, their modes,
PI parameters, and measurement model parameters.

Uses integer constants for mode flags (strings cannot be JAX-traced).
Branching on modes uses jnp.where for JIT safety.
"""

import jax.numpy as jnp
from typing import NamedTuple

from jax_distillation.control.pi import PIParams, create_pi_params
from jax_distillation.control.measurement import (
    MeasurementParams,
    create_measurement_params,
)

# Quality control mode constants (JIT-safe integers)
QUALITY_OFF = 0
QUALITY_TEMPERATURE = 1
QUALITY_COMPOSITION = 2

# Loop operation mode constants
LOOP_AUTO = 0
LOOP_MANUAL = 1


class LevelLoopConfig(NamedTuple):
    """Configuration for a level (inventory) control loop.

    Controlled variable: vessel holdup (M_cond or M_reb).
    Manipulated variable: product flow (D or B).

    When mode == LOOP_AUTO:
        PI controller tracks setpoint, agent does not control flow directly.
    When mode == LOOP_MANUAL:
        Agent controls flow directly, PI is bypassed.

    Attributes:
        mode: LOOP_AUTO or LOOP_MANUAL.
        pi_params: PI controller parameters.
        meas_params: Measurement model parameters for level.
        setpoint: Level setpoint [mol].
    """

    mode: int
    pi_params: PIParams
    meas_params: MeasurementParams
    setpoint: jnp.ndarray


class QualityLoopConfig(NamedTuple):
    """Configuration for a product quality control loop.

    Controlled variable depends on quality_mode:
        QUALITY_TEMPERATURE: tray temperature at tray_index
        QUALITY_COMPOSITION: product composition (x_D or x_B)
        QUALITY_OFF: no controller, agent sets MV directly

    Manipulated variable:
        Top loop: reflux_ratio
        Bottom loop: Q_R (reboiler duty)

    Attributes:
        quality_mode: QUALITY_OFF, QUALITY_TEMPERATURE, or QUALITY_COMPOSITION.
        loop_mode: LOOP_AUTO or LOOP_MANUAL (only used when quality_mode != OFF).
        pi_params: PI controller parameters.
        meas_params: Measurement model parameters.
        setpoint: Quality setpoint (temperature [K] or composition [mol frac]).
        tray_index: 0-indexed tray for temperature measurement.
    """

    quality_mode: int
    loop_mode: int
    pi_params: PIParams
    meas_params: MeasurementParams
    setpoint: jnp.ndarray
    tray_index: int


class ControlSystemConfig(NamedTuple):
    """Complete control system configuration.

    Bundles all four control loops:
    - Level control: reboiler and condenser inventory
    - Quality control: distillate and bottoms product quality

    Attributes:
        level_reboiler: Reboiler level loop config.
        level_condenser: Condenser level loop config.
        quality_distillate: Distillate quality loop config.
        quality_bottoms: Bottoms quality loop config.
    """

    level_reboiler: LevelLoopConfig
    level_condenser: LevelLoopConfig
    quality_distillate: QualityLoopConfig
    quality_bottoms: QualityLoopConfig


def default_level_loop_config(
    setpoint: float = 10.0,
    mode: int = LOOP_AUTO,
    Kp: float = 0.05,
    Ti: float = 50.0,
    u_min: float = 0.001,
    u_max: float = 0.2,
    du_max: float = 0.01,
) -> LevelLoopConfig:
    """Create default level loop configuration.

    Args:
        setpoint: Level setpoint [mol].
        mode: LOOP_AUTO or LOOP_MANUAL.
        Kp: Proportional gain.
        Ti: Integral time [s].
        u_min: Minimum flow output [mol/s].
        u_max: Maximum flow output [mol/s].
        du_max: Maximum flow change rate [mol/s^2].

    Returns:
        LevelLoopConfig with conservative defaults.
    """
    return LevelLoopConfig(
        mode=mode,
        pi_params=create_pi_params(Kp=Kp, Ti=Ti, u_min=u_min, u_max=u_max, du_max=du_max),
        meas_params=create_measurement_params(),  # No noise/delay for level
        setpoint=jnp.array(setpoint),
    )


def default_quality_loop_config(
    quality_mode: int = QUALITY_OFF,
    loop_mode: int = LOOP_AUTO,
    setpoint: float = 340.0,
    tray_index: int = 0,
    Kp: float = 0.5,
    Ti: float = 200.0,
    u_min: float = 0.0,
    u_max: float = 20000.0,
    du_max: float = 100.0,
    noise_std: float = 0.0,
    filter_alpha: float = 1.0,
    sample_period: float = 0.0,
    dead_time: float = 0.0,
    dt: float = 1.0,
) -> QualityLoopConfig:
    """Create default quality loop configuration.

    Args:
        quality_mode: QUALITY_OFF, QUALITY_TEMPERATURE, or QUALITY_COMPOSITION.
        loop_mode: LOOP_AUTO or LOOP_MANUAL.
        setpoint: Quality setpoint (temperature [K] or composition [mol frac]).
        tray_index: 0-indexed tray for temperature measurement.
        Kp: Proportional gain.
        Ti: Integral time [s].
        u_min: Minimum MV output.
        u_max: Maximum MV output.
        du_max: Maximum MV change rate.
        noise_std: Measurement noise std.
        filter_alpha: EWMA filter coefficient.
        sample_period: Sample period [s] for analyzers.
        dead_time: Dead time [s] for analyzers.
        dt: Simulation time step [s].

    Returns:
        QualityLoopConfig with specified settings.
    """
    return QualityLoopConfig(
        quality_mode=quality_mode,
        loop_mode=loop_mode,
        pi_params=create_pi_params(Kp=Kp, Ti=Ti, u_min=u_min, u_max=u_max, du_max=du_max),
        meas_params=create_measurement_params(
            noise_std=noise_std,
            filter_alpha=filter_alpha,
            sample_period=sample_period,
            dead_time=dead_time,
            dt=dt,
        ),
        setpoint=jnp.array(setpoint),
        tray_index=tray_index,
    )


def default_industrial_config(column_config=None) -> ControlSystemConfig:
    """Create default industrial control configuration.

    Default setup:
    - Level loops: ON (AUTO) with PI control, fixed setpoints
    - Quality loops: OFF (agent controls Q_R and reflux_ratio directly)

    This matches the legacy behavior where the agent controls Q_R and
    reflux_ratio, and level control handles D and B flows.

    Args:
        column_config: Optional ColumnConfig for deriving setpoints and
            tray indices. If None, uses sensible defaults.

    Returns:
        ControlSystemConfig with industrial defaults.
    """
    # Extract defaults from column config if available
    if column_config is not None:
        M_reb_sp = float(column_config.controllers.M_setpoint_reboiler)
        M_cond_sp = float(column_config.controllers.M_setpoint_condenser)
        n_trays = column_config.geometry.n_trays
        dt = float(column_config.simulation.dt)
    else:
        M_reb_sp = 10.0
        M_cond_sp = 5.0
        n_trays = 10
        dt = 1.0

    # Level loops: ON with PI control
    # Negative Kp: PI error = SP - PV. When level is high (PV > SP),
    # error < 0. With Kp < 0, P = Kp * error > 0, increasing outflow.
    # This is the correct "reverse-acting" behavior for level control.
    level_reb = default_level_loop_config(
        setpoint=M_reb_sp,
        mode=LOOP_AUTO,
        Kp=-0.05,
        Ti=50.0,
        u_min=0.001,
        u_max=0.2,
        du_max=0.05,
    )

    level_cond = default_level_loop_config(
        setpoint=M_cond_sp,
        mode=LOOP_AUTO,
        Kp=-0.05,
        Ti=50.0,
        u_min=0.001,
        u_max=0.2,
        du_max=0.05,
    )

    # Quality loops: OFF by default (agent controls MVs directly)
    quality_dist = default_quality_loop_config(
        quality_mode=QUALITY_OFF,
        tray_index=1,  # Near top
        Kp=-0.5,  # Negative: higher T_top -> decrease reflux ratio
        Ti=200.0,
        u_min=1.0,
        u_max=10.0,
        du_max=0.5,
        dt=dt,
    )

    quality_bot = default_quality_loop_config(
        quality_mode=QUALITY_OFF,
        tray_index=n_trays - 2,  # Near bottom
        Kp=500.0,  # Positive: higher T_bottom error -> increase Q_R
        Ti=200.0,
        u_min=0.0,
        u_max=20000.0,
        du_max=100.0,
        dt=dt,
    )

    return ControlSystemConfig(
        level_reboiler=level_reb,
        level_condenser=level_cond,
        quality_distillate=quality_dist,
        quality_bottoms=quality_bot,
    )
