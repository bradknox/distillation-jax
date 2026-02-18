"""Control system logic: signal extraction and control step.

This module ties together PI controllers, measurement models, and the
control configuration to produce a ColumnAction from the agent's
action and the current column state.

Key design decisions:
- Mode branching uses jnp.where (both paths execute, only one result used)
- All operations are pure JAX for JIT compatibility
- When external PI level loops are active, embedded level control is
  disabled by setting Kp=0 in ColumnConfig (done at env init time)
"""

import jax
import jax.numpy as jnp
from typing import NamedTuple

from jax_distillation.control.pi import pi_step
from jax_distillation.control.measurement import measure_step
from jax_distillation.control.config import (
    ControlSystemConfig,
    QUALITY_OFF,
    QUALITY_TEMPERATURE,
    QUALITY_COMPOSITION,
    LOOP_AUTO,
    LOOP_MANUAL,
)
from jax_distillation.control.state import (
    ControlSystemState,
    LoopState,
)
from jax_distillation.column.column import ColumnAction


class ControlSignals(NamedTuple):
    """Extracted signals from column state for control loops.

    Attributes:
        M_reb: Reboiler liquid holdup [mol].
        M_cond: Condenser liquid holdup [mol].
        tray_T: Tray temperatures [K], shape (n_trays,).
        tray_x: Tray compositions [mol frac], shape (n_trays,).
        x_D: Distillate composition [mol frac].
        x_B: Bottoms composition [mol frac].
    """

    M_reb: jnp.ndarray
    M_cond: jnp.ndarray
    tray_T: jnp.ndarray
    tray_x: jnp.ndarray
    x_D: jnp.ndarray
    x_B: jnp.ndarray


def extract_signals(column_state) -> ControlSignals:
    """Extract control-relevant signals from column state.

    Args:
        column_state: FullColumnState from the column simulator.

    Returns:
        ControlSignals with all measured quantities.
    """
    return ControlSignals(
        M_reb=column_state.reboiler.M,
        M_cond=column_state.condenser.M,
        tray_T=column_state.tray_T,
        tray_x=column_state.tray_x,
        x_D=column_state.condenser.x,
        x_B=column_state.reboiler.x,
    )


def _level_loop_step(
    loop_state: LoopState,
    measured_level: jnp.ndarray,
    setpoint: jnp.ndarray,
    agent_flow: jnp.ndarray,
    loop_config,
    dt: jnp.ndarray,
    rng_key: jnp.ndarray,
) -> tuple[jnp.ndarray, LoopState]:
    """Execute one step of a level control loop.

    Args:
        loop_state: Current loop state (PI + measurement).
        measured_level: True level value.
        setpoint: Level setpoint.
        agent_flow: Agent's direct flow command (used in MANUAL mode).
        loop_config: LevelLoopConfig for this loop.
        dt: Time step.
        rng_key: Random key for measurement noise.

    Returns:
        Tuple of (flow_command, new_loop_state).
    """
    # Measurement step
    meas_value, new_meas_state = measure_step(
        measured_level, loop_state.meas_state, loop_config.meas_params, dt, rng_key
    )

    # PI control step
    error = setpoint - meas_value
    pi_output, new_pi_state = pi_step(
        error, loop_state.pi_state, loop_config.pi_params, dt
    )

    # Select between AUTO (PI output) and MANUAL (agent flow)
    flow = jnp.where(
        loop_config.mode == LOOP_AUTO,
        pi_output,
        agent_flow,
    )

    new_loop_state = LoopState(pi_state=new_pi_state, meas_state=new_meas_state)
    return flow, new_loop_state


def _quality_loop_step(
    loop_state: LoopState,
    tray_T: jnp.ndarray,
    composition: jnp.ndarray,
    setpoint: jnp.ndarray,
    agent_mv: jnp.ndarray,
    loop_config,
    dt: jnp.ndarray,
    rng_key: jnp.ndarray,
) -> tuple[jnp.ndarray, LoopState]:
    """Execute one step of a quality control loop.

    Args:
        loop_state: Current loop state (PI + measurement).
        tray_T: Tray temperature at the controlled tray index.
        composition: Product composition (x_D or x_B).
        setpoint: Quality setpoint (temperature or composition).
        agent_mv: Agent's direct MV command (used when quality is OFF).
        loop_config: QualityLoopConfig for this loop.
        dt: Time step.
        rng_key: Random key for measurement noise.

    Returns:
        Tuple of (mv_command, new_loop_state).
    """
    # Select true value based on quality mode
    # TEMPERATURE mode: use tray temperature
    # COMPOSITION mode: use composition
    # OFF: doesn't matter (agent_mv used directly)
    true_value = jnp.where(
        loop_config.quality_mode == QUALITY_TEMPERATURE,
        tray_T,
        composition,
    )

    # Measurement step
    meas_value, new_meas_state = measure_step(
        true_value, loop_state.meas_state, loop_config.meas_params, dt, rng_key
    )

    # PI control step
    error = setpoint - meas_value
    pi_output, new_pi_state = pi_step(
        error, loop_state.pi_state, loop_config.pi_params, dt
    )

    # Select output based on quality mode
    # OFF: use agent_mv directly
    # AUTO: use PI output
    # MANUAL: use agent_mv
    is_active = loop_config.quality_mode != QUALITY_OFF
    is_auto = loop_config.loop_mode == LOOP_AUTO
    use_pi = is_active & is_auto

    mv = jnp.where(use_pi, pi_output, agent_mv)

    new_loop_state = LoopState(pi_state=new_pi_state, meas_state=new_meas_state)
    return mv, new_loop_state


def control_step(
    control_state: ControlSystemState,
    column_state,
    agent_action: dict,
    config: ControlSystemConfig,
    dt: jnp.ndarray,
    rng_key: jnp.ndarray,
) -> tuple[ColumnAction, ControlSystemState]:
    """Execute one complete control system step.

    Takes the agent's action (decoded from the action array), runs all
    control loops, and produces a ColumnAction for the physics simulator.

    The agent_action dict keys depend on the control configuration:
    - Quality OFF: agent provides 'Q_R' and/or 'reflux_ratio'
    - Quality ON: agent provides setpoints ('T_top_setpoint', etc.)
    - Level AUTO: level setpoints are fixed; agent doesn't control flows
    - Level MANUAL: agent provides 'B_flow' and/or 'D_flow'

    Args:
        control_state: Current control system state.
        column_state: Current FullColumnState.
        agent_action: Dict of agent action values (from ActionSpec.decode).
        config: Control system configuration.
        dt: Time step [s].
        rng_key: Random key for measurement noise.

    Returns:
        Tuple of (ColumnAction, new ControlSystemState).
    """
    signals = extract_signals(column_state)

    # Split RNG for each loop
    k1, k2, k3, k4 = jax.random.split(rng_key, 4)

    # --- Level control ---

    # Reboiler level loop
    agent_B = agent_action.get("B_flow", jnp.array(0.03))
    B_flow, new_level_reb = _level_loop_step(
        control_state.level_reboiler,
        signals.M_reb,
        config.level_reboiler.setpoint,
        agent_B,
        config.level_reboiler,
        dt,
        k1,
    )

    # Condenser level loop
    agent_D = agent_action.get("D_flow", jnp.array(0.02))
    D_flow, new_level_cond = _level_loop_step(
        control_state.level_condenser,
        signals.M_cond,
        config.level_condenser.setpoint,
        agent_D,
        config.level_condenser,
        dt,
        k2,
    )

    # --- Quality control ---

    # Distillate quality loop (MV = reflux_ratio)
    dist_tray_T = signals.tray_T[config.quality_distillate.tray_index]
    # Agent provides either reflux_ratio (OFF) or setpoint (ON)
    agent_rr = agent_action.get("reflux_ratio", jnp.array(3.0))
    # When quality is ON, agent provides setpoint; use config setpoint
    # as fallback. The setpoint may come from the agent action dict.
    dist_setpoint = agent_action.get(
        "T_top_setpoint",
        agent_action.get(
            "x_D_setpoint",
            config.quality_distillate.setpoint,
        ),
    )
    # Override config setpoint with agent-provided setpoint
    reflux_ratio, new_quality_dist = _quality_loop_step(
        control_state.quality_distillate,
        dist_tray_T,
        signals.x_D,
        dist_setpoint,
        agent_rr,
        config.quality_distillate,
        dt,
        k3,
    )

    # Bottoms quality loop (MV = Q_R)
    bot_tray_T = signals.tray_T[config.quality_bottoms.tray_index]
    agent_QR = agent_action.get("Q_R", jnp.array(5000.0))
    bot_setpoint = agent_action.get(
        "T_bottom_setpoint",
        agent_action.get(
            "x_B_setpoint",
            config.quality_bottoms.setpoint,
        ),
    )
    Q_R, new_quality_bot = _quality_loop_step(
        control_state.quality_bottoms,
        bot_tray_T,
        signals.x_B,
        bot_setpoint,
        agent_QR,
        config.quality_bottoms,
        dt,
        k4,
    )

    # Build ColumnAction
    # When external level PI is active, B_flow and D_flow feed into
    # B_setpoint and D_setpoint of ColumnAction. The embedded P-only
    # controllers become passthroughs (Kp=0), so D = D_setpoint, B = B_setpoint.
    column_action = ColumnAction(
        Q_R=Q_R,
        reflux_ratio=reflux_ratio,
        B_setpoint=B_flow,
        D_setpoint=D_flow,
    )

    new_control_state = ControlSystemState(
        level_reboiler=new_level_reb,
        level_condenser=new_level_cond,
        quality_distillate=new_quality_dist,
        quality_bottoms=new_quality_bot,
    )

    return column_action, new_control_state
