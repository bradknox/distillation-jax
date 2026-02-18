"""PI controller with anti-windup and rate limiting.

Pure JAX implementation suitable for JIT compilation and use with
jax.lax.scan for efficient batched simulation.

Controller design:
    u(t) = Kp * e(t) + Ki * integral(e(t))
    where Ki = Kp / Ti (integral time formulation)

Anti-windup:
    Integral accumulation is frozen when the output is saturated
    and the error would drive it further into saturation.

Rate limiting:
    Output change per step is clamped to du_max * dt.
"""

import jax.numpy as jnp
from typing import NamedTuple


class PIParams(NamedTuple):
    """Parameters for a PI controller.

    Uses integral time formulation: Ki = Kp / Ti.

    Attributes:
        Kp: Proportional gain.
        Ti: Integral time [s]. Ki = Kp / Ti. Set to inf to disable integral.
        u_min: Minimum output (saturation lower bound).
        u_max: Maximum output (saturation upper bound).
        du_max: Maximum output change rate [units/s]. Set to inf to disable.
    """

    Kp: jnp.ndarray
    Ti: jnp.ndarray
    u_min: jnp.ndarray
    u_max: jnp.ndarray
    du_max: jnp.ndarray


class PIState(NamedTuple):
    """Internal state of a PI controller.

    Attributes:
        integral: Accumulated integral of error [units*s].
        prev_u: Previous output value (for rate limiting).
        prev_error: Previous error value.
    """

    integral: jnp.ndarray
    prev_u: jnp.ndarray
    prev_error: jnp.ndarray


def create_pi_params(
    Kp: float = 1.0,
    Ti: float = 100.0,
    u_min: float = 0.0,
    u_max: float = 1.0,
    du_max: float = float("inf"),
) -> PIParams:
    """Create PI controller parameters.

    Args:
        Kp: Proportional gain.
        Ti: Integral time [s]. Ki = Kp / Ti.
        u_min: Minimum output.
        u_max: Maximum output.
        du_max: Maximum output change rate [units/s].

    Returns:
        PIParams instance.
    """
    return PIParams(
        Kp=jnp.array(Kp),
        Ti=jnp.array(Ti),
        u_min=jnp.array(u_min),
        u_max=jnp.array(u_max),
        du_max=jnp.array(du_max),
    )


def create_pi_state(initial_output: float = 0.0) -> PIState:
    """Create initial PI controller state.

    Args:
        initial_output: Initial output value (for bumpless transfer).

    Returns:
        PIState with zero integral and the given initial output.
    """
    return PIState(
        integral=jnp.array(0.0),
        prev_u=jnp.array(initial_output),
        prev_error=jnp.array(0.0),
    )


def pi_step(
    error: jnp.ndarray,
    state: PIState,
    params: PIParams,
    dt: jnp.ndarray,
) -> tuple[jnp.ndarray, PIState]:
    """Execute one PI controller step.

    Computes output u from error using PI control law with anti-windup
    and rate limiting. All operations are pure JAX (no Python if/else
    on traced values), suitable for JIT compilation.

    Args:
        error: Current error (setpoint - measurement).
        state: Current PI controller state.
        params: PI controller parameters.
        dt: Time step [s].

    Returns:
        Tuple of (output u, new PIState).
    """
    # Compute integral gain
    Ki = params.Kp / params.Ti

    # Proportional term
    P = params.Kp * error

    # Tentative integral update (trapezoidal integration)
    tentative_integral = state.integral + 0.5 * (error + state.prev_error) * dt

    # Tentative integral term
    I = Ki * tentative_integral

    # Unsaturated output
    u_unsat = P + I

    # Apply saturation
    u_sat = jnp.clip(u_unsat, params.u_min, params.u_max)

    # Apply rate limiting
    delta_u = u_sat - state.prev_u
    delta_u_max = params.du_max * dt
    delta_u_clamped = jnp.clip(delta_u, -delta_u_max, delta_u_max)
    u = state.prev_u + delta_u_clamped

    # Re-apply saturation after rate limiting
    u = jnp.clip(u, params.u_min, params.u_max)

    # Anti-windup: freeze integral if output is saturated and error
    # would drive it further into saturation.
    # Saturated high AND error > 0 => freeze (error pushes integral up)
    # Saturated low AND error < 0 => freeze (error pushes integral down)
    at_upper = u_unsat >= params.u_max
    at_lower = u_unsat <= params.u_min
    freeze = (at_upper & (error > 0)) | (at_lower & (error < 0))
    new_integral = jnp.where(freeze, state.integral, tentative_integral)

    new_state = PIState(
        integral=new_integral,
        prev_u=u,
        prev_error=error,
    )

    return u, new_state
