"""Centralized validation functions for distillation column state and config.

All functions are pure Python (not JIT-compiled) and check physical constraints
from phase1.md. They use generous tolerances to catch only genuine bugs, not
numerical noise.

phase1.md references:
- Temperature bounds: Section 1.3.1 (lines 187-193) — Antoine valid ranges
- Composition bounds: Section 5.4 (line 663) — 0 ≤ x_i ≤ 1
- Holdup positivity: Section 5.4 (line 664) — M_i ≥ 0
- No NaN/Inf: Section 5.4 (line 665)
- Monotonic temperature: Section 5.2 (line 645) — at steady state only
"""

import jax.numpy as jnp
import numpy as np


def validate_temperatures(state, config) -> list[str]:
    """Check all temperatures within [T_min_physical - 10, T_max_physical + 10].

    The ±10K margin means this only fires on solver failures, not noise.

    Args:
        state: FullColumnState.
        config: ColumnConfig.

    Returns:
        List of violation messages (empty if valid).
    """
    violations = []
    thermo = config.thermo

    T_min_physical = float(jnp.minimum(thermo.antoine_1.T_min, thermo.antoine_2.T_min))
    T_max_physical = float(jnp.maximum(thermo.antoine_1.T_max, thermo.antoine_2.T_max))

    # Generous bounds: ±10K beyond Antoine valid range
    T_lo = T_min_physical - 10.0
    T_hi = T_max_physical + 10.0

    # Tray temperatures
    tray_T = np.asarray(state.tray_T)
    for i, T in enumerate(tray_T):
        if T < T_lo or T > T_hi:
            violations.append(
                f"Tray {i} temperature {T:.1f}K outside [{T_lo:.1f}, {T_hi:.1f}]K"
            )

    # Reboiler temperature
    T_reb = float(state.reboiler.T)
    if T_reb < T_lo or T_reb > T_hi:
        violations.append(
            f"Reboiler temperature {T_reb:.1f}K outside [{T_lo:.1f}, {T_hi:.1f}]K"
        )

    # Condenser temperature
    T_cond = float(state.condenser.T)
    if T_cond < T_lo or T_cond > T_hi:
        violations.append(
            f"Condenser temperature {T_cond:.1f}K outside [{T_lo:.1f}, {T_hi:.1f}]K"
        )

    return violations


def validate_compositions(state) -> list[str]:
    """Check x in [-0.1, 1.1] for all trays, reboiler, condenser.

    The ±0.1 margin allows for small numerical drift; catches only real bugs.

    Args:
        state: FullColumnState.

    Returns:
        List of violation messages (empty if valid).
    """
    violations = []
    x_lo = -0.1
    x_hi = 1.1

    # Tray compositions
    tray_x = np.asarray(state.tray_x)
    for i, x in enumerate(tray_x):
        if x < x_lo or x > x_hi:
            violations.append(
                f"Tray {i} composition {x:.4f} outside [{x_lo}, {x_hi}]"
            )

    # Reboiler composition
    x_reb = float(state.reboiler.x)
    if x_reb < x_lo or x_reb > x_hi:
        violations.append(
            f"Reboiler composition {x_reb:.4f} outside [{x_lo}, {x_hi}]"
        )

    # Condenser composition
    x_cond = float(state.condenser.x)
    if x_cond < x_lo or x_cond > x_hi:
        violations.append(
            f"Condenser composition {x_cond:.4f} outside [{x_lo}, {x_hi}]"
        )

    return violations


def validate_holdups(state) -> list[str]:
    """Check M > -0.01 for all trays, reboiler, condenser.

    Small negative tolerance allows for numerical noise; catches real drain bugs.

    Args:
        state: FullColumnState.

    Returns:
        List of violation messages (empty if valid).
    """
    violations = []
    M_min = -0.01

    # Tray holdups
    tray_M = np.asarray(state.tray_M)
    for i, M in enumerate(tray_M):
        if M < M_min:
            violations.append(f"Tray {i} holdup {M:.4f} mol < {M_min}")

    # Reboiler holdup
    M_reb = float(state.reboiler.M)
    if M_reb < M_min:
        violations.append(f"Reboiler holdup {M_reb:.4f} mol < {M_min}")

    # Condenser holdup
    M_cond = float(state.condenser.M)
    if M_cond < M_min:
        violations.append(f"Condenser holdup {M_cond:.4f} mol < {M_min}")

    return violations


def validate_no_nan_inf(state) -> list[str]:
    """Check no NaN or Inf in any state field. Any NaN/Inf is always a bug.

    Args:
        state: FullColumnState.

    Returns:
        List of violation messages (empty if valid).
    """
    violations = []

    fields = [
        ("tray_M", state.tray_M),
        ("tray_x", state.tray_x),
        ("tray_T", state.tray_T),
        ("tray_L_out", state.tray_L_out),
        ("reboiler.M", state.reboiler.M),
        ("reboiler.x", state.reboiler.x),
        ("reboiler.T", state.reboiler.T),
        ("condenser.M", state.condenser.M),
        ("condenser.x", state.condenser.x),
        ("condenser.T", state.condenser.T),
        ("t", state.t),
        ("V_prev", state.V_prev),
    ]

    for name, arr in fields:
        arr_np = np.asarray(arr)
        if np.any(np.isnan(arr_np)):
            violations.append(f"NaN detected in {name}")
        if np.any(np.isinf(arr_np)):
            violations.append(f"Inf detected in {name}")

    return violations


def validate_column_state(state, config) -> list[str]:
    """Check physical consistency of column state. Returns list of violations.

    Uses generous tolerances — only catches genuine bugs, not numerical noise.
    Does NOT check temperature monotonicity because the profile can be
    temporarily non-monotonic during transients.

    Args:
        state: FullColumnState.
        config: ColumnConfig.

    Returns:
        List of violation messages (empty if valid).
    """
    violations = []
    violations.extend(validate_no_nan_inf(state))
    violations.extend(validate_temperatures(state, config))
    violations.extend(validate_compositions(state))
    violations.extend(validate_holdups(state))
    return violations


def assert_column_state(state, config):
    """Like validate_column_state but raises on first violation.

    Args:
        state: FullColumnState.
        config: ColumnConfig.

    Raises:
        AssertionError: If any physical constraint is violated.
    """
    violations = validate_column_state(state, config)
    if violations:
        msg = "Column state validation failed:\n  " + "\n  ".join(violations)
        raise AssertionError(msg)
