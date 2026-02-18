"""Auto-tuning for distillation column PI controllers.

Uses deterministic step-test based identification followed by
Skogestad IMC (SIMC) tuning rules.

For each enabled PI loop:
1. Run column to steady state with level loops AUTO, quality loops OFF
2. Apply step to MV (Q_R, reflux_ratio, B_flow, or D_flow)
3. Record CV response (temperature, composition, or holdup)
4. Fit FOPDT model (K, tau, theta)
5. Compute PI gains using SIMC rules

References:
    Skogestad, S. (2003). Simple analytic rules for model reduction
    and PID controller tuning. Journal of Process Control, 13(4), 291-309.
"""

import numpy as np
from dataclasses import dataclass

from jax_distillation.control.config import (
    QUALITY_OFF,
    QUALITY_TEMPERATURE,
    QUALITY_COMPOSITION,
    LOOP_AUTO,
    LOOP_MANUAL,
    ControlSystemConfig,
    LevelLoopConfig,
    QualityLoopConfig,
)
from jax_distillation.control.pi import create_pi_params


@dataclass
class FOPDTModel:
    """First-Order Plus Dead Time model parameters.

    For standard process: G(s) = K * exp(-theta*s) / (tau*s + 1)
    For integrating process: G(s) = K * exp(-theta*s) / s

    Attributes:
        K: Steady-state gain (or integrating gain for integrating processes).
        tau: Time constant [s] (0 for integrating processes).
        theta: Dead time [s].
        is_integrating: True for integrating processes (level loops).
    """

    K: float
    tau: float
    theta: float
    is_integrating: bool = False


@dataclass
class StepTestResult:
    """Result from an open-loop step test.

    Attributes:
        loop_name: Name of the loop tested.
        model: Identified FOPDT model.
        cv_initial: CV value before step.
        cv_final: CV value at end of test.
        mv_initial: MV value before step.
        mv_step: MV step size applied.
        cv_response: Full CV response time series.
    """

    loop_name: str
    model: FOPDTModel
    cv_initial: float
    cv_final: float
    mv_initial: float
    mv_step: float
    cv_response: np.ndarray


def _smooth(data, window):
    """Apply centered moving average to smooth oscillatory data.

    Args:
        data: 1D array to smooth.
        window: Window size (will be rounded to odd number).

    Returns:
        Smoothed array of same length.
    """
    if window < 3:
        return data.copy()
    window = window | 1  # Make odd
    kernel = np.ones(window) / window
    # Pad to preserve length
    pad = window // 2
    padded = np.pad(data, (pad, pad), mode='edge')
    return np.convolve(padded, kernel, mode='valid')[:len(data)]


def _fit_fopdt(cv_response, cv_initial, step_size, dt):
    """Fit FOPDT model from step response data.

    Uses area-based identification with smoothing for noisy data:
    1. K = steady-state gain = (CV_final - CV_initial) / step_size
    2. theta = dead time from initial response delay
    3. tau = time constant from 63.2% rise time

    For integrating processes (no steady state), identifies the
    integrating gain K' = ramp_slope / step_size.

    Args:
        cv_response: Array of CV values after step.
        cv_initial: CV value before step.
        step_size: MV step size applied.
        dt: Simulation time step [s].

    Returns:
        FOPDTModel with identified parameters.
    """
    n = len(cv_response)
    if n < 10 or abs(step_size) < 1e-12:
        return FOPDTModel(K=0.0, tau=dt, theta=0.0)

    # Smooth response to handle oscillatory data
    window = max(n // 10, 5)
    cv_smooth = _smooth(cv_response, window)

    # Final value (average last 20% of smoothed data)
    n_tail = max(n // 5, 2)
    cv_final_avg = np.mean(cv_smooth[-n_tail:])
    delta_cv = cv_final_avg - cv_initial

    # Check for zero response
    if abs(delta_cv) < 1e-10 and np.std(cv_smooth - cv_initial) < 1e-8:
        return FOPDTModel(K=0.0, tau=dt, theta=0.0)

    # Check if integrating: is the response still trending at end?
    # Use smoothed data to avoid oscillation-induced false trends
    if n > 20:
        quarter = max(n // 4, 5)
        t_end = np.arange(n - quarter, n, dtype=float) * dt
        slope_end = np.polyfit(t_end, cv_smooth[n - quarter:], 1)[0]

        t_mid = np.arange(quarter, 2 * quarter, dtype=float) * dt
        slope_mid = np.polyfit(t_mid, cv_smooth[quarter:2 * quarter], 1)[0]

        # Only consider integrating if slopes are meaningful relative to
        # the total change and response duration. A settled first-order
        # response may have tiny residual slopes from numerical effects.
        total_time = n * dt
        min_slope = abs(delta_cv) / (10.0 * total_time)  # 10% of avg rate

        if (abs(slope_mid) > min_slope and abs(slope_end) > min_slope
                and abs(slope_mid) > 1e-10):
            ratio = abs(slope_end / slope_mid)
            if ratio > 0.5:
                # Integrating process: fit ramp slope from middle section
                mid_start = n // 4
                mid_end = 3 * n // 4
                t_fit = np.arange(mid_start, mid_end, dtype=float) * dt
                slope = np.polyfit(
                    t_fit, cv_smooth[mid_start:mid_end], 1
                )[0]
                K_star = slope / step_size  # [CV_units/s per MV_unit]

                # Dead time from raw data (smoothing shifts timing)
                noise_floor = 0.05 * abs(slope * n * dt)
                noise_floor = max(noise_floor, 1e-8)
                sign = np.sign(slope)
                theta_idx = 0
                for i in range(n):
                    if sign * (cv_response[i] - cv_initial) > noise_floor:
                        theta_idx = max(0, i - 1)
                        break
                theta = theta_idx * dt

                return FOPDTModel(
                    K=K_star, tau=0.0, theta=theta, is_integrating=True
                )

    # Standard FOPDT fitting (use smoothed data for thresholds)
    K = delta_cv / step_size
    sign = np.sign(delta_cv)

    # Dead time: first time raw response exceeds 5% of total change
    # (use raw data to avoid smoothing-induced time shift)
    threshold_05 = 0.05 * abs(delta_cv)
    theta_idx = 0
    for i in range(n):
        if sign * (cv_response[i] - cv_initial) > threshold_05:
            theta_idx = max(0, i - 1)
            break
    theta = theta_idx * dt

    # Time constant: time from dead_time to 63.2% of total change (smoothed)
    threshold_632 = 0.632 * abs(delta_cv)
    tau_idx = theta_idx
    for i in range(theta_idx, n):
        if sign * (cv_response[i] - cv_initial) >= threshold_632:
            tau_idx = i
            break
    else:
        # Didn't reach 63.2% - extrapolate
        tau_idx = n - 1

    tau = max((tau_idx - theta_idx) * dt, dt)

    return FOPDTModel(K=K, tau=tau, theta=theta)


def _skogestad_pi_tuning(model, tau_c_factor=2.0, min_Ti=1.0):
    """Compute PI gains using Skogestad IMC (SIMC) rules.

    For FOPDT process G(s) = K * exp(-theta*s) / (tau*s + 1):
        Kc = (1/K) * tau / (tau_c + theta)
        Ti = min(tau, 4*(tau_c + theta))

    For integrating process G(s) = K'/s * exp(-theta*s):
        Kc = 1 / (K' * (tau_c + theta))
        Ti = 4 * (tau_c + theta)

    Args:
        model: FOPDT model from step test.
        tau_c_factor: Closed-loop time constant multiplier.
            tau_c = tau_c_factor * max(theta, tau/4, 1.0).
            Higher values give more conservative tuning.
        min_Ti: Minimum integral time [s]. Level loops typically
            need min_Ti=20-50 to avoid excessive flow variation.

    Returns:
        Dict with 'Kp' and 'Ti' keys.
    """
    if abs(model.K) < 1e-12:
        return {"Kp": 0.0, "Ti": 1000.0}

    if model.is_integrating:
        # Integrating process
        theta = model.theta
        tau_c = tau_c_factor * max(theta, 1.0)
        Kp = 1.0 / (model.K * (tau_c + theta))
        Ti = 4.0 * (tau_c + theta)
    else:
        # Standard FOPDT
        theta = model.theta
        tau_c = tau_c_factor * max(theta, model.tau / 4.0, 1.0)
        Kp = (1.0 / model.K) * model.tau / (tau_c + theta)
        Ti = min(model.tau, 4.0 * (tau_c + theta))

    Ti = max(Ti, min_Ti)

    return {"Kp": float(Kp), "Ti": float(Ti)}


def _create_test_config(control_config, loop_name):
    """Create a control config for step testing.

    For quality loop tests: level loops stay AUTO, quality loops OFF.
    For level loop tests: test loop MANUAL, other level AUTO, quality OFF.

    Args:
        control_config: Original control configuration.
        loop_name: Loop being tested.

    Returns:
        ControlSystemConfig configured for step testing.
    """
    # Quality loops OFF for all step tests
    quality_dist_off = control_config.quality_distillate._replace(
        quality_mode=QUALITY_OFF
    )
    quality_bot_off = control_config.quality_bottoms._replace(
        quality_mode=QUALITY_OFF
    )

    if loop_name in ("quality_distillate", "quality_bottoms"):
        # Quality loop test: level AUTO, quality OFF
        return ControlSystemConfig(
            level_reboiler=control_config.level_reboiler._replace(mode=LOOP_AUTO),
            level_condenser=control_config.level_condenser._replace(mode=LOOP_AUTO),
            quality_distillate=quality_dist_off,
            quality_bottoms=quality_bot_off,
        )
    elif loop_name == "level_reboiler":
        # Level reb test: reb MANUAL, cond AUTO, quality OFF
        return ControlSystemConfig(
            level_reboiler=control_config.level_reboiler._replace(mode=LOOP_MANUAL),
            level_condenser=control_config.level_condenser._replace(mode=LOOP_AUTO),
            quality_distillate=quality_dist_off,
            quality_bottoms=quality_bot_off,
        )
    elif loop_name == "level_condenser":
        # Level cond test: cond MANUAL, reb AUTO, quality OFF
        return ControlSystemConfig(
            level_reboiler=control_config.level_reboiler._replace(mode=LOOP_AUTO),
            level_condenser=control_config.level_condenser._replace(mode=LOOP_MANUAL),
            quality_distillate=quality_dist_off,
            quality_bottoms=quality_bot_off,
        )
    else:
        raise ValueError(f"Unknown loop name: {loop_name}")


def _get_mv_cv(loop_name, control_config, env):
    """Get MV name and CV extractor function for a loop.

    Args:
        loop_name: Loop being tested.
        control_config: Target control configuration (determines CV selection).
        env: Environment instance (for state access).

    Returns:
        Tuple of (mv_name, cv_extractor) where cv_extractor(env, info) -> float.
    """
    if loop_name == "quality_distillate":
        mv_name = "reflux_ratio"
        quality_mode = control_config.quality_distillate.quality_mode
        tray_index = control_config.quality_distillate.tray_index
        if quality_mode == QUALITY_TEMPERATURE:
            def cv_extractor(e, info):
                return float(e._state.tray_T[tray_index])
        else:
            def cv_extractor(e, info):
                return float(info["outputs"]["x_D"])
        return mv_name, cv_extractor

    elif loop_name == "quality_bottoms":
        mv_name = "Q_R"
        quality_mode = control_config.quality_bottoms.quality_mode
        tray_index = control_config.quality_bottoms.tray_index
        if quality_mode == QUALITY_TEMPERATURE:
            def cv_extractor(e, info):
                return float(e._state.tray_T[tray_index])
        else:
            def cv_extractor(e, info):
                return float(info["outputs"]["x_B"])
        return mv_name, cv_extractor

    elif loop_name == "level_reboiler":
        mv_name = "B_flow"
        def cv_extractor(e, info):
            return float(info["reboiler_holdup"])
        return mv_name, cv_extractor

    elif loop_name == "level_condenser":
        mv_name = "D_flow"
        def cv_extractor(e, info):
            return float(info["condenser_holdup"])
        return mv_name, cv_extractor

    else:
        raise ValueError(f"Unknown loop name: {loop_name}")


def step_test(
    column_config,
    control_config,
    loop_name,
    step_fraction=0.1,
    n_settle=500,
    n_response=500,
    verbose=False,
):
    """Run deterministic open-loop step test for one control loop.

    Creates a temporary environment configured for the step test,
    settles to steady state, applies a step to the MV, and records
    the CV response.

    For quality loops: level loops remain in AUTO for stability.
    For level loops: the other level loop stays in AUTO.

    Args:
        column_config: Column configuration.
        control_config: Target control configuration (determines CV selection).
        loop_name: Loop to test: "level_reboiler", "level_condenser",
            "quality_distillate", or "quality_bottoms".
        step_fraction: Step size as fraction of MV range.
        n_settle: Steps to reach steady state.
        n_response: Steps to record response.
        verbose: Print progress information.

    Returns:
        StepTestResult with identified FOPDT model.
    """
    from jax_distillation.env.base_env import DistillationColumnEnv

    dt = float(column_config.simulation.dt)

    # Create test control config
    test_config = _create_test_config(control_config, loop_name)

    # Create environment with test config
    env = DistillationColumnEnv(
        config=column_config,
        control_config=test_config,
        max_episode_steps=n_settle + n_response + 100,
    )

    # Get MV name and CV extractor
    mv_name, cv_extractor = _get_mv_cv(loop_name, control_config, env)

    # Get default action
    default_action = env.action_spec.default_action()

    # Find MV index in action array
    mv_index = None
    for i, dim in enumerate(env.action_spec.dims):
        if dim.name == mv_name:
            mv_index = i
            break

    if mv_index is None:
        raise ValueError(
            f"MV '{mv_name}' not found in action spec: "
            f"{[d.name for d in env.action_spec.dims]}"
        )

    # Reset and settle
    obs, info = env.reset(seed=0)

    if verbose:
        print(f"  Settling for {n_settle} steps...")

    for _ in range(n_settle):
        obs, _, _, _, info = env.step(default_action)

    # Record CV at steady state
    cv_initial = cv_extractor(env, info)
    mv_initial = float(default_action[mv_index])

    if verbose:
        print(f"  CV initial: {cv_initial:.6f}, MV initial: {mv_initial:.4f}")

    # Compute step size
    mv_range = float(
        env.action_space.high[mv_index] - env.action_space.low[mv_index]
    )
    mv_step = step_fraction * mv_range

    # Apply step (clip to bounds)
    step_action = default_action.copy()
    step_action[mv_index] = np.clip(
        step_action[mv_index] + mv_step,
        env.action_space.low[mv_index],
        env.action_space.high[mv_index],
    )
    actual_step = float(step_action[mv_index]) - mv_initial

    if verbose:
        print(f"  Applying step: {mv_name} += {actual_step:.4f}")

    # Record response
    cv_response = np.zeros(n_response)
    for i in range(n_response):
        obs, _, _, _, info = env.step(step_action)
        cv_response[i] = cv_extractor(env, info)

    cv_final = float(cv_response[-1])

    if verbose:
        print(f"  CV final: {cv_final:.6f}")

    # Fit FOPDT model
    model = _fit_fopdt(cv_response, cv_initial, actual_step, dt)

    if verbose:
        kind = "integrating" if model.is_integrating else "first-order"
        print(
            f"  Model ({kind}): K={model.K:.6f}, "
            f"tau={model.tau:.1f}, theta={model.theta:.1f}"
        )

    return StepTestResult(
        loop_name=loop_name,
        model=model,
        cv_initial=cv_initial,
        cv_final=cv_final,
        mv_initial=mv_initial,
        mv_step=actual_step,
        cv_response=cv_response,
    )


def _apply_tuning(control_config, tuning_results):
    """Apply tuning results to create updated ControlSystemConfig.

    Replaces PI gains (Kp, Ti) for tuned loops while preserving
    all other settings (bounds, rates, modes, setpoints).

    Args:
        control_config: Original control configuration.
        tuning_results: Dict of tuning results keyed by loop name.

    Returns:
        Updated ControlSystemConfig.
    """
    def _update_level(loop_config, loop_name):
        if loop_name not in tuning_results:
            return loop_config
        r = tuning_results[loop_name]
        new_pi = create_pi_params(
            Kp=r["Kp"],
            Ti=r["Ti"],
            u_min=float(loop_config.pi_params.u_min),
            u_max=float(loop_config.pi_params.u_max),
            du_max=float(loop_config.pi_params.du_max),
        )
        return LevelLoopConfig(
            mode=loop_config.mode,
            pi_params=new_pi,
            meas_params=loop_config.meas_params,
            setpoint=loop_config.setpoint,
        )

    def _update_quality(loop_config, loop_name):
        if loop_name not in tuning_results:
            return loop_config
        r = tuning_results[loop_name]
        new_pi = create_pi_params(
            Kp=r["Kp"],
            Ti=r["Ti"],
            u_min=float(loop_config.pi_params.u_min),
            u_max=float(loop_config.pi_params.u_max),
            du_max=float(loop_config.pi_params.du_max),
        )
        return QualityLoopConfig(
            quality_mode=loop_config.quality_mode,
            loop_mode=loop_config.loop_mode,
            pi_params=new_pi,
            meas_params=loop_config.meas_params,
            setpoint=loop_config.setpoint,
            tray_index=loop_config.tray_index,
        )

    return ControlSystemConfig(
        level_reboiler=_update_level(
            control_config.level_reboiler, "level_reboiler"
        ),
        level_condenser=_update_level(
            control_config.level_condenser, "level_condenser"
        ),
        quality_distillate=_update_quality(
            control_config.quality_distillate, "quality_distillate"
        ),
        quality_bottoms=_update_quality(
            control_config.quality_bottoms, "quality_bottoms"
        ),
    )


def auto_tune(
    column_config,
    control_config,
    seed=0,
    cache_dir=None,
    verbose=False,
):
    """Auto-tune enabled PI loops using step-test identification.

    For each enabled loop, performs a deterministic step test to identify
    process dynamics, then computes PI gains using Skogestad IMC (SIMC)
    tuning rules.

    Tuning is deterministic: fixed step sizes, fixed horizons, no
    randomization. Results are cached by configuration hash.

    Args:
        column_config: Column configuration (physical parameters).
        control_config: Control system configuration to tune.
        seed: Kept for API consistency (procedure is deterministic).
        cache_dir: Optional directory for disk caching. If None, only
            in-memory caching is used.
        verbose: Print tuning progress and results.

    Returns:
        Updated ControlSystemConfig with tuned PI parameters.
    """
    from .tuning_cache import config_hash, load_tuning, save_tuning

    # Compute cache key
    tune_key = config_hash(column_config, control_config)

    if verbose:
        print(f"Auto-tune key: {tune_key[:16]}...")

    # Check cache
    cached = load_tuning(tune_key, cache_dir)
    if cached is not None:
        if verbose:
            print("Using cached tuning results")
        return _apply_tuning(control_config, cached)

    # Determine which loops need tuning
    loops_to_tune = []
    if control_config.level_reboiler.mode == LOOP_AUTO:
        loops_to_tune.append("level_reboiler")
    if control_config.level_condenser.mode == LOOP_AUTO:
        loops_to_tune.append("level_condenser")
    if control_config.quality_distillate.quality_mode != QUALITY_OFF:
        loops_to_tune.append("quality_distillate")
    if control_config.quality_bottoms.quality_mode != QUALITY_OFF:
        loops_to_tune.append("quality_bottoms")

    if not loops_to_tune:
        if verbose:
            print("No loops to tune")
        return control_config

    if verbose:
        print(f"Loops to tune: {loops_to_tune}")

    # Run step tests and compute tuning
    tuning_results = {}
    for loop_name in loops_to_tune:
        if verbose:
            print(f"\n--- Step test: {loop_name} ---")

        result = step_test(
            column_config, control_config, loop_name, verbose=verbose,
        )
        # Level loops need conservative tuning (high min_Ti) to avoid
        # excessive flow variation that propagates through the column.
        # Quality loops can use standard SIMC tuning.
        is_level = loop_name.startswith("level_")
        gains = _skogestad_pi_tuning(
            result.model,
            min_Ti=30.0 if is_level else 1.0,
        )

        tuning_results[loop_name] = {
            "Kp": float(gains["Kp"]),
            "Ti": float(gains["Ti"]),
            "K": float(result.model.K),
            "tau": float(result.model.tau),
            "theta": float(result.model.theta),
            "is_integrating": result.model.is_integrating,
        }

        if verbose:
            print(f"  Tuned: Kp={gains['Kp']:.6f}, Ti={gains['Ti']:.1f}")

    # Save to cache
    save_tuning(tune_key, tuning_results, cache_dir)

    # Apply tuning to config
    return _apply_tuning(control_config, tuning_results)
