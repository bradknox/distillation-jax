"""Gymnasium environment for distillation column control.

This module provides a Gymnasium-compatible environment for RL training
on distillation column control tasks.
"""

import gymnasium as gym
import numpy as np
import jax
import jax.numpy as jnp
from typing import Any

from jax_distillation.column.config import (
    ColumnConfig,
    SafetyLimits,
    create_teaching_column_config,
    create_config_with_external_control,
    create_default_safety_limits,
)
from jax_distillation.column.column import (
    FullColumnState,
    ColumnAction,
    ColumnOutputs,
    column_step,
    make_column_step_fn,
    create_initial_column_state,
    create_default_action,
)
from jax_distillation.env.spaces import (
    create_action_space,
    create_reduced_action_space,
    create_observation_space,
    ObservationNormalizer,
    ActionDenormalizer,
)
from jax_distillation.env.rewards import (
    RewardConfig,
    create_default_reward_config,
    compute_reward,
)
from jax_distillation.core.validation import assert_column_state


class DistillationColumnEnv(gym.Env):
    """Gymnasium environment for distillation column control.

    This environment simulates a distillation column and provides
    a standard RL interface for training control policies.

    Observation Space:
        Normalized state information including tray temperatures,
        compositions, and product qualities.

    Action Space:
        Control inputs: reboiler duty, reflux ratio, and flow setpoints.

    Reward:
        Configurable combination of:
        - Product purity (tracking target compositions)
        - Energy efficiency (minimizing reboiler duty)
        - Stability (smooth operation)
        - Constraint satisfaction

    Episode Termination:
        - Maximum steps reached
        - Constraint violations (optional)
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        config: ColumnConfig | None = None,
        reward_config: RewardConfig | None = None,
        max_episode_steps: int = 1000,
        use_reduced_action_space: bool = False,
        include_flows_in_obs: bool = True,
        include_holdups_in_obs: bool = False,
        terminate_on_constraint_violation: bool = False,
        render_mode: str | None = None,
        control_config=None,
        safety_limits: SafetyLimits | None = None,
    ):
        """Initialize the distillation column environment.

        Args:
            config: Column configuration. Uses teaching column if None.
            reward_config: Reward configuration. Uses defaults if None.
            max_episode_steps: Maximum steps per episode.
            use_reduced_action_space: If True, only control Q_R and reflux ratio.
                Ignored when control_config is provided.
            include_flows_in_obs: Include flow rates in observation.
            include_holdups_in_obs: Include liquid holdups in observation.
            terminate_on_constraint_violation: End episode on constraint violation.
            render_mode: Rendering mode ("human" or "rgb_array").
            control_config: ControlSystemConfig for layered control.
                If None, uses legacy behavior (direct action space).
                If provided, builds ActionSpec-based action space and
                runs control loops in step().
            safety_limits: Safety interlock thresholds (LALL/LAHH) for
                emergency shutdown. Uses IEC 61511 defaults if None.
        """
        super().__init__()

        # Configuration
        self.config = config or create_teaching_column_config()
        self.reward_config = reward_config or create_default_reward_config()
        self.max_episode_steps = max_episode_steps
        self.terminate_on_constraint = terminate_on_constraint_violation
        self.render_mode = render_mode
        self.safety_limits = safety_limits or create_default_safety_limits()

        # Control system
        self.control_config = control_config
        self._control_state = None
        self.action_spec = None

        # Space parameters
        self.use_reduced_action_space = use_reduced_action_space
        self.include_flows_in_obs = include_flows_in_obs
        self.include_holdups_in_obs = include_holdups_in_obs

        # Create spaces
        n_trays = self.config.geometry.n_trays

        if control_config is not None:
            # Control system mode: build action space from ActionSpec
            from jax_distillation.control.action_spec import build_action_spec
            from jax_distillation.control.config import LOOP_AUTO

            self.action_spec = build_action_spec(control_config)
            self.action_space = self.action_spec.box_space()

            # Disable embedded level control where external PI is active
            external_reb = control_config.level_reboiler.mode == LOOP_AUTO
            external_cond = control_config.level_condenser.mode == LOOP_AUTO
            self.config = create_config_with_external_control(
                self.config, external_reb, external_cond
            )
        elif use_reduced_action_space:
            self.action_space = create_reduced_action_space()
        else:
            self.action_space = create_action_space()

        self.observation_space = create_observation_space(
            n_trays=n_trays,
            include_flows=include_flows_in_obs,
            include_holdups=include_holdups_in_obs,
        )

        # Normalizers
        self.obs_normalizer = ObservationNormalizer()
        self.action_denormalizer = ActionDenormalizer()

        # State
        self._state: FullColumnState | None = None
        self._prev_x_D: float = 0.0
        self._prev_x_B: float = 0.0
        self._step_count: int = 0
        self._rng_key = None

        # Default action values for reduced action space
        self._default_B_setpoint = 0.03
        self._default_D_setpoint = 0.02

        # Create JIT-compiled step function for performance
        self._jit_step_fn = jax.jit(make_column_step_fn(self.config))

        # Create batched step function for scan-based multi_step
        if self.control_config is not None:
            self._batched_step_fn = self._make_scan_step_fn()
        else:
            self._batched_step_fn = None

    def update_config(self, new_config: ColumnConfig):
        """Replace the column config, rebuild JIT functions, and reset state.

        Use this when simulator parameters (Murphree efficiency, hydraulics,
        feed conditions, etc.) change at runtime.  Rebuilding the JIT step
        functions takes 1-2 seconds.

        Args:
            new_config: New ColumnConfig to use.
        """
        self.config = new_config
        self._jit_step_fn = jax.jit(make_column_step_fn(self.config))
        if self.control_config is not None:
            self._batched_step_fn = self._make_scan_step_fn()
        self.reset()

    def update_control_config(self, new_control_config):
        """Replace the control config, rebuild scan function, reset control state.

        Use this when PI gains change (e.g., after auto-tuning).  Does not
        change the action spec or action space since only Kp/Ti are affected.

        Args:
            new_control_config: New ControlSystemConfig with tuned PI params.
        """
        self.control_config = new_control_config
        self._batched_step_fn = self._make_scan_step_fn()
        from jax_distillation.control.state import create_control_state
        self._control_state = create_control_state(new_control_config)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the environment to initial state.

        Args:
            seed: Random seed for reproducibility.
            options: Additional options (e.g., custom initial state).

        Returns:
            Tuple of (initial_observation, info_dict).
        """
        super().reset(seed=seed)

        # Initialize RNG for measurement noise
        import jax
        rng_seed = seed if seed is not None else 0
        self._rng_key = jax.random.PRNGKey(rng_seed)

        # Handle options
        if options and "initial_state" in options:
            self._state = options["initial_state"]
        else:
            self._state = create_initial_column_state(self.config)

        # Validate initial state (catches bugs in state construction or custom states)
        assert_column_state(self._state, self.config)

        self._step_count = 0

        # Initialize control system state if configured
        if self.control_config is not None:
            from jax_distillation.control.state import create_control_state
            self._control_state = create_control_state(self.control_config)

        # Get initial products for stability tracking
        action = self._get_default_action()
        _, outputs = self._jit_step_fn(self._state, action)
        self._prev_x_D = float(outputs.x_D)
        self._prev_x_B = float(outputs.x_B)

        observation = self._get_observation()
        info = self._get_info()

        return observation, info

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Execute one environment step.

        When control_config is set, the flow is:
        1. Decode agent action via ActionSpec
        2. Run control_step to produce ColumnAction
        3. Step the physics
        4. Return observation and info with controller details

        Args:
            action: Control action from the agent.

        Returns:
            Tuple of (observation, reward, terminated, truncated, info).
        """
        import jax

        if self.control_config is not None:
            # Control system path
            column_action, control_info = self._control_step(action)
        else:
            # Legacy path
            column_action = self._process_action(action)
            control_info = None

        # Step the simulation (using JIT-compiled function)
        self._state, outputs = self._jit_step_fn(self._state, column_action)
        self._step_count += 1

        # Validate state after physics step (catches solver failures, NaN propagation)
        assert_column_state(self._state, self.config)

        # Get observation
        observation = self._get_observation()

        # Compute reward
        x_D = float(outputs.x_D)
        x_B = float(outputs.x_B)
        dx_D = x_D - self._prev_x_D
        dx_B = x_B - self._prev_x_B

        reward, reward_components = compute_reward(
            x_D=x_D,
            x_B=x_B,
            Q_R=float(outputs.Q_R),
            dx_D=dx_D,
            dx_B=dx_B,
            tray_M=np.array(self._state.tray_M),
            tray_T=np.array(self._state.tray_T),
            config=self.reward_config,
        )

        # Update previous values
        self._prev_x_D = x_D
        self._prev_x_B = x_B

        # Check termination conditions
        terminated = False
        if self.terminate_on_constraint and reward_components["constraint"] < -1.0:
            terminated = True

        # Check safety interlocks (ESD)
        safety_trip = self._check_safety_interlocks(
            float(self._state.reboiler.M),
            float(self._state.condenser.M),
        )
        if safety_trip is not None:
            terminated = True

        truncated = self._step_count >= self.max_episode_steps

        # Info
        info = self._get_info()
        if safety_trip is not None:
            info["safety_trip"] = safety_trip
        info["reward_components"] = reward_components
        info["outputs"] = {
            "D": float(outputs.D),
            "x_D": x_D,
            "B": float(outputs.B),
            "x_B": x_B,
            "Q_R": float(outputs.Q_R),
            "Q_C": float(outputs.Q_C),
        }
        if control_info is not None:
            info["control"] = control_info
        if self.action_spec is not None:
            info["action_spec"] = self.action_spec.to_dicts()

        return observation, reward, terminated, truncated, info

    def _control_step(self, action: np.ndarray) -> tuple[ColumnAction, dict]:
        """Run control system to produce ColumnAction from agent action.

        Args:
            action: Raw action array from agent.

        Returns:
            Tuple of (ColumnAction, control_info dict).
        """
        import jax
        import jax.numpy as jnp
        from jax_distillation.control.system import control_step
        from jax_distillation.control.config import LOOP_AUTO

        # Clip and decode action
        action = np.clip(action, self.action_space.low, self.action_space.high)
        agent_action_dict = self.action_spec.decode(action)

        # Convert dict values to jnp arrays
        agent_action_jax = {
            k: jnp.array(v) for k, v in agent_action_dict.items()
        }

        dt = self.config.simulation.dt
        self._rng_key, subkey = jax.random.split(self._rng_key)

        column_action, new_control_state = control_step(
            self._control_state,
            self._state,
            agent_action_jax,
            self.control_config,
            dt,
            subkey,
        )
        self._control_state = new_control_state

        # Build control info for debugging
        control_info = {
            "Q_R_cmd": float(column_action.Q_R),
            "reflux_ratio_cmd": float(column_action.reflux_ratio),
            "B_cmd": float(column_action.B_setpoint),
            "D_cmd": float(column_action.D_setpoint),
            "agent_action": agent_action_dict,
        }

        return column_action, control_info

    def _make_scan_step_fn(self):
        """Create JIT-compiled batch step function for scan.

        Returns a function that runs N steps of control_step + column_step
        using jax.lax.scan for efficient batched execution.
        """
        config = self.config
        control_config = self.control_config
        col_step_fn = make_column_step_fn(config)
        from jax_distillation.control.system import control_step as ctrl_step

        @jax.jit
        def batched_step(col_state, ctrl_state, agent_action_jax, rng_keys):
            dt = config.simulation.dt

            def scan_body(carry, rng_key):
                cs, cts = carry
                col_action, new_cts = ctrl_step(
                    cts, cs, agent_action_jax, control_config, dt, rng_key
                )
                new_cs, outputs = col_step_fn(cs, col_action)
                return (new_cs, new_cts), (
                    outputs, col_action, new_cs.condenser.M, new_cs.reboiler.M
                )

            final_carry, stacked = jax.lax.scan(
                scan_body, (col_state, ctrl_state), rng_keys
            )
            return final_carry, stacked

        return batched_step

    def multi_step(
        self, action: np.ndarray, n_steps: int
    ) -> tuple[list[dict], bool]:
        """Run N environment steps efficiently.

        Uses jax.lax.scan for batched execution when n_steps > 5 and
        control_config is set. Falls back to a Python loop otherwise.

        Args:
            action: Action array (held constant for all N steps).
            n_steps: Number of steps to execute.

        Returns:
            Tuple of (list of info dicts, terminated flag).
        """
        if n_steps <= 0:
            return [], False

        # Fall back to Python loop for small counts or legacy mode
        if n_steps <= 5 or self._batched_step_fn is None:
            infos = []
            terminated = False
            for _ in range(n_steps):
                obs, reward, term, trunc, info = self.step(action)
                infos.append(info)
                if term or trunc:
                    terminated = True
                    break
            return infos, terminated

        # Scan path: efficient batched execution
        # 1. Decode action once
        clipped = np.clip(action, self.action_space.low, self.action_space.high)
        agent_action_dict = self.action_spec.decode(clipped)
        agent_action_jax = {
            k: jnp.array(v) for k, v in agent_action_dict.items()
        }

        # 2. Pre-split RNG keys
        rng_keys = jax.random.split(self._rng_key, n_steps + 1)
        self._rng_key = rng_keys[-1]
        step_keys = rng_keys[:n_steps]

        # 3. Run scan
        (new_col_state, new_ctrl_state), stacked = self._batched_step_fn(
            self._state, self._control_state, agent_action_jax, step_keys
        )

        # 4. Update internal state
        self._state = new_col_state
        self._control_state = new_ctrl_state
        self._step_count += n_steps

        # 5. Unstack scan outputs into info dicts, checking safety at each step
        stacked_outputs, stacked_actions, stacked_cond_M, stacked_reb_M = stacked
        infos = []
        safety_trip = None
        for i in range(n_steps):
            info = {
                "step": self._step_count - n_steps + i + 1,
                "time": float(stacked_outputs.x_D[i]) * 0,  # placeholder
                "condenser_holdup": float(stacked_cond_M[i]),
                "reboiler_holdup": float(stacked_reb_M[i]),
                "outputs": {
                    "D": float(stacked_outputs.D[i]),
                    "x_D": float(stacked_outputs.x_D[i]),
                    "B": float(stacked_outputs.B[i]),
                    "x_B": float(stacked_outputs.x_B[i]),
                    "Q_R": float(stacked_outputs.Q_R[i]),
                    "Q_C": float(stacked_outputs.Q_C[i]),
                },
                "control": {
                    "Q_R_cmd": float(stacked_actions.Q_R[i]),
                    "reflux_ratio_cmd": float(stacked_actions.reflux_ratio[i]),
                    "B_cmd": float(stacked_actions.B_setpoint[i]),
                    "D_cmd": float(stacked_actions.D_setpoint[i]),
                },
            }
            # Check safety interlocks on this step's holdups
            if safety_trip is None:
                safety_trip = self._check_safety_interlocks(
                    float(stacked_reb_M[i]),
                    float(stacked_cond_M[i]),
                )
            if safety_trip is not None:
                info["safety_trip"] = safety_trip
            infos.append(info)

        # 6. Check termination on final state
        terminated = self._step_count >= self.max_episode_steps
        if safety_trip is not None:
            terminated = True

        return infos, terminated

    def _process_action(self, action: np.ndarray) -> ColumnAction:
        """Convert numpy action to ColumnAction.

        Args:
            action: Raw action from agent.

        Returns:
            ColumnAction for simulation.
        """
        # Clip action to valid range
        action = np.clip(action, self.action_space.low, self.action_space.high)

        if self.use_reduced_action_space:
            Q_R = float(action[0])
            reflux_ratio = float(action[1])
            B_setpoint = self._default_B_setpoint
            D_setpoint = self._default_D_setpoint
        else:
            Q_R = float(action[0])
            reflux_ratio = float(action[1])
            B_setpoint = float(action[2])
            D_setpoint = float(action[3])

        return ColumnAction(
            Q_R=jnp.array(Q_R),
            reflux_ratio=jnp.array(reflux_ratio),
            B_setpoint=jnp.array(B_setpoint),
            D_setpoint=jnp.array(D_setpoint),
        )

    def _get_default_action(self) -> ColumnAction:
        """Get default action for initial evaluation."""
        return create_default_action(
            Q_R=5000.0,
            reflux_ratio=3.0,
            B_setpoint=self._default_B_setpoint,
            D_setpoint=self._default_D_setpoint,
        )

    def _get_observation(self) -> np.ndarray:
        """Extract observation from current state.

        Returns:
            Normalized observation array.
        """
        state = self._state
        n_trays = self.config.geometry.n_trays

        obs_parts = []

        # Tray temperatures (normalized)
        tray_T_norm = self.obs_normalizer.normalize_temperature(np.array(state.tray_T))
        obs_parts.append(tray_T_norm)

        # Tray compositions (already in [0, 1])
        obs_parts.append(np.array(state.tray_x))

        # Reboiler state
        reb_T_norm = self.obs_normalizer.normalize_temperature(
            np.array([float(state.reboiler.T)])
        )
        obs_parts.append(reb_T_norm)
        obs_parts.append(np.array([float(state.reboiler.x)]))

        # Condenser state
        cond_T_norm = self.obs_normalizer.normalize_temperature(
            np.array([float(state.condenser.T)])
        )
        obs_parts.append(cond_T_norm)
        obs_parts.append(np.array([float(state.condenser.x)]))

        # Flow information (if included)
        if self.include_flows_in_obs:
            # Use condenser/reboiler states as proxies for product flows
            # In full implementation, would compute actual flows
            D_norm = self.obs_normalizer.normalize_flow(np.array([0.02]))  # Approximate
            B_norm = self.obs_normalizer.normalize_flow(np.array([0.03]))
            x_D = np.array([float(state.condenser.x)])
            x_B = np.array([float(state.reboiler.x)])
            obs_parts.extend([D_norm, B_norm, x_D, x_B])

        # Holdups (if included)
        if self.include_holdups_in_obs:
            tray_M_norm = self.obs_normalizer.normalize_holdup(np.array(state.tray_M))
            reb_M_norm = self.obs_normalizer.normalize_holdup(
                np.array([float(state.reboiler.M)])
            )
            cond_M_norm = self.obs_normalizer.normalize_holdup(
                np.array([float(state.condenser.M)])
            )
            obs_parts.extend([tray_M_norm, reb_M_norm, cond_M_norm])

        observation = np.concatenate(obs_parts).astype(np.float32)

        # Clip to valid range
        observation = np.clip(observation, 0.0, 1.0)

        return observation

    def _check_safety_interlocks(self, M_reb: float, M_cond: float) -> str | None:
        """Check safety interlock thresholds against current holdups.

        Implements level-based Safety Instrumented Functions (SIFs) per
        IEC 61511. Thresholds are fractions of the vessel level range,
        where vessel_capacity = 2 * M_setpoint (setpoint at 50%).

        Args:
            M_reb: Current reboiler holdup [mol].
            M_cond: Current condenser holdup [mol].

        Returns:
            Description of the triggered interlock, or None if all OK.
        """
        sl = self.safety_limits
        if not sl.enabled:
            return None

        M_sp_reb = float(self.config.controllers.M_setpoint_reboiler)
        M_sp_cond = float(self.config.controllers.M_setpoint_condenser)

        # Vessel capacity = 2 * setpoint (setpoint at 50% of range)
        reb_capacity = 2.0 * M_sp_reb
        cond_capacity = 2.0 * M_sp_cond

        # Reboiler LALL — risk: dry heating of tubes
        if M_reb < sl.reboiler_level_low_low * reb_capacity:
            return (
                f"Reboiler LALL: holdup {M_reb:.3f} mol < "
                f"{sl.reboiler_level_low_low*100:.0f}% of vessel range "
                f"({sl.reboiler_level_low_low * reb_capacity:.3f} mol). "
                f"Trip: heat source shutdown."
            )

        # Reboiler LAHH — risk: liquid carryover
        if M_reb > sl.reboiler_level_high_high * reb_capacity:
            return (
                f"Reboiler LAHH: holdup {M_reb:.3f} mol > "
                f"{sl.reboiler_level_high_high*100:.0f}% of vessel range "
                f"({sl.reboiler_level_high_high * reb_capacity:.3f} mol). "
                f"Trip: feed isolation."
            )

        # Condenser LALL — risk: reflux pump cavitation
        if M_cond < sl.condenser_level_low_low * cond_capacity:
            return (
                f"Condenser LALL: holdup {M_cond:.3f} mol < "
                f"{sl.condenser_level_low_low*100:.0f}% of vessel range "
                f"({sl.condenser_level_low_low * cond_capacity:.3f} mol). "
                f"Trip: reflux pump shutdown."
            )

        # Condenser LAHH — risk: overfill to flare
        if M_cond > sl.condenser_level_high_high * cond_capacity:
            return (
                f"Condenser LAHH: holdup {M_cond:.3f} mol > "
                f"{sl.condenser_level_high_high*100:.0f}% of vessel range "
                f"({sl.condenser_level_high_high * cond_capacity:.3f} mol). "
                f"Trip: feed isolation."
            )

        return None

    def _get_info(self) -> dict[str, Any]:
        """Get additional information about current state.

        Returns:
            Info dictionary.
        """
        state = self._state
        return {
            "step": self._step_count,
            "time": float(state.t),
            "reboiler_holdup": float(state.reboiler.M),
            "condenser_holdup": float(state.condenser.M),
            "tray_holdup_mean": float(np.mean(np.array(state.tray_M))),
        }

    def render(self) -> np.ndarray | None:
        """Render the environment.

        Returns:
            RGB array if render_mode is "rgb_array", None otherwise.
        """
        if self.render_mode is None:
            return None

        # Simple text rendering for "human" mode
        if self.render_mode == "human":
            state = self._state
            print(f"\nStep {self._step_count}:")
            print(f"  Distillate x: {float(state.condenser.x):.3f}")
            print(f"  Bottoms x: {float(state.reboiler.x):.3f}")
            print(f"  Reboiler T: {float(state.reboiler.T):.1f} K")
            print(f"  Condenser T: {float(state.condenser.T):.1f} K")
            return None

        # For "rgb_array" mode, return a simple visualization
        if self.render_mode == "rgb_array":
            # Create a simple column visualization
            n_trays = self.config.geometry.n_trays
            height = 100 + n_trays * 20
            width = 200
            img = np.ones((height, width, 3), dtype=np.uint8) * 255

            # Draw column outline
            img[20:height - 20, 50:150, :] = 200

            # Draw trays with color based on composition
            state = self._state
            for i, x in enumerate(state.tray_x):
                y = 30 + i * 20
                color = int(255 * float(x))
                img[y : y + 15, 60:140, 0] = color
                img[y : y + 15, 60:140, 1] = 0
                img[y : y + 15, 60:140, 2] = 255 - color

            return img

        return None

    def close(self):
        """Clean up environment resources."""
        pass


def make_env(
    config_kwargs: dict[str, Any] | None = None,
    env_kwargs: dict[str, Any] | None = None,
) -> DistillationColumnEnv:
    """Factory function to create environment.

    Args:
        config_kwargs: Arguments for create_teaching_column_config.
        env_kwargs: Arguments for DistillationColumnEnv.

    Returns:
        Configured environment instance.
    """
    config_kwargs = config_kwargs or {}
    env_kwargs = env_kwargs or {}

    config = create_teaching_column_config(**config_kwargs)
    return DistillationColumnEnv(config=config, **env_kwargs)


# Register environment with Gymnasium
gym.register(
    id="DistillationColumn-v0",
    entry_point="jax_distillation.env.base_env:DistillationColumnEnv",
    max_episode_steps=1000,
)
