"""Action specification system for dynamic action spaces.

Builds a Gymnasium-compatible action space based on which control loops
are enabled. When a controller is ON, the agent sets a setpoint; when
OFF, the agent sets the manipulated variable directly.

The ActionSpec is constructed once at environment initialization and
remains static for the episode lifetime (Gym cannot change action_space
mid-episode).
"""

import numpy as np
from typing import NamedTuple
from gymnasium import spaces

from jax_distillation.control.config import (
    ControlSystemConfig,
    QUALITY_OFF,
    QUALITY_TEMPERATURE,
    QUALITY_COMPOSITION,
    LOOP_AUTO,
    LOOP_MANUAL,
)


class ActionDim(NamedTuple):
    """Specification for a single action dimension.

    Attributes:
        name: Short identifier (e.g., 'Q_R', 'T_top_setpoint').
        low: Lower bound of the action.
        high: Upper bound of the action.
        default: Default value.
        units: Physical units string.
        description: Human-readable description.
    """

    name: str
    low: float
    high: float
    default: float
    units: str
    description: str


class ActionSpec:
    """Ordered specification of active action dimensions.

    Built from a ControlSystemConfig, this object describes which
    action dimensions the agent controls and their bounds.

    Attributes:
        dims: List of ActionDim in order.
    """

    def __init__(self, dims: list[ActionDim]):
        self.dims = dims
        self._name_to_idx = {d.name: i for i, d in enumerate(dims)}

    @property
    def n_dims(self) -> int:
        """Number of action dimensions."""
        return len(self.dims)

    @property
    def names(self) -> list[str]:
        """List of action dimension names."""
        return [d.name for d in self.dims]

    def box_space(self) -> spaces.Box:
        """Create a Gymnasium Box action space.

        Returns:
            Box space with bounds from all active action dimensions.
        """
        low = np.array([d.low for d in self.dims], dtype=np.float32)
        high = np.array([d.high for d in self.dims], dtype=np.float32)
        return spaces.Box(low=low, high=high, dtype=np.float32)

    def default_action(self) -> np.ndarray:
        """Get the default action (center of action space).

        Returns:
            Array of default values for all dimensions.
        """
        return np.array([d.default for d in self.dims], dtype=np.float32)

    def encode(self, named_values: dict[str, float]) -> np.ndarray:
        """Encode a dict of named values into an action array.

        Missing keys use the default value for that dimension.

        Args:
            named_values: Dict mapping action names to values.

        Returns:
            Action array with values in the correct order.
        """
        action = self.default_action()
        for name, value in named_values.items():
            if name in self._name_to_idx:
                action[self._name_to_idx[name]] = value
        return action

    def decode(self, action: np.ndarray) -> dict[str, float]:
        """Decode an action array into a dict of named values.

        Args:
            action: Action array (length must match n_dims).

        Returns:
            Dict mapping action names to values.
        """
        return {d.name: float(action[i]) for i, d in enumerate(self.dims)}

    def to_dicts(self) -> list[dict]:
        """Serialize action spec to list of dicts (for info dict).

        Returns:
            List of serializable dicts describing each dimension.
        """
        return [
            {
                "name": d.name,
                "low": d.low,
                "high": d.high,
                "default": d.default,
                "units": d.units,
                "description": d.description,
            }
            for d in self.dims
        ]


def build_action_spec(config: ControlSystemConfig) -> ActionSpec:
    """Build an ActionSpec from a control system configuration.

    Logic:
    - Quality distillate OFF -> agent controls reflux_ratio
    - Quality distillate ON (TEMP or COMP) -> agent controls setpoint
    - Quality bottoms OFF -> agent controls Q_R
    - Quality bottoms ON (TEMP or COMP) -> agent controls setpoint
    - Level reboiler AUTO -> B_flow not in action space (PI controls it)
    - Level reboiler MANUAL -> agent controls B_flow
    - Level condenser AUTO -> D_flow not in action space (PI controls it)
    - Level condenser MANUAL -> agent controls D_flow

    Args:
        config: Control system configuration.

    Returns:
        ActionSpec describing the active action dimensions.
    """
    dims = []

    # --- Bottoms quality / Q_R ---
    if config.quality_bottoms.quality_mode == QUALITY_OFF:
        # Agent controls Q_R directly
        dims.append(
            ActionDim(
                name="Q_R",
                low=float(config.quality_bottoms.pi_params.u_min),
                high=float(config.quality_bottoms.pi_params.u_max),
                default=5000.0,
                units="W",
                description="Reboiler duty",
            )
        )
    elif config.quality_bottoms.quality_mode == QUALITY_TEMPERATURE:
        # Agent controls temperature setpoint
        dims.append(
            ActionDim(
                name="T_bottom_setpoint",
                low=330.0,
                high=380.0,
                default=float(config.quality_bottoms.setpoint),
                units="K",
                description="Bottom tray temperature setpoint",
            )
        )
    elif config.quality_bottoms.quality_mode == QUALITY_COMPOSITION:
        # Agent controls composition setpoint
        dims.append(
            ActionDim(
                name="x_B_setpoint",
                low=0.001,
                high=0.5,
                default=float(config.quality_bottoms.setpoint),
                units="mol frac",
                description="Bottoms composition setpoint",
            )
        )

    # --- Distillate quality / reflux_ratio ---
    if config.quality_distillate.quality_mode == QUALITY_OFF:
        # Agent controls reflux_ratio directly
        dims.append(
            ActionDim(
                name="reflux_ratio",
                low=float(config.quality_distillate.pi_params.u_min),
                high=float(config.quality_distillate.pi_params.u_max),
                default=3.0,
                units="",
                description="Reflux ratio (R/D)",
            )
        )
    elif config.quality_distillate.quality_mode == QUALITY_TEMPERATURE:
        # Agent controls temperature setpoint
        dims.append(
            ActionDim(
                name="T_top_setpoint",
                low=330.0,
                high=370.0,
                default=float(config.quality_distillate.setpoint),
                units="K",
                description="Top tray temperature setpoint",
            )
        )
    elif config.quality_distillate.quality_mode == QUALITY_COMPOSITION:
        # Agent controls composition setpoint
        dims.append(
            ActionDim(
                name="x_D_setpoint",
                low=0.5,
                high=0.999,
                default=float(config.quality_distillate.setpoint),
                units="mol frac",
                description="Distillate composition setpoint",
            )
        )

    # --- Reboiler level / B_flow ---
    if config.level_reboiler.mode == LOOP_MANUAL:
        dims.append(
            ActionDim(
                name="B_flow",
                low=float(config.level_reboiler.pi_params.u_min),
                high=float(config.level_reboiler.pi_params.u_max),
                default=0.03,
                units="mol/s",
                description="Bottoms product flow rate",
            )
        )

    # --- Condenser level / D_flow ---
    if config.level_condenser.mode == LOOP_MANUAL:
        dims.append(
            ActionDim(
                name="D_flow",
                low=float(config.level_condenser.pi_params.u_min),
                high=float(config.level_condenser.pi_params.u_max),
                default=0.02,
                units="mol/s",
                description="Distillate product flow rate",
            )
        )

    return ActionSpec(dims)
