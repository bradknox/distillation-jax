"""Control system package for distillation column.

Provides PI controllers, measurement models, and a layered control
architecture for industrial-standard distillation control.

Control layers:
    Layer 1 (Regulatory): Level control for condenser/reboiler inventory
    Layer 2 (Quality): Temperature or composition control for products
"""

from jax_distillation.control.pi import (
    PIParams,
    PIState,
    create_pi_params,
    create_pi_state,
    pi_step,
)
from jax_distillation.control.measurement import (
    MeasurementParams,
    MeasurementState,
    create_measurement_params,
    create_measurement_state,
    measure_step,
)
from jax_distillation.control.config import (
    QUALITY_OFF,
    QUALITY_TEMPERATURE,
    QUALITY_COMPOSITION,
    LOOP_AUTO,
    LOOP_MANUAL,
    LevelLoopConfig,
    QualityLoopConfig,
    ControlSystemConfig,
    default_level_loop_config,
    default_quality_loop_config,
    default_industrial_config,
)
from jax_distillation.control.state import (
    LoopState,
    ControlSystemState,
    create_loop_state,
    create_control_state,
)
from jax_distillation.control.system import (
    ControlSignals,
    extract_signals,
    control_step,
)
from jax_distillation.control.action_spec import (
    ActionDim,
    ActionSpec,
    build_action_spec,
)
from jax_distillation.control.tuning import (
    FOPDTModel,
    StepTestResult,
    step_test,
    auto_tune,
)
from jax_distillation.control.tuning_cache import (
    config_hash,
    load_tuning,
    save_tuning,
    clear_memory_cache,
)

__all__ = [
    # PI controller
    "PIParams",
    "PIState",
    "create_pi_params",
    "create_pi_state",
    "pi_step",
    # Measurement model
    "MeasurementParams",
    "MeasurementState",
    "create_measurement_params",
    "create_measurement_state",
    "measure_step",
    # Config constants
    "QUALITY_OFF",
    "QUALITY_TEMPERATURE",
    "QUALITY_COMPOSITION",
    "LOOP_AUTO",
    "LOOP_MANUAL",
    # Config types
    "LevelLoopConfig",
    "QualityLoopConfig",
    "ControlSystemConfig",
    "default_level_loop_config",
    "default_quality_loop_config",
    "default_industrial_config",
    # State
    "LoopState",
    "ControlSystemState",
    "create_loop_state",
    "create_control_state",
    # System
    "ControlSignals",
    "extract_signals",
    "control_step",
    # Action spec
    "ActionDim",
    "ActionSpec",
    "build_action_spec",
    # Tuning
    "FOPDTModel",
    "StepTestResult",
    "step_test",
    "auto_tune",
    # Tuning cache
    "config_hash",
    "load_tuning",
    "save_tuning",
    "clear_memory_cache",
]
