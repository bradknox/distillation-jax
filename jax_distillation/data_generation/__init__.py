"""Data generation utilities for distillation column RL.

Provides tools for generating training datasets:
- Operator intervention trajectories (simulating human operators)
"""

from jax_distillation.data_generation.operator_interventions import (
    InterventionConfig,
    generate_operator_trajectory,
)

__all__ = [
    "InterventionConfig",
    "generate_operator_trajectory",
]
