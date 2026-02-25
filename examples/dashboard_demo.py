"""Example: Interactive distillation column dashboard.

Demonstrates the real-time Matplotlib dashboard with:
- Dynamic sliders for Q_R and reflux_ratio
- Strip charts showing compositions, flows, and holdups
- Tray temperature and composition profiles
- Holdup alarm indicators

Usage:
    python examples/dashboard_demo.py

Close the window to exit.
"""

from jax_distillation.column.config import (
    create_teaching_column_config,
    create_default_safety_limits,
)
from jax_distillation.control.config import default_industrial_config
from jax_distillation.env.base_env import DistillationColumnEnv
from jax_distillation.visualization.dashboard import Dashboard


def main():
    print("=" * 60)
    print("Distillation Column Dashboard Demo")
    print("=" * 60)

    # Create column config
    config = create_teaching_column_config()

    # Create control config (level loops AUTO, quality loops OFF)
    ctrl_config = default_industrial_config(config)

    # Safety interlock thresholds (IEC 61511 defaults).
    # Fractions of vessel level range; setpoint is at 50% of range.
    # Modify here to change when emergency shutdown triggers.
    safety_limits = create_default_safety_limits(
        reboiler_level_low_low=0.10,    # 10% of range → trip heat source
        reboiler_level_high_high=0.90,  # 90% of range → isolate feed
        condenser_level_low_low=0.10,   # 10% of range → trip reflux pump
        condenser_level_high_high=0.90, # 90% of range → isolate feed
    )

    # Create environment
    env = DistillationColumnEnv(
        config=config,
        control_config=ctrl_config,
        max_episode_steps=10_000_000,  # Effectively infinite; use Reset button
        safety_limits=safety_limits,
    )

    print(f"\nAction spec: {env.action_spec.names}")
    print(f"Action dims: {env.action_spec.n_dims}")
    print("\nStarting dashboard... Close the window to exit.")

    # Create and run dashboard
    dashboard = Dashboard(env, history_len=500, update_interval_ms=50)
    dashboard.run()


if __name__ == "__main__":
    main()
