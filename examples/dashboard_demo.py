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

from jax_distillation.column.config import create_teaching_column_config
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

    # Create environment
    env = DistillationColumnEnv(
        config=config,
        control_config=ctrl_config,
        max_episode_steps=10000,
    )

    print(f"\nAction spec: {env.action_spec.names}")
    print(f"Action dims: {env.action_spec.n_dims}")
    print("\nStarting dashboard... Close the window to exit.")

    # Create and run dashboard
    dashboard = Dashboard(env, history_len=500, update_interval_ms=50)
    dashboard.run()


if __name__ == "__main__":
    main()
