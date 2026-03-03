"""Example: Distillation column with layered control system.

Demonstrates the control system with:
- PI level control for reboiler and condenser inventory
- Agent-controlled Q_R and reflux_ratio (quality loops OFF)

Compares operation with and without the control system.
"""

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from jax_distillation.column.config import create_teaching_column_config
from jax_distillation.column.column import (
    column_step,
    create_initial_column_state,
    create_default_action,
)
from jax_distillation.control.config import default_industrial_config
from jax_distillation.env.base_env import DistillationColumnEnv


def run_controlled_simulation():
    """Run and compare controlled vs uncontrolled column."""
    print("=" * 60)
    print("Controlled Distillation Column Simulation")
    print("=" * 60)

    config = create_teaching_column_config()

    # --- Uncontrolled baseline (legacy) ---
    print("\n1. Running uncontrolled simulation (legacy)...")
    legacy_action = create_default_action(Q_R=5000.0, reflux_ratio=3.0, B_setpoint=0.03, D_setpoint=0.02)
    legacy_init = create_initial_column_state(config)

    def legacy_step(state, _):
        new_state, outputs = column_step(state, legacy_action, config)
        return new_state, (outputs.x_D, outputs.x_B, new_state.reboiler.M, new_state.condenser.M)

    _, (x_D_arr, x_B_arr, M_reb_arr, M_cond_arr) = jax.lax.scan(
        legacy_step, legacy_init, None, length=500
    )
    legacy_data = {
        "x_D": [float(v) for v in x_D_arr],
        "x_B": [float(v) for v in x_B_arr],
        "M_reb": [float(v) for v in M_reb_arr],
        "M_cond": [float(v) for v in M_cond_arr],
    }

    # --- Controlled with PI level loops ---
    print("2. Running controlled simulation (PI level loops)...")
    ctrl_config = default_industrial_config(config)
    env_ctrl = DistillationColumnEnv(
        config=config, control_config=ctrl_config, max_episode_steps=500
    )
    obs, info = env_ctrl.reset(seed=42)

    ctrl_data = {"x_D": [], "x_B": [], "M_reb": [], "M_cond": [], "B_cmd": [], "D_cmd": []}
    action = env_ctrl.action_spec.default_action()

    print(f"   Action spec: {env_ctrl.action_spec.names}")
    print(f"   Action dims: {env_ctrl.action_spec.n_dims}")

    infos, _ = env_ctrl.multi_step(action, n_steps=500)
    for info in infos:
        ctrl_data["x_D"].append(info["outputs"]["x_D"])
        ctrl_data["x_B"].append(info["outputs"]["x_B"])
        ctrl_data["M_reb"].append(info["reboiler_holdup"])
        ctrl_data["M_cond"].append(info["condenser_holdup"])
        ctrl_data["B_cmd"].append(info["control"]["B_cmd"])
        ctrl_data["D_cmd"].append(info["control"]["D_cmd"])

    # --- Plot comparison ---
    print("3. Generating comparison plot...")
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    t = np.arange(500)

    # Product compositions
    axes[0, 0].plot(t, legacy_data["x_D"], label="Legacy", alpha=0.7)
    axes[0, 0].plot(t, ctrl_data["x_D"], label="PI Control", alpha=0.7)
    axes[0, 0].set_ylabel("x_D [mol frac]")
    axes[0, 0].set_title("Distillate Composition")
    axes[0, 0].legend()

    axes[0, 1].plot(t, legacy_data["x_B"], label="Legacy", alpha=0.7)
    axes[0, 1].plot(t, ctrl_data["x_B"], label="PI Control", alpha=0.7)
    axes[0, 1].set_ylabel("x_B [mol frac]")
    axes[0, 1].set_title("Bottoms Composition")
    axes[0, 1].legend()

    # Holdups
    axes[1, 0].plot(t, legacy_data["M_reb"], label="Legacy", alpha=0.7)
    axes[1, 0].plot(t, ctrl_data["M_reb"], label="PI Control", alpha=0.7)
    axes[1, 0].axhline(y=10.0, color="k", linestyle="--", alpha=0.3, label="Setpoint")
    axes[1, 0].set_ylabel("M_reb [mol]")
    axes[1, 0].set_title("Reboiler Holdup")
    axes[1, 0].legend()

    axes[1, 1].plot(t, legacy_data["M_cond"], label="Legacy", alpha=0.7)
    axes[1, 1].plot(t, ctrl_data["M_cond"], label="PI Control", alpha=0.7)
    axes[1, 1].axhline(y=5.0, color="k", linestyle="--", alpha=0.3, label="Setpoint")
    axes[1, 1].set_ylabel("M_cond [mol]")
    axes[1, 1].set_title("Condenser Holdup")
    axes[1, 1].legend()

    # Controller outputs
    axes[2, 0].plot(t, ctrl_data["B_cmd"], color="tab:green")
    axes[2, 0].set_ylabel("B [mol/s]")
    axes[2, 0].set_xlabel("Time step")
    axes[2, 0].set_title("PI Level Controller: Bottoms Flow")

    axes[2, 1].plot(t, ctrl_data["D_cmd"], color="tab:orange")
    axes[2, 1].set_ylabel("D [mol/s]")
    axes[2, 1].set_xlabel("Time step")
    axes[2, 1].set_title("PI Level Controller: Distillate Flow")

    fig.suptitle("Distillation Column: Legacy vs PI Level Control", fontsize=14)
    plt.tight_layout()
    plt.savefig("artifacts/controlled_simulation.png", dpi=150, bbox_inches="tight")
    print(f"   Saved: artifacts/controlled_simulation.png")

    # Summary
    print("\n4. Results summary:")
    print(f"   Legacy final x_D: {legacy_data['x_D'][-1]:.4f}")
    print(f"   Controlled final x_D: {ctrl_data['x_D'][-1]:.4f}")
    print(f"   Legacy final M_reb: {legacy_data['M_reb'][-1]:.2f}")
    print(f"   Controlled final M_reb: {ctrl_data['M_reb'][-1]:.2f}")
    print(f"   Controlled final B_cmd: {ctrl_data['B_cmd'][-1]:.4f}")
    print(f"   Controlled final D_cmd: {ctrl_data['D_cmd'][-1]:.4f}")


if __name__ == "__main__":
    run_controlled_simulation()
