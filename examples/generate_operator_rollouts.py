"""Generate operator intervention datasets for offline RL.

Creates datasets that mimic human operators making occasional control
moves on a distillation column. Uses a Poisson process for event timing
and bounded random walks for action perturbations.

Saves datasets as .npz files under artifacts/datasets/.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from jax_distillation.env.base_env import DistillationColumnEnv
from jax_distillation.control.config import default_industrial_config
from jax_distillation.data_generation.operator_interventions import (
    InterventionConfig,
    generate_operator_trajectory,
)


def main():
    print("=" * 60)
    print("Operator Intervention Dataset Generator")
    print("=" * 60)

    # Create environment with control system
    ctrl_config = default_industrial_config()
    env = DistillationColumnEnv(
        control_config=ctrl_config,
        max_episode_steps=5000,
    )

    print(f"\nAction space: {env.action_spec.names}")
    print(f"Action dims: {env.action_spec.n_dims}")

    # Generate dataset
    n_steps = 2000
    config = InterventionConfig(
        poisson_rate=1.0 / 200.0,  # ~1 intervention every 200 steps
        move_std=0.15,
        n_dims_per_intervention=1,
        seed=42,
    )

    print(f"\nGenerating {n_steps} steps with Poisson rate {config.poisson_rate:.4f}...")
    dataset = generate_operator_trajectory(env, n_steps, config)

    n_interventions = np.sum(dataset["intervention_markers"])
    print(f"Generated {n_interventions} interventions in {n_steps} steps")
    print(f"  Mean reward: {dataset['rewards'].mean():.4f}")
    print(f"  Episodes completed: {dataset['dones'].sum()}")

    # Save dataset
    save_dir = "artifacts/datasets"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "operator_rollout_001.npz")
    np.savez_compressed(
        save_path,
        observations=dataset["observations"],
        actions=dataset["actions"],
        rewards=dataset["rewards"],
        dones=dataset["dones"],
        intervention_markers=dataset["intervention_markers"],
    )
    print(f"\nSaved dataset to: {save_path}")
    print(f"  Observations shape: {dataset['observations'].shape}")
    print(f"  Actions shape: {dataset['actions'].shape}")

    # Plot
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    t = np.arange(n_steps)

    # Actions
    for i, name in enumerate(env.action_spec.names):
        axes[0].plot(t, dataset["actions"][:, i], label=name, alpha=0.8)
    # Mark interventions
    int_times = dataset["intervention_times"]
    for it in int_times:
        axes[0].axvline(x=it, color="red", alpha=0.15, linewidth=0.5)
    axes[0].set_ylabel("Action value")
    axes[0].set_title("Agent Actions with Operator Interventions")
    axes[0].legend()

    # Rewards
    axes[1].plot(t, dataset["rewards"], alpha=0.7, color="tab:green")
    axes[1].set_ylabel("Reward")
    axes[1].set_title("Rewards")

    # Intervention markers
    axes[2].fill_between(
        t, 0, dataset["intervention_markers"].astype(float),
        alpha=0.5, color="red", label="Intervention"
    )
    axes[2].set_ylabel("Intervention")
    axes[2].set_xlabel("Time step")
    axes[2].set_title("Intervention Events")

    plt.tight_layout()
    plot_path = "artifacts/operator_rollout.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    print(f"Saved plot to: {plot_path}")


if __name__ == "__main__":
    main()
