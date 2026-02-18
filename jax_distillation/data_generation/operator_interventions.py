"""Operator intervention trajectory generator.

Generates rollouts that mimic human operators making occasional control
moves. Intervention times follow a Poisson process (no periodicity).
At each intervention, one or more action dimensions are adjusted via
a bounded random walk.

Usage:
    env = DistillationColumnEnv(control_config=ctrl_config)
    config = InterventionConfig(poisson_rate=1/300.0)
    dataset = generate_operator_trajectory(env, n_steps=5000, config=config)
"""

import numpy as np
from typing import NamedTuple, Any
from dataclasses import dataclass, field


@dataclass
class InterventionConfig:
    """Configuration for operator intervention generation.

    Attributes:
        poisson_rate: Average intervention rate [1/step].
            Example: 1/300 = one intervention every ~300 steps.
        move_std: Standard deviation of random walk step for each
            action dimension, as fraction of action range.
        n_dims_per_intervention: Number of action dimensions to adjust
            per intervention (clamped to available dims).
        seed: Random seed for reproducibility.
    """

    poisson_rate: float = 1.0 / 300.0
    move_std: float = 0.1
    n_dims_per_intervention: int = 1
    seed: int = 42


def generate_operator_trajectory(
    env,
    n_steps: int,
    config: InterventionConfig = None,
    base_action: np.ndarray = None,
    seed: int = None,
) -> dict[str, np.ndarray]:
    """Generate a trajectory with operator-style interventions.

    Runs the environment for n_steps, with Poisson-distributed
    intervention events. At each intervention, a subset of action
    dimensions is perturbed by a bounded random walk.

    Args:
        env: Gymnasium environment (must support reset/step).
        n_steps: Number of simulation steps.
        config: Intervention configuration. Uses defaults if None.
        base_action: Starting action. If None, uses midpoint of
            action space.
        seed: Override seed (takes precedence over config.seed).

    Returns:
        Dict with keys:
            'observations': shape (n_steps, obs_dim)
            'actions': shape (n_steps, act_dim)
            'rewards': shape (n_steps,)
            'dones': shape (n_steps,) - True at episode boundaries
            'intervention_markers': shape (n_steps,) - True at interventions
            'intervention_times': list of step indices where interventions occur
    """
    config = config or InterventionConfig()
    rng_seed = seed if seed is not None else config.seed
    rng = np.random.default_rng(rng_seed)

    # Get action space info
    act_low = env.action_space.low
    act_high = env.action_space.high
    act_range = act_high - act_low
    act_dim = env.action_space.shape[0]

    # Initialize action
    if base_action is None:
        current_action = 0.5 * (act_low + act_high)
    else:
        current_action = np.array(base_action, dtype=np.float32)

    # Reset environment
    obs, info = env.reset(seed=int(rng.integers(0, 2**31)))
    obs_dim = obs.shape[0]

    # Pre-allocate arrays
    observations = np.zeros((n_steps, obs_dim), dtype=np.float32)
    actions = np.zeros((n_steps, act_dim), dtype=np.float32)
    rewards = np.zeros(n_steps, dtype=np.float32)
    dones = np.zeros(n_steps, dtype=bool)
    intervention_markers = np.zeros(n_steps, dtype=bool)
    intervention_times = []

    for step in range(n_steps):
        # Check for intervention (Poisson process)
        if rng.random() < config.poisson_rate:
            intervention_markers[step] = True
            intervention_times.append(step)

            # Choose which dimensions to adjust
            n_adjust = min(config.n_dims_per_intervention, act_dim)
            dims_to_adjust = rng.choice(act_dim, size=n_adjust, replace=False)

            # Bounded random walk
            for dim in dims_to_adjust:
                delta = rng.normal(0, config.move_std * act_range[dim])
                current_action[dim] = np.clip(
                    current_action[dim] + delta, act_low[dim], act_high[dim]
                )

        # Step environment
        obs, reward, terminated, truncated, info = env.step(current_action.copy())

        observations[step] = obs
        actions[step] = current_action
        rewards[step] = reward
        dones[step] = terminated or truncated

        # Reset if done
        if terminated or truncated:
            obs, info = env.reset()

    return {
        "observations": observations,
        "actions": actions,
        "rewards": rewards,
        "dones": dones,
        "intervention_markers": intervention_markers,
        "intervention_times": intervention_times,
    }
