#!/usr/bin/env python3
"""Benchmark env.step() vs env.multi_step() vs parallel vmap envs on CPU and GPU.

Three groups of scenarios:

  Single env (DistillationColumnEnv):
    - Single env.step() call
    - 500 x env.step() in a Python loop
    - 500 steps via env.multi_step() (lax.scan)

  N_ENVS parallel envs (DistillationEnvJax via vmap):
    - vmap(env.step) called 500 times in a Python loop
    - vmap(env.step) inside lax.scan (entire rollout = one XLA program)

All throughput figures are in env-steps/sec.

Usage:
    python scripts/benchmark_speed.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import jax
import jax.numpy as jnp

from jax_distillation.column.config import create_teaching_column_config
from jax_distillation.control.config import default_industrial_config
from jax_distillation.env.base_env import DistillationColumnEnv
from jax_distillation.env.jax_env import DistillationEnvJax

N_STEPS = 500
N_ENVS = 64
N_REPS = 3


def timed(fn):
    """Warmup once, then time N_REPS runs. Returns (list_of_times, warmup_sec)."""
    t0 = time.perf_counter()
    fn()
    warmup = time.perf_counter() - t0

    times = []
    for _ in range(N_REPS):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)

    return times, warmup


def rates_str(times, n_steps):
    return " / ".join(f"{n_steps/t:,.0f}" for t in times)


def benchmark_device(device_label: str, device) -> None:
    print(f"\n=== {device_label} ({device}) ===")

    # ------------------------------------------------------------------
    # Single-env scenarios (DistillationColumnEnv, Gymnasium API)
    # ------------------------------------------------------------------
    print(f"\n  -- Single env (DistillationColumnEnv) --")

    config = create_teaching_column_config()
    ctrl_config = default_industrial_config(config)
    env = DistillationColumnEnv(
        config=config, control_config=ctrl_config, max_episode_steps=N_STEPS + 100
    )
    env.reset(seed=0)
    action = env.action_spec.default_action()

    # Single env.step()
    env.reset(seed=0)
    t0 = time.perf_counter()
    obs, _, _, _, _ = env.step(action)
    jax.block_until_ready(obs)
    warmup = time.perf_counter() - t0
    print(f"  Warmup (single step, JIT compile): {warmup:.2f}s")

    single_times = []
    for _ in range(N_REPS):
        env.reset(seed=0)
        t0 = time.perf_counter()
        obs, _, _, _, _ = env.step(action)
        jax.block_until_ready(obs)
        single_times.append(time.perf_counter() - t0)
    print(f"  Single env.step():                 {rates_str(single_times, 1)} steps/sec")

    # Python loop: 500 x env.step()
    env.reset(seed=0)
    t0 = time.perf_counter()
    for _ in range(N_STEPS):
        obs, _, _, _, _ = env.step(action)
    jax.block_until_ready(obs)
    warmup = time.perf_counter() - t0
    print(f"  Warmup (loop, JIT compile): {warmup:.2f}s")

    loop_times = []
    for _ in range(N_REPS):
        env.reset(seed=0)
        t0 = time.perf_counter()
        for _ in range(N_STEPS):
            obs, _, _, _, _ = env.step(action)
        jax.block_until_ready(obs)
        loop_times.append(time.perf_counter() - t0)
    print(f"  Python loop ({N_STEPS} steps):         {rates_str(loop_times, N_STEPS)} steps/sec")

    # env.multi_step() (lax.scan)
    env.reset(seed=0)
    t0 = time.perf_counter()
    env.multi_step(action, n_steps=N_STEPS)
    warmup = time.perf_counter() - t0
    print(f"  Warmup (multi_step, JIT compile): {warmup:.2f}s")

    multi_times = []
    for _ in range(N_REPS):
        env.reset(seed=0)
        t0 = time.perf_counter()
        env.multi_step(action, n_steps=N_STEPS)
        multi_times.append(time.perf_counter() - t0)
    print(f"  env.multi_step ({N_STEPS} steps):      {rates_str(multi_times, N_STEPS)} steps/sec")

    print(f"\n  Speedup multi_step vs loop (best): {min(loop_times)/min(multi_times):.1f}x")

    # ------------------------------------------------------------------
    # Parallel-env scenarios (DistillationEnvJax, Gymnax API, vmap)
    # ------------------------------------------------------------------
    print(f"\n  -- {N_ENVS} parallel envs (DistillationEnvJax, vmap) --")

    jax_env = DistillationEnvJax()
    params = jax_env.default_params

    reset_fn = jax.vmap(jax_env.reset, in_axes=(0, None))
    step_fn = jax.vmap(jax_env.step, in_axes=(0, 0, 0, None))

    init_keys = jax.random.split(jax.random.PRNGKey(0), N_ENVS)
    _, init_states = reset_fn(init_keys, params)

    # Fixed action for all envs: Q_R=5000, reflux=3, B_sp=0.03, D_sp=0.02
    actions = (
        jnp.zeros((N_ENVS, 4))
        .at[:, 0].set(5000.0)
        .at[:, 1].set(3.0)
        .at[:, 2].set(0.03)
        .at[:, 3].set(0.02)
    )

    total_env_steps = N_ENVS * N_STEPS

    # vmap + Python loop: vmapped step called N_STEPS times from Python
    def _vmap_loop():
        states = init_states
        key = jax.random.PRNGKey(1)
        for _ in range(N_STEPS):
            all_keys = jax.random.split(key, N_ENVS + 1)
            obs, states, rewards, dones, infos = step_fn(
                all_keys[:N_ENVS], states, actions, params
            )
            key = all_keys[-1]
        jax.block_until_ready(obs)

    vmap_loop_times, vmap_loop_warmup = timed(_vmap_loop)
    print(f"  Warmup (vmap loop, JIT compile): {vmap_loop_warmup:.2f}s")
    print(f"  vmap loop ({N_STEPS} steps, {N_ENVS} envs):  {rates_str(vmap_loop_times, total_env_steps)} env-steps/sec")

    # vmap + lax.scan: entire rollout for all envs = one XLA program
    @jax.jit
    def run_vmap_scan(init_states, actions):
        def scan_body(carry, _):
            key, states = carry
            all_keys = jax.random.split(key, N_ENVS + 1)
            obs, states, rewards, dones, infos = step_fn(
                all_keys[:N_ENVS], states, actions, params
            )
            return (all_keys[-1], states), rewards

        _, rewards = jax.lax.scan(
            scan_body, (jax.random.PRNGKey(1), init_states), None, length=N_STEPS
        )
        return rewards

    def _vmap_scan():
        rewards = run_vmap_scan(init_states, actions)
        jax.block_until_ready(rewards)

    vmap_scan_times, vmap_scan_warmup = timed(_vmap_scan)
    print(f"  Warmup (vmap scan, JIT compile): {vmap_scan_warmup:.2f}s")
    print(f"  vmap scan ({N_STEPS} steps, {N_ENVS} envs):  {rates_str(vmap_scan_times, total_env_steps)} env-steps/sec")

    print(f"\n  Speedup vmap scan vs vmap loop (best): {min(vmap_loop_times)/min(vmap_scan_times):.1f}x")
    print(f"  Speedup vmap scan vs single-env loop (best): {min(loop_times)/min(vmap_scan_times) * N_ENVS:.1f}x  (per env-step)")


def main():
    print("Distillation column simulation benchmark")
    print(f"N_STEPS={N_STEPS}, N_ENVS={N_ENVS}, N_REPS={N_REPS} (all reps shown as rep1 / rep2 / rep3)")

    cpu = jax.devices("cpu")[0]
    gpus = [d for d in jax.devices() if d.platform == "gpu"]

    benchmark_device("CPU", cpu)
    for gpu in gpus:
        benchmark_device("GPU", gpu)

    print("\nDone.")


if __name__ == "__main__":
    main()
