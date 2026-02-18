Below is a concrete implementation spec you can hand to “cloud/Claude code” to implement. It is written to avoid any “magic high-level control”: **every high-level target becomes real controller logic**, and when a controller is “off,” the agent controls the *lower-level manipulated variable* instead.

---

## 0) Quick terminology (so the rest reads cleanly)

* **Condenser / reflux drum**: the top vessel that collects condensed vapor. Its liquid **holdup** (inventory) must be kept in a safe range.
* **Reboiler / bottom sump**: the bottom vessel that boils liquid. Its liquid holdup must be kept safe.
* **Distillate flow** (`D` in the code today): liquid leaving the top as product.
* **Bottoms flow** (`B`): liquid leaving the bottom as product.
* **Reboiler duty** (`Q_R`): heat added in the reboiler (Watts).
* **Reflux**: liquid sent back down the column from the top. In the code today, reflux is set indirectly via **reflux ratio** (`reflux_ratio = reflux / distillate`).
* **PI controller**: Proportional–Integral controller. The *integral* term accumulates past error to remove steady-state error.
* **Anti-windup**: logic that prevents the integral term from “running away” when the controller output is saturated at a min/max limit.

---

## 1) Core principle (“2A refactor principle,” clarified)

For each controlled quantity, there are exactly two realistic possibilities:

1. **Controller ON (AUTO)**
   The RL agent sets a **setpoint** (target). A real PI controller converts setpoint error into a **lower-level command** (for example `Q_R` or `reflux_ratio` or `D_flow`).

2. **Controller OFF (MANUAL)**
   The RL agent directly sets the **lower-level manipulated variable** (for example `Q_R` directly).
   **No case exists where the agent sets a high-level variable without controller logic.**

This is implemented as a *static* environment configuration: the enabled/disabled controller set is chosen when the environment is constructed, and therefore the Gym action space can be constructed correctly. (Gym cannot safely change `action_space` shape mid-episode.)

---

## 2) What controllers we will implement (industrial-standard first)

### 2.1 Inventory management (Layer 1 “regulatory control”)

These are the minimum “real plant” loops that keep the column from draining or overfilling.

1. **Condenser/reflux-drum level controller**

   * **Controlled variable**: condenser holdup (liquid inventory) `M_cond` (already in state as `state.condenser.M`)
   * **Manipulated variable**: **distillate flow** `D_flow`
   * **Controller**: PI (standard). Output is clamped to `[D_min, D_max]`.
   * **Default setpoint**: fixed in config (operators rarely change level setpoints).

2. **Reboiler/sump level controller**

   * **Controlled variable**: reboiler holdup `M_reb` (`state.reboiler.M`)
   * **Manipulated variable**: **bottoms flow** `B_flow`
   * **Controller**: PI. Output clamped to `[B_min, B_max]`.
   * **Default setpoint**: fixed in config.

**Note about your current code:** right now you have *proportional-only* level control embedded inside `condenser_step()` and `reboiler_step()` via `*_level_control(...)`, producing `D` and `B` from `D_setpoint` / `B_setpoint`. That’s a reasonable first approximation, but this spec moves to explicit PI loops with explicit ON/OFF and makes the agent-interface consistent.

### 2.2 Product quality control (Layer 2)

This is what the ChemEng professor is calling “one-point” or “two-point” control.

We will support **two alternative measurement choices** for quality control at each end:

* **Temperature-based quality control** (industrial standard)
* **Composition-based quality control** (optional, realistic but slower instrumentation)

For each end (top and bottom), we choose exactly one of: `{OFF, TEMPERATURE, COMPOSITION}`.

#### Top quality loop (distillate)

* **Controlled variable** depends on mode:

  * TEMPERATURE mode: tray temperature at a configurable tray index near the top, `T_top_tray`
  * COMPOSITION mode: distillate composition `x_D` (already in outputs)
* **Manipulated variable**: `reflux_ratio_cmd`
* **Controller**: PI with saturation `[reflux_ratio_min, reflux_ratio_max]`
* **Instrumentation realism**:

  * Temperature measurement: optional Gaussian noise + optional first-order measurement filter
  * Composition measurement: optional sample period + dead-time delay + noise (to mimic a gas chromatograph). Defaults should be *slow*, e.g. sample every 300–900 seconds with comparable delay.

#### Bottom quality loop (bottoms)

* **Controlled variable** depends on mode:

  * TEMPERATURE mode: tray temperature at configurable tray index near the bottom, `T_bottom_tray`
  * COMPOSITION mode: bottoms composition `x_B`
* **Manipulated variable**: `Q_R_cmd`
* **Controller**: PI with saturation `[Q_R_min, Q_R_max]`
* **Instrumentation realism**: same philosophy as above.

**Two-point control**: enable both top and bottom quality loops.
**One-point control**: enable only one (top or bottom), leave the other OFF (then the agent controls the corresponding manipulated variable directly).

---

## 3) Action space must reflect which controllers are active

### 3.1 Agent never controls “quality” directly without a controller

Examples:

* If top quality loop is **ON** in TEMPERATURE mode → agent action includes `T_top_setpoint`, **not** `reflux_ratio`.
* If top quality loop is **OFF** → agent action includes `reflux_ratio`, **not** `T_top_setpoint`.

Same for bottom:

* bottom loop ON → agent sets `T_bottom_setpoint` or `x_B_setpoint`
* bottom loop OFF → agent sets `Q_R`

Inventory loops:

* If condenser level loop ON → agent does **not** set `D_flow` (it’s produced by controller).
* If condenser level loop OFF → agent must set `D_flow` directly.
  (Same for reboiler level / `B_flow`.)

### 3.2 Implementation approach: an explicit `ActionSpec`

Create a new module: `jax_distillation/control/action_spec.py` defining:

* `ActionDim`: `{name, units, min, max, description}`
* `ActionSpec`: ordered list of `ActionDim` + methods:

  * `box_space() -> gymnasium.spaces.Box`
  * `encode(dict) -> np.ndarray`
  * `decode(np.ndarray) -> dict`

The environment stores `self.action_spec` and exposes:

* `env.action_space = self.action_spec.box_space()`
* `info["action_spec"] = [serializable dicts]` on reset and step (for GUI + debugging)

This avoids the “undefined variable” frustration: every action dimension has a name and description.

---

## 4) Where this lives in the codebase (exact files and new APIs)

### 4.1 New package: `jax_distillation/control/`

Add these files:

1. `jax_distillation/control/pi.py`

   * `PIParams(Kp, Ki, u_min, u_max, rate_limit=None, anti_windup=True)`
   * `PIState(integral, prev_u)`
   * `pi_step(params, state, error, dt) -> (new_state, u)`

     * If `rate_limit` present: clamp Δu per step
     * **Anti-windup**: if saturated, either (a) freeze integral update, or (b) back-calculate. Start with “freeze integral when saturated and error drives further into saturation.”

2. `jax_distillation/control/measurement.py`

   * `MeasurementParams(noise_std=0, filter_tau=None, sample_period_steps=1, dead_time_steps=0)`
   * `MeasurementState(filter_state, last_sampled_value, dead_time_buffer, step_counter)`
   * `measure_step(true_value, key_or_rng, params, state) -> (measured_value, new_state)`
   * Must support both JAX (`jax.random`) and NumPy modes (Gym).

3. `jax_distillation/control/config.py`

   * Enums (use `Literal` strings to avoid extra deps):

     * `QualityMode = "off" | "temperature" | "composition"`
     * `LoopMode = "auto" | "manual"`
   * `LevelLoopConfig`: setpoint, PI params, bounds, mode
   * `QualityLoopConfig`: mode, tray_index (if temperature), setpoint bounds, PI params, measurement params
   * `ControlSystemConfig`: bundles all loops + default bounds (`Q_R_min/max`, `reflux_ratio_min/max`, `D_min/max`, `B_min/max`)
   * Provide `default_industrial_config(column_config)` that picks reasonable tray indices and ranges.

4. `jax_distillation/control/state.py`

   * `ControlSystemState` holding:

     * PI states for each enabled PI loop (level + quality)
     * measurement states (especially for composition analyzers if enabled)

5. `jax_distillation/control/system.py`

   * `extract_signals(column_state, column_outputs, config) -> Signals`

     * Signals include `M_cond`, `M_reb`, tray temperatures vector, `x_D`, `x_B`.
   * `build_action_spec(control_config, column_config) -> ActionSpec`
   * `control_step(control_state, signals, agent_action_dict, control_config, dt, rng) -> (new_control_state, column_action)`

     * Produces a **standardized “plant action”** object (see below).

### 4.2 Define a single internal “plant action” interface

Right now the physics step expects:
`ColumnAction(Q_R, reflux_ratio, B_setpoint, D_setpoint)`

To reduce refactor risk, keep that signature, but **clarify semantics**:

* `B_setpoint` and `D_setpoint` become *the commanded product flows* that the physics uses (if you keep embedded level control, set embedded Kp=0 when you’re using the new external controllers; otherwise you’ll double-control).

**Required code changes:**

* Add an option in the column config/controller params to disable embedded level control cleanly:

  * simplest: set `Kp_level_reboiler = 0` and `Kp_level_condenser = 0` when external level control is enabled
* Update documentation/comments in:

  * `jax_distillation/column/column.py` `ColumnAction` docstring
  * `jax_distillation/env/spaces.py` (action descriptions)

### 4.3 Modify Gym env (`jax_distillation/env/base_env.py`)

Add constructor args:

* `control_config: ControlSystemConfig | None = None`
* `control_enabled: bool = True` (if `control_config` provided, this toggles using it; primarily for debugging)

Behavior:

* If `control_config is None`: keep current behavior (legacy action space).
* If provided:

  * Build `self.action_spec = build_action_spec(control_config, self.config)`
  * Set `self.action_space = self.action_spec.box_space()`
  * Initialize `self.control_state = init_control_state(...)`
  * In `step()`:

    1. decode action vector → `agent_action_dict`
    2. compute `signals` from current state (+ maybe last outputs)
    3. call `control_step(...)` → `ColumnAction`
    4. step physics
    5. return info that includes:

       * controller setpoints
       * controller outputs (`Q_R_cmd`, `reflux_ratio_cmd`, `D_cmd`, `B_cmd`)
       * measured values used by controllers (including delayed composition measurements)

### 4.4 Modify JAX env (`jax_distillation/env/jax_env.py`)

Add an analogous control path, but keep it pure/JIT-able:

* Extend `EnvState` to include `control_state`
* Extend `step()` to call `control_step` (JAX version)
* Expose an `action_spec` attribute (not a Gym space, but the same structure) so downstream RL code can build correct policy heads.

---

## 5) Composition control vs temperature control (why both exist)

### Temperature-based (industrial default)

* Pros: fast measurements, cheap sensors, stable control.
* Cons: indirect proxy for composition; mapping depends on pressure and mixture.

### Composition-based (optional but realistic)

* Pros: directly controls product quality (`x_D`, `x_B`).
* Cons: real composition analyzers are often slow (sample-and-hold + delay). This can make control harder and can create partially observed dynamics—valuable for RL research, but should be optional.

Implementation detail that matters: **composition controllers must use delayed/sampled measurements by default**, otherwise it will be “too clean” compared to reality.

---

## 6) When “fixed setpoints” are useful (and realistic)

Fixed setpoints are realistic for loops operators typically do not “optimize” moment-to-moment:

* Level setpoints (inventory targets) are usually fixed.
* Pressure setpoints (if you add pressure control later) are fixed.
* Some quality setpoints may be fixed in a training scenario to make the RL problem “regulate to known targets.”

In simulator terms, fixed setpoints reduce action dimension and make comparisons across algorithms more meaningful. But they should be fixed **only** where that matches real operations.

So: default configs fix level setpoints; quality setpoints can be either fixed (benchmarking) or agent-controlled (RL).

---

## 7) Operator intervention generator (simple, no periodicity)

Create: `jax_distillation/data_generation/operator_interventions.py`

### 7.1 Goal

Generate rollouts that mimic human operators making occasional control moves:

* **Intervention times are not periodic.**
* At each intervention, adjust one or more controllable targets within sensible bounds.
* Between interventions, hold targets constant.

### 7.2 Timing model (no pattern)

Use a **Poisson event process** (a standard way to model random event times without periodicity):

* Each step has probability `p = 1 - exp(-λ * dt)` of an intervention
* `λ` is the average intervention rate (for example one intervention every ~5 minutes → λ ≈ 1/300 per second)

Optionally allow a heavier-tailed dwell time distribution (lognormal) later, but start with Poisson.

### 7.3 Move model

At an intervention:

* Choose a subset of action dimensions (1–k) with configurable probabilities.
* For each chosen dimension, apply either:

  * bounded random walk: `a_new = clip(a_old + Normal(0, σ), min, max)`
  * or bounded resample: `a_new ~ Uniform(min, max)` (less realistic; keep optional)

Return:

* action sequence
* “intervention markers” (boolean per step)
* resulting rollouts saved as a dataset: observations, actions, rewards, terminals, infos

### 7.4 Integration

Provide a script example:
`examples/generate_operator_rollouts.py`

* Accepts control_config choices and action_spec
* Saves datasets under `artifacts/datasets/...`

---

## 8) GUI dashboard (dynamic action controls + engineer-recognizable outputs)

No new GUI framework dependency is required initially: implement with **Matplotlib widgets** (already in deps). Add later Streamlit/Dash only if you decide it’s worth it.

Create: `examples/gui_dashboard.py` (or `jax_distillation/gui/dashboard.py` + example runner)

### 8.1 Controls panel (dynamic)

* Build sliders from `env.action_spec`:

  * one slider per action dimension with name + units + min/max
* Show controller mode summary (which loops ON/OFF, and whether they are temperature vs composition).

### 8.2 Outputs (what a ChemEng expects to see)

At minimum show, in real units:

**Trends over time (strip charts)**

* distillate composition `x_D`
* bottoms composition `x_B`
* reboiler duty `Q_R`
* reflux ratio `reflux_ratio`
* distillate flow `D`
* bottoms flow `B`
* condenser holdup `M_cond`
* reboiler holdup `M_reb`

**Profiles (current snapshot)**

* tray temperature profile vs tray number
* tray composition profile vs tray number
* flooding fraction profile (already computed in outputs)
* weeping flags profile

**Alarm-style indicators**

* flooding fraction above threshold
* holdup outside safe bounds
* compositions out of [0,1] (should never happen, but good check)

### 8.3 Interaction loop

* Run simulation in a timer loop (e.g., 10 Hz display, but physics dt can remain 1 s simulated).
* The dashboard reads current slider positions → encodes to action vector → steps env.
* If you want toggling controllers in the GUI, treat it as *rebuilding the env* (because action space changes).

---

## 9) Tests (unit + integration + public-data validation)

### 9.1 Unit tests (fast, no physics)

Add under `tests/control/`:

1. `test_pi_controller.py`

* step response of PI: zero error → steady output
* saturation: output clamps to min/max
* anti-windup: when saturated, integral does not diverge (assert bounded)
* rate limit: output changes capped per step

2. `test_action_spec.py`

* for multiple controller configurations, assert:

  * action_spec dims match expected names
  * Gym `Box` shape matches
  * encode/decode are inverses

3. `test_measurement_models.py`

* composition analyzer delay: measured value equals true value from `dead_time_steps` ago
* sample-and-hold: value only updates every `sample_period_steps`

### 9.2 Integration tests (physics + controllers)

Add under `tests/integration/`:

1. `test_level_control_stability.py`

* enable external level PI loops, disable embedded level control (Kp=0)
* run 500–2000 steps; assert:

  * condenser holdup stays within bounds
  * reboiler holdup stays within bounds

2. `test_temperature_quality_control.py`

* top/bottom quality in temperature mode (two-point)
* apply a step change in temperature setpoints; assert:

  * controller outputs (`Q_R`, `reflux_ratio`) move in the correct direction
  * the controlled tray temperatures move toward setpoints (within tolerance over time)

3. `test_composition_quality_control_delay.py`

* composition mode with dead-time + sampling
* assert controller uses delayed measurement (by checking measured signal matches a delayed buffer)

### 9.3 Publicly-available-data tests (already present; improve hygiene)

You already pull external benchmark/thermo data in `tests/validation_pack/`.

Two improvements to implement:

* Mark any tests that require network access as `@pytest.mark.benchmark` (or `slow`) and make CI skip them by default unless an env var is set.
* Add a single “smoke test” that verifies cached-data paths work offline once downloaded.

This keeps the project reliable while still supporting real-data validation.

---

## 10) Documentation updates (no new doc files unless truly necessary)

Do *not* add new documentation files. Instead:

1. Update `README.md`

* Replace the fixed 4D action-space section with:

  * “Action space is configuration-dependent”
  * give 2–3 concrete examples of action dims under typical controller configurations (temperature two-point vs manual)
* Add a short “Control Architecture” section describing Layer 1 (inventory) and Layer 2 (quality).

2. Update docstrings in-place:

* `jax_distillation/env/base_env.py` (explain `control_config`, action_spec, what ON/OFF means)
* `jax_distillation/env/spaces.py` (note legacy vs action_spec-based)
* `jax_distillation/column/column.py` `ColumnAction` docstring: clarify meanings/units explicitly

3. Add docstrings to new control modules

* In particular, every control loop should say:

  * controlled variable
  * manipulated variable
  * what happens when OFF

---

## 11) Default “industrial realism” configuration (what ships as the default)

Implement `default_industrial_config(...)` such that:

* Level loops: ON (AUTO), PI, fixed setpoints.
* Quality loops: ON in TEMPERATURE mode by default (two-point).
* Composition quality loops: available but OFF by default.
* Measurement realism: temperature lightly filtered + small noise; composition has delay + sample-and-hold if enabled.
* Actuator realism: saturations always enforced; rate limits enabled with conservative defaults.

This matches your rule: **always more realistic by default**, while still allowing OFF modes for experiments.

---

## Addendum: Deterministic auto-tuning once per column configuration

### Goal

Support optional controller auto-tuning that runs **once per distinct column configuration**, produces **deterministic** PI gains (fixed random seed), and caches results so subsequent runs do not retune.

### Requirements

1. **API**

* Add `auto_tune: bool = False` and `auto_tune_seed: int = 0` to `ControlSystemConfig` (or env constructor).
* Add `auto_tune_cache_dir: str | Path | None = None`

  * If `None`, disable disk caching (still allow in-memory caching during process lifetime).
  * If provided, cache tuned gains to disk.

2. **When tuning occurs**

* Auto-tuning runs at **environment initialization time** (or first `reset()`), **not per episode**.
* Auto-tuning runs only when:

  * `auto_tune=True`, and
  * a cache entry for the exact column configuration + control-architecture settings does not already exist.

3. **Determinism**

* Use a fixed seed `auto_tune_seed` for any randomized aspects of tuning (if any).
* Prefer fully deterministic procedures (fixed step tests, fixed durations). If randomness is not needed, do not use it.

4. **Configuration hashing (cache key)**

* Define a stable, explicit hash key `tune_key` based on:

  * all physical column parameters (`ColumnConfig` serialized canonically),
  * controller architecture choices (which loops enabled, temperature vs composition mode, sensor tray indices),
  * actuator bounds and measurement-model settings that affect tuning.
* Use a canonical JSON serialization with sorted keys; compute `sha256` over bytes to form `tune_key`.

5. **Tuning procedure (deterministic step-test based)**

* For each enabled PI loop to be tuned, perform a deterministic excitation around a nominal operating point:

  * Apply a small step (or two-level relay) to the manipulated variable while holding others constant (with level loops still enabled in AUTO to maintain inventory stability).
  * Measure the controlled variable response over a fixed horizon.
* Derive approximate dynamics for each loop (at minimum: steady-state gain sign/magnitude and a dominant time constant).
* Compute PI gains from these derived quantities using a standard rule (documented in code comments), aiming for conservative stability margins.
* Store tuned `Kp`, `Ki`, and any filter constants (if you tune them) into `ControlSystemConfig`.

6. **Caching behavior**

* In-memory cache: `dict[tune_key] -> tuned_params` for process lifetime.
* Optional disk cache: write to `auto_tune_cache_dir / f"{tune_key}.json"`.
* On load, validate schema version. Include `schema_version` in the cached JSON.

7. **Logging / transparency**

* When tuning runs, log:

  * tune_key
  * which loops were tuned
  * measured step response summary (e.g., estimated gain/time constant)
  * final PI gains
* Include an option `auto_tune_verbose: bool` to control logging.

8. **Tests**

* Add tests that:

  * confirm auto-tune runs only once per config (second init hits cache and does not rerun step tests),
  * confirm determinism: two runs with the same config and seed yield identical gains,
  * confirm changing any hashed config field changes `tune_key` and triggers retuning.

9. **Documentation**

* Update existing docstrings (no new doc files):

  * `ControlSystemConfig` docstring: explain auto_tune behavior and determinism.
  * Env constructor docstring: explain tuning runs at init/reset, not per episode, and how caching works.

---
