# Dashboard GUI Design Guide

This document captures all user-provided design guidance and key implementation decisions for the interactive dashboard (`jax_distillation/visualization/dashboard.py`). Claude should consult this when modifying the dashboard or building future GUI features.

## Target Audience

The dashboard is designed for **chemical engineers and operators**, not ML practitioners. The original spec (Section 8.2) is titled "Outputs (what a ChemEng expects to see)." All labels, tooltips, and displays should be accessible to someone without deep RL or coding background.

## User-Stated Design Principles

1. **No jargon** -- "Explain each variable and plot focus in precise terms but without jargon."
2. **Plain technical English titles** -- "Use plain technical English for subplot titles and variables, only including code variable names like x_D in parentheses." Example: "Distillate Purity (x_D)" not "x_D".
3. **The user does not know the code variables** -- "Remember that I don't understand those variables. Propose in a way I can understand." Always present options in plain English, not code notation.
4. **All axes labeled with variable and units** -- "All axes should be labeled with the variable and units being measured."
5. **Show simulator time** -- "Show the amount of time that has passed." Display simulator time (from `state.t`), not wall-clock time.

## Layout Decisions (User-Directed)

### Trend Plot Arrangement

The user chose **Option A (group by which end of the column)** with these modifications:
- **Column 0 = Bottoms** (bottom of column) -- user specified: "make the first column for bottoms"
- **Column 1 = Distillate** (top of column)
- **Column 2 = Profiles** (temperature and composition)
- **Heat (Q_R) and liquid recycled (reflux ratio) go in the bottom row** -- user specified: "put heat at the lowest row, along with liquid recycled"

Current layout:
```
Row 0: Bottoms Purity (x_B)     | Distillate Purity (x_D)    | Temperature Profile
Row 1: Bottoms Flow (B)         | Distillate Flow (D)         |
Row 2: Reboiler Holdup (M_reb)  | Condenser Holdup (M_cond)   | Composition Profile
Row 3: Reboiler Duty (Q_R)      | Reflux Ratio (R/D)          |
```

### Overlap Prevention

The user identified overlapping subplots as a problem at reasonable window sizes. The robust fix includes:
- **Figure size: 16x12** (increased from 16x10 for 20% more vertical space)
- **Only the bottom row shows "Time Step" x-labels and tick labels** -- rows 1-3 hide them, saving ~20px per row
- `hspace=0.45`, `wspace=0.35`, `top=0.92`
- `pad=6` on all titles for spacing
- Slider block uses compact 0.03 per-slider spacing with 0.02 height axes
- Gap of 0.08 between plot area bottom and first slider

### Slider Block Order (Bottom to Top)

- `y=0.005`: Help text (italic gray)
- `y=0.02`: Start/Pause/Resume + Reset Zoom buttons
- Speed slider + TextBox (below action sliders)
- Action sliders (one per ActionSpec dimension)

## Speed Control

User requested: "Add a slider that controls the simulation speed (from something slower than real time to much faster) but also allows manually entering the speed."

Implementation:
- **Log-scale slider**: range 0.01x to 1000x (log10 scale: -2 to +3)
- **Editable TextBox** next to slider for manual entry
- **Default: 1x** (real time)
- **Wall-clock timing**: elapsed time between frames determines step count, compensating for slow rendering
- **Spiral-of-death cap**: max 500 steps per frame to prevent runaway after window hide/system lag
- **Batch stepping**: `env.multi_step()` uses `jax.lax.scan` for n_steps > 5 (efficient), Python loop for n_steps <= 5 (avoids JIT recompilation)

## Y-Axis Scaling

User explicitly rejected the original dynamic scaling: "The dynamic scaling of the y axis is too responsive, creating a bounce effect."

User-directed fix: "Show it to the max y value seen while exponentially decaying that value (and updating it any time a new max y value is seen)."

Implementation:
- **Expand immediately** (snap to new max/min)
- **Contract with exponential decay** (base factor `_Y_DECAY_BASE = 0.002`)
- **Decay slows at higher speed** to prevent jittery axes: `effective_decay = base / max(1, speed_mult)`
- **Composition plots have fixed ranges**: x_D in [0.5, 1.0], x_B in [0.0, 0.5]
- **Margins**: at least 5% of data range, 5% of magnitude, or 0.01 absolute
- **Zoom reset clears tracking** so it re-initializes from current data

## Tooltips

User requested: "Add tool tips that explain each variable and plot focus in precise terms but without jargon."

Implementation:
- **Hover-triggered** text box with light yellow background, gray border
- **Text wrapping** at 55 characters
- **Position near cursor**, clamped within figure bounds
- **Jargon-free content** -- example: "Distillate Purity (x_D): How pure the top product is. Values close to 1.0 mean nearly pure methanol. Typical target: above 0.95."
- **Slider tooltips include range info**: appends "Range: {low} to {high} {units}."

## Start / Pause Behavior

User requested: "I actually would like it to not start automatically but have the pause/resume button show 'Start'."

Implementation:
- **Dashboard starts paused** -- simulation does not run until the user clicks "Start"
- **Button label cycle**: "Start" → (click) → "Pause" → (click) → "Resume" → (click) → "Pause" ...
- The "Start" label only appears on initial load; after that it toggles between "Pause" and "Resume"

## Zoom / Pan / Reset

User identified the problem: "If you drag a box on a subplot, it zooms into that box. There does not appear to be a way to zoom back out."

Three zoom reset mechanisms:
1. **"Reset Zoom" button** -- resets all axes
2. **'r' key** -- same effect
3. **Double-click** on any plot -- resets just that axis

## Alarms and Safety Indicators

From the original spec:
- **Holdup out of bounds**: red bold text at top-center (e.g., "REBOILER HOLDUP: X.X mol")
- **Red dashed reference lines** on holdup trend plots showing safe bounds
- Limits: M_cond [0.5, 25.0] mol, M_reb [1.0, 50.0] mol

## Color Scheme

- Trend lines: Matplotlib tab palette (blue, orange, red, green, cyan, purple, olive, brown)
- Alarm text: red, bold, fontsize=10
- Safety limit lines: red dashed, linewidth=0.8, alpha=0.6
- Tooltips: light yellow background, gray border, alpha=0.95
- Help text: gray (0.5), italic, fontsize=7
- Sim time display: dark gray (0.3), fontsize=9
- Profile lines: red circles (temperature), blue squares (composition), markersize=4

## Naming Conventions

| Key | Title | Y-Label |
|-----|-------|---------|
| x_D | Distillate Purity (x_D) | Mole Fraction |
| x_B | Bottoms Purity (x_B) | Mole Fraction |
| Q_R | Reboiler Duty (Q_R) | Power [W] |
| reflux_ratio | Reflux Ratio (R/D) | Ratio |
| D | Distillate Flow (D) | Flow [mol/s] |
| B | Bottoms Flow (B) | Flow [mol/s] |
| M_cond | Condenser Holdup (M_cond) | Holdup [mol] |
| M_reb | Reboiler Holdup (M_reb) | Holdup [mol] |

## Framework

User specified: "No new GUI framework dependency is required initially: implement with Matplotlib widgets (already in deps). Add later Streamlit/Dash only if you decide it's worth it."

Current implementation uses: `matplotlib.widgets` (Slider, Button, TextBox) + `FuncAnimation`.

## Headless / Testing Support

- `run_headless(n_steps)` runs without display, returns history dict
- Must work with `MPLBACKEND=Agg`
- Used for automated smoke testing

## Not Yet Implemented (From Original Spec)

These were specified in the original user spec but have not been built yet:
- **Flooding fraction profile** plot (data is computed in column outputs)
- **Weeping flags profile** plot (data is computed in column outputs)
- **Flooding fraction alarm** indicator
- **Composition out-of-bounds alarm** (should never trigger, but good safety check)
- **Controller mode summary** display (which loops are ON/OFF, temperature vs composition mode)
- **Column schematic diagram** with labels (user asked: "Would it be possible to draw the column on the GUI with labels?" -- confirmed feasible, not yet implemented)

## Controller Toggling

User's original spec: "If you want toggling controllers in the GUI, treat it as rebuilding the env (because action space changes)." This is because Gymnasium cannot safely change `action_space` shape mid-episode.

## Performance Notes

- **Canvas rendering is the bottleneck** (~63ms headless Agg, ~150-300ms interactive macOS), not simulation (~2.5ms per step)
- Wall-clock timing ensures actual sim speed matches the speed setting regardless of frame rate
- `multi_step()` with `jax.lax.scan` achieves ~860 steps/sec after JIT warmup
- Different `n_steps` values cause JIT recompilation (~1.3s each), but frame rate stabilizes quickly
