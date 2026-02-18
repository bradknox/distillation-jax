"""Interactive Matplotlib dashboard for distillation column monitoring.

Provides real-time visualization with dynamic action sliders built from
the environment's ActionSpec. Shows trends, profiles, and alarm indicators
that a chemical engineer would expect.

Usage:
    from jax_distillation.visualization.dashboard import Dashboard
    from jax_distillation.env.base_env import DistillationColumnEnv
    from jax_distillation.control.config import default_industrial_config

    env = DistillationColumnEnv(control_config=default_industrial_config())
    dashboard = Dashboard(env, history_len=500)
    dashboard.run()  # Opens interactive window
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from matplotlib.animation import FuncAnimation


class Dashboard:
    """Interactive dashboard for distillation column control.

    Creates a Matplotlib figure with:
    - Dynamic sliders from ActionSpec (name, units, bounds)
    - Strip charts: x_D, x_B, Q_R, reflux_ratio, D, B, M_cond, M_reb
    - Profiles: tray temperature, tray composition
    - Alarm indicators: holdup violations

    The dashboard reads slider positions each frame, encodes them to an
    action array, steps the environment, and updates all plots.

    Attributes:
        env: Gymnasium environment with ActionSpec.
        history_len: Number of timesteps shown in trend plots.
    """

    def __init__(self, env, history_len=500, update_interval_ms=100):
        """Initialize dashboard.

        Args:
            env: DistillationColumnEnv with control_config set.
            history_len: Number of points in trend history.
            update_interval_ms: Milliseconds between animation frames.
        """
        self.env = env
        self.history_len = history_len
        self.update_interval_ms = update_interval_ms

        # Action spec
        if env.action_spec is None:
            raise ValueError(
                "Dashboard requires an environment with control_config set. "
                "Pass control_config to DistillationColumnEnv."
            )
        self.action_spec = env.action_spec
        self.n_action_dims = self.action_spec.n_dims

        # History buffers
        self._init_history()

        # Build figure
        self._build_figure()

        # Reset environment
        obs, info = self.env.reset(seed=0)
        self._current_action = self.action_spec.default_action()
        self._step_count = 0
        self._paused = False

    def _init_history(self):
        """Initialize history buffers for trend plots."""
        n = self.history_len
        self.history = {
            "x_D": np.full(n, np.nan),
            "x_B": np.full(n, np.nan),
            "Q_R": np.full(n, np.nan),
            "reflux_ratio": np.full(n, np.nan),
            "D": np.full(n, np.nan),
            "B": np.full(n, np.nan),
            "M_cond": np.full(n, np.nan),
            "M_reb": np.full(n, np.nan),
        }
        self.t_history = np.arange(n, dtype=float)

    def _build_figure(self):
        """Build the Matplotlib figure with all panels."""
        n_sliders = self.n_action_dims

        # Layout: trends on left (4 rows x 2 cols), profiles on right (2 rows)
        # Sliders at bottom
        fig = plt.figure(figsize=(16, 10))
        self.fig = fig

        # Create grid: main area + slider area
        slider_height = 0.04 * n_sliders + 0.08
        gs_main = fig.add_gridspec(
            4, 3,
            left=0.06, right=0.97, top=0.95,
            bottom=slider_height + 0.02,
            hspace=0.35, wspace=0.35,
        )

        # --- Trend plots (left 2 columns, 4 rows) ---
        self.ax_xD = fig.add_subplot(gs_main[0, 0])
        self.ax_xB = fig.add_subplot(gs_main[0, 1])
        self.ax_QR = fig.add_subplot(gs_main[1, 0])
        self.ax_RR = fig.add_subplot(gs_main[1, 1])
        self.ax_D = fig.add_subplot(gs_main[2, 0])
        self.ax_B = fig.add_subplot(gs_main[2, 1])
        self.ax_Mcond = fig.add_subplot(gs_main[3, 0])
        self.ax_Mreb = fig.add_subplot(gs_main[3, 1])

        # --- Profile plots (right column, 2 rows) ---
        self.ax_T_profile = fig.add_subplot(gs_main[0:2, 2])
        self.ax_x_profile = fig.add_subplot(gs_main[2:4, 2])

        # Initialize trend lines
        self.lines = {}
        trend_config = [
            ("x_D", self.ax_xD, "Distillate x_D", "tab:blue"),
            ("x_B", self.ax_xB, "Bottoms x_B", "tab:orange"),
            ("Q_R", self.ax_QR, "Reboiler Duty Q_R [W]", "tab:red"),
            ("reflux_ratio", self.ax_RR, "Reflux Ratio", "tab:green"),
            ("D", self.ax_D, "Distillate Flow D [mol/s]", "tab:cyan"),
            ("B", self.ax_B, "Bottoms Flow B [mol/s]", "tab:purple"),
            ("M_cond", self.ax_Mcond, "Condenser Holdup [mol]", "tab:olive"),
            ("M_reb", self.ax_Mreb, "Reboiler Holdup [mol]", "tab:brown"),
        ]
        for key, ax, title, color in trend_config:
            line, = ax.plot([], [], color=color, linewidth=1)
            self.lines[key] = line
            ax.set_title(title, fontsize=9)
            ax.set_xlim(0, self.history_len)
            ax.tick_params(labelsize=7)
            ax.grid(True, alpha=0.3)

        # Set y-limits for composition plots
        self.ax_xD.set_ylim(0.5, 1.0)
        self.ax_xB.set_ylim(0.0, 0.5)

        # Profile lines
        n_trays = self.env.config.geometry.n_trays
        trays = np.arange(1, n_trays + 1)
        self.trays = trays
        self.line_T_profile, = self.ax_T_profile.plot(
            trays, np.zeros(n_trays), 'o-', color='tab:red', markersize=4
        )
        self.ax_T_profile.set_title("Temperature Profile", fontsize=9)
        self.ax_T_profile.set_xlabel("Tray (1=top)", fontsize=8)
        self.ax_T_profile.set_ylabel("T [K]", fontsize=8)
        self.ax_T_profile.grid(True, alpha=0.3)
        self.ax_T_profile.tick_params(labelsize=7)

        self.line_x_profile, = self.ax_x_profile.plot(
            trays, np.zeros(n_trays), 's-', color='tab:blue', markersize=4
        )
        self.ax_x_profile.set_title("Composition Profile", fontsize=9)
        self.ax_x_profile.set_xlabel("Tray (1=top)", fontsize=8)
        self.ax_x_profile.set_ylabel("x [mol frac]", fontsize=8)
        self.ax_x_profile.set_ylim(0, 1)
        self.ax_x_profile.grid(True, alpha=0.3)
        self.ax_x_profile.tick_params(labelsize=7)

        # --- Alarm text ---
        self.alarm_text = fig.text(
            0.5, 0.97, "", ha="center", va="top",
            fontsize=10, color="red", fontweight="bold",
        )

        # --- Sliders ---
        self.sliders = []
        for i, dim in enumerate(self.action_spec.dims):
            ax_slider = fig.add_axes([
                0.15, slider_height - 0.04 * (i + 1), 0.65, 0.025
            ])
            label = f"{dim.name}"
            if dim.units:
                label += f" [{dim.units}]"
            slider = Slider(
                ax_slider, label,
                valmin=dim.low, valmax=dim.high,
                valinit=dim.default,
                valstep=None,
            )
            slider.label.set_fontsize(8)
            slider.valtext.set_fontsize(7)
            self.sliders.append(slider)

        # Pause button
        ax_pause = fig.add_axes([0.85, 0.01, 0.1, 0.03])
        self.btn_pause = Button(ax_pause, "Pause", hovercolor='0.8')
        self.btn_pause.on_clicked(self._toggle_pause)
        self.btn_pause.label.set_fontsize(8)

        fig.suptitle("Distillation Column Dashboard", fontsize=12)

    def _toggle_pause(self, event):
        """Toggle pause/resume."""
        self._paused = not self._paused
        self.btn_pause.label.set_text("Resume" if self._paused else "Pause")

    def _read_sliders(self):
        """Read current slider values and encode to action array."""
        action = np.array(
            [s.val for s in self.sliders], dtype=np.float32
        )
        return action

    def _update_history(self, info):
        """Shift history buffers and append new values."""
        for key in self.history:
            self.history[key] = np.roll(self.history[key], -1)

        outputs = info.get("outputs", {})
        control = info.get("control", {})

        self.history["x_D"][-1] = outputs.get("x_D", np.nan)
        self.history["x_B"][-1] = outputs.get("x_B", np.nan)
        self.history["Q_R"][-1] = control.get("Q_R_cmd", outputs.get("Q_R", np.nan))
        self.history["reflux_ratio"][-1] = control.get(
            "reflux_ratio_cmd", np.nan
        )
        self.history["D"][-1] = control.get("D_cmd", outputs.get("D", np.nan))
        self.history["B"][-1] = control.get("B_cmd", outputs.get("B", np.nan))
        self.history["M_cond"][-1] = info.get("condenser_holdup", np.nan)
        self.history["M_reb"][-1] = info.get("reboiler_holdup", np.nan)

    def _update_plots(self):
        """Update all plot data."""
        t = self.t_history

        # Update trend lines
        for key, line in self.lines.items():
            data = self.history[key]
            line.set_data(t, data)
            ax = line.axes
            valid = data[~np.isnan(data)]
            if len(valid) > 0:
                ymin, ymax = valid.min(), valid.max()
                margin = max(0.05 * (ymax - ymin), 0.01)
                ax.set_ylim(ymin - margin, ymax + margin)

        # Keep x_D and x_B axes fixed for readability
        self.ax_xD.set_ylim(0.5, 1.0)
        self.ax_xB.set_ylim(0.0, 0.5)

        # Update profile plots
        state = self.env._state
        if state is not None:
            tray_T = np.array(state.tray_T)
            tray_x = np.array(state.tray_x)
            self.line_T_profile.set_ydata(tray_T)
            self.ax_T_profile.set_ylim(
                tray_T.min() - 2, tray_T.max() + 2
            )
            self.line_x_profile.set_ydata(tray_x)

        # Alarms
        alarms = []
        M_reb = self.history["M_reb"][-1]
        M_cond = self.history["M_cond"][-1]
        if not np.isnan(M_reb) and (M_reb < 1.0 or M_reb > 50.0):
            alarms.append(f"REBOILER HOLDUP: {M_reb:.1f} mol")
        if not np.isnan(M_cond) and (M_cond < 0.5 or M_cond > 25.0):
            alarms.append(f"CONDENSER HOLDUP: {M_cond:.1f} mol")

        self.alarm_text.set_text(" | ".join(alarms) if alarms else "")

    def _animate(self, frame):
        """Animation callback: step env and update display."""
        if self._paused:
            return

        # Read slider values
        action = self._read_sliders()

        # Step environment
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step_count += 1

        # Reset if episode ends
        if terminated or truncated:
            obs, info = self.env.reset()
            # Step once to get info with outputs
            obs, _, _, _, info = self.env.step(action)

        # Update history and plots
        self._update_history(info)
        self._update_plots()

    def run(self):
        """Start the interactive dashboard.

        Opens a Matplotlib window with animation. Close the window to stop.
        """
        self.anim = FuncAnimation(
            self.fig,
            self._animate,
            interval=self.update_interval_ms,
            blit=False,
            cache_frame_data=False,
        )
        plt.show()

    def run_headless(self, n_steps=100):
        """Run dashboard logic without display (for testing).

        Steps the environment n_steps times using default action.

        Args:
            n_steps: Number of steps to simulate.

        Returns:
            Dict with final history buffers.
        """
        action = self.action_spec.default_action()
        for _ in range(n_steps):
            obs, reward, terminated, truncated, info = self.env.step(action)
            if terminated or truncated:
                obs, info = self.env.reset()
                obs, _, _, _, info = self.env.step(action)
            self._update_history(info)

        return dict(self.history)
