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

import math
import textwrap
import time

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, TextBox
from matplotlib.animation import FuncAnimation


def _screen_capped_figsize(want_w, want_h, margin_px=80):
    """Return (width, height) in inches, shrunk to fit the screen if needed.

    Uses Tk to query the monitor resolution.  Falls back to the requested
    size if screen detection fails (e.g. headless / Agg backend).

    Args:
        want_w: Desired figure width in inches.
        want_h: Desired figure height in inches.
        margin_px: Pixel margin to keep from screen edges (taskbar, etc.).
    """
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        scr_w = root.winfo_screenwidth()
        scr_h = root.winfo_screenheight()
        root.destroy()
    except Exception:
        return (want_w, want_h)

    dpi = matplotlib.rcParams.get("figure.dpi", 100)
    max_w = (scr_w - margin_px) / dpi
    max_h = (scr_h - margin_px) / dpi

    if want_w <= max_w and want_h <= max_h:
        return (want_w, want_h)

    scale = min(max_w / want_w, max_h / want_h)
    return (want_w * scale, want_h * scale)


# Holdup safety limits (used for alarms and reference lines)
_HOLDUP_LIMITS = {
    "M_cond": {"low": 0.5, "high": 25.0, "units": "mol"},
    "M_reb": {"low": 1.0, "high": 50.0, "units": "mol"},
}

# Technical English display names for action slider labels
_SLIDER_DISPLAY_NAMES = {
    "Q_R": "Reboiler Duty (Q_R)",
    "reflux_ratio": "Reflux Ratio (R/D)",
    "T_bottom_setpoint": "Bottoms Temp. SP (T_B)",
    "T_top_setpoint": "Distillate Temp. SP (T_D)",
    "x_B_setpoint": "Bottoms Comp. SP (x_B)",
    "x_D_setpoint": "Distillate Comp. SP (x_D)",
    "B_flow": "Bottoms Flow (B)",
    "D_flow": "Distillate Flow (D)",
}

# Jargon-free tooltip text for action sliders
_SLIDER_TOOLTIPS = {
    "Q_R": (
        "Reboiler Duty (Q_R): How much heat is added at "
        "the bottom of the column. More heat means more "
        "boiling, which drives the separation. In watts."
    ),
    "reflux_ratio": (
        "Reflux Ratio (R/D): Controls how much liquid is "
        "recycled back into the column vs. taken as product. "
        "Higher values give purer output but reduce the "
        "amount collected."
    ),
    "B_flow": (
        "Bottoms Flow (B): Rate at which bottom product is "
        "removed. Usually controlled automatically to "
        "maintain the reboiler level."
    ),
    "D_flow": (
        "Distillate Flow (D): Rate at which top product is "
        "removed. Usually controlled automatically to "
        "maintain the condenser level."
    ),
    "T_bottom_setpoint": (
        "Bottom Temperature Setpoint: Target temperature "
        "near the bottom of the column. The controller "
        "adjusts heat input to track this target."
    ),
    "T_top_setpoint": (
        "Top Temperature Setpoint: Target temperature near "
        "the top of the column. The controller adjusts "
        "reflux to track this target."
    ),
    "x_B_setpoint": (
        "Bottoms Composition Setpoint: Target methanol "
        "concentration in the bottom product. Lower values "
        "mean purer water output."
    ),
    "x_D_setpoint": (
        "Distillate Composition Setpoint: Target methanol "
        "concentration in the top product. Higher values "
        "mean purer methanol output."
    ),
}

# Plain-English titles, y-axis labels, and jargon-free tooltip descriptions
_TREND_META = {
    "x_D": {
        "title": "Distillate Purity (x_D)",
        "ylabel": "Mole Fraction",
        "tooltip": (
            "Distillate Purity (x_D): How pure the top "
            "product is. Values close to 1.0 mean nearly "
            "pure methanol. Typical target: above 0.95."
        ),
    },
    "x_B": {
        "title": "Bottoms Purity (x_B)",
        "ylabel": "Mole Fraction",
        "tooltip": (
            "Bottoms Purity (x_B): How much methanol remains "
            "in the bottom product. Values close to 0 mean "
            "nearly pure water. Typical target: below 0.05."
        ),
    },
    "Q_R": {
        "title": "Reboiler Duty (Q_R)",
        "ylabel": "Power [W]",
        "tooltip": (
            "Reboiler Duty (Q_R): Heat input at the bottom "
            "of the column. More heat produces more vapor, "
            "which drives the separation. Measured in watts."
        ),
    },
    "reflux_ratio": {
        "title": "Reflux Ratio (R/D)",
        "ylabel": "Ratio",
        "tooltip": (
            "Reflux Ratio (R/D): How much liquid is sent "
            "back into the column vs. taken out as product. "
            "Higher ratios give purer product but reduce the "
            "amount collected."
        ),
    },
    "D": {
        "title": "Distillate Flow (D)",
        "ylabel": "Flow [mol/s]",
        "tooltip": (
            "Distillate Flow (D): Rate at which top product "
            "is withdrawn. Automatically controlled by the "
            "condenser level controller in auto mode."
        ),
    },
    "B": {
        "title": "Bottoms Flow (B)",
        "ylabel": "Flow [mol/s]",
        "tooltip": (
            "Bottoms Flow (B): Rate at which bottom product "
            "is withdrawn. Automatically controlled by the "
            "reboiler level controller in auto mode."
        ),
    },
    "M_cond": {
        "title": "Condenser Holdup (M_cond)",
        "ylabel": "Holdup [mol]",
        "tooltip": (
            "Condenser Holdup (M_cond): Amount of liquid in "
            "the condenser drum at the top. Safe range: "
            "0.5 to 25.0 mol. Red dashed lines show the "
            "safe limits."
        ),
    },
    "M_reb": {
        "title": "Reboiler Holdup (M_reb)",
        "ylabel": "Holdup [mol]",
        "tooltip": (
            "Reboiler Holdup (M_reb): Amount of liquid in "
            "the reboiler at the bottom. Safe range: "
            "1.0 to 50.0 mol. Red dashed lines show the "
            "safe limits."
        ),
    },
}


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

    # Base exponential decay factor for smooth y-axis scaling (per frame).
    # At 0.002, excess range decays to ~37% in 500 frames (50s at 100ms/frame).
    _Y_DECAY_BASE = 0.002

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

        # Simulation timestep for speed calculations
        self._sim_dt = float(env.config.simulation.dt)

        # History buffers
        self._init_history()

        # Smooth y-axis tracking dicts
        self._y_min_smooth = {}
        self._y_max_smooth = {}

        # Speed control: simulation speed multiplier
        # Default: 1x (real time)
        self._speed_mult = 1.0

        # Build figure
        self._build_figure()

        # Reset environment
        obs, info = self.env.reset(seed=0)
        self._current_action = self.action_spec.default_action()
        self._step_count = 0
        self._paused = True
        self._last_animate_time = time.monotonic()
        self._sim_debt = 0.0  # Accumulated fractional sim-seconds owed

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
        # Bottom area: action sliders, speed slider, buttons, help text
        # All sliders (action + speed) in a contiguous block
        gridspec_bottom = max(0.28, 0.18 + 0.03 * n_sliders)

        fig = plt.figure(figsize=_screen_capped_figsize(16, 12))
        self.fig = fig

        # Disable the "Configure subplots" toolbar button (no effect on gridspec layouts).
        # Can't remove it on macOS (hardcoded count), so make it a no-op.
        toolbar = getattr(getattr(fig.canvas, 'manager', None), 'toolbar', None)
        if toolbar is not None:
            toolbar.configure_subplots = lambda *args: None

        # Create grid: main area above slider area
        gs_main = fig.add_gridspec(
            4, 3,
            left=0.08, right=0.97, top=0.92,
            bottom=gridspec_bottom,
            hspace=0.45, wspace=0.35,
        )

        # --- Trend plots (left 2 columns, 4 rows) ---
        # Col 0 = Bottoms (bottom of column), Col 1 = Distillate (top of column)
        # Row 0: Product purity
        # Row 1: Product flow
        # Row 2: Tank level (holdup)
        # Row 3: Control input (heat / liquid recycled)
        self.ax_xB = fig.add_subplot(gs_main[0, 0])
        self.ax_xD = fig.add_subplot(gs_main[0, 1])
        self.ax_B = fig.add_subplot(gs_main[1, 0])
        self.ax_D = fig.add_subplot(gs_main[1, 1])
        self.ax_Mreb = fig.add_subplot(gs_main[2, 0])
        self.ax_Mcond = fig.add_subplot(gs_main[2, 1])
        self.ax_QR = fig.add_subplot(gs_main[3, 0])
        self.ax_RR = fig.add_subplot(gs_main[3, 1])

        # --- Profile plots (right column, 2 rows) ---
        self.ax_T_profile = fig.add_subplot(gs_main[0:2, 2])
        self.ax_x_profile = fig.add_subplot(gs_main[2:4, 2])

        # Initialize trend lines and configure axes
        self.lines = {}
        trend_config = [
            ("x_D", self.ax_xD, "tab:blue"),
            ("x_B", self.ax_xB, "tab:orange"),
            ("Q_R", self.ax_QR, "tab:red"),
            ("reflux_ratio", self.ax_RR, "tab:green"),
            ("D", self.ax_D, "tab:cyan"),
            ("B", self.ax_B, "tab:purple"),
            ("M_cond", self.ax_Mcond, "tab:olive"),
            ("M_reb", self.ax_Mreb, "tab:brown"),
        ]

        # Build axes -> tooltip mapping
        self._ax_tooltips = {}

        # Only bottom-row trend axes show x-axis labels and tick labels
        bottom_row_axes = {self.ax_QR, self.ax_RR}

        for key, ax, color in trend_config:
            line, = ax.plot([], [], color=color, linewidth=1)
            self.lines[key] = line
            meta = _TREND_META[key]
            ax.set_title(meta["title"], fontsize=9, pad=6)
            ax.set_ylabel(meta["ylabel"], fontsize=7)
            if ax in bottom_row_axes:
                ax.set_xlabel("Time Step", fontsize=7)
            else:
                ax.set_xlabel("")
                ax.tick_params(labelbottom=False)
            ax.set_xlim(0, self.history_len)
            ax.tick_params(labelsize=7)
            ax.grid(True, alpha=0.3)
            self._ax_tooltips[ax] = meta["tooltip"]

        # Set fixed y-limits for composition plots
        self.ax_xD.set_ylim(0.5, 1.0)
        self.ax_xB.set_ylim(0.0, 0.5)

        # Add holdup safety limit lines (red dashed)
        for key, limits in _HOLDUP_LIMITS.items():
            ax = self.ax_Mcond if key == "M_cond" else self.ax_Mreb
            ax.axhline(
                limits["low"], color="red", linestyle="--",
                linewidth=0.8, alpha=0.6,
            )
            ax.axhline(
                limits["high"], color="red", linestyle="--",
                linewidth=0.8, alpha=0.6,
            )

        # Profile lines (condenser + trays + reboiler)
        n_trays = self.env.config.geometry.n_trays
        # X-axis positions: 0=Condenser, 1..n_trays=Trays, n_trays+1=Reboiler
        n_profile_pts = n_trays + 2
        profile_x = np.arange(n_profile_pts)
        self.n_trays = n_trays

        # Custom x-tick labels
        profile_labels = ["Cond."] + [str(i) for i in range(1, n_trays + 1)] + ["Reb."]

        self.line_T_profile, = self.ax_T_profile.plot(
            profile_x, np.zeros(n_profile_pts), 'o-', color='tab:red', markersize=4
        )
        self.ax_T_profile.set_title("Temperature Profile", fontsize=9, pad=6)
        self.ax_T_profile.set_xlabel("Stage", fontsize=8)
        self.ax_T_profile.set_ylabel("Temperature [K]", fontsize=8)
        self.ax_T_profile.set_xticks(profile_x)
        self.ax_T_profile.set_xticklabels(profile_labels, fontsize=6)
        self.ax_T_profile.grid(True, alpha=0.3)
        self.ax_T_profile.tick_params(labelsize=7)
        self._ax_tooltips[self.ax_T_profile] = (
            "Temperature Profile: Temperature at each stage "
            "from condenser (top) through trays to reboiler "
            "(bottom). Should increase from top to bottom "
            "when the column is operating normally."
        )

        self.line_x_profile, = self.ax_x_profile.plot(
            profile_x, np.zeros(n_profile_pts), 's-', color='tab:blue', markersize=4
        )
        self.ax_x_profile.set_title("Composition Profile", fontsize=9, pad=6)
        self.ax_x_profile.set_xlabel("Stage", fontsize=8)
        self.ax_x_profile.set_ylabel("Composition [mol frac]", fontsize=8)
        self.ax_x_profile.set_ylim(0, 1)
        self.ax_x_profile.set_xticks(profile_x)
        self.ax_x_profile.set_xticklabels(profile_labels, fontsize=6)
        self.ax_x_profile.grid(True, alpha=0.3)
        self.ax_x_profile.tick_params(labelsize=7)
        self._ax_tooltips[self.ax_x_profile] = (
            "Composition Profile: Methanol concentration at "
            "each stage. The condenser (left) holds the "
            "distillate (x_D), the reboiler (right) holds "
            "the bottoms (x_B)."
        )

        # --- Alarm text ---
        self.alarm_text = fig.text(
            0.5, 0.97, "", ha="center", va="top",
            fontsize=10, color="red", fontweight="bold",
        )

        # --- Elapsed time display ---
        self._time_text = fig.text(
            0.08, 0.96, "Elapsed: 0.0s | Step: 0",
            ha="left", va="top", fontsize=9, color="0.3",
        )

        # --- Tooltip text (hidden initially) ---
        self._tooltip_text = fig.text(
            0.5, 0.5, "", ha="left", va="bottom", fontsize=8,
            visible=False,
            bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow",
                      ec="0.7", alpha=0.95),
        )

        # --- Slider positioning ---
        # All sliders in a contiguous block below the plot area.
        # gap of 0.08 between gridspec_bottom and first slider for tick labels
        slider_top_y = gridspec_bottom - 0.08

        # --- Action sliders ---
        self.sliders = []
        self._slider_tooltips = {}
        for i, dim in enumerate(self.action_spec.dims):
            y_pos = slider_top_y - 0.03 * i
            ax_slider = fig.add_axes([0.15, y_pos, 0.55, 0.02])
            # Use technical English display name (units shown after number)
            display_name = _SLIDER_DISPLAY_NAMES.get(dim.name, dim.name)
            slider = Slider(
                ax_slider, display_name,
                valmin=dim.low, valmax=dim.high,
                valinit=dim.default,
                valstep=None,
            )
            slider.label.set_fontsize(8)
            slider.valtext.set_fontsize(7)
            # Format value with units suffix (or plain number if no units)
            units_suffix = f" {dim.units}" if dim.units else ""
            slider.valtext.set_text(f"{dim.default:.4g}{units_suffix}")
            slider.on_changed(
                lambda val, u=units_suffix, s=slider: s.valtext.set_text(
                    f"{val:.4g}{u}"
                )
            )
            self.sliders.append(slider)
            # Use jargon-free tooltip, with range info appended
            tip = _SLIDER_TOOLTIPS.get(dim.name, f"{display_name}: {dim.description}")
            tip += f" Range: {dim.low} to {dim.high}"
            if dim.units:
                tip += f" {dim.units}"
            tip += "."
            self._slider_tooltips[ax_slider] = tip
            self._ax_tooltips[ax_slider] = tip

        # --- Sim Speed slider (log scale) + editable TextBox ---
        speed_y = slider_top_y - 0.03 * n_sliders
        ax_speed = fig.add_axes([0.15, speed_y, 0.35, 0.02])
        # Log10 slider: -2 to 3 → speed 0.01x to 1000x
        # Default: log10(10) = 1.0
        self._speed_slider = Slider(
            ax_speed, "Sim Speed",
            valmin=-2.0, valmax=3.0,
            valinit=0.0, valstep=None,  # log10(1x) = 0
        )
        self._speed_slider.label.set_fontsize(8)
        # Hide the slider's own value text (textbox is the sole display)
        self._speed_slider.valtext.set_visible(False)
        self._speed_slider.on_changed(self._on_speed_slider_changed)
        self._ax_tooltips[ax_speed] = (
            "Sim Speed: How fast simulation time passes "
            "compared to real time. 1 = real time, "
            "10 = 10 times faster, 0.1 = 10 times "
            "slower. Range: 0.01 to 1000."
        )

        # Editable speed value with units label
        ax_speed_text = fig.add_axes([0.52, speed_y, 0.07, 0.02])
        self._speed_textbox = TextBox(
            ax_speed_text, "", initial="1",
        )
        self._speed_textbox.on_submit(self._on_speed_text_submit)
        self._ax_tooltips[ax_speed_text] = (
            "Type a speed multiplier and press Enter. "
            "Examples: 0.1 for slow motion, 100 for "
            "fast forward."
        )
        # Units label after the textbox
        fig.text(
            0.60, speed_y + 0.01,
            "\u00d7 wall-clock time",
            ha="left", va="center", fontsize=8, color="0.3",
        )

        # --- Buttons ---
        button_y = 0.02
        ax_pause = fig.add_axes([0.75, button_y, 0.08, 0.03])
        self.btn_pause = Button(ax_pause, "Start", hovercolor='0.8')
        self.btn_pause.on_clicked(self._toggle_pause)
        self.btn_pause.label.set_fontsize(8)

        ax_reset_zoom = fig.add_axes([0.84, button_y, 0.1, 0.03])
        self._btn_reset_zoom = Button(
            ax_reset_zoom, "Reset Zoom", hovercolor='0.8'
        )
        self._btn_reset_zoom.on_clicked(self._reset_zoom)
        self._btn_reset_zoom.label.set_fontsize(8)

        # --- Help text ---
        fig.text(
            0.08, 0.005,
            "Tip: Pan/zoom with toolbar icons. Press 'r' or double-click a plot to reset zoom.",
            ha="left", va="bottom", fontsize=7, color="0.5",
            fontstyle="italic",
        )

        fig.suptitle("Distillation Column Dashboard", fontsize=12)

        # Store original axis limits for zoom reset
        self._original_xlims = {}
        self._original_ylims = {}
        for ax in fig.axes:
            self._original_xlims[ax] = ax.get_xlim()
            self._original_ylims[ax] = ax.get_ylim()

        # Connect event handlers
        fig.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)
        fig.canvas.mpl_connect("key_press_event", self._on_key_press)
        fig.canvas.mpl_connect("button_press_event", self._on_click)
        fig.canvas.mpl_connect("resize_event", self._on_resize)

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------

    def _on_mouse_move(self, event):
        """Show tooltip when hovering over a plot or slider axis."""
        if event.inaxes is None:
            self._tooltip_text.set_visible(False)
            self.fig.canvas.draw_idle()
            return

        tip = self._ax_tooltips.get(event.inaxes)
        if tip:
            # Wrap text to prevent overflow beyond window
            wrapped = textwrap.fill(tip, width=55)
            # Position tooltip near cursor in figure coordinates
            inv = self.fig.transFigure.inverted()
            fx, fy = inv.transform((event.x, event.y))
            # Clamp so tooltip stays within the figure
            fx = min(fx, 0.55)
            fy = min(fy + 0.03, 0.95)
            # If near the bottom, shift up
            if fy < 0.15:
                fy = min(fy + 0.08, 0.95)
            self._tooltip_text.set_position((fx, fy))
            self._tooltip_text.set_text(wrapped)
            self._tooltip_text.set_visible(True)
        else:
            self._tooltip_text.set_visible(False)
        self.fig.canvas.draw_idle()

    def _on_key_press(self, event):
        """Handle keyboard shortcuts."""
        if event.key == "r":
            self._reset_zoom(event)

    def _on_click(self, event):
        """Double-click on a plot to reset its zoom."""
        if event.dblclick and event.inaxes is not None:
            ax = event.inaxes
            if ax in self._original_xlims:
                ax.set_xlim(self._original_xlims[ax])
                ax.set_ylim(self._original_ylims[ax])
                # Clear smooth tracking for this axis so it re-initializes
                for key, line in self.lines.items():
                    if line.axes is ax:
                        self._y_min_smooth.pop(key, None)
                        self._y_max_smooth.pop(key, None)
                # Also clear profile tracking if applicable
                if ax is self.ax_T_profile:
                    self._y_min_smooth.pop("T_profile", None)
                    self._y_max_smooth.pop("T_profile", None)
                self.fig.canvas.draw_idle()

    def _reset_zoom(self, event):
        """Reset all axes to their original limits."""
        for ax in self.fig.axes:
            if ax in self._original_xlims:
                ax.set_xlim(self._original_xlims[ax])
                ax.set_ylim(self._original_ylims[ax])
        # Clear all smooth y-axis tracking
        self._y_min_smooth.clear()
        self._y_max_smooth.clear()
        self.fig.canvas.draw_idle()

    def _on_resize(self, event):
        """Handle window resize. Gridspec manages layout automatically."""
        pass

    # ------------------------------------------------------------------
    # Speed control callbacks
    # ------------------------------------------------------------------

    @staticmethod
    def _format_speed(speed_mult):
        """Format speed multiplier for display (e.g., '10x', '0.01x')."""
        if speed_mult >= 100:
            return f"{int(round(speed_mult))}x"
        elif speed_mult >= 1:
            return f"{speed_mult:.1f}x"
        else:
            return f"{speed_mult:.2g}x"

    def _on_speed_slider_changed(self, val):
        """Update speed from log-scale slider."""
        self._speed_mult = 10.0 ** val
        self._speed_textbox.set_val(f"{self._speed_mult:g}")

    def _on_speed_text_submit(self, text):
        """Update speed from text box entry."""
        try:
            speed_mult = float(text.strip())
            speed_mult = max(0.01, min(1000.0, speed_mult))
        except (ValueError, TypeError):
            speed_mult = self._speed_mult
        self._speed_mult = speed_mult
        log_val = max(-2.0, min(3.0, math.log10(max(0.01, speed_mult))))
        self._speed_slider.set_val(log_val)

    # ------------------------------------------------------------------
    # Core dashboard logic
    # ------------------------------------------------------------------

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

    def _smooth_ylim(self, key, target_min, target_max, decay):
        """Apply exponential smooth tracking to y-axis limits.

        Expands immediately, shrinks with exponential decay.

        Args:
            key: Tracking key for this axis.
            target_min: Current data minimum (with margin).
            target_max: Current data maximum (with margin).
            decay: Decay factor per frame (smaller = slower shrink).

        Returns:
            (smooth_min, smooth_max) tuple.
        """
        if key not in self._y_max_smooth:
            self._y_min_smooth[key] = target_min
            self._y_max_smooth[key] = target_max
        else:
            # Max: snap up immediately, decay down slowly
            if target_max > self._y_max_smooth[key]:
                self._y_max_smooth[key] = target_max
            else:
                self._y_max_smooth[key] = (
                    self._y_max_smooth[key] * (1 - decay)
                    + target_max * decay
                )
            # Min: snap down immediately, decay up slowly
            if target_min < self._y_min_smooth[key]:
                self._y_min_smooth[key] = target_min
            else:
                self._y_min_smooth[key] = (
                    self._y_min_smooth[key] * (1 - decay)
                    + target_min * decay
                )
        return self._y_min_smooth[key], self._y_max_smooth[key]

    def _update_plots(self, info):
        """Update all plot data with smooth y-axis scaling."""
        t = self.t_history

        # Effective decay: slower at higher speed to prevent jittery axes
        effective_decay = self._Y_DECAY_BASE / max(1.0, self._speed_mult)

        # Update trend lines with exponentially decaying y-axis
        for key, line in self.lines.items():
            data = self.history[key]
            line.set_data(t, data)
            ax = line.axes

            # Skip smooth scaling for fixed-range composition plots
            if key in ("x_D", "x_B"):
                continue

            valid = data[~np.isnan(data)]
            if len(valid) == 0:
                continue

            current_min = float(valid.min())
            current_max = float(valid.max())
            data_range = current_max - current_min
            data_center = (current_max + current_min) / 2.0
            # Margin: at least 5% of range, 5% of magnitude, or 0.01
            margin = max(
                0.05 * data_range,
                0.05 * abs(data_center),
                0.01,
            )
            target_min = current_min - margin
            target_max = current_max + margin

            smooth_min, smooth_max = self._smooth_ylim(
                key, target_min, target_max, effective_decay
            )
            ax.set_ylim(smooth_min, smooth_max)

        # Keep x_D and x_B axes fixed
        self.ax_xD.set_ylim(0.5, 1.0)
        self.ax_xB.set_ylim(0.0, 0.5)

        # Update profile plots with smooth y-axis scaling
        # Full profile: condenser (index 0) + trays (1..n) + reboiler (n+1)
        state = self.env._state
        if state is not None:
            tray_T = np.array(state.tray_T)
            tray_x = np.array(state.tray_x)
            cond_T = float(state.condenser.T)
            cond_x = float(state.condenser.x)
            reb_T = float(state.reboiler.T)
            reb_x = float(state.reboiler.x)

            full_T = np.concatenate([[cond_T], tray_T, [reb_T]])
            full_x = np.concatenate([[cond_x], tray_x, [reb_x]])

            self.line_T_profile.set_ydata(full_T)
            self.line_x_profile.set_ydata(full_x)

            # Smooth y-axis for temperature profile
            T_min, T_max = float(full_T.min()), float(full_T.max())
            T_margin = max(2.0, 0.05 * (T_max - T_min))
            smooth_T_min, smooth_T_max = self._smooth_ylim(
                "T_profile", T_min - T_margin, T_max + T_margin,
                effective_decay,
            )
            self.ax_T_profile.set_ylim(smooth_T_min, smooth_T_max)

        # Alarms
        alarms = []
        M_reb = self.history["M_reb"][-1]
        M_cond = self.history["M_cond"][-1]
        lim_reb = _HOLDUP_LIMITS["M_reb"]
        lim_cond = _HOLDUP_LIMITS["M_cond"]
        if not np.isnan(M_reb) and (
            M_reb < lim_reb["low"] or M_reb > lim_reb["high"]
        ):
            alarms.append(f"REBOILER HOLDUP: {M_reb:.1f} mol")
        if not np.isnan(M_cond) and (
            M_cond < lim_cond["low"] or M_cond > lim_cond["high"]
        ):
            alarms.append(f"CONDENSER HOLDUP: {M_cond:.1f} mol")
        self.alarm_text.set_text(" | ".join(alarms) if alarms else "")

        # Simulator time display
        sim_time = float(self.env._state.t) if self.env._state is not None else 0.0
        self._time_text.set_text(
            f"Sim Time: {sim_time:.1f}s | Step: {self._step_count} | "
            f"Speed: {self._format_speed(self._speed_mult)}"
        )

    def _animate(self, frame):
        """Animation callback: step env and update display.

        Uses wall-clock timing to determine how many simulation steps
        should have occurred, compensating for slow rendering frames.
        """
        if self._paused:
            self._last_animate_time = time.monotonic()
            self._sim_debt = 0.0
            return

        now = time.monotonic()
        elapsed_wall = now - self._last_animate_time
        self._last_animate_time = now

        # Accumulate sim-seconds owed (carries fractional steps across frames)
        self._sim_debt += elapsed_wall * self._speed_mult
        n_steps = int(self._sim_debt / self._sim_dt + 1e-9)
        self._sim_debt -= n_steps * self._sim_dt

        # Cap to prevent spiral-of-death (if window was hidden or system lagged)
        n_steps = min(n_steps, 500)

        if n_steps == 0:
            return

        action = self._read_sliders()

        # Step environment (uses scan-batched multi_step for efficiency)
        infos, terminated = self.env.multi_step(action, n_steps)
        self._step_count += n_steps

        # Update history from all step outputs
        for info in infos:
            self._update_history(info)

        if terminated:
            self.env.reset()
            self._last_animate_time = time.monotonic()

        # Update plots once with the final info
        if infos:
            self._update_plots(infos[-1])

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
        infos, _ = self.env.multi_step(action, n_steps)
        for info in infos:
            self._update_history(info)

        return dict(self.history)
