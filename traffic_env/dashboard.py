"""Live matplotlib dashboard shown next to the SUMO window.

Left: stopped cars per approach and the signal colours over time (with decision markers).
Right: status (including the average green time of each light), a narrated event log, and the
LIVE CONTROLS: traffic pressure, add cars, priority lights, restart, 1/2 lanes.
"""
import textwrap

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider

import config

LINE_COLORS = {"N": "#1f77b4", "S": "#17becf", "W": "#ff7f0e", "E": "#d62728"}
EVENT_COLORS = {"decision": "#0b3d91", "yellow": "#c98a00", "all_red": "#b00020",
                "green": "#1b8a3a", "passed": "#00797a", "end": "#333333",
                "inject": "#7a3db8", "pressure": "#7a3db8", "priority": "#b5179e", "lanes": "#7a3db8"}
# colour of the NS / EW signal for each controller label
_SIGNAL = {"NS_G": ("#2e9e4f", "#d93025"), "NS_Y": ("#f5c400", "#d93025"),
           "EW_G": ("#d93025", "#2e9e4f"), "EW_Y": ("#d93025", "#f5c400"),
           "ALL_RED": ("#d93025", "#d93025")}
_BTN, _BTN_ON = "0.85", "#8fd0ff"


class LiveDashboard:
    def __init__(self, title, window=240, every=2, show=True):
        self.window, self.every, self.show = window, every, show
        self.title = title
        self.env = None
        self.restart_requested = False
        self._last_logged_scale = 1.0
        if show:
            plt.ion()
        self.fig = plt.figure(figsize=(14.5, 8))
        gs = self.fig.add_gridspec(2, 2, width_ratios=[1.7, 1.2], height_ratios=[2.2, 1],
                                   hspace=0.28, wspace=0.12, left=0.07, right=0.985, top=0.9, bottom=0.07)
        self.ax_q = self.fig.add_subplot(gs[0, 0])
        self.ax_s = self.fig.add_subplot(gs[1, 0], sharex=self.ax_q)
        self.ax_t = self.fig.add_subplot(gs[:, 1])
        self.fig.suptitle(f"Smart traffic light - {title}", fontsize=14, fontweight="bold")
        self._add_controls()
        if show:
            plt.show(block=False)

    # ---------------------------------------------------------- live controls
    def _row(self, y, n, labels, callbacks, x0, w, gap=0.004, h=0.038):
        bw = (w - gap * (n - 1)) / n
        buttons = []
        for i in range(n):
            ax = self.fig.add_axes([x0 + i * (bw + gap), y, bw, h])
            btn = Button(ax, labels[i], color=_BTN, hovercolor="0.75")
            btn.label.set_fontsize(7.5)
            btn.on_clicked(callbacks[i])
            buttons.append(btn)
        return buttons

    def _add_controls(self):
        pos = self.ax_t.get_position()
        x0, w, step = pos.x0, pos.width, 0.044
        self.ax_t.set_position([x0, 0.385, w, pos.y1 - 0.385])
        self.fig.text(x0, 0.365, "LIVE CONTROLS", fontsize=10, fontweight="bold", va="center")
        y = 0.012
        self.btn_restart, self.btn_lanes = self._row(
            y, 2, ["RESTART everything", "Lanes: 1  (click for 2)"],
            [self._on_restart, self._on_lanes], x0, w)
        y += step
        self.btn_prio = self._row(
            y, 3, ["Priority N/S lights", "Priority W/E lights", "No priority"],
            [lambda e: self._on_priority("NS"), lambda e: self._on_priority("EW"),
             lambda e: self._on_priority(None)], x0, w)
        self.btn_add = []
        for n in (10, 5, 1):                       # rows from bottom to top: +10, +5, +1
            y += step
            self.btn_add += self._row(
                y, 4, [f"+{n} car{'s' if n > 1 else ''} {a}" for a in config.APPROACHES],
                [lambda e, a=a, n=n: self._on_add(a, n) for a in config.APPROACHES], x0, w)
        y += step
        self.btn_pressure = self._row(
            y, 4, ["Pressure -", "Pressure +", "Pressure 0 (no cars)", "Pressure normal"],
            [lambda e: self._step_pressure(-0.25), lambda e: self._step_pressure(+0.25),
             lambda e: self.slider.set_val(0.0), lambda e: self.slider.set_val(1.0)], x0, w)
        y += step
        self.slider = Slider(self.fig.add_axes([x0 + 0.1 * w, y + 0.004, 0.8 * w, 0.028]),
                             "Pressure", 0.0, 3.0, valinit=1.0, valstep=0.05)
        self.slider.on_changed(self._on_pressure)

    def bind(self, env):
        """Connect the controls to an environment (also used again after a restart)."""
        self.env = env
        self.restart_requested = False
        self._last_logged_scale = env.demand_scale
        self.slider.eventson = False                 # show the value without triggering the callback
        self.slider.set_val(env.demand_scale)
        self.slider.eventson = True
        self._refresh_controls()

    def _refresh_controls(self):
        env = self.env
        if env is None:
            return
        self.btn_lanes.label.set_text(f"Lanes: {env.lanes}  (click for {3 - env.lanes})")
        for btn, stage in zip(self.btn_prio[:2], ("NS", "EW")):
            btn.ax.set_facecolor(_BTN_ON if env.priority == stage else _BTN)
        self.btn_prio[2].ax.set_facecolor(_BTN_ON if env.priority is None else _BTN)

    def _live(self):
        return self.env is not None and self.env.running

    def _on_pressure(self, value):
        if self._live():
            log = abs(value - self._last_logged_scale) >= 0.25 or value == 0
            if log:
                self._last_logged_scale = value
            self.env.set_demand_scale(value, log=log)

    def _step_pressure(self, delta):
        self.slider.set_val(min(3.0, max(0.0, round(self.slider.val + delta, 2))))

    def _on_add(self, approach, n):
        if self._live():
            self.env.add_vehicles(approach, n)

    def _on_priority(self, stage):
        if self._live():
            self.env.set_priority(stage)
            self._refresh_controls()

    def _on_lanes(self, _event):
        if self._live():
            self.env.set_lanes(3 - self.env.lanes)
            self._refresh_controls()

    def _on_restart(self, _event):
        self.restart_requested = True

    # called by the environment after every simulated second
    def __call__(self, env):
        if env.time % self.every == 0 or env.time >= config.EPISODE_SECONDS:
            self.draw(env)

    @staticmethod
    def _green_line(env, stage):
        avg = env.avg_green(stage)
        now = f", now {env.green_counted}s" if env.signal.stage == stage and env.signal.mode == "green" else ""
        return f"{stage}: {'-' if avg is None else f'{avg:.1f}s'} avg ({env.green_n[stage]} greens{now})"

    def draw(self, env):
        hist = env.history
        t_now = env.time
        lo = max(0, t_now - self.window)
        rows = [h for h in hist if h[0] >= lo]
        ts = [h[0] for h in rows]

        ax = self.ax_q
        ax.clear()
        for i, a in enumerate(config.APPROACHES):
            ax.plot(ts, [h[1 + i] for h in rows], lw=2, color=LINE_COLORS[a], label=a)
        for ev in env.events:
            if ev["kind"] == "decision" and ev["t"] >= lo:
                ax.axvline(ev["t"], color="#0b3d91", ls="--", lw=1.4)
                ax.text(ev["t"], 0.98, " decision", transform=ax.get_xaxis_transform(),
                        color="#0b3d91", fontsize=8, va="top", rotation=90)
        ax.set_xlim(lo, max(lo + self.window, t_now + 5))
        ax.set_ylim(0, max(10, max([max(h[1:5]) for h in rows] + [0]) + 3))
        ax.set_ylabel("stopped cars")
        ax.set_title("Cars stopped at the red light, per approach", fontsize=11, loc="left")
        ax.legend(loc="upper left", ncol=4, fontsize=9, frameon=False)
        ax.grid(alpha=0.3)
        plt.setp(ax.get_xticklabels(), visible=False)

        ax = self.ax_s
        ax.clear()
        for j in range(2):                                   # NS row, EW row
            y = 1 - j
            start, cur = None, None
            for h in rows + [(t_now + 1, 0, 0, 0, 0, "END")]:
                label = h[5]
                if label != cur:
                    if cur in _SIGNAL:
                        ax.broken_barh([(start, h[0] - start)], (y - 0.4, 0.8),
                                       facecolors=_SIGNAL[cur][j], edgecolor="none")
                    start, cur = h[0], label
        ax.set_yticks([1, 0])
        ax.set_yticklabels(["North/South\nsignal", "West/East\nsignal"])
        ax.set_ylim(-0.6, 1.6)
        ax.set_xlabel("simulation time (s)")
        for ev in env.events:
            if ev["kind"] == "decision" and ev["t"] >= lo:
                ax.axvline(ev["t"], color="#0b3d91", ls="--", lw=1.4)

        ax = self.ax_t
        ax.clear()
        ax.axis("off")
        stopped = "  ".join(f"{a}:{n}" for a, n in zip(config.APPROACHES, env.halting))
        state = "EMPTY streets" if env.empty else "traffic"
        head = (f"time {env.time:4d}s / {config.EPISODE_SECONDS}s   signal: {env.signal.label()}   ({state})\n"
                f"stopped cars  {stopped}      passed so far: {env.crossed}\n"
                f"lanes: {env.lanes}   pressure: {env.demand_scale:.2f}x   priority: {env.priority or 'none'}\n"
                f"AVERAGE GREEN TIME (empty-street time not counted)\n"
                f"  {self._green_line(env, 'NS')}\n  {self._green_line(env, 'EW')}")
        ax.text(0, 1, head, va="top", family="monospace", fontsize=8.6, fontweight="bold")
        ax.text(0, 0.69, "SUMO colours: red = stopped, orange = slow/starting,\n"
                         "green = moving, blue = passed the junction",
                va="top", family="monospace", fontsize=7.6)
        ax.text(0, 0.61, "EVENT LOG (newest first)", fontsize=10, fontweight="bold", va="top")
        y = 0.565
        for ev in env.events[::-1]:
            lines = textwrap.wrap(f"t={ev['t']}s  {ev['text']}", 62)
            if y - 0.026 * len(lines) < 0:
                break
            ax.text(0, y, "\n".join(lines), fontsize=7.6, va="top",
                    color=EVENT_COLORS.get(ev["kind"], "black"))
            y -= 0.026 * len(lines) + 0.01
        self._refresh_controls()
        if self.show:
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()
            plt.pause(0.001)

    def save(self, path):
        self.fig.savefig(path, dpi=130)
