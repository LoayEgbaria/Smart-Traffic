"""
Regenerates every image and GIF used in README.md (saved to docs/images).
    python make_media.py# everything (takes a few minutes)
    python make_media.py --skip-gifs# only the figures
The GIFs are drawn from real SUMO data (vehicle positions, signal states, events).
Needs the trained models in outputs/models.
"""
import argparse
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sumolib
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from PIL import Image

import config
from agents.baselines import ActuatedController
from traffic_env import SumoTrafficEnv
from traffic_env.network import build_network
from traffic_env.dashboard import EVENT_COLORS, LiveDashboard, _SIGNAL

OUT = config.ROOT / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
STATUS = {"stopped": "#d93025", "slow": "#f29900", "moving": "#2e9e4f", "passed": "#1a73e8"}


def load_controller():
    path = config.MODELS / "dqn_seed0.zip"
    if path.exists():
        from stable_baselines3 import DQN
        return DQN.load(str(path)), "DQN agent"
    return ActuatedController(), "Actuated controller"


# =============================================================== GIF renderer
class JunctionView:
    """Top-down picture of the junction drawn from live SUMO data."""

    def __init__(self, title, half=115):
        self.half, self.title = half, title
        self.fig = plt.figure(figsize=(12, 6.4), dpi=62)
        self.ax = self.fig.add_axes([0.0, 0.0, 0.56, 1.0])
        self.info = self.fig.add_axes([0.575, 0.02, 0.415, 0.96])
        self.frames, self.palette = [], None

    def _load_net(self):
        """Lane shapes straight from the SUMO network, so the picture is exactly the simulated geometry."""
        if hasattr(self, "lanes"):
            return
        net = sumolib.net.readNet(str(build_network()), withInternal=True)
        jx, jy = net.getNode(config.JUNCTION_ID).getCoord()
        self.lanes, self.stop_pts = [], {}
        for edge in net.getEdges(withInternal=True):
            for lane in edge.getLanes():
                shape = [(x - jx, y - jy) for x, y in lane.getShape()]
                self.lanes.append((lane.getID(), shape, lane.getWidth()))
        self.junction_shape = [(x - jx, y - jy) for x, y in net.getNode(config.JUNCTION_ID).getShape()]
        for a in config.APPROACHES:                       # where each approach ends (stop line)
            edge = net.getEdge(f"{a}2C")
            self.stop_pts[a] = [[(x - jx, y - jy) for x, y in ln.getShape()] for ln in edge.getLanes()]

    @staticmethod
    def _strip(shape, width):
        """Polygon of a polyline drawn `width` metres wide."""
        pts = np.array(shape, dtype=float)
        left, right = [], []
        for i in range(len(pts)):
            j0, j1 = max(0, i - 1), min(len(pts) - 1, i + 1)
            d = pts[j1] - pts[j0]
            n = np.array([-d[1], d[0]]) / (np.hypot(*d) or 1.0)
            left.append(pts[i] + n * width / 2)
            right.append(pts[i] - n * width / 2)
        return left + right[::-1]

    def _road(self, ax):
        self._load_net()
        ax.add_patch(Polygon(self.junction_shape, color="#4a4f57", zorder=1))
        for _, shape, width in self.lanes:
            ax.add_patch(Polygon(self._strip(shape, width), fc="#4a4f57", ec="#e8e8e8", lw=0.5, zorder=1.2))
        # stop lines + turn arrows on the last metres of every incoming lane
        for a, lanes in self.stop_pts.items():
            for k, shape in enumerate(lanes):
                (x1, y1), (x2, y2) = shape[-2], shape[-1]
                d = np.array([x2 - x1, y2 - y1]); d /= np.hypot(*d)
                n = np.array([-d[1], d[0]])
                end = np.array([x2, y2])
                ax.plot(*zip(end + n * 1.6, end - n * 1.6), color="white", lw=2.2, zorder=2)
                st = config.stage_of(a)
                n_lanes = len(lanes)
                right_only = (k == 0)# lane 0 of the pocket = right-turn lane
                base = end - d * 16
                tip = end - d * 9
                if right_only:
                    tip = tip - n * 2.2 # arrow bends to the right (n points left)
                ax.add_patch(FancyArrowPatch(tuple(base), tuple(tip), arrowstyle="-|>", mutation_scale=9,
                                             lw=1.4, color="white", zorder=2, connectionstyle="arc3,rad=-0.3" if right_only else "arc3,rad=0"))

    def _lamp(self, ax, x, y, colour):
        ax.add_patch(FancyBboxPatch((x - 1.6, y - 1.6), 3.2, 3.2, boxstyle="round,pad=0.3", color="#1b1b1b", zorder=6))
        ax.add_patch(Circle((x, y), 1.3, color=colour, zorder=7))

    def _lamps(self, ax, side_col, hwy_col):
        for a, lanes in self.stop_pts.items():
            (x1, y1), (x2, y2) = lanes[0][-2], lanes[0][-1]
            d = np.array([x2 - x1, y2 - y1]); d /= np.hypot(*d)
            n = np.array([-d[1], d[0]])
            pos = np.array([x2, y2]) - n * 3.4 - d * 3.0 # right-hand side of the road, before the line
            self._lamp(ax, *pos, hwy_col if a in config.HIGHWAY else side_col)

    def render(self, env, caption="", status_line=""):
        ax, H = self.ax, self.half
        ax.clear()
        ax.set_xlim(-H, H)
        ax.set_ylim(-H, H)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.add_patch(Rectangle((-H, -H), 2 * H, 2 * H, color="#e4ebe6", zorder=0))
        self._road(ax)
        side, hwy = _SIGNAL.get(env.signal.label(), ("#d93025", "#d93025"))
        self._lamps(ax, side, hwy)
        api = env.api
        jx, jy = api.junction.getPosition(config.JUNCTION_ID) # SUMO shifts the network origin
        for vid in api.vehicle.getIDList():
            x, y = api.vehicle.getPosition(vid)
            x, y = x - jx, y - jy
            if abs(x) > H or abs(y) > H:
                continue
            a = np.radians(api.vehicle.getAngle(vid))
            hx, hy = np.sin(a), np.cos(a)
            cx, cy = x - hx * 3.0, y - hy * 3.0
            L, W = 6.6, 3.5
            px, py = -hy, hx
            pts = [(cx + hx * L / 2 + px * W / 2, cy + hy * L / 2 + py * W / 2),
                   (cx + hx * L / 2 - px * W / 2, cy + hy * L / 2 - py * W / 2),
                   (cx - hx * L / 2 - px * W / 2, cy - hy * L / 2 - py * W / 2),
                   (cx - hx * L / 2 + px * W / 2, cy - hy * L / 2 + py * W / 2)]
            road, speed = api.vehicle.getRoadID(vid), api.vehicle.getSpeed(vid)
            kind = "passed" if (road.startswith(":") or road.startswith("C2")) else \
                   "stopped" if speed < 0.1 else "slow" if speed < 5 else "moving"
            ax.add_patch(Polygon(pts, color=STATUS[kind], zorder=5, ec="black", lw=0.3))
        for lab, (x, y) in {"N": (-9, H - 8), "S": (9, -H + 8), "W": (-H + 10, 9), "E": (H - 10, -9)}.items():
            ax.text(x, y, lab, ha="center", va="center", fontsize=13, fontweight="bold", color="#555", zorder=8)

        inf = self.info
        inf.clear()
        inf.axis("off")
        inf.text(0, 1.0, self.title, fontsize=15, fontweight="bold", va="top")
        if caption:
            inf.text(0, 0.925, caption, fontsize=12.5, fontweight="bold", va="top", color="#b5179e")
        stopped = "  ".join(f"{a}:{n}" for a, n in zip(config.APPROACHES, env.halting))
        avg = lambda st: "-" if env.avg_green(st) is None else f"{env.avg_green(st):.1f}s"
        prio = {None: "equal", "HWY": f"highway {env.prio_s:.0%}", "SIDE": f"side street {env.prio_s:.0%}"}[env.priority]
        inf.text(0, 0.84, f"time {env.time:4d}s    signal {env.signal.label():8s}  {'(streets empty)' if env.empty else ''}\n"
                          f"stopped cars   {stopped}\ncars passed    {env.crossed}\n"
                          f"pressure {env.demand_scale:.1f}x   priority: {prio}\n"
                          f"average green  highway {avg('HWY')}   side {avg('SIDE')}",
                 fontsize=10.5, family="monospace", va="top")
        inf.text(0, 0.58, "red = stopped   orange = slow   green = moving   blue = passed",
                 fontsize=8.8, va="top", family="monospace", color="#444")
        inf.text(0, 0.535, "EVENT LOG", fontsize=11, fontweight="bold", va="top")
        y = 0.49
        import textwrap
        for ev in env.events[::-1]:
            lines = textwrap.wrap(f"t={ev['t']}s {ev['text']}", 58)
            if y - 0.034 * len(lines) < 0:
                break
            inf.text(0, y, "\n".join(lines), fontsize=8.6, va="top", color=EVENT_COLORS.get(ev["kind"], "black"))
            y -= 0.034 * len(lines) + 0.012
        self.fig.canvas.draw()
        img = Image.fromarray(np.asarray(self.fig.canvas.buffer_rgba())[..., :3])
        q = img.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        self.frames.append(q)

    def save(self, path, ms=110):
        self.frames[0].save(path, save_all=True, append_images=self.frames[1:], duration=ms, loop=0, optimize=True)
        print("saved", path, f"{path.stat().st_size / 1e6:.1f} MB, {len(self.frames)} frames", flush=True)


def gif_simulation(controller, name):
    """Rush hour: cars stop at red, the controller decides, the light turns green, cars pass."""
    env = SumoTrafficEnv(scenario="rush")
    view = JunctionView(f"{name} - rush hour")
    start, stop = 690, 840

    def tick(e):
        if start <= e.time <= stop:
            view.render(e)
    env.on_tick = tick
    obs, _ = env.reset(seed=config.EVAL_SEED_OFFSET + 3)
    done = False
    while not done and env.time < stop:
        a, _ = controller.predict(obs, deterministic=True)
        obs, _, _, done, _ = env.step(int(a))
    env.close()
    view.save(OUT / "simulation_demo.gif", ms=100)


def gif_features(controller, name):
    """Scripted tour of every live control."""
    env = SumoTrafficEnv(scenario="balanced")
    view = JunctionView(f"{name} - live controls")
    def press_plus_one(e):  # the "+1 car" button pressed 5 times
        for _ in range(5):
            e.add_vehicles("N", 1)

    script = [(25, "Pressure 2.0x: extra cars from random roads", lambda e: e.set_demand_scale(2.0)),
              (85, "+1 car button on road N, pressed 5 times", press_plus_one),
              (125, "Priority slider -> side street", lambda e: e.set_priority_level(-1.0)),
              (185, "Priority slider -> equal (middle)", lambda e: e.set_priority_level(0.0)),
              (235, "Pressure 0: no new cars, streets empty", lambda e: e.set_demand_scale(0.0)),
              (300, "Empty streets: the green light stays green", lambda e: None)]
    state = {"caption": "Normal traffic (pressure 1.0x, highway priority)", "i": 0}

    def tick(e):
        if state["i"] < len(script) and e.time >= script[state["i"]][0]:
            _, state["caption"], fn = script[state["i"]]
            fn(e)
            state["i"] += 1
        if e.time % 2 == 0 and e.time <= 340:
            view.render(e, caption=state["caption"])
    env.on_tick = tick
    obs, _ = env.reset(seed=config.EVAL_SEED_OFFSET + 5)
    done = False
    while not done and env.time < 340:
        a, _ = controller.predict(obs, deterministic=True)
        obs, _, _, done, _ = env.step(int(a))
    env.close()
    view.save(OUT / "live_controls_demo.gif", ms=110)


# ================================================================== figures
def dashboard_screenshot(controller):
    env = SumoTrafficEnv(scenario="rush")
    dash = LiveDashboard("DQN controller | rush traffic", every=2, show=False)
    env.on_tick = dash
    obs, _ = env.reset(seed=config.EVAL_SEED_OFFSET + 3)
    dash.bind(env)
    done = False
    while not done and env.time < 520:
        if env.time >= 300 and env.priority == "HWY":
            dash.prio_slider.set_val(-0.6)  # if we drags the priority slider to the side street
        a, _ = controller.predict(obs, deterministic=True)
        obs, _, _, done, _ = env.step(int(a))
    dash.draw(env)
    dash.fig.savefig(OUT / "dashboard.png", dpi=105)
    env.close()
    plt.close(dash.fig)
    print("saved dashboard.png", flush=True)


def run_many(make_env_kwargs, setup=None, seeds=8, scenario="balanced"):
    env = SumoTrafficEnv(scenario=scenario, **make_env_kwargs)
    rows = []
    for s in range(seeds):
        obs, _ = env.reset(seed=config.EVAL_SEED_OFFSET + s)
        if setup:
            setup(env)
        pol, done = ActuatedController(), False
        while not done:
            a, _ = pol.predict(obs)
            obs, _, _, done, info = env.step(a)
        rows.append(info["episode_metrics"])
    env.close()
    return rows


def layout_figure():
    """Static picture of the junction: lanes, allowed movements, the two extra right-turn lanes."""
    view = JunctionView("", half=115)
    fig, ax = plt.subplots(figsize=(9, 8.2), dpi=110)
    H = 115
    ax.set_xlim(-H, H)
    ax.set_ylim(-H, H)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((-H, -H), 2 * H, 2 * H, color="#e4ebe6", zorder=0))
    view._road(ax)
    view._lamps(ax, "#2e9e4f", "#d93025")
    kw = dict(fontsize=9.5, fontweight="bold", ha="center", va="center", zorder=9,
              bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#555", lw=0.8))
    def note(xy, target, text):
        ax.annotate(text, xy=target, xytext=xy, fontsize=9.5, fontweight="bold", ha="center", va="center",
                    zorder=9, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#555", lw=0.8),
                    arrowprops=dict(arrowstyle="->", color="#222", lw=1.4))
    note((-80, 45), (-80, 4), "HIGHWAY (W - E)\n2 straight lanes\nper direction")
    note((-55, -45), (-55, -9), "3rd lane opens:\nRIGHT TURN ONLY")
    note((55, 45), (55, 9), "3rd lane opens:\nRIGHT TURN ONLY")
    note((85, -40), (30, -2), "NO left turns\nanywhere")
    note((55, 85), (-3, 70), "SIDE STREET (N - S)\n1 lane: straight only")
    note((-70, 85), (-9, 40), "2nd lane opens: RIGHT TURN\n(merges onto the highway)")
    note((60, -85), (9, -45), "2nd lane opens: RIGHT TURN\n(merges onto the highway)")
    ax.text(0, 0, "traffic\nlight", fontsize=8, ha="center", va="center", color="white", zorder=9)
    ax.set_title("The simulated junction (drawn from the SUMO network)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "junction_layout.png", dpi=110)
    plt.close(fig)
    plt.close(view.fig)
    print("saved junction_layout.png", flush=True)


def priority_figure():
    levels = [(-1.0, "side street\n(slider -1)"), (-0.5, "-0.5"), (0.0, "equal\n(slider 0)"),
              (0.5, "highway 50%\n(default)"), (1.0, "highway\n(slider +1)")]
    data = []
    for lvl, _ in levels:
        rows = run_many({"priority_level": lvl}, scenario="rush")
        side = np.mean([(m["avg_stopped_N"] + m["avg_stopped_S"]) / 2 for m in rows])
        hwy = np.mean([(m["avg_stopped_W"] + m["avg_stopped_E"]) / 2 for m in rows])
        data.append((side, hwy))
    print("PRIORITY", [(round(a, 1), round(b, 1)) for a, b in data], flush=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    x = np.arange(len(levels))
    ax.bar(x - 0.2, [d[0] for d in data], 0.4, label="side street (N, S)", color="#1f77b4")
    ax.bar(x + 0.2, [d[1] for d in data], 0.4, label="highway (W, E)", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in levels], fontsize=9)
    ax.set_ylabel("seconds stopped per vehicle (lower = better)")
    ax.set_title("Effect of the priority slider (rush hour, Actuated, 8 episodes each)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "priority_effect.png", dpi=140)
    plt.close(fig)
    print("saved priority_effect.png", flush=True)


def pressure_figure():
    levels = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    counts = [run_many({}, setup=lambda e, v=v: e.set_demand_scale(v), seeds=3)[0]["vehicles_inserted"]
              for v in levels]
    print("PRESSURE", dict(zip(levels, counts)), flush=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.bar([f"{v:.1f}x" for v in levels], counts, color="#7a3db8")
    for i, c in enumerate(counts):
        ax.text(i, c + 15, str(c), ha="center", fontsize=9)
    ax.set_xlabel("traffic pressure")
    ax.set_ylabel("cars entering in 30 minutes")
    ax.set_title("Traffic pressure: 0 = no new cars, 1 = normal, above 1 = extra cars")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "pressure_effect.png", dpi=140)
    plt.close(fig)
    print("saved pressure_effect.png", flush=True)


def box(ax, x, y, w, h, text, colour, fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05", fc=colour, ec="#333", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold")


def arrow(ax, p, q, text="", both=False, dy=0.035):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<->" if both else "->", mutation_scale=16, lw=1.6, color="#333"))
    if text:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + dy, text, ha="center", fontsize=8.5, color="#222")


def diagrams():
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box(ax, 0.02, 0.38, 0.2, 0.24, "SUMO\ntraffic simulator\n(highway, side\nstreet, traffic light)", "#d7e8ff")
    box(ax, 0.38, 0.30, 0.24, 0.40, "SumoTrafficEnv\n(Gymnasium)\n\nstate - reward\nsignal rules\nlive controls", "#fff0c2")
    box(ax, 0.78, 0.60, 0.2, 0.26, "Controller\nDQN / PPO / Q-learning\n/ SARSA + Fixed /\nActuated / Max-pressure", "#d9f2d9")
    box(ax, 0.78, 0.14, 0.2, 0.26, "Dashboard + SUMO-GUI\nevent log, +1 car,\nsliders", "#f3d9f2")
    arrow(ax, (0.22, 0.56), (0.38, 0.56), "vehicles, queues", both=False)
    arrow(ax, (0.38, 0.44), (0.22, 0.44), "signal colours,\nnew cars")
    arrow(ax, (0.62, 0.66), (0.78, 0.76), "observation (14 numbers)", dy=0.05)
    arrow(ax, (0.78, 0.62), (0.62, 0.54), "action: keep / switch", dy=-0.075)
    arrow(ax, (0.62, 0.40), (0.78, 0.33), "events, history", dy=0.05)
    arrow(ax, (0.78, 0.19), (0.62, 0.27), "pressure, +1 car,\npriority slider, restart", dy=-0.11)
    ax.set_title("How the parts work together", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "architecture.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 3.6))
    G, Y, R = "#2e9e4f", "#f5c400", "#d93025"
    rows = {"Side street\n(N/S)": [(0, 30, G, "GREEN  (10-120 s)"), (30, 4, Y, "4 s"), (34, 38, R, "RED")],
            "Highway\n(W/E)": [(0, 36, R, "RED"), (36, 30, G, "GREEN  (10-150 s)"), (66, 4, Y, "4 s"), (70, 2, R, "")]}
    for k, (name, segs) in enumerate(rows.items()):
        y = 1.2 - k * 1.3
        ax.text(-1.0, y + 0.5, name, ha="right", va="center", fontsize=10, fontweight="bold")
        for start, width, col, label in segs:
            ax.add_patch(Rectangle((start, y), width, 1.0, color=col, ec="white", lw=1.5))
            if label:
                ax.text(start + width / 2, y + 0.5, label, ha="center", va="center", fontsize=9,
                        fontweight="bold", color="black" if col == Y else "white")
    ax.add_patch(Rectangle((34, -0.2), 2, 3.4, fc="none", ec="#222", lw=1.4, ls="--"))
    ax.annotate("ALL RED 2 s\n(junction is cleared)", xy=(35, 3.2), xytext=(35, 3.75), ha="center", fontsize=9,
                arrowprops=dict(arrowstyle="->", color="#222"))
    ax.annotate("YELLOW 4 s\n(cars must stop)", xy=(32, 2.2), xytext=(24, 3.75), ha="center", fontsize=9,
                arrowprops=dict(arrowstyle="->", color="#222"))
    ax.set_xlim(-14, 74)
    ax.set_ylim(-1.5, 4.5)
    ax.axis("off")
    ax.set_title("Every change of light: green > yellow > all-red > green", fontsize=13, fontweight="bold")
    fig.text(0.5, 0.02, "Never both streets green. No left turns, so every movement of a stage is conflict-free; "
                        "no right turn on red. Priority street: longer green.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "signal_rules.png", dpi=140)
    plt.close(fig)
    print("saved diagrams", flush=True)


def copy_existing():
    for name in ("comparison.png", "fairness.png", "priority_experiment.png", "reward_ablation.png", "queue_timeseries.png", "learning_curves.png"):
        src = config.FIGURES / name
        if src.exists():
            shutil.copy(src, OUT / name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--skip-gifs", action="store_true")
    args = p.parse_args()
    ctrl, name = load_controller()
    copy_existing()
    diagrams()
    dashboard_screenshot(ctrl)
    layout_figure()
    priority_figure()
    pressure_figure()
    if not args.skip_gifs:
        gif_simulation(ctrl, name)
        gif_features(ctrl, name)
