"""
loay egbaria


Live simulation: SUMO-GUI shows the real vehicles and traffic lights, and a dashboard
narrates what happens (cars stop -> decision -> light turns green -> cars pass).

    python visualize.py --controller dqn # trained agent
    python visualize.py --controller fixed --scenario rush
    python visualize.py --controller dqn --fast     # no artificial delays
    python visualize.py --controller dqn --demand-scale 1.5 --vph N=600 E=200
    python visualize.py --controller dqn --tag priority     # agent trained with street priorities
    python visualize.py --controller dqn --no-gui    # headless, saves the dashboard as a PNG

Live controls in the dashboard window: the "Pressure" slider scales the traffic, and the
"+1 cars" buttons insert cars on a road.
Vehicle colours in SUMO-GUI:  red = stopped, orange = slow/starting, green = moving,
blue = already passed the junction (use --natural-colors for realistic car colours).
"""
import argparse
import sys
import time

import config
from agents.baselines import ActuatedController, FixedTimeController, MaxPressureController

parser = argparse.ArgumentParser()
parser.add_argument("--controller", default="dqn", choices=["dqn", "ppo", "qlearning", "sarsa", "fixed", "actuated", "pressure"])
parser.add_argument("--model", default=None, help="path to a trained .zip (default: <models>/<algo>_seed0.zip)")
parser.add_argument("--scenario", default="rush", choices=list(config.SCENARIOS))
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--speed", type=float, default=3.0,
                    help="simulated seconds per real second (0 = as fast as possible)")
parser.add_argument("--pause", type=float, default=0.8, help="real seconds to freeze on decisions / green starts")
parser.add_argument("--fast", action="store_true", help="no delays at all (speed 0, pause 0)")
parser.add_argument("--priority", type=float, default=None, help="street priority: -1 = side street, 0 = equal, +1 = highway (default {})".format(config.DEFAULT_PRIORITY))
parser.add_argument("--duration", type=int, default=None, help="episode length in simulated seconds (default 1800)")
parser.add_argument("--test-restart-at", type=int, default=None, help=argparse.SUPPRESS)
parser.add_argument("--demand-scale", type=float, default=1.0, help="traffic pressure: 1 = normal, 2 = double")
parser.add_argument("--vph", nargs="+", default=None, help="vehicles/hour per road, e.g. N=600 E=200")
parser.add_argument("--weights", nargs="+", default=None, help="street priorities, e.g. N=3 S=3")
parser.add_argument("--tag", default=None, help="use the models of a tagged training run")
parser.add_argument("--natural-colors", action="store_true", help="realistic car colours instead of status colours")
parser.add_argument("--dash-every", type=int, default=None, help="redraw the dashboard every N simulated seconds")
parser.add_argument("--no-gui", action="store_true", help="no SUMO window; save the dashboard to a PNG")
parser.add_argument("--no-dashboard", action="store_true")
args = parser.parse_args()

import matplotlib
if args.no_gui or args.no_dashboard:
    matplotlib.use("Agg")

config.apply_cli(args.tag, args.weights, args.vph, args.duration)
if args.fast:
    args.speed, args.pause = 0.0, 0.0

from traffic_env import SumoTrafficEnv
from traffic_env.dashboard import LiveDashboard

_PALETTE = [(200, 40, 40), (40, 90, 200), (30, 30, 30), (230, 230, 230), (120, 120, 130),
            (30, 140, 90), (230, 140, 30), (140, 60, 160)]


def load_controller():
    if args.controller in ("qlearning", "sarsa"):
        from agents.tabular import NAMES, TabularAgent
        path = args.model or str(config.MODELS / f"{args.controller}_seed0.npz")
        try:
            return TabularAgent.load(path), NAMES[args.controller]
        except FileNotFoundError:
            sys.exit(f"No trained model at {path}. Run `python train.py --algo {args.controller}` first.")
    if args.controller in ("dqn", "ppo"):
        from stable_baselines3 import DQN, PPO
        path = args.model or str(config.MODELS / f"{args.controller}_seed0.zip")
        try:
            model = {"dqn": DQN, "ppo": PPO}[args.controller].load(path)
        except FileNotFoundError:
            sys.exit(f"No trained model at {path}. Run `python train.py` first.")
        return model, args.controller.upper()
    ctrl = {"fixed": FixedTimeController, "actuated": ActuatedController,
            "pressure": MaxPressureController}[args.controller]()
    return ctrl, ctrl.name


def colour_vehicles(env, painted):
    """Status colours (stopped / slow / moving / passed) or, with --natural-colors,
    one realistic colour per vehicle."""
    veh = env.api.vehicle
    for vid in veh.getIDList():
        if args.natural_colors:
            if vid not in painted:
                painted.add(vid)
                veh.setColor(vid, (*_PALETTE[hash(vid) % len(_PALETTE)], 255))
            continue
        road = veh.getRoadID(vid)
        speed = veh.getSpeed(vid)
        if road.startswith(":") or road.startswith("C2"):
            colour = (40, 110, 230, 255)        # passed the stop line
        elif speed < 0.1:
            colour = (220, 40, 40, 255)         # stopped at red / in queue
        elif speed < 5.0:
            colour = (255, 150, 0, 255)         # slow, queue discharging
        else:
            colour = (40, 180, 60, 255)         # driving normally
        veh.setColor(vid, colour)














#########################################################################3
def main():
    controller, name = load_controller()
    use_gui = not args.no_gui
    env = SumoTrafficEnv(scenario=args.scenario, use_gui=use_gui, demand_scale=args.demand_scale,
                         priority_level=args.priority)
    every = args.dash_every or (10 if args.fast else 2)
    dash = None if args.no_dashboard else LiveDashboard(f"{name} controller | {args.scenario} traffic",
                                                       every=every, show=use_gui)
    painted = set()

    def on_tick(e):
        if use_gui:
            colour_vehicles(e, painted)
            if args.speed > 0:
                time.sleep(1.0 / args.speed)
        if dash:
            dash(e)
        if args.test_restart_at is not None and e.time == args.test_restart_at and dash:
            dash.restart_requested = True # simulates pressing the RESTART button

    def on_event(ev):
        print(f"t={ev['t']:4d}s  [{ev['kind']:8s}] {ev['text']}", flush=True)
        if use_gui and args.pause > 0 and ev["kind"] in ("decision", "green"):
            time.sleep(args.pause)

    env.on_tick, env.on_event = on_tick, on_event

    def start_episode():
        obs, _ = env.reset(seed=config.EVAL_SEED_OFFSET + args.seed)
        if use_gui:
            try:
                env.api.gui.setSchema("View #0", "real world")     # realistic vehicle shapes
            except Exception:
                pass
        painted.clear()
        if dash:
            dash.bind(env)
        if hasattr(controller, "reset"):
            controller.reset()
        return obs

    obs = start_episode()
    try:
        while True:
            done = False
            while not done and not (dash and dash.restart_requested):
                action, _ = controller.predict(obs, deterministic=True)
                obs, _, _, done, info = env.step(int(action))
            if dash and dash.restart_requested:
                print("\n--- RESTART: everything starts from the beginning ---\n", flush=True)
                args.test_restart_at = None
                obs = start_episode()
                continue
            print("\nEpisode metrics:")
            for k, v in info["episode_metrics"].items():
                print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")
            if not dash:
                break
            dash.draw(env)
            if not use_gui:
                config.FIGURES.mkdir(parents=True, exist_ok=True)
                out = config.FIGURES / f"live_dashboard_{args.controller}_{args.scenario}.png"
                dash.save(out)
                print("saved", out)
                break
            import matplotlib.pyplot as plt
            print("Episode finished. Press RESTART to run again, or close the dashboard window to exit.")
            while plt.fignum_exists(dash.fig.number) and not dash.restart_requested:
                plt.pause(0.1)
            if not dash.restart_requested:
                break
            print("\n--- RESTART: everything starts from the beginning ---\n", flush=True)
            obs = start_episode()
    except KeyboardInterrupt:
        print("Stopped by user.")
    except Exception as exc: # like if the SUMO window or the dashboard was closed
        text = str(exc).lower()
        if not any(w in text for w in ("connection", "closed", "invalid command", "figure")):
            raise
        print("A window was closed.")
    finally:
        env.close()













if __name__ == "__main__":
    main()
