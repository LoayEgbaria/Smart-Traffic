"""
loay egbaria


Console-only run (with no windows): prints the full narrated event timeline.

    python run_simulation.py --controller ppo --scenario rush --seed 3
    python run_simulation.py --controller fixed --events-csv outputs/results/events.csv
"""
import argparse
import csv

import config
from agents.baselines import ActuatedController, FixedTimeController, MaxPressureController
from traffic_env import SumoTrafficEnv

p = argparse.ArgumentParser()
p.add_argument("--controller", default="ppo", choices=["dqn", "ppo", "qlearning", "sarsa", "fixed", "actuated", "pressure"])
p.add_argument("--model", default=None)
p.add_argument("--scenario", default="balanced", choices=list(config.SCENARIOS))
p.add_argument("--seed", type=int, default=0)
p.add_argument("--priority", type=float, default=None, help="street priority: -1 = side street, 0 = equal, +1 = highway (default {})".format(config.DEFAULT_PRIORITY))
p.add_argument("--duration", type=int, default=None, help="episode length in simulated seconds")
p.add_argument("--demand-scale", type=float, default=1.0, help="traffic pressure: 1 = normal, 2 = double")
p.add_argument("--vph", nargs="+", default=None, help="vehicles/hour per road, e.g. N=600 E=200")
p.add_argument("--weights", nargs="+", default=None, help="street priorities, e.g. N=3 S=3")
p.add_argument("--tag", default=None, help="use the models of a tagged training run")
p.add_argument("--events-csv", default=None, help="optionally save all events to a CSV file")
args = p.parse_args()
config.apply_cli(args.tag, args.weights, args.vph, args.duration)

if args.controller in ("qlearning", "sarsa"):
    from agents.tabular import TabularAgent
    controller = TabularAgent.load(args.model or str(config.MODELS / f"{args.controller}_seed0.npz"))
elif args.controller in ("dqn", "ppo"):
    from stable_baselines3 import DQN, PPO
    controller = {"dqn": DQN, "ppo": PPO}[args.controller].load(
        args.model or str(config.MODELS / f"{args.controller}_seed0.zip"))
else:
    controller = {"fixed": FixedTimeController, "actuated": ActuatedController,
                  "pressure": MaxPressureController}[args.controller]()

env = SumoTrafficEnv(scenario=args.scenario, demand_scale=args.demand_scale, priority_level=args.priority)
env.on_event = lambda ev: print(f"t={ev['t']:4d}s  [{ev['kind']:8s}] {ev['text']}")
obs, _ = env.reset(seed=config.EVAL_SEED_OFFSET + args.seed)
done = False
while not done:
    action, _ = controller.predict(obs, deterministic=True)
    obs, _, _, done, info = env.step(int(action))
print("\nMetrics:", {k: round(v, 2) for k, v in info["episode_metrics"].items()})
if args.events_csv:
    with open(args.events_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["t", "kind", "text"])
        w.writeheader()
        w.writerows(env.events)
    print("saved", args.events_csv)
env.close()
