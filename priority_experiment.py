"""
Priority experiment: how do the controllers react when the street priority changes?
    python priority_experiment.py  # 5 slider positions x 3 scenarios x 15 episodes
    python priority_experiment.py --episodes 5
The priority slider (-1 = side street ... 0 = equal ... +1 = highway) is a RULE LAYER inside the environment: it
changes how long the priority street may keep the green and how soon the other street must hand it over. It
is applied in exactly the same way to every controller, and the agents never see the slider. The DQN agents were
trained only with the default setting (+0.5), so this experiment also shows how well they cope with
priorities they never trained with.
Outputs: outputs/results/priority_experiment.csv, priority_summary.csv, outputs/figures/priority_experiment.png
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np


import pandas as pd

import config
from agents.baselines import ActuatedController, FixedTimeController, MaxPressureController
from evaluate import load_agents, run_episode
from traffic_env import SumoTrafficEnv

LEVELS = [-1.0, -0.5, 0.0, 0.5, 1.0]
NAMES = {-1.0: "side street\n(-1)", -0.5: "-0.5", 0.0: "equal\n(0)", 0.5: "highway 50%\n(+0.5, default)", 1.0: "highway\n(+1)"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=15)
    args = p.parse_args()
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    controllers = [(c.name, 0, c) for c in (FixedTimeController(), ActuatedController(), MaxPressureController())]
    controllers += [a for a in load_agents() if a[0] == "DQN"]
    rows = []
    for level in LEVELS:
        env = SumoTrafficEnv(priority_level=level)
        for scenario in config.SCENARIOS:
            for name, seed, ctrl in controllers:
                for s in range(args.episodes):
                    m, _ = run_episode(ctrl, scenario, s, env=env)
                    rows.append({"priority": level, "scenario": scenario, "controller": name, "train_seed": seed,
                                 "eval_seed": s,
                                 "highway_wait": (m["avg_stopped_W"] + m["avg_stopped_E"]) / 2,
                                 "side_wait": (m["avg_stopped_N"] + m["avg_stopped_S"]) / 2, **m})
        env.close()
        print("finished priority level", level, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS / "priority_experiment.csv", index=False)
    cols = ["highway_wait", "side_wait", "avg_stopped_time_per_vehicle", "p95_wait", "throughput_per_hour"]
    per_ep = df.groupby(["priority", "controller", "scenario", "eval_seed"])[cols].mean().reset_index()
    summary = per_ep.groupby(["priority", "controller"])[cols].mean().round(2)
    summary.to_csv(config.RESULTS / "priority_summary.csv")
    print(summary.to_string())

    order = ["Fixed-time", "Actuated", "Max-pressure", "DQN"]
    colors = {"Fixed-time": "#6b7aa8", "Actuated": "#1f77b4", "Max-pressure": "#2e9e4f", "DQN": "#ef8a17"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, col, title in zip(axes, ["highway_wait", "side_wait", "p95_wait"],
                              ["highway: seconds stopped per car", "side street: seconds stopped per car",
                               "all cars: 95th percentile wait (s)"]):
        for name in order:
            y = [summary.loc[(lv, name), col] for lv in LEVELS]
            ax.plot(range(len(LEVELS)), y, marker="o", lw=2, color=colors[name], label=name)
        ax.set_xticks(range(len(LEVELS)))
        ax.set_xticklabels([NAMES[lv] for lv in LEVELS], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("priority slider")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("The same traffic, different street priorities (all scenarios averaged; DQN trained only at +0.5)",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(config.FIGURES / "priority_experiment.png", dpi=150)
    plt.close(fig)
    print("saved", config.FIGURES / "priority_experiment.png")


if __name__ == "__main__":
    main()
