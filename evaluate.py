"""Compare baselines and trained agents on identical, unseen traffic.

    python evaluate.py                    # all scenarios, N_EVAL_SEEDS episodes each
    python evaluate.py --seeds 3          # quicker
Outputs (outputs/results, outputs/figures): evaluation_results.csv, summary.csv,
comparison.png, queue_timeseries.png, learning_curves.png
"""
import argparse
import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from agents.baselines import all_baselines
from traffic_env import SumoTrafficEnv


def run_episode(controller, scenario, seed, keep_history=False, env=None):
    """Run one full episode; returns (metrics, history)."""
    own_env = env is None
    env = env or SumoTrafficEnv(scenario=scenario)
    env.scenario = scenario
    obs, _ = env.reset(seed=config.EVAL_SEED_OFFSET + seed)
    if hasattr(controller, "reset"):
        controller.reset()
    done = False
    while not done:
        action, _ = controller.predict(obs, deterministic=True)
        obs, _, _, done, info = env.step(int(action))
    metrics, history = info["episode_metrics"], (list(env.history) if keep_history else None)
    if own_env:
        env.close()
    return metrics, history


def load_agents():
    from stable_baselines3 import DQN, PPO
    agents = []
    for algo, cls in (("dqn", DQN), ("ppo", PPO)):
        for path in sorted(glob.glob(str(config.MODELS / f"{algo}_seed*.zip"))):
            seed = int(path.split("seed")[-1].split(".")[0])
            agents.append((algo.upper(), seed, cls.load(path)))
    return agents


def plot_learning_curves():
    fig, ax = plt.subplots(figsize=(8, 4.5))
    found = False
    for algo, color in (("dqn", "#ef8a17"), ("ppo", "#2a6fdb")):
        curves = []
        for path in sorted(glob.glob(str(config.LOGS / f"{algo}_seed*.monitor.csv"))):
            df = pd.read_csv(path, skiprows=1)
            if len(df) > 5:
                curves.append(df["r"].rolling(10, min_periods=1).mean().to_numpy())
        if curves:
            found = True
            n = min(map(len, curves))
            arr = np.array([c[:n] for c in curves])
            x = np.arange(n)
            ax.plot(x, arr.mean(0), color=color, label=f"{algo.upper()} (mean of {len(curves)} seeds)")
            ax.fill_between(x, arr.min(0), arr.max(0), color=color, alpha=0.2)
    if found:
        ax.set_xlabel("training episode")
        ax.set_ylabel("episode return (higher is better)")
        ax.set_title("Learning curves (10-episode moving average)")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(config.FIGURES / "learning_curves.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=config.N_EVAL_SEEDS)
    p.add_argument("--tag", default=None, help="evaluate the models of a tagged training run")
    p.add_argument("--weights", nargs="+", default=None, help="street priorities, e.g. N=3 S=3")
    args = p.parse_args()
    config.apply_cli(args.tag, args.weights)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    config.FIGURES.mkdir(parents=True, exist_ok=True)

    controllers = [(c.name, 0, c) for c in all_baselines()] + load_agents()
    env = SumoTrafficEnv()
    rows, series = [], {}
    for scenario in config.SCENARIOS:
        for name, train_seed, ctrl in controllers:
            for s in range(args.seeds):
                keep = (scenario == "rush" and s == 0 and train_seed == 0)
                m, hist = run_episode(ctrl, scenario, s, keep_history=keep, env=env)
                rows.append({"scenario": scenario, "controller": name, "train_seed": train_seed,
                             "eval_seed": s, **m})
                if keep:
                    series[name] = hist
        print(f"finished scenario: {scenario}", flush=True)
    env.close()

    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS / "evaluation_results.csv", index=False)
    order = [c[0] for c in controllers]
    order = list(dict.fromkeys(order))
    cols = ["avg_stopped_time_per_vehicle", "mean_queue", "max_total_queue",
            "vehicles_crossed", "backlog_at_end"] + [f"avg_stopped_{a}" for a in config.APPROACHES]
    summary = df.groupby(["scenario", "controller"])[cols].mean().round(2)
    summary = summary.reindex(pd.MultiIndex.from_product([list(config.SCENARIOS), order]))
    summary.to_csv(config.RESULTS / "summary.csv")
    print(summary.to_string())

    # --- bar chart: seconds stopped per vehicle (lower is better)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    width = 0.8 / len(order)
    for i, name in enumerate(order):
        means = [df[(df.scenario == sc) & (df.controller == name)]["avg_stopped_time_per_vehicle"].mean()
                 for sc in config.SCENARIOS]
        stds = [df[(df.scenario == sc) & (df.controller == name)]["avg_stopped_time_per_vehicle"].std()
                for sc in config.SCENARIOS]
        ax.bar(np.arange(len(config.SCENARIOS)) + i * width, means, width, yerr=np.nan_to_num(stds),
               capsize=3, label=name)
    ax.set_xticks(np.arange(len(config.SCENARIOS)) + width * (len(order) - 1) / 2)
    ax.set_xticklabels(list(config.SCENARIOS))
    ax.set_ylabel("seconds stopped per vehicle (lower is better)")
    ax.set_title("Controller comparison on unseen traffic (mean +/- std over episodes)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "comparison.png", dpi=150)
    plt.close(fig)

    # --- queue time series for one rush-hour episode
    if series:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for name, hist in series.items():
            t = [h[0] for h in hist]
            ax.plot(t, [sum(h[1:5]) for h in hist], lw=1.4, label=name)
        ax.set_xlabel("simulation time (s)")
        ax.set_ylabel("total stopped cars")
        ax.set_title("Rush-hour episode: stopped cars over time (same traffic for all)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(config.FIGURES / "queue_timeseries.png", dpi=150)
        plt.close(fig)

    plot_learning_curves()
    print("saved results to", config.RESULTS, "and figures to", config.FIGURES)


if __name__ == "__main__":
    main()
