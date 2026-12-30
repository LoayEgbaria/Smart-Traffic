"""
Reward-function ablation: train the same agent with different reward functions and compare.
    python ablation.py     # DQN, 4 rewards x 3 seeds x 100k decisions (40 min)
    python ablation.py --algo ppo --timesteps 50000 --seeds 0 1
    python ablation.py --plot-only   # redraw the table / figure from the saved CSV
Reward functions (config.REWARD_MODES):
    queue       -(stopped cars per second)  [the default]
    wait        -(sum of the waiting times of all cars on the approach roads)
    queue_fair  -(stopped cars) - 0.1 * (longest wait on any road)
    throughput  +(cars that crossed the stop line)
Every agent is evaluated with the SAME metric, whatever reward it was trained with:
seconds stopped per vehicle, plus the longest wait any car experienced (fairness) and throughput.
Results: outputs/results/ablation_results.csv, ablation_summary.csv, outputs/figures/reward_ablation.png
(the CSV is saved after every run, so an interrupted ablation continues where it stopped).
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from evaluate import run_episode
from train import train_one
from traffic_env import SumoTrafficEnv

LABELS = {"queue": "queue\n(stopped cars)", "wait": "wait\n(waiting times)",
          "queue_fair": "queue + fairness", "throughput": "throughput"}
COLORS = {"queue": "#1a73e8", "wait": "#f29900", "queue_fair": "#2e9e4f", "throughput": "#b5179e"}


def summarize_and_plot(df):
    per_seed = df.groupby(["reward", "train_seed"]).mean(numeric_only=True).reset_index()
    cols = ["avg_stopped_time_per_vehicle", "max_wait_seen", "vehicles_crossed", "mean_queue"]
    summary = per_seed.groupby("reward")[cols].agg(["mean", "std"]).round(2)
    order = [m for m in config.REWARD_MODES if m in summary.index]
    summary = summary.reindex(order)
    summary.to_csv(config.RESULTS / "ablation_summary.csv")
    print(summary.to_string())

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    panels = [("avg_stopped_time_per_vehicle", "seconds stopped per vehicle\n(lower = better)"),
              ("max_wait_seen", "longest wait of any car (s)\n(lower = fairer)"),
              ("vehicles_crossed", "cars that crossed the junction\n(higher = better)")]
    for ax, (col, title) in zip(axes, panels):
        means = [per_seed[per_seed.reward == m][col].mean() for m in order]
        stds = [per_seed[per_seed.reward == m][col].std() for m in order]
        ax.bar([LABELS[m] for m in order], means, yerr=np.nan_to_num(stds), capsize=4,
               color=[COLORS[m] for m in order])
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelsize=8)
    n_seeds = per_seed.train_seed.nunique()
    fig.suptitle(f"Reward-function ablation ({df.algo.iloc[0].upper()}, {n_seeds} training seeds; error bars = std over seeds)",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(config.FIGURES / "reward_ablation.png", dpi=150)
    plt.close(fig)
    print("saved", config.FIGURES / "reward_ablation.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", default="dqn", choices=["dqn", "ppo", "qlearning", "sarsa"])
    p.add_argument("--timesteps", type=int, default=100_000)
    p.add_argument("--seeds", nargs="+", type=int, default=config.TRAIN_SEEDS)
    p.add_argument("--episodes", type=int, default=config.N_EVAL_SEEDS, help="evaluation episodes per scenario")
    p.add_argument("--modes", nargs="+", default=list(config.REWARD_MODES), choices=list(config.REWARD_MODES))
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--tag", default=None)
    args = p.parse_args()
    config.apply_cli(args.tag)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    csv = config.RESULTS / "ablation_results.csv"
    df = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
    if args.plot_only:
        summarize_and_plot(df)
        return

    env = SumoTrafficEnv() # evaluation env (default reward)
    for mode in args.modes:
        for seed in args.seeds:
            if len(df) and ((df.reward == mode) & (df.train_seed == seed) & (df.algo == args.algo)).any():
                print(f"skip {mode} seed {seed} (already done)")
                continue
            print(f"Training {args.algo.upper()} with reward '{mode}', seed {seed}, {args.timesteps:,} decisions ...", flush=True)
            model = train_one(args.algo, seed, args.timesteps, reward_mode=mode)
            rows = []
            for scenario in config.SCENARIOS:
                for s in range(args.episodes):
                    metrics, _ = run_episode(model, scenario, s, env=env)
                    rows.append({"algo": args.algo, "reward": mode, "train_seed": seed,
                                 "scenario": scenario, "eval_seed": s, **metrics})
            df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
            df.to_csv(csv, index=False)
            print(f"  done: {np.mean([r['avg_stopped_time_per_vehicle'] for r in rows]):.1f} s stopped per vehicle", flush=True)
    env.close()
    summarize_and_plot(df)


if __name__ == "__main__":
    main()
