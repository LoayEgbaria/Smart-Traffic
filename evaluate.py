"""
loay egb


Compare baselines and trained agents on identical, unseen traffic.

    python evaluate.py    # all scenarios, N_EVAL_SEEDS episodes each
    python evaluate.py --seeds 3          # quicker
Outputs (outputs/results, outputs/figures): evaluation_results.csv, summary.csv, statistics.csv,
paired_tests.csv, comparison.png, fairness.png, queue_timeseries.png, learning_curves.png

Metrics: average seconds stopped per vehicle, 95th percentile (P95) of the seconds stopped by a vehicle,
longest wait, throughput, and the share of cars that were stopped for more than 60 s in total.
Statistics: each "episode" is one (scenario, evaluation seed). Every controller drives the SAME traffic in an
episode, so controllers are compared with PAIRED differences. For the learning agents the 3 training seeds are
averaged inside an episode .
"""
import argparse
import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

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
    from agents.tabular import NAMES, TabularAgent
    agents = []
    for algo in ("qlearning", "sarsa"):
        for path in sorted(glob.glob(str(config.MODELS / f"{algo}_seed*.npz"))):
            seed = int(path.split("seed")[-1].split(".")[0])
            agents.append((NAMES[algo], seed, TabularAgent.load(path)))
    for algo, cls in (("dqn", DQN), ("ppo", PPO)):
        for path in sorted(glob.glob(str(config.MODELS / f"{algo}_seed*.zip"))):
            seed = int(path.split("seed")[-1].split(".")[0])
            agents.append((algo.upper(), seed, cls.load(path)))
    return agents


def plot_learning_curves():
    fig, ax = plt.subplots(figsize=(8, 4.5))
    found = False
    for algo, color in (("dqn", "#ef8a17"), ("ppo", "#2a6fdb"), ("qlearning", "#2e9e4f"), ("sarsa", "#b5179e")):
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
            ax.plot(x, arr.mean(0), color=color, label=f"{algo.upper() if len(algo) < 5 else algo} (mean of {len(curves)} seeds)")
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


METRICS = {"avg_stopped_time_per_vehicle": "average wait (s)", "p95_wait": "P95 wait (s)",
           "max_wait_seen": "longest wait (s)", "throughput_per_hour": "throughput (cars/h)",
           "share_wait_over_60s": "cars stopped > 60 s (share)"}


def ci95(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return 0.0
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def episode_table(df, metric):
    """rows = (scenario, eval_seed) episode, columns = controller (training seeds averaged)."""
    return df.groupby(["scenario", "eval_seed", "controller"])[metric].mean().unstack("controller")


def statistics_tables(df, order):
    """Mean, std and 95% confidence interval of every metric for every controller (+ overall)."""
    rows = []
    for metric in METRICS:
        ep = episode_table(df, metric)
        overall = ep.groupby("eval_seed").mean() # average of the 3 scenarios, per traffic seed
        for name in order:
            for sc, table in [(s, ep.loc[s]) for s in config.SCENARIOS] + [("overall", overall)]:
                x = table[name].to_numpy()
                rows.append({"metric": metric, "scenario": sc, "controller": name, "n_episodes": len(x),
                             "mean": x.mean(), "std": x.std(ddof=1), "ci95": ci95(x)})
    return pd.DataFrame(rows)


def paired_tests(df, order, ref="DQN"):
    """Paired comparison of the reference agent with every other controller (average wait and P95)."""
    rows = []
    for metric in ("avg_stopped_time_per_vehicle", "p95_wait"):
        ep = episode_table(df, metric)
        overall = ep.groupby("eval_seed").mean()
        for name in order:
            if name == ref:
                continue
            for sc, table in [(s, ep.loc[s]) for s in config.SCENARIOS] + [("overall", overall)]:
                d = (table[ref] - table[name]).to_numpy()           # negative = reference is better
                t, p = stats.ttest_rel(table[ref], table[name])
                try:
                    pw = stats.wilcoxon(d).pvalue
                except ValueError:
                    pw = np.nan
                rows.append({"metric": metric, "scenario": sc, "reference": ref, "versus": name,
                             "n_episodes": len(d), "mean_difference": d.mean(), "ci95": ci95(d),
                             "p_ttest": p, "p_wilcoxon": pw, f"{ref}_better_in_share": float(np.mean(d < 0))})
    return pd.DataFrame(rows)













########################################################################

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
    order = list(dict.fromkeys(c[0] for c in controllers))
    cols = list(METRICS) + ["median_wait", "mean_queue", "max_total_queue", "backlog_at_end"] \
        + [f"avg_stopped_{a}" for a in config.APPROACHES]
    summary = df.groupby(["scenario", "controller"])[cols].mean().round(2)
    summary = summary.reindex(pd.MultiIndex.from_product([list(config.SCENARIOS), order]))
    summary.to_csv(config.RESULTS / "summary.csv")
    print(summary[list(METRICS)].to_string())

    st = statistics_tables(df, order)
    st.to_csv(config.RESULTS / "statistics.csv", index=False)
    pt = paired_tests(df, order)
    pt.to_csv(config.RESULTS / "paired_tests.csv", index=False)
    print("\nOVERALL (mean +/- 95% CI over", args.seeds, "traffic seeds)")
    for metric in METRICS:
        sub = st[(st.metric == metric) & (st.scenario == "overall")].set_index("controller").loc[order]
        print(f"  {METRICS[metric]:28s}", "  ".join(f"{n}: {r['mean']:.2f}+/-{r['ci95']:.2f}" for n, r in sub.iterrows()))
    print("\nPAIRED TESTS (DQN minus other; negative = DQN better), overall average wait:")
    print(pt[(pt.metric == "avg_stopped_time_per_vehicle") & (pt.scenario == "overall")].round(3).to_string(index=False))

    # --- bar chart: seconds stopped per vehicle (lower is better), error bars = 95% CI
    fig, ax = plt.subplots(figsize=(10, 4.8))
    width = 0.8 / len(order)
    for i, name in enumerate(order):
        sub = st[(st.metric == "avg_stopped_time_per_vehicle") & (st.controller == name)].set_index("scenario")
        ax.bar(np.arange(len(config.SCENARIOS)) + i * width, [sub.loc[sc, "mean"] for sc in config.SCENARIOS], width,
               yerr=[sub.loc[sc, "ci95"] for sc in config.SCENARIOS], capsize=3, label=name)
    ax.set_xticks(np.arange(len(config.SCENARIOS)) + width * (len(order) - 1) / 2)
    ax.set_xticklabels(list(config.SCENARIOS))
    ax.set_ylabel("seconds stopped per vehicle (lower is better)")
    ax.set_title(f"Controller comparison on unseen traffic (mean and 95% CI, {args.seeds} episodes per scenario)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "comparison.png", dpi=150)
    plt.close(fig)

    # --- fairness: P95 wait and share of cars stopped more than 60 s (overall = mean of the scenarios)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, metric, title in ((axes[0], "p95_wait", "95th percentile of the seconds a car is stopped\n(lower = fairer)"),
                              (axes[1], "share_wait_over_60s", "share of cars stopped for more than 60 s\n(lower = fairer)")):
        sub = st[(st.metric == metric) & (st.scenario == "overall")].set_index("controller").loc[order]
        scale = 100 if metric.startswith("share") else 1
        ax.bar(order, sub["mean"] * scale, yerr=sub["ci95"] * scale, capsize=3,
               color=["#6b7aa8" if n in ("Fixed-time", "Actuated", "Max-pressure") else "#ef8a17" for n in order])
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("%" if scale == 100 else "seconds")
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Fairness (blue = rules, orange = learning; error bars = 95% CI)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(config.FIGURES / "fairness.png", dpi=150)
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
