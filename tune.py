"""
loay egb

Hyper-parameter search with Optuna.

    python tune.py --algo ppo --trials 12
    python tune.py --algo dqn --trials 12 --timesteps 30000
Saves the best parameters to outputs/results/best_<algo>_params.json; then train with
`python train.py --algo <algo> --tuned`.
"""
import argparse
import json

import optuna

import config
from evaluate import run_episode
from train import train_one

p = argparse.ArgumentParser()
p.add_argument("--algo", default="ppo", choices=["dqn", "ppo", "qlearning", "sarsa"])
p.add_argument("--trials", type=int, default=12)
p.add_argument("--timesteps", type=int, default=30_000)
p.add_argument("--tag", default=None)
p.add_argument("--weights", nargs="+", default=None)
args = p.parse_args()
config.apply_cli(args.tag, args.weights)

TUNE_SEEDS = [config.EVAL_SEED_OFFSET + 5000 + i for i in range(4)]   # never used for final evaluation



###########################################
def suggest(trial):
    if args.algo in ("qlearning", "sarsa"):
        return dict(alpha=trial.suggest_float("alpha", 0.02, 0.5, log=True),
                    gamma=trial.suggest_float("gamma", 0.9, 0.999),
                    eps_start=1.0, eps_end=trial.suggest_float("eps_end", 0.01, 0.15),
                    eps_fraction=trial.suggest_float("eps_fraction", 0.1, 0.6))
    if args.algo == "ppo":
        return dict(learning_rate=trial.suggest_float("learning_rate", 1e-4, 2e-3, log=True),
                    gamma=trial.suggest_float("gamma", 0.9, 0.999),
                    n_steps=trial.suggest_categorical("n_steps", [512, 1024, 2048]),
                    batch_size=trial.suggest_categorical("batch_size", [64, 128, 256]),
                    ent_coef=trial.suggest_float("ent_coef", 1e-4, 0.05, log=True))
    return dict(learning_rate=trial.suggest_float("learning_rate", 1e-4, 2e-3, log=True),
                gamma=trial.suggest_float("gamma", 0.9, 0.999),
                buffer_size=100_000, learning_starts=2_000,
                batch_size=trial.suggest_categorical("batch_size", [32, 64, 128]),
                train_freq=4,
                target_update_interval=trial.suggest_categorical("target_update_interval", [500, 1000, 2000]),
                exploration_fraction=trial.suggest_float("exploration_fraction", 0.1, 0.5),
                exploration_final_eps=0.05)


def objective(trial):
    model = train_one(args.algo, seed=0, timesteps=args.timesteps, hparams=suggest(trial))
    scores = [run_episode(model, "balanced", s)[0]["avg_stopped_time_per_vehicle"] for s in TUNE_SEEDS]
    return sum(scores) / len(scores)          # seconds stopped per vehicle: lower is better


optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
study.optimize(objective, n_trials=args.trials, show_progress_bar=True)
config.RESULTS.mkdir(parents=True, exist_ok=True)
out = config.RESULTS / f"best_{args.algo}_params.json"
out.write_text(json.dumps(study.best_params, indent=2))
print("best value (s stopped / vehicle):", round(study.best_value, 2))
print("best params:", study.best_params, "->", out)
