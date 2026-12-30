"""
loay egbaria 


Train DQN, PPO, Q-learning and SARSA agents on the SUMO intersection.

    python train.py # DQN + PPO + Q-learning + SARSA, all TRAIN_SEEDS
    python train.py --algo qlearning sarsa   # only the tabular agents
    python train.py --algo dqn --reward wait --tag reward_wait   # another reward function
    python train.py --algo ppo --seeds 0 --timesteps 20000
    python train.py --tuned                  # use hyper-parameters found by tune.py
    python train.py --tag priority --weights N=3 S=3    # street priority (own sub-folder)

Models -> outputs/models/<algo>_seed<seed>.zip (.npz for Q-learning / SARSA), learning logs -> outputs/logs/
Training uses random demand (different traffic every episode) so the agent generalises.
"""
import argparse
import json

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.monitor import Monitor

import config
from agents.tabular import TabularAgent
from traffic_env import SumoTrafficEnv

ALGOS = {"dqn": DQN, "ppo": PPO}
TABULAR = ("qlearning", "sarsa")
HPARAMS = {
    "dqn": dict(learning_rate=5e-4, gamma=0.99, buffer_size=100_000, learning_starts=2_000,
                batch_size=64, train_freq=4, target_update_interval=1_000,
                exploration_fraction=0.3, exploration_final_eps=0.05),
    "ppo": dict(learning_rate=3e-4, gamma=0.99, n_steps=1024, batch_size=128, ent_coef=0.01),
}


def train_one(algo, seed, timesteps, hparams=None, log_name=None, verbose=0, reward_mode=None):
    env = SumoTrafficEnv(scenario=None, reward_mode=reward_mode)
    if log_name:
        env = Monitor(env, filename=str(config.LOGS / log_name))
    if algo in TABULAR:
        agent = TabularAgent(algo, seed=seed, **(hparams or {}))
        agent.learn(env, timesteps)
        env.close()
        return agent
    model = ALGOS[algo]("MlpPolicy", env, seed=seed, verbose=verbose, **(hparams or HPARAMS[algo]))
    model.learn(total_timesteps=timesteps)
    env.close()
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", nargs="+", default=["dqn", "ppo", "qlearning", "sarsa"],
                   choices=list(ALGOS) + list(TABULAR))
    p.add_argument("--reward", default=None, choices=list(config.REWARD_MODES),
                   help="reward function (default: config.REWARD_MODE)")
    p.add_argument("--seeds", nargs="+", type=int, default=config.TRAIN_SEEDS)
    p.add_argument("--timesteps", type=int, default=config.TOTAL_TIMESTEPS)
    p.add_argument("--tuned", action="store_true", help="use outputs/results/best_<algo>_params.json")
    p.add_argument("--tag", default=None, help="keep this run in its own sub-folder (e.g. priority)")
    p.add_argument("--weights", nargs="+", default=None, help="street priorities, e.g. N=3 S=3")
    p.add_argument("--vph", nargs="+", default=None, help="vehicles/hour per road, e.g. N=500")
    args = p.parse_args()

    config.apply_cli(args.tag, args.weights, args.vph)
    config.MODELS.mkdir(parents=True, exist_ok=True)
    config.LOGS.mkdir(parents=True, exist_ok=True)
    if args.tag or args.weights:
        config.save_weights()                  # evaluate / visualize read it back via --tag
        print("street weights:", config.STREET_WEIGHT)
    for algo in args.algo:
        hp = HPARAMS.get(algo)
        if args.tuned:
            with open(config.RESULTS / f"best_{algo}_params.json") as f:
                hp = {**(hp or {}), **json.load(f)}
        for seed in args.seeds:
            print(f"Training {algo.upper()} seed={seed} for {args.timesteps:,} decisions ...", flush=True)
            model = train_one(algo, seed, args.timesteps, hp, log_name=f"{algo}_seed{seed}",
                              reward_mode=args.reward)
            model.save(str(config.MODELS / f"{algo}_seed{seed}"))
            ext = "npz" if algo in TABULAR else "zip"
            print(f"  saved {config.MODELS / f'{algo}_seed{seed}.{ext}'}", flush=True)


if __name__ == "__main__":
    main()
