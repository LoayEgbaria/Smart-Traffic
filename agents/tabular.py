"""
loay egbaria

Tabular Q-learning and SARSA agents.

The 14-number observation of the environment is reduced to a small discrete state:
    * stopped cars on the N/S stage      (5 buckets)
    * stopped cars on the W/E stage      (5 buckets)
    * current stage                      (2 values)
    * elapsed green time                 (4 buckets)
    * longest wait of the red stage      (3 buckets)
-> 600 states x 2 actions. Both agents learn a Q-table with epsilon-greedy exploration:

    Q-learning (off-policy):  Q(s,a) += alpha * (r + gamma * max_a' Q(s',a')  - Q(s,a))
    SARSA      (on-policy):   Q(s,a) += alpha * (r + gamma * Q(s',a')         - Q(s,a))   a' = action actually taken

The agent has the same interface as the Stable-Baselines3 models and the rule-based
controllers: predict(obs, deterministic) -> (action, None).
"""
import numpy as np

import config

DIMS = (len(config.QUEUE_BINS) + 1, len(config.QUEUE_BINS) + 1, 2,
        len(config.GREEN_BINS) + 1, len(config.WAIT_BINS) + 1)
N_STATES = int(np.prod(DIMS))
NAMES = {"qlearning": "Q-learning", "sarsa": "SARSA"}


def _bucket(value, bins):
    return int(np.searchsorted(bins, round(float(value), 3), side="right"))


def discretize(obs):
    """14 observation numbers -> one integer state in [0, N_STATES)."""
    q = [float(x) * config.MAX_QUEUE for x in obs[0:4]]
    wait = [float(x) * config.MAX_WAIT for x in obs[4:8]]
    stage = 0 if obs[12] < 0.5 else 1
    elapsed = float(obs[13]) * config.MAX_GREEN
    red_wait = max(wait[2], wait[3]) if stage == 0 else max(wait[0], wait[1])
    idx = (_bucket(q[0] + q[1], config.QUEUE_BINS), _bucket(q[2] + q[3], config.QUEUE_BINS), stage,
           _bucket(elapsed, config.GREEN_BINS), _bucket(red_wait, config.WAIT_BINS))
    return int(np.ravel_multi_index(idx, DIMS))



######################################
class TabularAgent:
    def __init__(self, kind="qlearning", seed=0, **hparams):
        if kind not in NAMES:
            raise ValueError("kind must be 'qlearning' or 'sarsa'")
        self.kind, self.seed = kind, seed
        self.hp = {**config.TABULAR, **hparams}
        self.q = np.zeros((N_STATES, 2))
        self.rng = np.random.default_rng(seed)

    @property
    def name(self):
        return NAMES[self.kind]

    # --------------------------------------------------------------- acting
    def predict(self, obs, deterministic=True):
        """Greedy action (ties go to 'keep green')."""
        return int(np.argmax(self.q[discretize(obs)])), None

    def _epsilon_greedy(self, s, eps):
        if self.rng.random() < eps:
            return int(self.rng.integers(2))
        return int(np.argmax(self.q[s]))

    # ------------------------------------------------------------- learning
    def learn(self, env, timesteps):
        hp = self.hp
        obs, _ = env.reset(seed=self.seed)
        s, a = discretize(obs), None
        decay_steps = max(1, int(hp["eps_fraction"] * timesteps))
        for t in range(timesteps):
            eps = max(hp["eps_end"], hp["eps_start"] - (hp["eps_start"] - hp["eps_end"]) * t / decay_steps)
            if a is None:
                a = self._epsilon_greedy(s, eps)
            obs2, r, terminated, truncated, _ = env.step(a)
            s2 = discretize(obs2)
            a2 = None
            if self.kind == "qlearning":
                bootstrap = np.max(self.q[s2])
            else:
                a2 = self._epsilon_greedy(s2, eps)
                bootstrap = self.q[s2, a2]
            target = r + hp["gamma"] * (0.0 if terminated else bootstrap)   # a time limit is not a terminal state
            self.q[s, a] += hp["alpha"] * (target - self.q[s, a])
            if terminated or truncated:
                obs, _ = env.reset()
                s, a = discretize(obs), None
            else:
                s, a = s2, a2
        return self

    # ------------------------------------------------------------ save/load
    def save(self, path):
        np.savez(path, q=self.q, kind=self.kind, seed=self.seed)

    @classmethod
    def load(cls, path):
        path = str(path)
        if not path.endswith(".npz"):
            path += ".npz"
        data = np.load(path)
        agent = cls(str(data["kind"]), int(data["seed"]))
        agent.q = data["q"]
        return agent
