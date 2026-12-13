"""Rule-based (non-RL) signal controllers. They only use the observation vector.

Same interface as Stable-Baselines3 models: predict(obs, deterministic) -> (action, None).
The environment enforces MIN_GREEN / MAX_GREEN, so a controller only *requests* a switch.
All controllers respect config.STREET_WEIGHT: queues and waits on a high-priority street
count more, so that street gets more green.
"""
import config


def _decode(obs):
    w = config.STREET_WEIGHT
    q = [float(obs[i]) * config.MAX_QUEUE * w[a] for i, a in enumerate(config.APPROACHES)]
    wait = [float(obs[4 + i]) * config.MAX_WAIT * w[a] for i, a in enumerate(config.APPROACHES)]
    stage = 0 if obs[12] < 0.5 else 1                          # 0 = NS green, 1 = EW green
    elapsed = float(obs[13]) * config.MAX_GREEN
    ns, ew = q[0] + q[1], q[2] + q[3]
    cur, oth = (ns, ew) if stage == 0 else (ew, ns)
    w_cur, w_oth = ((max(wait[0], wait[1]), max(wait[2], wait[3])) if stage == 0
                    else (max(wait[2], wait[3]), max(wait[0], wait[1])))
    return cur, oth, w_cur, w_oth, elapsed, stage


class FixedTimeController:
    """Classic pre-timed signal. Green time is split in proportion to the square root of the street weights
    (equal weights -> every stage gets `green_seconds`)."""
    name = "Fixed-time"

    def __init__(self, green_seconds=30):
        self.green_seconds = green_seconds

    def reset(self):
        pass

    def predict(self, obs, deterministic=True):
        *_, elapsed, stage = _decode(obs)
        w = config.STREET_WEIGHT
        ns, ew = (w["N"] + w["S"]) / 2, (w["W"] + w["E"]) / 2
        ns, ew = ns ** 0.5, ew ** 0.5               # square root keeps the split moderate
        share = (ns if stage == 0 else ew) / (ns + ew) * 2
        green = min(config.MAX_GREEN, max(config.MIN_GREEN, self.green_seconds * share))
        return (1 if elapsed >= green else 0), None


class ActuatedController:
    """Queue-actuated: end the green when its queue is empty (gap-out) or the
    other side has waited much longer."""
    name = "Actuated"

    def reset(self):
        pass

    def predict(self, obs, deterministic=True):
        cur, oth, w_cur, w_oth, *_ = _decode(obs)
        switch = (cur <= 1 and oth >= 2) or (oth >= 1.5 * cur + 3) or (w_oth > 75)
        return int(switch), None


class MaxPressureController:
    """Gives green to the stage with the larger (weighted) queue, with a margin."""
    name = "Max-pressure"

    def reset(self):
        pass

    def predict(self, obs, deterministic=True):
        cur, oth, *_ = _decode(obs)
        return int(oth > cur + 2), None


def all_baselines():
    return [FixedTimeController(), ActuatedController(), MaxPressureController()]
