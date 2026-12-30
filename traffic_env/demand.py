"""Vehicle demand: vehicle types, routes, and the seeded list of arrivals.

Arrivals are drawn with NumPy from a seed, so every controller evaluated with the
same seed faces exactly the same vehicles (common random numbers). The environment
inserts them one by one through TraCI/libsumo, which also lets you change the traffic
pressure and add cars while the simulation is running.
"""
import numpy as np

import config

# destination of each movement, per approach (right-hand traffic).
# Highway (W, E): NO left turn.  Side street (N, S): NO left either - straight and right only.
_MOVES = {
    "N": {"straight": "S", "right": "W"},
    "S": {"straight": "N", "right": "E"},
    "W": {"straight": "E", "right": "S"},
    "E": {"straight": "W", "right": "N"},
}

_VTYPES = """<routes>
  <vType id="car" guiShape="passenger" length="4.8" width="1.8" height="1.5" accel="2.6" decel="4.5" sigma="0.5" minGap="2.5" maxSpeed="{v}" color="0.2,0.5,0.9"/>
""".format(v=config.SPEED_LIMIT)


def movement_table():
    return _MOVES


def pick_vtype(rng):
    names = list(config.VEHICLE_MIX)
    p = np.array([config.VEHICLE_MIX[n] for n in names], dtype=float)
    return str(rng.choice(names, p=p / p.sum()))


def pick_move(rng, approach):
    share = config.TURN_SHARE[approach]
    names = list(share)
    p = np.array([share[n] for n in names], dtype=float)
    return str(rng.choice(names, p=p / p.sum()))


def profile_factor(t):
    """Time-of-episode demand multiplier (light - rush - medium)."""
    for start, end, factor in config.DEMAND_PROFILE:
        if start <= t < end:
            return factor
    return config.DEMAND_PROFILE[-1][2]


def generate_arrivals(rng, multipliers):
    """Return a time-sorted list of (depart_time, approach, movement, vehicle_type)."""
    arrivals = []
    for a in config.APPROACHES:
        for start, end, factor in config.DEMAND_PROFILE:
            rate = config.BASE_VPH[a] * multipliers[a] * factor / 3600.0   # veh / s
            if rate <= 0:
                continue
            t = float(start)
            while True:
                t += rng.exponential(1.0 / rate)                           # Poisson process
                if t >= min(end, config.EPISODE_SECONDS):
                    break
                arrivals.append((t, a, pick_move(rng, a), pick_vtype(rng)))
    arrivals.sort(key=lambda x: x[0])
    return arrivals


def write_routes(path):
    """Write the SUMO route file: vehicle types and the 8 routes (no vehicles)."""
    lines = [_VTYPES]
    for a in config.APPROACHES:
        for move, dest in _MOVES[a].items():
            lines.append(f'  <route id="{a}_{move}" edges="{a}F {a}2C C2{dest}"/>')
    lines.append("</routes>")
    path.write_text("\n".join(lines), encoding="utf-8")
