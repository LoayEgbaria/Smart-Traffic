"""Central configuration. Every tunable number of the project lives here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUMO_DIR = ROOT / "sumo_files"
OUTPUTS = ROOT / "outputs"
MODELS = MODELS_BASE = OUTPUTS / "models"
FIGURES = FIGURES_BASE = OUTPUTS / "figures"
RESULTS = RESULTS_BASE = OUTPUTS / "results"
LOGS = LOGS_BASE = OUTPUTS / "logs"

# ---- Road network -------------------------------------------------------
APPROACHES = ("N", "S", "W", "E")      # compass side of each incoming road
EDGE_LENGTH = 250.0                    # metres, every road
SPEED_LIMIT = 13.89                    # m/s (= 50 km/h)
JUNCTION_ID = "C"                      # the signalised junction

# ---- Traffic-signal rules (real-world constraints) ----------------------
MIN_GREEN = 10                         # s, a green phase can never be shorter
MAX_GREEN = 60                         # s, a green phase is forced to end here
YELLOW = 4                             # s, amber before every red
ALL_RED = 2                            # s, clearance time with all signals red
DELTA_TIME = 5                         # s between two agent decisions (during green)

# ---- Episode and demand -------------------------------------------------
EPISODE_SECONDS = 1800
BASE_VPH = {"N": 300, "S": 260, "W": 280, "E": 340}   # vehicles/hour per approach
TURN_SHARE = {"left": 0.15, "straight": 0.70, "right": 0.15}
# (start s, end s, multiplier): light - rush - medium traffic
DEMAND_PROFILE = [(0, 600, 0.8), (600, 1200, 1.3), (1200, 1800, 0.9)]

# Evaluation scenarios: per-approach multiplier on BASE_VPH
SCENARIOS = {
    "balanced":   {"N": 1.0, "S": 1.0, "W": 1.0, "E": 1.0},
    "rush":       {"N": 1.4, "S": 1.4, "W": 1.4, "E": 1.4},
    "asymmetric": {"N": 1.6, "S": 1.6, "W": 0.6, "E": 0.6},
}

# ---- Observation normalisation -----------------------------------------
MAX_QUEUE = 30                         # vehicles per approach
MAX_WAIT = 120                         # seconds

# ---- RL experiments -----------------------------------------------------
TOTAL_TIMESTEPS = 150_000              # agent decisions per training run
TRAIN_SEEDS = [0, 1, 2]
EVAL_SEED_OFFSET = 1000                # evaluation seeds never used in training
N_EVAL_SEEDS = 8                       # episodes per (controller, scenario)
REWARD_SCALE = 100.0                   # reward = -(stopped vehicle-seconds) / REWARD_SCALE

# ---- Vehicles: passenger cars only ---------------------------------------
VEHICLE_MIX = {"car": 1.0}

# ---- Street priority -----------------------------------------------------
# A waiting car on a street with weight 3 "costs" 3x in the reward, so the agent
# gives that street more green. Models must be re-trained after changing weights
# (use `--tag priority --weights N=3 S=3` so the default models are kept).
STREET_WEIGHT = {"N": 1.0, "S": 1.0, "W": 1.0, "E": 1.0}


def parse_pairs(items):
    """['N=3', 'S=2.5'] -> {'N': 3.0, 'S': 2.5}"""
    out = {}
    for item in items or []:
        key, _, value = item.partition("=")
        key = key.strip().upper()
        if key not in APPROACHES or not value:
            raise SystemExit(f"Bad value '{item}': use e.g. N=3 (roads: {', '.join(APPROACHES)})")
        out[key] = float(value)
    return out


def use_tag(tag):
    """Keep models/logs/results of a special run (e.g. street priorities) in sub-folders."""
    global MODELS, LOGS, RESULTS, FIGURES
    MODELS, LOGS = MODELS_BASE / tag, LOGS_BASE / tag
    RESULTS, FIGURES = RESULTS_BASE / tag, FIGURES_BASE / tag
    for folder in (MODELS, LOGS, RESULTS, FIGURES):
        folder.mkdir(parents=True, exist_ok=True)
    saved = MODELS / "weights.json"
    if saved.exists():
        import json
        STREET_WEIGHT.update(json.loads(saved.read_text()))


def save_weights():
    import json
    MODELS.mkdir(parents=True, exist_ok=True)
    (MODELS / "weights.json").write_text(json.dumps(STREET_WEIGHT))


def apply_cli(tag=None, weights=None, vph=None, duration=None):
    """Apply the common command-line options --tag, --weights, --vph, --duration."""
    global EPISODE_SECONDS
    if tag:
        use_tag(tag)
    STREET_WEIGHT.update(parse_pairs(weights))
    BASE_VPH.update(parse_pairs(vph))
    if duration and duration > 0:                 # longer episode: keep the last demand level
        EPISODE_SECONDS = int(duration)
        start, _, factor = DEMAND_PROFILE[-1]
        DEMAND_PROFILE[-1] = (start, EPISODE_SECONDS, factor)


# ---- Priority for one traffic-light group (live button) -------------------
PRIORITY_EXTRA = 10          # s: the priority light stays green this much longer (min green 10 -> 20 s)
PRIORITY_MAX_GREEN = 75      # s: maximum green of the priority light (normal: MAX_GREEN)
PRIORITY_OTHER_MAX = 20      # s: the other light must hand the green over after this long if
                             #    cars are waiting at the priority light
