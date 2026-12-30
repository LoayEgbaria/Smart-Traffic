"""Central configuration. Every tunable number of the project lives here."""


from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUMO_DIR = ROOT / "sumo_files"
OUTPUTS = ROOT / "outputs"
MODELS = MODELS_BASE = OUTPUTS / "models"
FIGURES = FIGURES_BASE = OUTPUTS / "figures"
RESULTS = RESULTS_BASE = OUTPUTS / "results"
LOGS = LOGS_BASE = OUTPUTS / "logs"


#############################
# ---- Road network -------------------------------------------------------
APPROACHES = ("N", "S", "W", "E")      # compass side of each incoming road
# Highway (main street) = West/East axis; side street = North/South axis.
HIGHWAY = ("W", "E")
SIDE = ("N", "S")
STAGES = ("SIDE", "HWY")               # stage 0 = side street green, stage 1 = highway green
STAGE_NAMES = {"SIDE": "Side street (N/S)", "HWY": "Highway (W/E)"}
JUNCTION_ID = "C"                      # the signalised junction
# Geometry (metres).  Each approach = long "far" part + short "pocket" part where the extra lane opens.
#   Highway : 2 straight lanes, the 3rd lane (right-turn only) opens in the last POCKET_LENGTH m.
#   Side st.: 1 lane, a 2nd lane (right-turn only, merges onto the highway) opens in the last POCKET_LENGTH m.
FAR_LENGTH = {"HWY": 220.0, "SIDE": 150.0}
POCKET_LENGTH = {"HWY": 100.0, "SIDE": 90.0}
OUT_LENGTH = 250.0
SPEED = {"HWY": 19.44, "SIDE": 13.89}  # m/s (= 70 km/h highway, 50 km/h side street)
SPEED_LIMIT = SPEED["HWY"]             # fastest vehicle speed
LANES_IN = {"HWY": 2, "SIDE": 1}       # lanes before the pocket (pocket adds one right-turn lane)
LANES_OUT = {"HWY": 2, "SIDE": 1}      # lanes leaving the junction




##############################################
def stage_of(approach):
    return "HWY" if approach in HIGHWAY else "SIDE"

# ---- Traffic-signal rules (real-world constraints) ----------------------
MIN_GREEN = 10                         # s, a green phase can never be shorter
MAX_GREEN = 120                        # s, a green phase is forced to end here
YELLOW = 4                             # s, amber before every red
ALL_RED = 2                            # s, clearance time with all signals red
DELTA_TIME = 5                         # s between two agent decisions (during green)

# ---- Episode and demand -------------------------------------------------
EPISODE_SECONDS = 1800
BASE_VPH = {"N": 430, "S": 390, "W": 1220, "E": 1350}   # vehicles/hour per approach (highway carries more)
# Turn shares per approach. Highway: NO left turn (only straight / right). Side street: NO left turn either (straight / right only).
TURN_SHARE = {
    "W": {"straight": 0.85, "right": 0.15},
    "E": {"straight": 0.85, "right": 0.15},
    "N": {"straight": 0.75, "right": 0.25},
    "S": {"straight": 0.75, "right": 0.25},
}
# (start s, end s, multiplier): light - rush - medium traffic
DEMAND_PROFILE = [(0, 600, 0.8), (600, 1200, 1.3), (1200, 1800, 0.9)]

# Evaluation scenarios: per-approach multiplier on BASE_VPH
SCENARIOS = {
    "balanced":   {"N": 1.0, "S": 1.0, "W": 1.0, "E": 1.0},
    "rush":       {"N": 1.4, "S": 1.4, "W": 1.4, "E": 1.4},
    "asymmetric": {"N": 1.8, "S": 1.8, "W": 0.7, "E": 0.7},    # busy side street, quiet highway
}

# ---- Observation normalisation -----------------------------------------
MAX_QUEUE = 30                         # vehicles per approach
MAX_WAIT = 120                         # seconds

# ---- RL experiments -----------------------------------------------------
TOTAL_TIMESTEPS = 150_000              # agent decisions per training run
TRAIN_SEEDS = [0, 1, 2]
EVAL_SEED_OFFSET = 1000                # evaluation seeds never used in training
N_EVAL_SEEDS = 30                       # episodes per (controller, scenario)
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


# ---- Street priority (live slider: -1 = side street ... 0 = equal ... +1 = highway) ----
# Strength s = |slider|. At s = 1 the priority street gets: +PRIORITY_EXTRA s longer minimum hold,
# a maximum green of PRIORITY_MAX_GREEN, and the other street must hand over the green after
# PRIORITY_OTHER_MAX s if cars wait on the priority street. Smaller s -> proportionally smaller effect.
DEFAULT_PRIORITY = 0.5       # highway has priority by default (slider position)
PRIORITY_EXTRA = 10
PRIORITY_MAX_GREEN = 150
PRIORITY_OTHER_MAX = 20


# ---- Reward function (reward ablation, see ablation.py) --------------------
# queue       : -(weighted stopped cars per second)                 [default]
# wait        : -(sum of the waiting times of all cars on the approach roads)
# queue_fair  : -(stopped cars) - FAIRNESS_COEF * (longest wait on any road)
# throughput  : +(cars that crossed the stop line)
REWARD_MODE = "queue"
REWARD_MODES = ("queue", "wait", "queue_fair", "throughput")
REWARD_SCALE_BY_MODE = {"queue": 100.0, "wait": 1500.0, "queue_fair": 150.0, "throughput": 3.0}
FAIRNESS_COEF = 0.1

# ---- Tabular agents (Q-learning and SARSA) ----------------------------------
# The 14 observations are reduced to 5 buckets -> 5*5*2*4*3 = 600 states.
TABULAR = dict(alpha=0.1, gamma=0.99, eps_start=1.0, eps_end=0.05, eps_fraction=0.3)
QUEUE_BINS = [1, 3, 6, 11]       # stopped cars on a stage: 0 | 1-2 | 3-5 | 6-10 | 11+
GREEN_BINS = [10, 20, 40]        # elapsed green (s): <10 | 10-19 | 20-39 | 40+
WAIT_BINS = [20, 45]             # longest wait of the red stage (s): <20 | 20-44 | 45+
