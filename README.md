# Smart Traffic Light Control with Reinforcement Learning (SUMO)

A DQN / PPO agent controls the traffic light of a 4-way intersection simulated in **SUMO**.
It is compared with classic controllers on identical, unseen traffic. A live view shows cars
stopping at red, the decision to switch, the light turning green, and the cars passing, and lets you
change the traffic while it runs.

## Project structure

```
smart_traffic_rl/
├── README.md
├── requirements.txt      Python dependencies (SUMO itself is installed by pip)
├── .gitignore
├── config.py             all constants: signal timings, demand, scenarios, priority, seeds, paths
├── train.py              train DQN / PPO (3 seeds)
├── tune.py               Optuna hyper-parameter search
├── evaluate.py           compare all controllers -> tables and figures
├── visualize.py          LIVE view: SUMO-GUI + dashboard with live controls
├── run_simulation.py     console-only run that prints the narrated event timeline
├── traffic_env/
│   ├── network.py        builds the SUMO network (2 lanes per road, lane 1 can be closed live)
│   ├── demand.py         cars, routes and seeded arrivals (same traffic for every controller)
│   ├── signal_rules.py   green > yellow > all-red, min/max green
│   ├── sumo_env.py       Gymnasium environment + live-control methods
│   └── dashboard.py      live dashboard and control buttons
├── agents/baselines.py   Fixed-time, Actuated, Max-pressure controllers
├── sumo_files/           generated SUMO files (rebuilt automatically)
└── outputs/              models/, logs/, results/, figures/
```

## Setup (Windows)

```
py -3.12 -m venv .venv
.venv\Scripts\activate.bat          (PowerShell: .venv\Scripts\Activate.ps1)
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Always work inside the venv (the prompt starts with `(.venv)`), or call `.venv\Scripts\python.exe` directly.

## Run

```
python visualize.py --controller dqn            # LIVE simulation
python visualize.py --controller dqn --fast     # no artificial delays
python visualize.py --controller fixed --scenario rush
python run_simulation.py --controller dqn       # text timeline only
python evaluate.py                              # tables + figures
python train.py                                 # retrain (about 35 min)
```

Options of `visualize.py`: `--controller dqn|ppo|fixed|actuated|pressure`, `--scenario balanced|rush|asymmetric`,
`--seed`, `--speed` (0 = unlimited), `--pause`, `--fast`, `--demand-scale`, `--vph N=600 E=200`, `--lanes 1|2`,
`--duration SECONDS`, `--weights`, `--tag`, `--natural-colors`, `--dash-every`, `--no-gui`, `--no-dashboard`.

## Live controls (dashboard window, bottom right)

| Control | What it does |
|---|---|
| Pressure slider, Pressure - / + / 0 / normal | 0 = no new cars enter (existing cars drive out, streets become empty); 1 = normal; above 1 extra cars enter from randomly chosen roads (all roads, or only some; re-drawn every 15-40 s and on every increase) |
| +1 / +5 / +10 cars N, S, W, E | insert that many cars on that road (they also enter when pressure is 0) |
| Priority N/S lights, Priority W/E lights, No priority | priority light: green at least 10 s longer (up to 75 s), the other light hands the green over after 20 s if cars wait at the priority light, and on empty streets the priority light is the green one. N and S always turn green together, so they are one light (same for W and E) |
| RESTART everything | starts again from time 0 with the settings you launched with |
| Lanes: 1 / 2 | opens or closes the second lane of every road live |

Rules applied by the environment, whichever controller is driving:
- **Empty streets:** the light that is green stays green (no switching, no all-red).
- **Average green time** of each light is shown in the dashboard. It is the mean over finished green phases, and
  green seconds during which the streets were empty are not counted (a phase with no traffic at all is skipped).
  The seconds counted so far in the running phase are shown as "now".
- Every change of light goes green > yellow 4 s > all-red 2 s > green; minimum green 10 s, maximum 60 s.
- A priority button overrides the agent's decisions while it is active.
- Vehicles are passenger cars only. SUMO colours show the status (red = stopped, orange = slow/starting, green = moving,
  blue = passed the junction); `--natural-colors` shows normal car colours.

## Street priority for the agent (optional)

```
python train.py --tag priority --weights N=3 S=3
python visualize.py --controller dqn --tag priority
```
A waiting car on a road with weight 3 counts 3x in the reward, so that road gets more green. This is separate from the
live priority buttons.

## RL problem definition

| Element | Definition |
|---|---|
| Environment | SUMO, one signalised 4-way junction, 250 m roads, 50 km/h, 2 lanes per road (lane 1 closed by default) |
| Episode | 1800 simulated seconds; Poisson arrivals with a rush-hour profile |
| State (14) | stopped cars per road, longest wait per road, vehicles on each road, current stage, elapsed green |
| Action | 0 = keep green, 1 = request switch |
| Reward | -(weighted vehicle-seconds spent stopped during the step) / 100 |
| Training demand | random every episode (scale 0.7-1.4, random N/S vs E/W imbalance) |
| Evaluation | 3 scenarios x 8 unseen seeds; every controller gets exactly the same vehicles |
| Metric | seconds stopped per vehicle (lower is better) |

## Results (8 unseen episodes per scenario, 1 lane per road; RL = 3 training seeds)

| Controller | balanced | rush | asymmetric | overall |
|---|---|---|---|---|
| Fixed-time (30 s) | 20.4 | 48.4 | 45.3 | 38.0 |
| Actuated | 15.2 | 48.6 | 18.3 | 27.4 |
| Max-pressure | 15.0 | 47.3 | 19.6 | 27.3 |
| DQN | 16.8 | 49.5 | 20.2 | 28.8 |
| PPO (tuned) | 16.5 | 50.8 | 30.5 | 32.6 |

The rule-based Actuated and Max-pressure controllers are slightly better than DQN (about 1.5 s, within the
episode-to-episode spread of about 15 s), and PPO is clearly worse in asymmetric traffic. Both agents beat the
fixed-time controller. In this setup the RL agents do not outperform a good rule-based controller.

## Limitations
- One isolated intersection, no pedestrians, no buses or trucks.
- 150k training decisions per run and 10 tuning trials; more training may change the RL results.
- The agents were trained with one lane per road; with 2 lanes or extreme pressure they run outside their training conditions.
- Demand comes from a statistical model, not measured traffic; no formal significance test.
- SUMO is set to resolve rare gridlocks inside the junction (`--ignore-junction-blocker 10`).
- The SUMO window and the mouse-operated dashboard buttons were not tested in the environment where the project was built
  (only headless runs and programmatic button calls).
