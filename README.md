# Smart Traffic Light Control with Reinforcement Learning (SUMO)
<h1 align="center">Smart Traffic Light Control with Reinforcement Learning</h1>

<p align="center">
  A DQN / PPO agent that controls a real traffic light in the <b>SUMO</b> traffic simulator,<br>
  with real signal rules and a live dashboard you can control while the simulation runs.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="SUMO" src="https://img.shields.io/badge/SUMO-1.2x-2e9e4f">
  <img alt="Gymnasium" src="https://img.shields.io/badge/Gymnasium-env-0081A5">
  <img alt="Stable-Baselines3" src="https://img.shields.io/badge/Stable--Baselines3-DQN%20%7C%20PPO-orange">
  <img alt="Optuna" src="https://img.shields.io/badge/Optuna-tuning-6e5ae6">
</p>

<p align="center">
  <img src="docs/images/simulation_demo.gif" alt="Rush-hour simulation: cars stop at red, the agent decides, the light turns green, cars pass" width="900">
</p>
<p align="center"><i>Rush hour at the junction: cars queue at the red light (red), the controller decides to switch,
the light goes yellow, all-red, then green, and the queue drives through (blue = passed the junction).</i></p>

---

## Table of contents
1. [Overview](#1-overview)
2. [Highlights](#2-highlights)
3. [Live demo](#3-live-demo)
4. [How it works](#4-how-it-works)
5. [Live controls](#5-live-controls)
6. [Results](#6-results)
7. [How the project was developed](#7-how-the-project-was-developed)
8. [Project structure](#8-project-structure)
9. [Installation and running (Windows)](#9-installation-and-running-windows)
10. [Command reference](#10-command-reference)
11. [Validation](#11-validation)
12. [Limitations and future work](#12-limitations-and-future-work)
13. [Tech stack](#13-tech-stack)
14. [Author](#14-author)

---

## 1. Overview

Traffic lights with fixed timings waste time: a road with no cars can keep the green while a long queue waits on the
other side. This project asks whether a **reinforcement learning (RL)** agent can decide *when to switch the light*
better than classic controllers.

The agent controls a 4-way intersection simulated in **SUMO** (a professional traffic simulator).
Every 5 simulated seconds it looks at the traffic (queues, waiting times, current light) and chooses to **keep the green**
or **ask to switch**. The environment enforces real-world rules (yellow, all-red, minimum and maximum green), so the
agent can never do anything unsafe.

The project also includes a **live simulation** where the traffic can be changed while it runs: more or fewer cars,
cars added on a chosen road, a priority for one light, one or two lanes, and a restart button.

> Final project for the *Introduction to Reinforcement Learning* course.

---

## 2. Highlights

- **Real traffic simulation (SUMO)** with real cars, queues, a real signalised junction, and left / straight / right turns.
- **Real traffic-light rules:** green, yellow (4 s), all-red (2 s), minimum green 10 s, maximum green 60 s.
- **Two RL algorithms** (DQN and PPO, Stable-Baselines3) trained with 3 random seeds each, plus **hyper-parameter tuning** with Optuna.
- **Three classic baselines** (Fixed-time, Actuated, Max-pressure) evaluated on exactly the same traffic.
- **Live dashboard** with decision markers, signal colours, a narrated event log and the **average green time of each light**.
- **Live controls:** traffic pressure, add cars (+1 / +5 / +10 per road), priority for a light, restart, and 1 or 2 lanes.
- **Smart empty-street behaviour:** if no car is on the roads, the light that is green simply stays green.
- **Street priority for training:** give a road a weight so the agent learns to give it more green.
- **Reproducible experiments:** seeded traffic, separate training / tuning / evaluation seeds, saved results and figures.

---

## 3. Live demo

### What you see during a decision
`stopped cars -> decision -> yellow -> all-red -> green -> cars pass`

| Colour in SUMO-GUI and in the pictures | Meaning |
|---|---|
| Red | stopped at the red light / in the queue |
| Orange | slow, starting to move |
| Green | driving normally |
| Blue | already passed the junction |

### Dashboard
<p align="center"><img src="docs/images/dashboard.png" alt="Live dashboard" width="900"></p>

The left side shows the cars stopped on each road and the colour of each light over time, with a dashed line at every
decision. The right side shows the status, the **average green time of each light**, the event log, and the control buttons.

### Live controls in action
<p align="center"><img src="docs/images/live_controls_demo.gif" alt="Live controls demo" width="900"></p>
<p align="center"><i>A scripted tour: pressure 2x, +10 cars on road W, priority for the N/S lights, a second lane,
then pressure 0 (no new cars) until the streets are empty and the green light stays green.</i></p>

> The GIFs are drawn from real SUMO data (vehicle positions, signal states and events) by `make_media.py`.
> They are a top-down redraw of the simulation, not a screen recording of the SUMO window.

---

## 4. How it works

<p align="center"><img src="docs/images/architecture.png" alt="Architecture" width="900"></p>

### The reinforcement learning problem

| Element | Definition |
|---|---|
| **Environment** | SUMO, one signalised 4-way junction, 250 m roads, 50 km/h, left / straight / right turns |
| **Episode** | 1800 simulated seconds (30 minutes) of traffic with a light - rush - medium profile |
| **State (14 numbers)** | stopped cars per road (4), longest waiting time per road (4), cars on each road (4), current stage, elapsed green |
| **Action** | `0` keep the current green, `1` ask to switch the light |
| **Reward** | minus the (weighted) number of seconds cars spend stopped during the step, divided by 100 |
| **Decision interval** | every 5 s while a light is green (a switch adds 6 s of yellow and all-red) |
| **Training traffic** | random every episode: demand scale 0.7-1.4, random N/S versus W/E imbalance |
| **Algorithms** | DQN and PPO (Stable-Baselines3), 150,000 decisions each, 3 seeds |
| **Metric** | average seconds each vehicle spent stopped (lower is better) |

### Real-world signal rules
<p align="center"><img src="docs/images/signal_rules.png" alt="Signal rules" width="900"></p>

The rules are enforced by the environment, whichever controller is driving:

- A light can only change after its **minimum green** (10 s) and is forced to change at the **maximum green** (60 s).
- Every change goes **green, yellow (4 s), all-red (2 s), green**. Cars are never released in conflict.
- **Empty streets:** when no car is on any road the green light stays green. No switching, no all-red.
- **Average green time** of each light is computed only from green time that had traffic (empty-street time is not counted).
- Left turns are *permissive* (they yield to oncoming traffic); straight and right turns have priority.
- A rare gridlock inside the junction is resolved by SUMO (`--ignore-junction-blocker 10`).

### Controllers compared

| Controller | Idea |
|---|---|
| **Fixed-time** | classic timer: each light gets 30 s of green |
| **Actuated** | ends the green when its queue is empty or the other side has waited too long |
| **Max-pressure** | gives the green to the side with the longer queue |
| **DQN / PPO** | learn when to switch from the reward, with no hand-written rule |

---

## 5. Live controls

All controls are in the dashboard window (bottom right) and work while the simulation runs.

| Control | What it does |
|---|---|
| **Pressure slider and Pressure - / + / 0 / normal** | `0` = no new cars enter (the cars already on the roads drive out and the streets become empty). `1` = normal traffic. Above `1`, extra cars enter from randomly chosen roads: sometimes all roads together, sometimes only one or two. The roads are re-drawn every 15-40 s and on every increase |
| **+1 / +5 / +10 cars N, S, W, E** | inserts that many cars on that road (this also works when the pressure is 0) |
| **Priority N/S lights, Priority W/E lights, No priority** | the priority light gets a green that is at least 10 s longer (up to 75 s); the other light must hand over after 20 s if cars wait at the priority light; on empty streets the priority light is the green one. North and South always turn green together, so they form one light (same for West and East) |
| **RESTART everything** | starts again from time 0 with the settings you launched with |
| **Lanes: 1 / 2** | opens or closes the second lane of every road, live |

<table>
<tr>
<td><img src="docs/images/pressure_effect.png" alt="Pressure effect"></td>
<td><img src="docs/images/lanes_effect.png" alt="Lanes effect"></td>
</tr>
<tr>
<td align="center"><i>Cars entering in 30 minutes for each pressure level (one episode). At pressure 0 no car enters.</i></td>
<td align="center"><i>The second lane cuts the waiting time sharply: rush hour 48.6 s to 7.5 s (Actuated, 8 episodes each).</i></td>
</tr>
</table>

<p align="center"><img src="docs/images/priority_effect.png" alt="Priority effect" width="620"></p>
<p align="center"><i>Priority buttons, rush hour, Actuated controller, 8 episodes each. Priority for N/S lowers the waiting time on the N/S roads
(49 s to 38 s) and raises it on the W/E roads (46 s to 61 s). Priority for W/E does the opposite.</i></p>

---

## 6. Results

Evaluation: **3 traffic scenarios x 8 unseen episodes**, 1 lane per road. Every controller faces exactly the same vehicles.
The RL rows average the 3 training seeds. Values are the average **seconds each vehicle spent stopped** (lower is better).

| Controller | balanced | rush | asymmetric | **overall** |
|---|---|---|---|---|
| Fixed-time (30 s) | 20.4 | 48.4 | 45.3 | 38.0 |
| Actuated | 15.2 | 48.6 | 18.3 | 27.4 |
| Max-pressure | 15.0 | 47.3 | 19.6 | **27.3** |
| DQN | 16.8 | 49.5 | 20.2 | 28.8 |
| PPO (tuned) | 16.5 | 50.8 | 30.5 | 32.6 |

<p align="center"><img src="docs/images/comparison.png" alt="Controller comparison" width="800"></p>

**Reading the results honestly**

- Both RL agents **clearly beat the fixed-time controller** (38.0 s overall).
- The rule-based Actuated and Max-pressure controllers are **slightly better than DQN** (about 1.5 s, much smaller than the
  episode-to-episode spread of about 15 s), so in this setup **RL is on par with a good rule, not better**.
- PPO is weaker than DQN, especially in asymmetric traffic, and varies more between training seeds.
- Training is stable: DQN's three seeds scored 27.3, 32.6 and 26.7 s overall.

<table>
<tr>
<td><img src="docs/images/queue_timeseries.png" alt="Queue over time"></td>
<td><img src="docs/images/learning_curves.png" alt="Learning curves"></td>
</tr>
<tr>
<td align="center"><i>Stopped cars over time in one rush-hour episode (same traffic for every controller).</i></td>
<td align="center"><i>Learning curves (moving average, 3 seeds).</i></td>
</tr>
</table>

---

## 7. How the project was developed

The project started as a simplified Python traffic simulator with a pygame window. It was reviewed, fixed and rebuilt on SUMO.

**Problems found in the first version**

- The light switched instantly: no yellow, no all-red, cars discharged in the same step as the switch.
- Queues were fractional numbers of cars and departures were truncated, so cars did not add up.
- The end of the episode was reported as `terminated` instead of `truncated` (a time limit).
- The picture drew queued cars at the far end of the road instead of at the stop line, and cars never moved.
- The time of day (rush hour) was not part of the observation.
- One training seed, one scenario, no hyper-parameter tuning, and no figures were saved.

**What was built**

1. SUMO environment with a real junction, real vehicles and real signal rules.
2. Seeded demand so every controller faces identical traffic; three baselines; DQN and PPO with 3 seeds; Optuna tuning.
3. Live view: SUMO-GUI with status colours plus a narrated dashboard.
4. Live controls: add cars, traffic pressure, per-light priority, restart, 1 or 2 lanes.
5. Empty-street rule and the average green time of each light.
6. Validation work that found and fixed real bugs, for example a SUMO call that *closed* a lane when it was meant to open it,
   and a rare gridlock inside the junction that distorted early evaluation results (the agents were retrained after the fix).

---

## 8. Project structure

```text
smart_traffic_rl/
├── README.md
├── requirements.txt          Python dependencies (SUMO is installed by pip)
├── config.py                 all constants: signal timings, demand, scenarios, priority, seeds, paths
├── train.py                  train DQN / PPO (3 seeds)
├── tune.py                   Optuna hyper-parameter search
├── evaluate.py               compare all controllers -> tables and figures
├── visualize.py              LIVE view: SUMO-GUI + dashboard with live controls
├── run_simulation.py         console run that prints the narrated event timeline
├── make_media.py             regenerates every image and GIF of this README
├── traffic_env/
│   ├── network.py            builds the SUMO network (2 lanes per road, lane 1 can be closed live)
│   ├── demand.py             cars, routes and seeded arrivals
│   ├── signal_rules.py       green > yellow > all-red, light groups
│   ├── sumo_env.py           Gymnasium environment, signal rules, live-control methods
│   └── dashboard.py          live dashboard and control buttons
├── agents/
│   └── baselines.py          Fixed-time, Actuated, Max-pressure controllers
├── sumo_files/               generated SUMO files (rebuilt automatically)
├── docs/images/              pictures and GIFs used in this README
└── outputs/                  models/, logs/, results/, figures/
```

---

## 9. Installation and running (Windows)

### First time
Open the project folder in a terminal (Command Prompt, or the VS Code terminal) and create a virtual environment:

```bat
py -3.12 -m venv venv
venv\Scripts\python.exe -c "import sys; print(sys.prefix)"
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\python.exe -m pip install -r requirements.txt
```
The second line must print a path that ends with `\venv`. Installing takes a few minutes. SUMO itself is installed by pip, so no
separate installer is needed.

### Every time
```bat
cd path\to\smart_traffic_rl
venv\Scripts\activate.bat
python visualize.py --controller dqn
```
Without activating: `venv\Scripts\python.exe visualize.py --controller dqn`.
In VS Code: *Ctrl+Shift+P > Python: Select Interpreter > venv*, then open a terminal.

### Troubleshooting
| Problem | Cause and fix |
|---|---|
| `No module named 'numpy._core.numeric'` | the packages come from the wrong Python (NumPy 1.x). Use the venv and `numpy>=2.0` |
| the prompt shows `(venv)` but packages load from `AppData\Roaming` | the venv was moved or copied. **A venv cannot be moved**: create a new one in the new folder |
| `Access is denied` when deleting a venv | deactivate it and close other terminals first, or create a venv with a new name |
| `visualize.py` not found | the terminal is in the wrong folder; `cd` into the folder that contains `visualize.py` |

---

## 10. Command reference

```bat
python visualize.py --controller dqn                  :: live simulation (SUMO window + dashboard)
python visualize.py --controller dqn --fast           :: no artificial delays
python visualize.py --controller dqn --lanes 2        :: start with two lanes per road
python visualize.py --controller dqn --demand-scale 1.5 --vph N=600 E=200
python visualize.py --controller actuated --scenario rush
python visualize.py --controller dqn --duration 3600  :: a one-hour episode
python run_simulation.py --controller dqn             :: text timeline only, no windows
python evaluate.py                                    :: comparison tables and figures
python train.py                                       :: retrain (about 35 minutes)
python tune.py --algo ppo --trials 10                 :: hyper-parameter search
python train.py --algo ppo --tuned                    :: train PPO with the tuned values
python train.py --tag priority --weights N=3 S=3      :: agents that favour the N/S roads
python make_media.py                                  :: regenerate the README pictures and GIFs
```

`visualize.py` options: `--controller dqn|ppo|fixed|actuated|pressure`, `--scenario balanced|rush|asymmetric`, `--seed`,
`--speed` (simulated seconds per real second, 0 = unlimited), `--pause`, `--fast`, `--demand-scale`, `--vph`, `--lanes 1|2`,
`--duration`, `--weights`, `--tag`, `--natural-colors`, `--dash-every`, `--no-gui` (headless, saves a PNG), `--no-dashboard`.

---

## 11. Validation

- The environment and every live control were tested headless on SUMO 1.29, on both back-ends (libsumo and traci), with identical results.
- Checked behaviours: signal states step by step; pressure 0 inserts no cars; extra cars at high pressure enter several roads;
  empty streets keep the green; the priority light gets the green on empty streets; lane toggling in the middle of a run leaves no stuck car;
  the restart button starts a clean second episode.
- Evaluation uses seeds never used for training or tuning, and identical vehicles for every controller.
- The dashboard buttons were exercised through their callbacks; the figures and GIFs are generated from real simulation data.

---

## 12. Limitations and future work

- One isolated intersection, one lane per road during training, passenger cars only.
- 150,000 training decisions per run and 10 tuning trials; longer training may change the RL results.
- With two lanes or extreme pressure the agents run outside their training conditions.
- Traffic comes from a statistical model, not measured data; there is no formal significance test (8 episodes per scenario).
- The priority buttons override the agent's decisions while they are active.

**Next steps:** pedestrians and crossings, T-junctions and several coordinated intersections, training with 2 lanes and random pressure,
longer training, and real traffic counts.

---

## 13. Tech stack

Python 3.12, SUMO (libsumo / traci), Gymnasium, Stable-Baselines3 (DQN, PPO), PyTorch, Optuna, NumPy, pandas, Matplotlib, Pillow.

---

## 14. Author

**Loay Egbaria**



## to run the project :
### if you have venv file :

cd C:\Courses\PROJECTS\Smart-Traffic

venv\Scripts\activate.bat

python visualize.py --controller dqn

### if you don't have venv file :
### create it :

py -3.12 -m venv venv

venv\Scripts\python.exe -c "import sys; print(sys.prefix)"

### install and run :

venv\Scripts\python.exe -m pip install --upgrade pip

venv\Scripts\python.exe -m pip install -r requirements.txt

venv\Scripts\python.exe visualize.py --controller dqn

## if you'r already have venv and you'r on it (cmd starts with (venv) ) then :
python visualize.py --controller dqn