<h1 align="center">Smart Traffic Light Control with Reinforcement Learning</h1>

<p align="center">
  Reinforcement-learning agents (DQN, PPO, Q-learning, SARSA) that control the traffic light of a <b>highway crossing a side street</b><br>
  in the <b>SUMO</b> simulator, with legal signal rules and a live dashboard.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="SUMO" src="https://img.shields.io/badge/SUMO-1.2x-2e9e4f">
  <img alt="Gymnasium" src="https://img.shields.io/badge/Gymnasium-env-0081A5">
  <img alt="Stable-Baselines3" src="https://img.shields.io/badge/Stable--Baselines3-DQN%20%7C%20PPO-orange">
  <img alt="Tabular agents" src="https://img.shields.io/badge/Tabular-Q--learning%20%7C%20SARSA-b5179e">
  <img alt="Optuna" src="https://img.shields.io/badge/Optuna-tuning-6e5ae6">
</p>

<p align="center">
  <img src="docs/images/simulation_demo.gif" alt="Rush-hour simulation: cars stop at red, the agent decides, the light turns green, cars pass" width="900">
</p>
<p align="center"><i>Rush hour at the junction: cars queue at the red light (red), the controller decides to switch,
the light goes yellow, all-red, then green, and the queue drives through (blue = passed the junction).
Highway: 2 lanes + a right-turn lane (W-E). Side street: 1 lane + a right-turn lane (N-S).</i></p>

---

## Table of contents
1. [Overview](#1-overview)
2. [Highlights](#2-highlights)
3. [Live demo](#3-live-demo)
4. [How it works](#4-how-it-works)
5. [Live controls](#5-live-controls)
6. [Results](#6-results) (main comparison, priority experiment, reward ablation)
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

The agent controls a **simplified model of a highway (main street) crossing a side street**, simulated in **SUMO** (a professional traffic simulator):
the highway has 2 straight lanes per direction and a third, right-turn-only lane that opens near the junction (no left turn);
the side street has 1 straight lane (no left turn there either), and a second right-turn lane opens near the junction so cars can merge onto the highway.
Every 5 simulated seconds it looks at the traffic (queues, waiting times, current light) and chooses to **keep the green**
or **ask to switch**. The environment enforces real-world rules (yellow, all-red, minimum and maximum green), so the
agent can never do anything unsafe.

The project also includes a **live simulation** where the traffic can be changed while it runs: more or fewer cars (pressure),
a **+1 car** button for every road, a **priority slider** (side street - equal - highway, highway by default), and a restart button.




---

## 2. Highlights

- **Real road layout (SUMO):** highway with 2 straight lanes + a right-turn lane per direction, a 1-lane side street with a right-turn lane that merges onto the highway. **No left turns anywhere**: every car goes straight or turns right.
- **Legal traffic-light rules:** conflict-free stages, green, yellow (4 s), all-red (2 s), minimum green 10 s / maximum green 120 s, no left turns at all (so the stages are conflict-free), no right turn on red.
- **Four RL algorithms:** deep **DQN** and **PPO** (Stable-Baselines3) and tabular **Q-learning** and **SARSA**, each trained with 3 random seeds, plus a **hyper-parameter tuning** script with Optuna (`tune.py`; the results below use the default values, PPO was not re-tuned for the new junction).
- **Reward-function ablation** (`ablation.py`): the same agent trained with four different rewards and compared on fairness and throughput as well as waiting time.
- **Three classic baselines** (Fixed-time, Actuated, Max-pressure) evaluated on exactly the same traffic.
- **Live dashboard** with decision markers, signal colours, a narrated event log and the **average green time of each light**.
- **Live controls:** traffic pressure, **+1 car** per road (press it as often as you like), a **street-priority slider** (highway by default), and restart.
- **Smart empty-street behaviour:** if no car is on the roads, the light that is green simply stays green.
- **Street priority:** the highway has priority by default; the slider moves it to equal or to the side street. For training you can also give a road a weight: give a road a weight so the agent learns to give it more green.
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
decision. The right side shows the status, the **average green time of each light**, the event log, and the controls:
pressure slider, **+1 car** buttons, **priority slider** and restart.

### Live controls in action
<p align="center"><img src="docs/images/live_controls_demo.gif" alt="Live controls demo" width="900"></p>
<p align="center"><i>A scripted tour: pressure 2x, the +1 car button pressed five times on road N, the priority slider moved to the side street
and then to the middle (equal), then pressure 0 (no new cars) until the streets are empty and the green light stays green.</i></p>

> The GIFs are drawn from real SUMO data (vehicle positions, signal states and events) by `make_media.py`.
> They are a top-down redraw of the simulation, not a screen recording of the SUMO window.

---

## 4. How it works

<p align="center"><img src="docs/images/architecture.png" alt="Architecture" width="900"></p>

### The junction
<p align="center"><img src="docs/images/junction_layout.png" alt="Junction layout" width="620"></p>

| | Highway (W - E) | Side street (N - S) |
|---|---|---|
| Lanes before the junction | 2 straight lanes | 1 lane |
| Near the junction | a **3rd lane opens on the right: right turn only** | a **2nd lane opens on the right: right turn only**, it merges onto the highway |
| Allowed movements | straight, right (**no left turn**) | straight, right (own lane) (**no left turn**) |
| Speed limit | 70 km/h | 50 km/h |
| Traffic (cars/hour per direction) | 1220 (W), 1350 (E) | 430 (N), 390 (S) |
| Turn shares | 85 % straight, 15 % right | 75 % straight, 25 % right |

Each approach is built from a long "far" edge and a short ~100 m "pocket" edge where the extra lane opens; cars choose the lane for their
destination and change lane into the pocket like real drivers. The picture above is drawn from the real SUMO network.

### The reinforcement learning problem

| Element | Definition |
|---|---|
| **Environment** | SUMO, a highway crossing a side street (layout above), one traffic light with two stages: highway / side street |
| **Episode** | 1800 simulated seconds (30 minutes) of traffic with a light - rush - medium profile |
| **State (14 numbers)** | stopped cars per road (4), longest waiting time per road (4), cars on each road (4), current stage, elapsed green |
| **Action** | `0` keep the current green, `1` ask to switch the light |
| **Reward** | minus the (weighted) number of seconds cars spend stopped during the step, divided by 100 |
| **Decision interval** | every 5 s while a light is green (a switch adds 6 s of yellow and all-red) |
| **Training traffic** | random every episode: demand scale 0.7-1.4, random side-street versus highway imbalance |
| **Algorithms** | DQN and PPO (Stable-Baselines3), tabular Q-learning and SARSA; 150,000 decisions each, 3 seeds |
| **Metric** | average seconds each vehicle spent stopped (lower is better) |

### Real-world signal rules
<p align="center"><img src="docs/images/signal_rules.png" alt="Signal rules" width="900"></p>

The rules are enforced by the environment, whichever controller is driving:

- **Two conflict-free stages:** *Highway* (W + E: straight lanes and right-turn lane together) and *Side street* (N + S). The two streets are **never green together**.
- A light can only change after its **minimum green** (10 s) and is forced to change at the **normal maximum green** (120 s). When the priority slider favours a street, *that* street may be held up to **150 s** at full strength (`MAX_GREEN + strength x 30 s`; 135 s at the default +0.5).
- Every change goes **green, yellow (4 s), all-red (2 s), green**. Cars are never released in conflict.
- **No left turns anywhere**, so every movement inside a stage is conflict-free (no permissive 'give way' signals are needed).
- **No right turn on red:** every right-turn lane follows its own street's signal.
- **Empty streets:** when no car is on any road the green light stays green (with a priority street, that street gets the green). No switching, no all-red.
- **Average green time** of each light is computed only from green time that had traffic (empty-street time is not counted).
- A rare gridlock inside the junction is resolved by SUMO (`--ignore-junction-blocker 10`).

### Controllers compared

| Controller | Idea |
|---|---|
| **Fixed-time** | classic pre-timed plan: 40 s highway green, 25 s side-street green |
| **Actuated** | ends the green when its queue is empty or the other side has waited too long |
| **Max-pressure** | gives the green to the side with the longer queue |
| **DQN / PPO** | deep RL: a neural network learns when to switch from the reward, with no hand-written rule |
| **Q-learning / SARSA** | tabular RL: a table of 600 discretised states learns the value of keep / switch |

### Tabular agents (Q-learning and SARSA)

To connect the project to the classic RL algorithms, the 14-number observation is reduced to a small discrete state and a
Q-table is learned with epsilon-greedy exploration (epsilon 1.0 to 0.05 over the first 30% of training, learning rate 0.1, gamma 0.99).

| State feature | Buckets |
|---|---|
| stopped cars on the side street (N + S) | 0, 1-2, 3-5, 6-10, 11+ |
| stopped cars on the highway (W + E) | 0, 1-2, 3-5, 6-10, 11+ |
| current stage | side street or highway |
| elapsed green time | below 10 s, 10-19 s, 20-39 s, 40+ s |
| longest wait of the red group | below 20 s, 20-44 s, 45+ s |

That gives 5 x 5 x 2 x 4 x 3 = **600 states x 2 actions**.

- **Q-learning (off-policy):** `Q(s,a) += alpha * (r + gamma * max Q(s',a') - Q(s,a))`
- **SARSA (on-policy):** `Q(s,a) += alpha * (r + gamma * Q(s',a') - Q(s,a))`, where `a'` is the action actually taken.

### Reward functions (ablation)

The agent never sees the evaluation metric; it only sees the reward. `ablation.py` trains the same DQN with four reward functions
and judges all of them with the same metrics (seconds stopped per vehicle, the longest wait any car experienced, and throughput):

| Reward | Definition |
|---|---|
| `queue` (default) | `r = - sum over every simulated second of (number of stopped cars)`, i.e. minus the **vehicle-seconds spent stopped** (scaled by 1/100). Every stopped car costs the same per second, whether it stopped 2 s or 90 s ago |
| `wait` | `r = - sum over every second of  sum_i wait_i`, where `wait_i` is the time car *i* has been **continuously** stopped so far (SUMO waiting time, it resets when the car moves). A car that has waited 60 s costs 60 times more than one that just stopped, so this reward gives **more weight to cars that have already waited long** and the two rewards are **not** equivalent (scaled by 1/1500) |
| `queue_fair` | `queue` plus `0.1 x` the longest current wait on any road (a fairness term; scaled by 1/150) |
| `throughput` | plus the number of cars that entered a leaving road (scaled by 1/3) |

---

## 5. Live controls

All controls are in the dashboard window (bottom right) and work while the simulation runs.

| Control | What it does |
|---|---|
| **Pressure slider and Pressure - / + / 0 / normal** | `0` = no new cars enter (the cars already on the roads drive out and the streets become empty). `1` = normal traffic. Above `1`, extra cars enter from randomly chosen roads: sometimes all roads together, sometimes only one or two. The roads are re-drawn every 15-40 s and on every increase |
| **+1 car N, S, W, E** | inserts one car on that road. Press it again for more cars (any amount); it also works when the pressure is 0 |
| **Priority slider** (side street - EQUAL - highway) | **default: highway priority** (+0.5). The middle is **equal priority**; each side favours one street, and the further you slide, the stronger it is. At full strength the priority street gets a green that is 10 s longer (up to 150 s) and the other street must hand over after 20 s if cars wait on the priority street; in between the effect scales smoothly. On empty streets the priority street is the green one. Buttons "Equal priority" / "Highway priority" jump to the middle / default |
| **RESTART everything** | starts again from time 0 with the settings you launched with |

<table>
<tr>
<td><img src="docs/images/pressure_effect.png" alt="Pressure effect"></td>
<td><img src="docs/images/priority_effect.png" alt="Priority effect"></td>
</tr>
<tr>
<td align="center"><i>Cars entering in 30 minutes for each pressure level (one episode). At pressure 0 no car enters.</i></td>
<td align="center"><i>Rush hour, Actuated controller, 8 episodes each. Moving the slider fully to the highway cuts the highway's waiting time (19 s to 11 s); moving it fully to the side street cuts the side street's waiting time (40 s to 10 s) and raises the highway's (19 s to 26 s). In the middle both streets are treated equally.</i></td>
</tr>
</table>

---

## 6. Results

### 6.1 Main comparison

Evaluation: **3 traffic scenarios x 30 unseen traffic seeds** (90 episodes per controller), default highway priority and 120 s maximum green. Every controller
faces exactly the same vehicles in an episode. The RL rows average the 3 training seeds *inside* each episode, so the 30 samples per scenario are independent
traffic, not independent models. "Overall" = average of the 3 scenarios; ± is the **95 % confidence interval** (t-distribution over the 30 traffic seeds).

Four primary metrics: **average wait** (seconds a vehicle is stopped, summed over all its stops; the scenario columns and "overall"), **P95 wait** (95 % of the vehicles
were stopped for this long or less), **longest wait** (the longest single stop of any vehicle) and **throughput** (cars that crossed the junction per hour);
the share of cars stopped for more than 60 s in total is added as a fairness indicator. Lower is better, except throughput.

| Controller | balanced | rush | asymmetric | **overall (mean ± 95% CI)** | P95 wait | longest wait | cars stopped > 60 s | throughput (cars/h) |
|---|---|---|---|---|---|---|---|---|
| Fixed-time | 14.1 | 23.3 | 19.8 | **19.1 ± 0.4** | 54 s | 49 s | 4.0 % | 3595 |
| Actuated | 9.1 | 22.5 | 13.5 | **15.0 ± 0.3** | 46 s | 42 s | 2.8 % | 3656 |
| Max-pressure | 9.4 | 24.0 | 14.5 | **16.0 ± 0.3** | 49 s | 35 s | 3.2 % | 3625 |
| **DQN** | 8.0 | 21.0 | 12.8 | **13.9 ± 0.3** | 46 s | 41 s | 3.1 % | 3597 |
| PPO | 7.8 | 22.1 | 18.9 | **16.3 ± 0.4** | 61 s | 44 s | 6.3 % | 3649 |
| Q-learning | 8.5 | 19.9 | 19.5 | **15.9 ± 0.4** | 53 s | 47 s | 4.3 % | 3601 |
| SARSA | 9.1 | 21.9 | 18.0 | **16.3 ± 0.4** | 64 s | 62 s | 4.7 % | 3629 |

<p align="center"><img src="docs/images/comparison.png" alt="Controller comparison" width="800"></p>
<p align="center"><img src="docs/images/fairness.png" alt="Fairness metrics" width="800"></p>

**Discussion of the results**

- **DQN has the lowest average wait** (13.9 s, 27 % less than the fixed-time plan). Against the best rule (Actuated, 15.0 s) a **paired test over the 30 traffic seeds**
  gives a difference of **-1.1 s (95 % CI ± 0.23 s, p < 0.001)**, and DQN is ahead in 30 of 30 traffic seeds when the 3 trained DQN models are averaged (`outputs/results/paired_tests.csv`).
- **But it depends on the training seed.** Taken one by one, DQN seeds 1 and 2 beat Actuated (-2.5 s and -1.9 s), while **DQN seed 0 is worse (+1.0 s)**.
  In short: "a typical trained DQN is about 1 s better than Actuated, and an unlucky training run can be worse", not "DQN always wins".
- **Fairness: DQN is not fairer than Actuated.** The P95 wait is the same (45.8 s vs 46.2 s, difference -0.4 s, CI ± 1.2 s, not significant); DQN is better in the rush hour (68 s vs 73 s)
  and worse in the asymmetric scenario (42 s vs 39 s). Max-pressure has the lowest *longest* wait (35 s), but a worse average.
  **PPO and SARSA are clearly less fair**: P95 of 61 s and 64 s, and 6.3 % / 4.7 % of their cars are stopped for more than 60 s (DQN 3.1 %, Actuated 2.8 %).
  A low average can hide a long tail, which is why these columns exist.
- **Throughput is almost the same for every controller** (3595-3656 cars/h over the three scenarios), because the junction is not overloaded in two of the three scenarios.
- **Rush-hour limitation.** In the rush hour the demand is close to the capacity of the junction. When a queue reaches the start of a road, new cars cannot enter the simulation and **are not counted as waiting**.
  DQN let in 2215 cars per rush episode against 2305 for Actuated (-4 %), so part of DQN's rush-hour advantage (-1.5 s) comes from fewer cars entering, and the fixed-time plan has the same effect. In the balanced and asymmetric
  scenarios every rule-based controller and DQN let in the same number of cars (1696 and about 1632), so the comparison there is clean. PPO, Q-learning and SARSA let in fewer cars in the asymmetric scenario (about 1595 versus 1632), which means their asymmetric-scenario waits (18-19.5 s) are, if anything, understated.
- **The tabular agents** (600 states, no neural network) end close to Actuated and Max-pressure on average (15.9 and 16.3 s versus 15.0 and 16.0 s), but collapse in the asymmetric scenario (about 18-19.5 s versus 12.8 s for DQN), where one street is much busier than usual.
- All learning agents beat the fixed plan, and so do Actuated and Max-pressure.
- The agents were trained and tested with the **highway-priority rule switched on** (default slider +0.5) and a 120 s maximum green, exactly as in the live window. **Every controller, rule-based or learned, runs under exactly the same priority setting** (it is a rule of the environment, not part of the controller).
- With no left turns, every stage is conflict-free and cars discharge faster, so all waiting times are lower.

### 6.2 Priority experiment: how do the controllers react when the priority changes?

The same junction, the same traffic (3 scenarios x 15 traffic seeds), but the priority slider is moved from −1 to +1. The rule layer treats every controller identically.
**The DQN agents were trained only at +0.5**, so this experiment shows how far a learned policy generalises to a rule setting it never saw.

| Priority slider | Controller | Highway wait | Side-street wait | Overall avg | P95 | Throughput (cars/h) |
|---|---|---|---|---|---|---|
| −1 (side street first) | Fixed-time | 29.9 s | 8.2 s | 23.9 s | 66 s | 3440 |
|  | Actuated | 21.3 s | 8.3 s | 17.4 s | 47 s | 3591 |
|  | Max-pressure | 22.6 s | 8.1 s | 18.2 s | 50 s | 3581 |
|  | **DQN** | 35.8 s | 7.4 s | 27.1 s | 100 s | 3241 |
| −0.5 | Fixed-time | 15.8 s | 23.1 s | 19.2 s | 55 s | 3604 |
|  | Actuated | 16.6 s | 19.4 s | 17.3 s | 48 s | 3641 |
|  | Max-pressure | 18.9 s | 17.4 s | 18.4 s | 50 s | 3621 |
|  | **DQN** | 21.7 s | 10.7 s | 18.6 s | 66 s | 3404 |
| 0 (equal) | Fixed-time | 15.8 s | 23.1 s | 19.2 s | 55 s | 3604 |
|  | Actuated | 14.6 s | 25.1 s | 17.9 s | 51 s | 3639 |
|  | Max-pressure | 15.7 s | 25.2 s | 19.0 s | 53 s | 3592 |
|  | **DQN** | 16.9 s | 14.4 s | 16.4 s | 59 s | 3473 |
| +0.5 (default) | Fixed-time | 15.8 s | 23.1 s | 19.2 s | 55 s | 3604 |
|  | Actuated | 10.5 s | 24.2 s | 14.8 s | 45 s | 3661 |
|  | Max-pressure | 11.0 s | 26.1 s | 15.9 s | 48 s | 3629 |
|  | **DQN** | 11.8 s | 17.2 s | 13.9 s | 46 s | 3607 |
| +1 (highway first) | Fixed-time | 8.0 s | 39.9 s | 19.3 s | 72 s | 3635 |
|  | Actuated | 7.6 s | 28.9 s | 14.4 s | 50 s | 3701 |
|  | Max-pressure | 7.4 s | 32.3 s | 15.2 s | 55 s | 3696 |
|  | **DQN** | 8.0 s | 25.4 s | 13.9 s | 47 s | 3682 |

<p align="center"><img src="docs/images/priority_experiment.png" alt="Priority experiment" width="850"></p>

- **The slider does what it should for every controller**: moving it towards +1 cuts the highway wait (Actuated 21 s → 8 s) and raises the side-street wait (8 s → 29 s); moving it towards −1 does the opposite. Fixed-time cannot react (its plan ignores the slider except for the rule layer, so the highway wait changes only at the extremes).
- **DQN is the best or tied for best from 0 to +1** (overall 16.4 s at 0 and 13.9 s at both +0.5 and +1).
- **DQN fails at −1 (side street first): 27.1 s overall, 99.9 s P95 and about 350 cars/h less throughput, against 17.4 s for Actuated.** The agent never saw this setting in training, so the highway queue builds up. This is a real limitation: the DQN policy is tied to the priority it was trained with. Retraining at each setting (or giving the agent the slider as an input) would be the fix and is listed as future work.
- At −0.5, DQN keeps the side street much shorter (10.7 s versus 17-19 s) but pays with a longer highway wait and a worse tail (P95 66 s versus 48-50 s).


### 6.3 Reward-function ablation

DQN trained with four different reward functions (3 training seeds each, 100,000 decisions, evaluated on 3 scenarios x 10 unseen traffic seeds, default priority).
Reward formulas are in section 4. These traffic seeds are a different set from the 30 used in 6.1, so the absolute numbers differ slightly from that table.

| Reward | Avg wait (mean over 3 seeds) | Range over the 3 training seeds | P95 wait | Longest wait | Cars stopped > 60 s | Throughput (cars/h) |
|---|---|---|---|---|---|---|
| `queue` (stopped cars) | 12.9 s | 12.3 - 13.7 s | 45 s | 51 s | 3 % | 3652 |
| `wait` (sum of current waiting times) | 13.5 s | 12.3 - 14.3 s | 43 s | 37 s | 2 % | 3594 |
| `queue_fair` (stopped cars + 0.1 x longest wait) | **12.6 s** | 12.3 - 12.8 s | **40 s** | 41 s | 2 % | 3629 |
| `throughput` (cars crossing) | 22.4 s | 19.7 - 24.3 s | 72 s | 48 s | 10 % | 3490 |

<p align="center"><img src="docs/images/reward_ablation.png" alt="Reward ablation" width="800"></p>

- **The reward matters, but only in one direction.** Rewarding throughput alone is clearly the worst (22.4 s, 10 % of cars stopped more than a minute): it pays for cars that cross, not for cars that wait, so the agent has no reason to clear a short queue on the quiet street.
- **The three waiting-based rewards are statistically indistinguishable on the average wait.** Their ranges over the training seeds overlap (12.3 - 14.3 s), so with 3 seeds I can not claim that one of them is better. The ordering `queue_fair` < `queue` < `wait` is a tendency, not a result.
- **`queue_fair` is the most stable** across seeds (12.3 - 12.8 s, the narrowest range) and has the best P95 (40 s versus 45 s for `queue`). This matches its design (it penalises the longest wait), but the difference in P95 is small and was measured with 3 seeds only.
- The reward used for the models in section 6.1 is `queue`. It stays the default because it is simple and as good as the alternatives on the average; switching to `queue_fair` would be the first thing to try for a fairer policy, but that was not re-run in this round.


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
4. Live controls: +1 car per road, traffic pressure, priority slider, restart.
5. Empty-street rule and the average green time of each light.
6. Tabular Q-learning and SARSA agents, and a reward-function ablation.
7. A realistic junction: highway with turn pockets, side street with a merging right-turn lane and no left turns, legal signal rules, highway priority by default.
8. Validation work that found and fixed real bugs, for example a SUMO call that *closed* a lane when it was meant to open it,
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
├── ablation.py               reward-function ablation (table + figure)
├── priority_experiment.py    all controllers under 5 priority-slider settings
├── visualize.py              LIVE view: SUMO-GUI + dashboard with live controls
├── run_simulation.py         console run that prints the narrated event timeline
├── make_media.py             regenerates every image and GIF of this README
├── traffic_env/
│   ├── network.py            builds the SUMO network: highway + side street, turn pockets
│   ├── demand.py             cars, routes and seeded arrivals
│   ├── signal_rules.py       green > yellow > all-red, legal stages (highway / side street)
│   ├── sumo_env.py           Gymnasium environment, signal rules, live-control methods
│   └── dashboard.py          live dashboard and control buttons
├── agents/
│   ├── baselines.py          Fixed-time, Actuated, Max-pressure controllers
│   └── tabular.py            tabular Q-learning and SARSA agents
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
if "cd path\to\smart_traffic_rl" : did not work correctly, its ok you can continue to the next command to run the project.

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
python visualize.py --controller dqn --priority 0       :: start with equal priority (-1 side street ... +1 highway)
python visualize.py --controller dqn --demand-scale 1.5 --vph N=600 E=1200
python visualize.py --controller actuated --scenario rush
python visualize.py --controller dqn --duration 3600  :: a one-hour episode
python run_simulation.py --controller dqn             :: text timeline only, no windows
python evaluate.py                                    :: comparison tables and figures
python train.py                                       :: retrain DQN, PPO, Q-learning, SARSA (about 45 minutes)
python train.py --algo qlearning sarsa                :: only the tabular agents (about 8 minutes)
python ablation.py                                    :: reward-function ablation (about 60 minutes, resumable)
python priority_experiment.py                         :: DQN / Actuated / Max-pressure / Fixed under 5 priority settings (about 15 minutes)
python train.py --algo dqn --reward wait --tag reward_wait   :: train with another reward
python tune.py --algo ppo --trials 10                 :: hyper-parameter search
python train.py --algo ppo --tuned                    :: train PPO with the tuned values
python train.py --tag priority --weights N=3 S=3      :: agents that favour the N/S roads
python make_media.py                                  :: regenerate the README pictures and GIFs
```

`visualize.py` options: `--controller dqn|ppo|qlearning|sarsa|fixed|actuated|pressure`, `--scenario balanced|rush|asymmetric`, `--seed`,
`--speed` (simulated seconds per real second, 0 = unlimited), `--pause`, `--fast`, `--demand-scale`, `--vph`, `--priority -1..1`,
`--duration`, `--weights`, `--tag`, `--natural-colors`, `--dash-every`, `--no-gui` (headless, saves a PNG), `--no-dashboard`.

---

## 11. Validation

- The environment and every live control were tested headless on SUMO 1.29, on both back-ends (libsumo and traci), with identical results.
- Checked behaviours: signal states step by step; pressure 0 inserts no cars; extra cars at high pressure enter several roads;
  empty streets keep the green; the priority street gets the green on empty streets; lane discipline (right-turners use the right-turn lane,
  highway cars go straight in 2 lanes, nobody turns left on either street, side-street cars use the straight lane or the right-turn lane); no stuck car after a priority change;
  the restart button starts a clean second episode.
- The tabular agents and the four reward functions were smoke-tested, then trained and evaluated in full; the evaluation numbers reproduce exactly when repeated.
- Evaluation uses seeds never used for training or tuning, and identical vehicles for every controller.
- The dashboard buttons were exercised through their callbacks; the figures and GIFs are generated from real simulation data.

---

## 12. Limitations and future work

- One isolated intersection, passenger cars only.
- 150,000 training decisions per run, default hyper-parameters (run `tune.py` to tune for this junction); longer training may change the RL results.

- The statistics use 30 traffic seeds per scenario.
- The priority slider overrides the agents decisions (longer greens, earlier hand-over) while it is not in the middle. It is a rule layer of the environment, applied identically to **every** controller; the agents never see it and were trained only at the default +0.5.


**Next steps:** 

pedestrians and crossings, a protected left-turn phase, T-junctions and several coordinated intersections, training with random pressure,
longer training, and real traffic counts.

---

## 13. Tech stack

Python 3.12, SUMO (libsumo / traci), Gymnasium, Stable-Baselines3 (DQN, PPO), PyTorch, Optuna, NumPy, SciPy (confidence intervals and paired tests), pandas, Matplotlib, Pillow.
Tabular **Q-learning and SARSA** are implemented from scratch in `agents/tabular.py` (not part of Stable-Baselines3).

---

## 14. Author And Developer :

**Loay Egbaria**
