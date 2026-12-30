"""Gymnasium environment around SUMO: a highway crossing a side street, with a traffic light.

State (14 numbers in [0, 1]):
    4  stopped vehicles per approach (N, S, W, E) / MAX_QUEUE
    4  longest waiting time per approach / MAX_WAIT
    4  vehicles on each approach road (moving + stopped) / MAX_QUEUE
    1  current stage (0 = side street N/S green, 1 = highway W/E green)
    1  elapsed green time / MAX_GREEN
Actions (Discrete 2): 0 = keep the current green, 1 = ask to switch stage.
    A request is only accepted after MIN_GREEN seconds; after MAX_GREEN the
    switch is forced. An accepted switch runs yellow -> all-red -> new green.
Reward: -(weighted vehicle-seconds spent stopped during the step) / REWARD_SCALE,
    where each stopped car counts config.STREET_WEIGHT[approach] (street priority).
Episode: EPISODE_SECONDS of simulated time (ends by truncation, a time limit).

Real-world rules enforced by the environment (on top of the agent / controller):
    * empty streets: the light that is green STAYS green (no switching, no all-red);
    * priority (live slider, default = highway): the priority street gets a longer green, gets the
      green sooner, and is the one that is green when the streets are empty (equal = nobody);
    * green time during which the streets were empty is NOT counted in the average green time.

Live controls: set_demand_scale() (traffic pressure), add_vehicles() (+1 car), set_priority_level()
(slider -1 side street ... 0 equal ... +1 highway).
"""
import os
import shutil

import gymnasium as gym
import numpy as np
import sumolib
from gymnasium import spaces

import config
from traffic_env.demand import generate_arrivals, pick_move, pick_vtype, profile_factor, write_routes
from traffic_env.network import build_network
from traffic_env.signal_rules import STAGE_APPROACHES, SignalController, other


def _binary(name):
    path = shutil.which(name)
    return path if path else sumolib.checkBinary(name)


def _load_api(use_gui):
    """libsumo is ~10x faster than traci but has no GUI (set TRAFFIC_BACKEND=traci to force traci)."""
    if not use_gui and os.environ.get("TRAFFIC_BACKEND", "libsumo") != "traci":
        try:
            import libsumo
            return libsumo
        except ImportError:
            pass
    import traci
    return traci


class SumoTrafficEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, scenario=None, use_gui=False, demand_scale=1.0, reward_mode=None, priority_level=None):
        super().__init__()
        self.reward_mode = reward_mode or config.REWARD_MODE
        if self.reward_mode not in config.REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {config.REWARD_MODES}")
        self.scenario = scenario            # name in config.SCENARIOS, or None = random demand
        self.use_gui = use_gui
        self.initial_demand_scale = float(demand_scale)
        self.initial_priority = config.DEFAULT_PRIORITY if priority_level is None else float(priority_level)
        self.api = _load_api(use_gui)
        self.net_path = build_network()
        self.route_path = config.SUMO_DIR / f"_routes_{os.getpid()}.rou.xml"
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(14,), dtype=np.float32)
        self.on_tick = None                 # callback(env) after every simulated second
        self.on_event = None                # callback(event dict) for every logged event
        self.running = False

    # ----------------------------------------------------------- lifecycle
    def _multipliers(self):
        if self.scenario is not None:
            return config.SCENARIOS[self.scenario]
        f = self.np_random.uniform(0.7, 1.4)
        side, hwy = self.np_random.uniform(0.6, 1.5, size=2)
        return {"N": f * side, "S": f * side, "W": f * hwy, "E": f * hwy}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.close()
        sumo_seed = int(self.np_random.integers(0, 2**31 - 1))
        demand_rng = np.random.default_rng(int(self.np_random.integers(0, 2**31 - 1)))
        self._live_rng = np.random.default_rng(int(self.np_random.integers(0, 2**31 - 1)))
        self.multipliers = self._multipliers()
        self.vph = dict(config.BASE_VPH)
        self.arrivals = generate_arrivals(demand_rng, self.multipliers)
        self.n_vehicles_planned = len(self.arrivals)
        self.weights = np.array([float(config.STREET_WEIGHT[a]) for a in config.APPROACHES])
        write_routes(self.route_path)
        cmd = [_binary("sumo-gui" if self.use_gui else "sumo"),
               "-n", str(self.net_path), "-r", str(self.route_path),
               "--seed", str(sumo_seed), "--step-length", "1",
               "--time-to-teleport", "-1", "--no-step-log", "true", "--no-warnings", "true",
               "--ignore-junction-blocker", "10",
               "--waiting-time-memory", "3600"]          # resolves rare gridlocks inside the junction
        if self.use_gui:
            cmd += ["--start", "--window-size", "1100,800"]
        self.api.start(cmd)
        self.running = True

        self.signal = SignalController(self.api)
        self.signal.show_green("SIDE" if self.np_random.random() < 0.5 else "HWY")
        self.time = 0
        self.events, self.history = [], []
        self.halting = [0] * 4
        self.halt_seconds = 0.0
        self.halt_by = [0.0] * 4
        self.inserted_by = [0] * 4
        self.max_total_queue = 0
        self.inserted = 0
        self.crossed = 0
        self.crossed_this_green = 0
        self._seen_out = set()
        self.veh_waits = []                           # total seconds stopped of each car (for P95 / fairness)
        self.n_switches = self.n_forced = 0
        self.demand_scale = self.initial_demand_scale
        self._arrival_idx = 0
        self._manual = []
        self._veh_counter = 0
        self.injected = 0
        self.max_wait_seen = 0.0                      # longest wait of any car (fairness metric)
        self.priority_level = 0.0                     # slider: -1 side street ... 0 equal ... +1 highway
        self.priority, self.prio_s = None, 0.0        # priority stage (None = equal) and its strength 0..1
        self.empty = True                             # no vehicle on any approach road
        self.counts = [0] * 4
        self.green_counted = 0                        # green seconds of this phase with traffic
        self.green_sum = {"SIDE": 0.0, "HWY": 0.0}
        self.green_n = {"SIDE": 0, "HWY": 0}
        self._active_sides = list(config.APPROACHES)  # roads that receive extra cars (high pressure)
        self._next_redraw = 0
        self.set_priority_level(self.initial_priority, log=False)
        self._tick()                                  # records time 0 (no step yet)
        self._log("green", f"Episode start: {config.STAGE_NAMES[self.signal.stage]} has green; {self._priority_text()}")
        return self._observation(), {}

    def close(self):
        if self.running:
            try:
                self.api.close()
            finally:
                self.running = False

    # ------------------------------------------------------------ live controls
    def set_demand_scale(self, value, log=True):
        """Traffic pressure: 1 = normal, 0 = no new cars, 2 = double. Raising it adds cars from
        randomly chosen roads (re-drawn on every increase)."""
        new = float(min(4.0, max(0.0, value)))
        if new > self.demand_scale:
            self._next_redraw = 0                      # new random roads for the extra cars
        self.demand_scale = new
        if log:
            msg = ("Traffic pressure 0: no new cars will enter" if new == 0
                   else f"Traffic pressure set to {new:.2f}x")
            self._log("pressure", msg)

    def add_vehicles(self, approach, n=5):
        """Insert n cars on road `approach` (N/S/W/E); they appear within the next second(s)."""
        if approach not in config.APPROACHES:
            raise ValueError(f"approach must be one of {config.APPROACHES}")
        self._manual.append((approach, int(n)))
        self._log("inject", f"+{int(n)} car on road {approach}" if int(n) == 1 else f"Adding {int(n)} cars on road {approach}")

    def _priority_text(self):
        if self.priority is None:
            return "EQUAL priority for both streets"
        return f"priority for the {config.STAGE_NAMES[self.priority]} ({self.prio_s * 100:.0f}%)"

    def set_priority_level(self, level, log=True):
        """Priority slider: -1 = side street, 0 = equal, +1 = highway (anything in between = weaker)."""
        level = float(min(1.0, max(-1.0, level)))
        if abs(level) < 0.05:
            level = 0.0
        self.priority_level = level
        self.prio_s = abs(level)
        self.priority = None if level == 0 else ("HWY" if level > 0 else "SIDE")
        if log:
            self._log("priority", self._priority_text())

    def avg_green(self, stage):
        n = self.green_n[stage]
        return self.green_sum[stage] / n if n else None

    # ------------------------------------------------------------ plumbing
    def _roads(self, a):
        return (f"{a}F", f"{a}2C")

    def _n_on(self, a):
        return sum(self.api.edge.getLastStepVehicleNumber(e) for e in self._roads(a))

    def _halt_on(self, a):
        return sum(self.api.edge.getLastStepHaltingNumber(e) for e in self._roads(a))

    def _ids_on(self, a):
        return [v for e in self._roads(a) for v in self.api.edge.getLastStepVehicleIDs(e)]

    def _log(self, kind, text):
        event = {"t": self.time, "kind": kind, "text": text}
        self.events.append(event)
        if self.on_event:
            self.on_event(event)

    def _add_vehicle(self, approach, move, vtype):
        vid = f"v{self._veh_counter}"
        self._veh_counter += 1
        # "free" = the emptiest lane that can still reach the destination; SUMO then moves right-turners
        # into the right-turn lane when the extra lane opens.
        self.api.vehicle.add(vid, f"{approach}_{move}", typeID=vtype, depart="now",
                             departLane="free", departSpeed="max")

    def _redraw_sides(self):
        k = int(self._live_rng.integers(1, len(config.APPROACHES) + 1))
        self._active_sides = [str(s) for s in self._live_rng.choice(config.APPROACHES, size=k, replace=False)]
        self._next_redraw = self.time + int(self._live_rng.integers(15, 41))

    def _spawn(self):
        """Insert the vehicles that arrive during the next simulated second."""
        horizon = self.time + 1
        scale = self.demand_scale
        while self._arrival_idx < len(self.arrivals) and self.arrivals[self._arrival_idx][0] < horizon:
            _, a, move, vtype = self.arrivals[self._arrival_idx]
            self._arrival_idx += 1
            if scale < 1.0 and self._live_rng.random() > scale:     # lower pressure: thin out (0 = none)
                continue
            self._add_vehicle(a, move, vtype)
        if scale > 1.0:                                              # higher pressure: extra random cars
            base = sum(self.vph[a] * self.multipliers[a] for a in config.APPROACHES) / 3600.0
            n_extra = int(self._live_rng.poisson(base * profile_factor(self.time) * (scale - 1.0)))
            if self.time >= self._next_redraw:
                self._redraw_sides()
            for _ in range(n_extra):
                a = str(self._live_rng.choice(self._active_sides))
                self._add_vehicle(a, pick_move(self._live_rng, a), pick_vtype(self._live_rng))
        while self._manual:
            a, n = self._manual.pop(0)
            for _ in range(n):
                self._add_vehicle(a, pick_move(self._live_rng, a), pick_vtype(self._live_rng))
                self.injected += 1

    def _tick(self, advance=False):
        """Advance SUMO by one second (if advance) and update all statistics.
        Returns the *weighted* number of stopped vehicles (used for the reward)."""
        api = self.api
        if advance:
            self._spawn()
            api.simulationStep()
            self.time = int(round(api.simulation.getTime()))
            for vid in api.simulation.getDepartedIDList():
                self.inserted += 1
                self.inserted_by[config.APPROACHES.index(api.vehicle.getRoadID(vid)[0])] += 1
        counts = [self._n_on(a) for a in config.APPROACHES]
        self.counts = counts
        self.empty = sum(counts) == 0
        if advance and self.signal.mode == "green":
            self.signal.green_elapsed += 1
            if not self.empty:
                self.green_counted += 1                # empty seconds are not counted
        self.halting = [self._halt_on(a) for a in config.APPROACHES]
        total = sum(self.halting)
        new_cross = 0
        for a in config.APPROACHES:                   # vehicles that entered an outgoing road
            for vid in api.edge.getLastStepVehicleIDs(f"C2{a}"):
                if vid not in self._seen_out:
                    self._seen_out.add(vid)
                    self.veh_waits.append(api.vehicle.getAccumulatedWaitingTime(vid))
                    self.crossed += 1
                    self.crossed_this_green += 1
                    new_cross += 1
        if advance:
            self.halt_seconds += total
            for i, h in enumerate(self.halting):
                self.halt_by[i] += h
        self.max_total_queue = max(self.max_total_queue, total)
        self.history.append((self.time, *self.halting, self.signal.label()))
        if self.on_tick:
            self.on_tick(self)
        return self._cost(new_cross)

    def _cost(self, new_cross):
        """Cost of the last simulated second; the reward is minus the cost (see config.REWARD_MODE)."""
        mode = self.reward_mode
        stopped = float(np.dot(self.weights, self.halting))
        if mode == "queue":
            return stopped
        if mode == "throughput":
            return -float(new_cross)
        sums, maxes = [], []
        for a in config.APPROACHES:
            waits = [self.api.vehicle.getWaitingTime(v) for v in self._ids_on(a)]
            sums.append(sum(waits))
            maxes.append(max(waits, default=0.0))
        if mode == "wait":
            return float(np.dot(self.weights, sums))
        return stopped + config.FAIRNESS_COEF * max(maxes)             # queue_fair

    def _advance(self, seconds):
        """Simulate `seconds` seconds; returns weighted stopped vehicle-seconds."""
        stopped = 0.0
        for _ in range(seconds):
            if self.time >= config.EPISODE_SECONDS:
                break
            stopped += self._tick(advance=True)
        return stopped

    def stage_queue(self, stage):
        idx = {a: i for i, a in enumerate(config.APPROACHES)}
        return sum(self.halting[idx[a]] for a in STAGE_APPROACHES[stage])

    def stage_count(self, stage):
        """Vehicles (moving + stopped) on the approach roads of a stage."""
        idx = {a: i for i, a in enumerate(config.APPROACHES)}
        return sum(self.counts[idx[a]] for a in STAGE_APPROACHES[stage])

    def _max_waits(self):
        waits = []
        for a in config.APPROACHES:
            ids = self._ids_on(a)
            waits.append(max((self.api.vehicle.getWaitingTime(v) for v in ids), default=0.0))
        return waits

    def _observation(self):
        counts = [self._n_on(a) for a in config.APPROACHES]
        waits = self._max_waits()
        self.max_wait_seen = max(self.max_wait_seen, max(waits))
        obs = (list(np.array(self.halting) / config.MAX_QUEUE)
               + list(np.array(waits) / config.MAX_WAIT)
               + list(np.array(counts) / config.MAX_QUEUE)
               + [0.0 if self.signal.stage == "SIDE" else 1.0,
                  self.signal.green_elapsed / config.MAX_GREEN])
        return np.clip(np.array(obs, dtype=np.float32), 0.0, 1.0)

    # ---------------------------------------------------------------- rules
    def _decide(self, action):
        """Apply the signal rules. Returns (switch?, reason)."""
        sig, prio = self.signal, self.priority
        cur, el = sig.stage, sig.green_elapsed
        if self.empty:                                  # nobody on the roads
            if prio and cur != prio and sig.can_switch():
                return True, f"streets empty: the priority light {prio} gets the green"
            return False, ""                            # the green light simply stays green
        max_green, min_hold = config.MAX_GREEN, config.MIN_GREEN
        st = self.prio_s                                # strength of the priority (0..1)
        if prio == cur:                                 # priority street is green: keep it longer
            max_green = config.MAX_GREEN + st * (config.PRIORITY_MAX_GREEN - config.MAX_GREEN)
            if not (self.stage_count(cur) == 0 and self.stage_queue(other(cur)) > 0):
                min_hold = config.MIN_GREEN + round(st * config.PRIORITY_EXTRA)
        if el >= max_green:
            return True, "FORCED (max green reached)"
        hand_over = config.MAX_GREEN - st * (config.MAX_GREEN - config.PRIORITY_OTHER_MAX)
        if prio and cur != prio and el >= hand_over and self.stage_queue(prio) > 0:
            return True, f"priority street ({config.STAGE_NAMES[prio]}) has waiting cars"
        if action == 1 and el >= min_hold:
            return True, "controller decision"
        return False, ""

    # ---------------------------------------------------------------- step
    def step(self, action):
        stopped = 0.0
        switch, reason = self._decide(int(action))
        if switch:
            stopped += self._switch_stage(reason)
        stopped += self._advance(config.DELTA_TIME)
        truncated = self.time >= config.EPISODE_SECONDS
        info = {"time": self.time, "cost": stopped}
        if truncated:
            self._log("end", f"Episode finished: {self.crossed} vehicles crossed the junction")
            info["episode_metrics"] = self.metrics()
        reward = -stopped / config.REWARD_SCALE_BY_MODE[self.reward_mode]
        return self._observation(), reward, False, truncated, info

    def _switch_stage(self, reason):
        sig = self.signal
        old, new = sig.stage, other(sig.stage)
        waits = self._max_waits()
        idx = {a: i for i, a in enumerate(config.APPROACHES)}
        w_old = max(waits[idx[a]] for a in STAGE_APPROACHES[old])
        w_new = max(waits[idx[a]] for a in STAGE_APPROACHES[new])
        self._log("decision", f"{reason}: switch {old} -> {new} | stopped cars {old}={self.stage_queue(old)} "
                              f"{new}={self.stage_queue(new)} | longest wait {old}={w_old:.0f}s {new}={w_new:.0f}s")
        green_len, counted = sig.green_elapsed, self.green_counted
        if counted > 0:                                 # phases without any traffic are not averaged
            self.green_sum[old] += counted
            self.green_n[old] += 1
        self.n_switches += 1
        self.n_forced += int(reason.startswith("FORCED"))
        stopped = 0.0
        sig.show_yellow()
        self._log("yellow", f"{old} turns YELLOW ({config.YELLOW}s): cars of {old} must stop at the line")
        stopped += self._advance(config.YELLOW)
        sig.show_all_red()
        self._log("all_red", f"ALL RED ({config.ALL_RED}s): the junction is cleared")
        stopped += self._advance(config.ALL_RED)
        avg = self.avg_green(old)
        self._log("passed", f"{old} phase finished: green {green_len}s ({counted}s with traffic), "
                            f"{self.crossed_this_green} cars passed | average green {old}: "
                            f"{'-' if avg is None else f'{avg:.1f}s'}")
        self.crossed_this_green = 0
        self.green_counted = 0
        sig.show_green(new)
        self._log("green", f"{new} turns GREEN: {self.stage_queue(new)} stopped cars start moving")
        return stopped

    # ------------------------------------------------------------- metrics
    def metrics(self):
        elapsed = max(1, self.time)
        out = {
            "mean_queue": self.halt_seconds / elapsed,
            "max_total_queue": float(self.max_total_queue),
            "avg_stopped_time_per_vehicle": self.halt_seconds / max(1, self.inserted),
            "vehicles_inserted": self.inserted,
            "vehicles_crossed": self.crossed,
            "backlog_at_end": self.api.vehicle.getIDCount() if self.running else 0,
            "signal_switches": self.n_switches,
            "injected_vehicles": self.injected,
            "max_wait_seen": float(self.max_wait_seen),
        }
        # Per-vehicle fairness metrics: every car that entered the network counts, the cars still on the
        # road at the end with the time they have already been stopped (a lower bound).
        waits = list(self.veh_waits)
        if self.running:
            waits += [self.api.vehicle.getAccumulatedWaitingTime(v) for v in self.api.vehicle.getIDList()
                      if v not in self._seen_out]
        w = np.array(waits, dtype=float) if waits else np.zeros(1)
        out["median_wait"] = float(np.percentile(w, 50))
        out["p95_wait"] = float(np.percentile(w, 95))
        out["share_wait_over_60s"] = float(np.mean(w > 60.0))
        out["throughput_per_hour"] = self.crossed / elapsed * 3600.0
        for i, a in enumerate(config.APPROACHES):       # seconds stopped per vehicle, per road
            out[f"avg_stopped_{a}"] = self.halt_by[i] / max(1, self.inserted_by[i])
        for stage in config.STAGES:
            out[f"avg_green_{stage}"] = self.avg_green(stage) or 0.0
        return out
