"""Real-world traffic-light logic for the highway / side-street junction.

Two conflict-free stages (like most real signalised junctions):
    HWY  : highway W + E   - straight lanes and the right-turn lane are green together
                              (there is no left turn, so nothing conflicts)
    SIDE : side street N + S - straight lane and the right-turn lane
A change of stage ALWAYS goes through   green -> yellow (4 s) -> all-red (2 s) -> green.

Legal rules modelled (as in real traffic codes):
    * the two streets never have green at the same time (no crossing conflicts);
    * a minimum green and a maximum green; amber and an all-red clearance interval;
    * there are NO left turns at all (neither on the highway nor on the side street), so every
      movement of a stage is conflict-free: no permissive 'g' signals are needed;
    * RIGHT turns follow their own lane's signal: no right turn on red;
"""
import config

# (approach, destination) pairs that are left turns / right turns (right-hand traffic)
_LEFT = {("N", "E"), ("S", "W"), ("W", "N"), ("E", "S")}
_RIGHT = {("N", "W"), ("S", "E"), ("W", "S"), ("E", "N")}

STAGE_APPROACHES = {"SIDE": config.SIDE, "HWY": config.HIGHWAY}


def other(stage):
    return "HWY" if stage == "SIDE" else "SIDE"


class SignalController:
    """Owns the colour of every signal head of junction C."""

    def __init__(self, api):
        self.api = api
        links = api.trafficlight.getControlledLinks(config.JUNCTION_ID)
        self.n_signals = len(links)
        self.link_move = []                       # per signal index: (approach, movement)
        for conn in links:
            in_lane, out_lane = conn[0][0], conn[0][1]
            a, dest = in_lane[0], out_lane.split("_")[0][-1]
            if (a, dest) in _LEFT:
                move = "left"
            elif (a, dest) in _RIGHT:
                move = "right"
            else:
                move = "straight"
            self.link_move.append((a, move))
        self.stage = "SIDE"
        self.mode = "green"                       # green | yellow | all_red
        self.green_elapsed = 0

    # ------------------------------------------------------------ states
    def _state(self, stage, colour):
        chars = []
        for a, move in self.link_move:
            if a not in STAGE_APPROACHES[stage]:
                chars.append("r")
            elif colour == "green":
                chars.append("G" if move != "left" else "g")
            else:
                chars.append("y")
        return "".join(chars)

    def _apply(self, state):
        self.api.trafficlight.setRedYellowGreenState(config.JUNCTION_ID, state)

    def show_green(self, stage):
        self.stage, self.mode, self.green_elapsed = stage, "green", 0
        self._apply(self._state(stage, "green"))

    def show_yellow(self):
        self.mode = "yellow"
        self._apply(self._state(self.stage, "yellow"))

    def show_all_red(self):
        self.mode = "all_red"
        self._apply("r" * self.n_signals)

    # ------------------------------------------------------------- rules
    def can_switch(self):
        return self.mode == "green" and self.green_elapsed >= config.MIN_GREEN

    def must_switch(self):
        return self.mode == "green" and self.green_elapsed >= config.MAX_GREEN

    def label(self):
        """Short name of the current signal state, used for plots and logs."""
        if self.mode == "all_red":
            return "ALL_RED"
        return f"{self.stage}_{'G' if self.mode == 'green' else 'Y'}"
