"""Real-world traffic-light logic for the 4-way junction.

Two stages (like most real intersections): NS (North+South) and EW (West+East).
A change of stage ALWAYS goes through   green -> yellow -> all-red -> green.
Left turns are *permissive* ('g': they yield to oncoming traffic), straight and
right turns have protected priority ('G').
"""
import config

# (approach, destination) pairs that are left turns / right turns (right-hand traffic)
_LEFT = {("N", "E"), ("S", "W"), ("W", "N"), ("E", "S")}
_RIGHT = {("N", "W"), ("S", "E"), ("W", "S"), ("E", "N")}

STAGE_APPROACHES = {"NS": ("N", "S"), "EW": ("W", "E")}


def other(stage):
    return "EW" if stage == "NS" else "NS"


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
        self.stage = "NS"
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
