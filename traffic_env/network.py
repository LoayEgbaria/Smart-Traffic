"""Builds the SUMO road network: a main street (highway) crossing a side street.

        N (side street)
        |
  W ----+---- E      Highway = West/East, side street = North/South.  Right-hand traffic.
        |
        S

HIGHWAY (W, E) - 2 straight lanes in each direction. In the last ~100 m before the stop line a
   THIRD lane opens on the right: it is RIGHT-TURN ONLY. There is NO left turn from the highway.
   Lane 0 (right-most) = right turn, lanes 1 and 2 = straight.
SIDE STREET (N, S) - 1 lane in each direction. In the last ~90 m a SECOND lane opens on the right:
   RIGHT-TURN ONLY (it merges onto the highway). Lane 0 = right turn, lane 1 = straight only.
   There is NO left turn anywhere: both streets only go straight or turn right.

Every approach is built from two edges: "<A>F" (the long "far" part, before the extra lane) and
"<A>2C" (the short "pocket" part with the extra lane, ending at the traffic light of junction C).
Leaving roads are "C2<A>".
"""
import shutil
import subprocess
import sys

import sumolib

import config
from traffic_env.demand import movement_table


def _binary(name):
    path = shutil.which(name)
    return path if path else sumolib.checkBinary(name)


def net_file():
    return config.SUMO_DIR / "intersection_highway.net.xml"


def build_network(force=False):
    """Create the network file (if missing) and return its path."""
    out = net_file()
    if out.exists() and not force:
        return out
    config.SUMO_DIR.mkdir(parents=True, exist_ok=True)
    J = config.JUNCTION_ID

    def dist(a, which):
        st = config.stage_of(a)
        return config.POCKET_LENGTH[st] + (config.FAR_LENGTH[st] if which == "outer" else 0.0)

    def xy(a, which):
        d = dist(a, which)
        return {"N": (0, d), "S": (0, -d), "W": (-d, 0), "E": (d, 0)}[a]

    nodes = ['<nodes>', f'  <node id="{J}" x="0" y="0" type="traffic_light"/>']
    for a in config.APPROACHES:
        x, y = xy(a, "outer")
        nodes.append(f'  <node id="{a}" x="{x}" y="{y}" type="dead_end"/>')
        x, y = xy(a, "pocket")
        nodes.append(f'  <node id="{a}p" x="{x}" y="{y}" type="priority"/>')
    nodes.append('</nodes>')

    edges = ['<edges>']
    for a in config.APPROACHES:
        st = config.stage_of(a)
        n_in, speed = config.LANES_IN[st], config.SPEED[st]
        edges.append(f'  <edge id="{a}F" from="{a}" to="{a}p" numLanes="{n_in}" speed="{speed}"/>')
        edges.append(f'  <edge id="{a}2C" from="{a}p" to="{J}" numLanes="{n_in + 1}" speed="{speed}"/>')
        edges.append(f'  <edge id="C2{a}" from="{J}" to="{a}" numLanes="{config.LANES_OUT[st]}" speed="{speed}"/>')
    edges.append('</edges>')

    cons = ['<connections>']
    for a, moves in movement_table().items():
        st = config.stage_of(a)
        # far part -> pocket part (the extra lane opens on the right, lane 0)
        if st == "HWY":                      # far lanes 0,1 -> pocket lanes 0..2
            for fl, tl in ((0, 0), (0, 1), (1, 1), (1, 2)):
                cons.append(f'  <connection from="{a}F" to="{a}2C" fromLane="{fl}" toLane="{tl}"/>')
        else:                                # far lane 0 -> pocket lanes 0,1
            for tl in (0, 1):
                cons.append(f'  <connection from="{a}F" to="{a}2C" fromLane="0" toLane="{tl}"/>')
        for move, dest in moves.items():
            dst_st = config.stage_of(dest)
            if move == "right":              # right-turn lane (lane 0) -> outer lane of the new road
                cons.append(f'  <connection from="{a}2C" to="C2{dest}" fromLane="0" toLane="0"/>')
            elif move == "straight" and st == "HWY":   # two straight lanes -> two lanes
                cons.append(f'  <connection from="{a}2C" to="C2{dest}" fromLane="1" toLane="0"/>')
                cons.append(f'  <connection from="{a}2C" to="C2{dest}" fromLane="2" toLane="1"/>')
            else:                            # side street straight: lane 1
                cons.append(f'  <connection from="{a}2C" to="C2{dest}" fromLane="1" toLane="0"/>')
    cons.append('</connections>')

    d = config.SUMO_DIR
    (d / "intersection.nod.xml").write_text("\n".join(nodes), encoding="utf-8")
    (d / "intersection.edg.xml").write_text("\n".join(edges), encoding="utf-8")
    (d / "intersection.con.xml").write_text("\n".join(cons), encoding="utf-8")

    cmd = [_binary("netconvert"),
           "-n", str(d / "intersection.nod.xml"), "-e", str(d / "intersection.edg.xml"),
           "-x", str(d / "intersection.con.xml"),
           "-o", str(out), "--no-turnarounds", "true", "--no-warnings", "true"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not out.exists():
        sys.exit("netconvert failed:\n" + result.stderr)
    return out
