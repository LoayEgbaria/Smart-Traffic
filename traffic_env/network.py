"""Builds the SUMO road network: one 4-way intersection with a traffic light.

Geometry: junction "C" in the centre; roads N2C, S2C, W2C, E2C come in and
C2N, C2S, C2W, C2E go out; right-hand traffic.
Every road has TWO lanes. Lane 0 (right lane) allows right, straight and left turns, so with
lane 1 closed the road behaves like a normal one-lane road. Lane 1 (left lane) allows straight
and left. The environment opens / closes lane 1 live (1 lane <-> 2 lanes).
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
    return config.SUMO_DIR / "intersection_2lane.net.xml"


def build_network(force=False):
    """Create the network file (if missing) and return its path."""
    out = net_file()
    if out.exists() and not force:
        return out
    config.SUMO_DIR.mkdir(parents=True, exist_ok=True)
    L = config.EDGE_LENGTH
    pos = {"N": (0, L), "S": (0, -L), "W": (-L, 0), "E": (L, 0)}

    nodes = ['<nodes>',
             f'  <node id="{config.JUNCTION_ID}" x="0" y="0" type="traffic_light"/>']
    nodes += [f'  <node id="{a}" x="{x}" y="{y}" type="dead_end"/>' for a, (x, y) in pos.items()]
    nodes.append('</nodes>')

    edges = ['<edges>']
    for a in config.APPROACHES:
        edges.append(f'  <edge id="{a}2C" from="{a}" to="{config.JUNCTION_ID}" numLanes="2" '
                     f'speed="{config.SPEED_LIMIT}"/>')
        edges.append(f'  <edge id="C2{a}" from="{config.JUNCTION_ID}" to="{a}" numLanes="2" '
                     f'speed="{config.SPEED_LIMIT}"/>')
    edges.append('</edges>')

    cons = ['<connections>']
    for a, moves in movement_table().items():
        for move, dest in moves.items():
            cons.append(f'  <connection from="{a}2C" to="C2{dest}" fromLane="0" toLane="0"/>')
            if move in ("straight", "left"):
                cons.append(f'  <connection from="{a}2C" to="C2{dest}" fromLane="1" toLane="1"/>')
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
