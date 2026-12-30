#!/usr/bin/env python3
"""Generate the narrow_passages world: scene.xml and its occupancy map, from one wall list.

    pixi run python simulation/mujoco/worlds/narrow_passages/authoring/make_world.py

Three lanes, one scenario each (map frame = scene frame, metres):

- doors     y 0..3: open strip, a wall with a 0.80 m door at x=4, a wall with a 0.65 m
            door at x=8. Spawn "doors" faces +x; the robot meets both doors head-on.
- y 3..4:   solid (CORRIDOR_LANE = False). With CORRIDOR_LANE = True, a straight corridor,
            0.90 m between the walls and 0.70 m between x=5 and x=8 (spawn "corridor" in
            world.toml and run_scenario.py would then need adding back).
- side_door y 4..9: a 1.0 m corridor along x with a 0.80 m door in its left wall at x=6,
            into a room. The robot drives along the corridor and turns 90 deg through the door.
            The room has a thin dark wall across its middle (ROOM_WALL) to follow a person
            around.

Edit WALLS / the constants and rerun; then `pixi run build-pkg walkie_mujoco_worlds`
only if you added files.
"""

from __future__ import annotations

import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORLD = HERE.parent

T = 0.10            # wall thickness
H = 1.20            # wall height
RES = 0.05          # map resolution
X0, Y0, X1, Y1 = 0.0, 0.0, 12.0, 9.0   # outer interior bounds

DOOR_A = (4.0, 1.5, 0.80)    # (wall x, door centre y, door width): lane "doors"
DOOR_B = (8.0, 1.5, 0.65)
CORR_Y = (3.0, 4.0)          # corridor lane walls (centre lines)
CORRIDOR_LANE = False        # False: the lane between CORR_Y is one solid block
NARROW = (5.0, 8.0, 0.70)    # corridor section x0..x1 narrowed to this clear width
SIDE_Y = (4.0, 5.15)         # side-door lane: corridor walls (centre lines), clear ~1.05 m
SIDE_DOOR = (6.0, 0.80)      # door in the upper corridor wall: centre x, width
LINK_GAP = 1.2               # opening between the lanes at the east wall
ROOM_WALL = (2.0, 9.35, 7.0)  # thin wall in the big room: x0, x1, centre y (dark material)
# Stand-in for a person to follow: a red sphere on a mocap body, moved by
# walkie_mujoco_plugins/MocapPosePlugin from /mujoco/mocap/person/pose (run_follow.py).
# No collisions; at 1.7 m it is above the collision monitor's point cloud band
# (0.3-1.5 m) and the 2D lidars, so Nav2 does not see it as an obstacle.
PERSON_START = (2.9, 1.5)
PERSON_Z = 1.7
PERSON_R = 0.15


def box(x0: float, y0: float, x1: float, y1: float) -> tuple[float, float, float, float]:
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def walls() -> list[tuple[str, tuple[float, float, float, float]]]:
    w: list[tuple[str, tuple[float, float, float, float]]] = []
    h = T / 2
    # outer boundary
    w.append(("outer_s", box(X0 - T, Y0 - T, X1 + T, Y0)))
    w.append(("outer_n", box(X0 - T, Y1, X1 + T, Y1 + T)))
    w.append(("outer_w", box(X0 - T, Y0, X0, Y1)))
    w.append(("outer_e", box(X1, Y0, X1 + T, Y1)))
    # lane "doors": two cross walls with a door each
    for name, (x, yc, width) in (("door_a", DOOR_A), ("door_b", DOOR_B)):
        w.append((f"{name}_lo", box(x - h, Y0, x + h, yc - width / 2)))
        w.append((f"{name}_hi", box(x - h, yc + width / 2, x + h, CORR_Y[0] - h)))
    # corridor lane walls
    # They stop LINK_GAP short of the east wall, so every lane connects there (the
    # spawns stay reachable from each other); the test sections are far from it.
    if CORRIDOR_LANE:
        for i, y in enumerate(CORR_Y):
            w.append((f"corridor_{i}", box(X0, y - h, X1 - LINK_GAP, y + h)))
        # narrowed corridor section: one block on the lower side
        clear = (CORR_Y[1] - CORR_Y[0]) - T
        w.append(("corridor_narrow", box(NARROW[0], CORR_Y[0] + h, NARROW[1], CORR_Y[0] + h + (clear - NARROW[2]))))
    else:
        # the lane filled in: one block from the doors lane's upper wall face to the side
        # corridor's lower wall face (the names corridor_1 etc. are no longer used)
        w.append(("corridor_block", box(X0, CORR_Y[0] - h, X1 - LINK_GAP, CORR_Y[1] + h)))
    # side-door lane: upper corridor wall with a door; the lower wall is corridor_1
    xd, wd = SIDE_DOOR
    w.append(("side_wall_w", box(X0, SIDE_Y[1] - h, xd - wd / 2, SIDE_Y[1] + h)))
    w.append(("side_wall_e", box(xd + wd / 2, SIDE_Y[1] - h, X1, SIDE_Y[1] + h)))
    # thin wall across the big room
    x0, x1, yc = ROOM_WALL
    w.append(("room_wall", box(x0, yc - h, x1, yc + h)))
    return w


def scene_xml(ws) -> str:
    geoms = []
    for name, (x0, y0, x1, y1) in ws:
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        sx, sy = (x1 - x0) / 2, (y1 - y0) / 2
        mat = "np_room_wall" if name == "room_wall" else "np_wall"
        geoms.append(
            f'      <geom name="{name}" type="box" pos="{cx:.4f} {cy:.4f} {H / 2:.4f}" '
            f'size="{sx:.4f} {sy:.4f} {H / 2:.4f}" material="{mat}"/>'
        )
    cx, cy = (X0 + X1) / 2, (Y0 + Y1) / 2
    return f"""<?xml version='1.0' encoding='utf-8'?>
<!-- Generated by authoring/make_world.py; edit that script, not this file. -->
<mujoco model="narrow_passages">
  <compiler angle="radian"/>
  <statistic center="{cx} {cy} 0.5"/>
  <visual>
    <global azimuth="-90" elevation="-70"/>
  </visual>
  <asset>
    <texture name="np_grid" type="2d" builtin="checker" rgb1=".78 .78 .76" rgb2=".70 .70 .68" width="512" height="512"/>
    <material name="np_floor" texture="np_grid" texrepeat="12 9" texuniform="false"/>
    <material name="np_wall" rgba=".85 .83 .78 1"/>
    <material name="np_room_wall" rgba=".12 .12 .12 1"/>
  </asset>
  <worldbody>
    <light pos="{cx} {cy} 6" dir="0 0 -1" directional="true" diffuse=".6 .6 .6"/>
    <geom name="floor" type="plane" pos="{cx} {cy} 0" size="{(X1 - X0) / 2 + 1} {(Y1 - Y0) / 2 + 1} 0.1" material="np_floor"/>
    <body name="walls">
{chr(10).join(geoms)}
    </body>
    <body name="person" mocap="true" pos="{PERSON_START[0]} {PERSON_START[1]} {PERSON_Z}">
      <geom name="person" type="sphere" size="{PERSON_R}" rgba="0.9 0.1 0.1 1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""


def write_map(ws) -> None:
    pad = 0.5
    ox, oy = X0 - pad, Y0 - pad
    nx = int(math.ceil((X1 - X0 + 2 * pad) / RES))
    ny = int(math.ceil((Y1 - Y0 + 2 * pad) / RES))
    occ = [[False] * nx for _ in range(ny)]
    for _, (x0, y0, x1, y1) in ws:
        # a cell is occupied when its centre lies inside the wall
        for j in range(ny):
            yc = oy + (j + 0.5) * RES
            if not (y0 <= yc <= y1):
                continue
            for i in range(nx):
                xc = ox + (i + 0.5) * RES
                if x0 <= xc <= x1:
                    occ[j][i] = True
    (WORLD / "map").mkdir(exist_ok=True)
    rows = []
    for j in reversed(range(ny)):   # PGM row 0 is the top (largest y)
        rows.append(bytes(0 if occ[j][i] else 254 for i in range(nx)))
    with open(WORLD / "map" / "map.pgm", "wb") as f:
        f.write(f"P5\n{nx} {ny}\n255\n".encode())
        f.write(b"".join(rows))
    (WORLD / "map" / "map.yaml").write_text(
        "# Generated by authoring/make_world.py\n"
        "image: map.pgm\nmode: trinary\n"
        f"resolution: {RES}\norigin: [{ox}, {oy}, 0]\n"
        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n"
    )


def main() -> None:
    ws = walls()
    (WORLD / "scene.xml").write_text(scene_xml(ws))
    write_map(ws)
    print(f"wrote {WORLD / 'scene.xml'} ({len(ws)} walls) and map/")


if __name__ == "__main__":
    main()
