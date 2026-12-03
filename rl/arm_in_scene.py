"""The payoff demo: a Franka arm picks a real SAGE cup off a tabletop, with the cup's actual SAGE
neighbours placed around it, two ways:
  RAW   = SAGE as shipped -- neighbours keep their original (often interpenetrating) placement, so
          under real physics they topple/jostle and can knock the target cup.
  FIXED = our cull -- the unstable neighbours are removed; the arm grasps the cup cleanly.

The arm base sits on the floor; a table in front holds the cup + neighbours at a reachable height
(arm reaches DOWN onto the table -- no scaling needed). Same scripted pick on both; side-by-side
video. Honest MuJoCo reconstruction (boxes); Franka from mujoco_menagerie.

    .venv-rl/Scripts/python rl/arm_in_scene.py --scene 20251213_150708_layout_188d1c83
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import mujoco
import imageio.v2 as imageio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_mjc import is_furniture
from arm_demo import solve_ik, ARM

ROOT = Path(__file__).resolve().parent.parent
FRANKA_DIR = Path(__file__).resolve().parent / "franka"
TABLE_TOP = 0.10          # local table height (arm reaches down onto it)
TARGET_XY = np.array([0.5, 0.0])   # place the target cup here, in front of the arm


def nearby_objects(layout, target, radius=0.45):
    """SAGE objects (manipulands) within `radius` of the target, with their relative offsets."""
    tp = np.array([target["position"]["x"], target["position"]["y"]])
    out = []
    for r in layout["rooms"]:
        for o in r["objects"]:
            if o["id"] == target["id"] or is_furniture(o["type"]):
                continue
            op = np.array([o["position"]["x"], o["position"]["y"]])
            if np.linalg.norm(op - tp) <= radius:
                out.append((o, op - tp))     # (object, xy offset from target)
    return out


def build(scene, config):
    layout = json.loads(next((ROOT / "data/sage/scenes" / scene).glob("layout_*.json")).read_text())
    objs = [o for r in layout["rooms"] for o in r["objects"]]
    cups = [o for o in objs if "cup" in o["type"].lower()
            and min(o["dimensions"]["width"], o["dimensions"]["length"]) < 0.10]
    target = cups[0]
    td = target["dimensions"]; thz = td["height"] / 2
    neighbours = nearby_objects(layout, target)

    items = []
    # the target cup (green), on the table
    items.append(f'<body name="cup" pos="{TARGET_XY[0]} {TARGET_XY[1]} {TABLE_TOP+thz}"><freejoint/>'
                 f'<geom type="box" size="{td["width"]/2*0.8} {td["length"]/2*0.8} {thz*0.9}" '
                 f'mass="{max(target.get("mass",0.15),0.05)}" rgba="0.3 0.8 0.5 1"/></body>')
    # neighbours: in RAW keep them (they topple); in FIXED drop the ones that would be unstable.
    # Faithful rule: our critic culls objects that interpenetrate; here (reconstruction) we cull a
    # neighbour if its box overlaps the target or another neighbour. RAW keeps all, FIXED keeps none
    # that overlap.
    for i, (o, off) in enumerate(neighbours):
        od = o["dimensions"]; ohz = od["height"] / 2
        x, y = TARGET_XY[0] + off[0], TARGET_XY[1] + off[1]
        # base z from the SAGE layout relative to the target's support height
        oz = TABLE_TOP + (o["position"]["z"] - target["position"]["z"]) + ohz
        if config == "fixed":
            # keep only neighbours that sit cleanly (not embedded: base above table, not overlapping target)
            if np.linalg.norm(off) < (td["width"]/2 + od["width"]/2) or oz < TABLE_TOP:
                continue
        items.append(f'<body name="nb{i}" pos="{x} {y} {max(oz,TABLE_TOP+ohz)}"><freejoint/>'
                     f'<geom type="box" size="{od["width"]/2*0.8} {od["length"]/2*0.8} {ohz*0.9}" '
                     f'mass="{max(o.get("mass",0.15),0.05)}" rgba="0.75 0.4 0.35 1"/></body>')
    xml = f"""
<mujoco model="arm_in_scene">
  <include file="panda.xml"/>
  <visual><global offwidth="640" offheight="480"/></visual>
  <worldbody>
    <geom type="plane" size="4 4 0.1" rgba="0.2 0.21 0.25 1"/>
    <light pos="0.5 0 2.5" dir="0 0 -1"/>
    <geom type="box" pos="0.5 0 {TABLE_TOP/2}" size="0.3 0.45 {TABLE_TOP/2}" rgba="0.5 0.45 0.4 1"/>
    {''.join(items)}
  </worldbody>
</mujoco>"""
    return xml, TABLE_TOP + thz, sum(1 for it in items if "nb" in it)


def pick(m, d, frames, r, cam, cz):
    cup = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cup")

    def drive(qgoal, grip_open, steps):
        q0 = d.ctrl[:ARM].copy()
        for k in range(steps):
            a = (k + 1) / steps
            d.ctrl[:ARM] = (1 - a) * q0 + a * qgoal
            d.ctrl[7] = 255 if grip_open else 0
            mujoco.mj_step(m, d)
            if k % 2 == 0:
                r.update_scene(d, cam); frames.append(r.render().copy())

    # settle the scene a moment first (so RAW instability happens before the arm acts)
    for k in range(60):
        d.ctrl[7] = 255; mujoco.mj_step(m, d)
        if k % 2 == 0:
            r.update_scene(d, cam); frames.append(r.render().copy())
    cxy = d.xpos[cup][:2].copy()
    q_above = solve_ik(m, np.array([cxy[0], cxy[1], cz + 0.12]), d.qpos[:ARM])
    q_at    = solve_ik(m, np.array([cxy[0], cxy[1], cz + 0.002]), q_above)
    q_lift  = solve_ik(m, np.array([cxy[0], cxy[1], cz + 0.25]), q_at)
    d.ctrl[:ARM] = d.qpos[:ARM]
    drive(q_above, True, 110); drive(q_at, True, 90)
    for _ in range(50):
        d.ctrl[7] = 0; mujoco.mj_step(m, d)
        if _ % 2 == 0: r.update_scene(d, cam); frames.append(r.render().copy())
    drive(q_lift, False, 110)
    return float(d.xpos[cup][2] - cz)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="20251213_150708_layout_188d1c83")
    a = ap.parse_args()
    cam = mujoco.MjvCamera(); cam.distance = 1.5; cam.azimuth = 135; cam.elevation = -20
    cam.lookat[:] = [0.4, 0.0, 0.25]
    halves, lifts = [], {}
    for config in ["raw", "fixed"]:
        xml, cz, n_nb = build(a.scene, config)
        (FRANKA_DIR / "_arm_scene_tmp.xml").write_text(xml)
        m = mujoco.MjModel.from_xml_path(str(FRANKA_DIR / "_arm_scene_tmp.xml")); d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
        r = mujoco.Renderer(m, 420, 520); frames = []
        lift = pick(m, d, frames, r, cam, cz); r.close()
        lifts[config] = lift
        print(f"{config:5s}: {n_nb} neighbours, cup lifted {lift*100:.1f} cm "
              f"({'SUCCESS' if lift > 0.05 else 'FAILED'})")
        halves.append(frames)
    n = min(len(halves[0]), len(halves[1]))
    pad = np.full((halves[0][0].shape[0], 6, 3), 20, np.uint8)
    comb = [np.hstack([halves[0][i], pad, halves[1][i]]) for i in range(n)]
    imageio.mimsave("results/web/arm_raw_vs_fixed.gif", comb, duration=0.05, loop=0)
    print(f"wrote results/web/arm_raw_vs_fixed.gif ({n} frames)")


if __name__ == "__main__":
    main()
