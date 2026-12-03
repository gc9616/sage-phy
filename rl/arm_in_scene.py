"""The payoff demo: a Franka arm picks a real SAGE cup off a tabletop crowded with that cup's
actual SAGE neighbours, two ways:
  RAW   = SAGE as shipped -- neighbours keep their original (interpenetrating) placement, so under
          real physics they topple/scatter across the workspace and can knock the target.
  FIXED = our cull -- the unstable neighbours are removed; the arm grasps the cup on a clean table.

The arm base is on the floor; a table in front holds the cup + neighbours at a reachable height
(the arm reaches DOWN). We first let the scene settle under real physics (RAW -> mess, FIXED ->
calm), then run the SAME scripted pick on both. Side-by-side video.

    .venv-rl/Scripts/python rl/arm_in_scene.py --scene 20251214_053356_layout_8f781783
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
from scene_mjc import is_furniture, auto_cull
from arm_demo import solve_ik, ARM

ROOT = Path(__file__).resolve().parent.parent
FRANKA_DIR = Path(__file__).resolve().parent / "franka"
TABLE_TOP = 0.12
TARGET_XY = np.array([0.52, 0.0])    # target cup here, in front of the arm
REACH_R = 0.33                        # keep neighbours within this of the target (arm workspace)


def build(scene, config, target_type, cull_ids):
    layout = json.loads(next((ROOT / "data/sage/scenes" / scene).glob("layout_*.json")).read_text())
    objs = [o for r in layout["rooms"] for o in r["objects"]]
    # target: a genuinely gripper-sized item (e.g. a metal can / shaker, <=6.5 cm wide) of the
    # requested type, with the most manipuland neighbours (most dramatic RAW).
    cull_ids = set(cull_ids)
    picks = [o for o in objs if target_type in o["type"].lower()
             and min(o["dimensions"]["width"], o["dimensions"]["length"]) <= 0.067]

    def ncount(c):
        cp = np.array([c["position"]["x"], c["position"]["y"]])
        return sum(1 for o in objs if o["id"] != c["id"] and not is_furniture(o["type"])
                   and np.linalg.norm(np.array([o["position"]["x"], o["position"]["y"]]) - cp) < 0.3)
    target = max(picks, key=ncount)
    tp = np.array([target["position"]["x"], target["position"]["y"]])
    td = target["dimensions"]; thz = td["height"] / 2
    radius = min(td["width"], td["length"]) / 2    # grippable radius (min dim, fits the 8 cm jaw)

    items, n_nb = [], 0
    items.append(f'<body name="cup" pos="{TARGET_XY[0]} {TARGET_XY[1]} {TABLE_TOP+thz}"><freejoint/>'
                 f'<geom type="cylinder" size="{radius} {thz*0.95}" '
                 f'mass="{max(target.get("mass",0.15),0.05)}" rgba="0.3 0.85 0.5 1"/></body>')
    for o in objs:
        if o["id"] == target["id"] or is_furniture(o["type"]):
            continue
        od = o["dimensions"]
        if od["height"] > 0.18:          # skip tall context objects (bottles/stands) that would
            continue                      # block any top-down grasp regardless of physics
        op = np.array([o["position"]["x"], o["position"]["y"]])
        off = op - tp
        if np.linalg.norm(off) > REACH_R:
            continue
        ohz = od["height"] / 2
        x, y = TARGET_XY[0] + off[0], TARGET_XY[1] + off[1]
        oz = TABLE_TOP + (o["position"]["z"] - target["position"]["z"]) + ohz
        dist = np.linalg.norm(off)
        if config == "fixed" and o["id"] in cull_ids:
            # our critic's cull — exactly the objects that drift/fall under real physics (from
            # scene_mjc.auto_cull, which settles the real scene and removes what moves). Nothing else.
            continue
        items.append(f'<body name="nb{n_nb}" pos="{x} {y} {max(oz,TABLE_TOP+ohz)}"><freejoint/>'
                     f'<geom type="box" size="{od["width"]/2*0.8} {od["length"]/2*0.8} {ohz*0.9}" '
                     f'mass="{max(o.get("mass",0.15),0.05)}" rgba="0.78 0.42 0.36 1"/></body>')
        n_nb += 1
    xml = f"""
<mujoco model="arm_in_scene">
  <include file="panda.xml"/>
  <visual><global offwidth="640" offheight="520"/><headlight diffuse="0.5 0.5 0.5" ambient="0.4 0.4 0.4"/></visual>
  <worldbody>
    <geom type="plane" size="4 4 0.1" rgba="0.26 0.27 0.32 1"/>
    <light pos="0.5 0.3 2.2" dir="-0.1 -0.1 -1" diffuse="0.9 0.9 0.9"/>
    <light pos="0.0 -0.6 1.6" dir="0.3 0.4 -1" diffuse="0.5 0.5 0.6"/>
    <geom type="box" pos="{TARGET_XY[0]} {TARGET_XY[1]} {TABLE_TOP/2}" size="0.34 0.4 {TABLE_TOP/2}"
          rgba="0.55 0.5 0.44 1"/>
    {''.join(items)}
  </worldbody>
</mujoco>"""
    return xml, TABLE_TOP + thz, n_nb


def run_config(scene, config, cam, target_type, cull_ids):
    xml, cz, n_nb = build(scene, config, target_type, cull_ids)
    (FRANKA_DIR / "_arm_scene_tmp.xml").write_text(xml)
    m = mujoco.MjModel.from_xml_path(str(FRANKA_DIR / "_arm_scene_tmp.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 460, 560); frames = []
    cup = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cup")

    def snap():
        r.update_scene(d, cam); frames.append(r.render().copy())

    # 1) settle: RAW neighbours fall/scatter; FIXED stays calm
    for k in range(70):
        d.ctrl[7] = 255; mujoco.mj_step(m, d)
        if k % 2 == 0:
            snap()
    # 2) scripted pick — use the LIVE object centre after settle, and grasp a touch BELOW centre
    #    (the hand-frame grasp point sits ~6.5 cm above where the fingers actually close).
    ccz = float(d.xpos[cup][2])
    cxy = d.xpos[cup][:2].copy()
    q_above = solve_ik(m, np.array([cxy[0], cxy[1], ccz + 0.16]), d.qpos[:ARM])
    q_at = solve_ik(m, np.array([cxy[0], cxy[1], ccz - 0.06]), q_above)
    q_lift = solve_ik(m, np.array([cxy[0], cxy[1], ccz + 0.30]), q_at)

    def drive(qgoal, grip_open, steps):
        q0 = d.ctrl[:ARM].copy()
        for k in range(steps):
            a = (k + 1) / steps
            d.ctrl[:ARM] = (1 - a) * q0 + a * qgoal
            d.ctrl[7] = 255 if grip_open else 0
            mujoco.mj_step(m, d)
            if k % 2 == 0:
                snap()

    d.ctrl[:ARM] = d.qpos[:ARM]
    drive(q_above, True, 110); drive(q_at, True, 130)   # longer descend so the arm arrives
    for _ in range(60):
        d.ctrl[7] = 0; mujoco.mj_step(m, d)
        if _ % 2 == 0: snap()
    drive(q_lift, False, 130)
    lift = float(d.xpos[cup][2] - ccz)
    r.close()
    return frames, lift, n_nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="20251213_204605_layout_6893f470")
    ap.add_argument("--target", default="metalcan")
    a = ap.parse_args()
    cam = mujoco.MjvCamera(); cam.distance = 1.55; cam.azimuth = 138; cam.elevation = -22
    cam.lookat[:] = [0.45, 0.0, 0.22]
    cull_ids, _ = auto_cull(a.scene)   # the real critic: settle the scene, cull what drifts
    print(f"critic culls {len(cull_ids)} unstable objects from the full scene")
    out = {}
    halves = []
    for config in ["raw", "fixed"]:
        fr, lift, n_nb = run_config(a.scene, config, cam, a.target, cull_ids)
        out[config] = (lift, n_nb)
        print(f"{config:5s}: {n_nb} neighbours, cup lifted {lift*100:.1f} cm "
              f"({'SUCCESS' if lift > 0.06 else 'FAILED'})")
        halves.append(fr)
    n = min(len(halves[0]), len(halves[1]))
    bar_l = np.tile([90, 42, 42], (22, halves[0][0].shape[1], 1)).astype(np.uint8)
    bar_r = np.tile([42, 85, 55], (22, halves[1][0].shape[1], 1)).astype(np.uint8)
    pad = np.full((halves[0][0].shape[0] + 22, 8, 3), 20, np.uint8)
    comb = [np.hstack([np.vstack([bar_l, halves[0][i]]), pad, np.vstack([bar_r, halves[1][i]])])
            for i in range(n)]
    imageio.mimsave("results/web/arm_raw_vs_fixed.gif", comb, duration=0.05, loop=0)
    print(f"wrote results/web/arm_raw_vs_fixed.gif ({n} frames)")


if __name__ == "__main__":
    main()
