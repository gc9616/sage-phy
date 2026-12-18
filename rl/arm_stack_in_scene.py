"""Stacking in a real SAGE scene, using REAL scene objects (not synthetic blocks): find two
similar-sized, gripper-width manipulands in the scene's own layout and stack one on the other,
amid the scene's actual clutter/furniture, RAW (SAGE-as-shipped neighbours, interpenetrating) vs
FIXED (our cull). Reuses the same scripted pick-stack-release-retreat waypoint pattern already
proven reliable in the synthetic curriculum (20/20, 1.17cm under grounded physics).

    .venv-rl/Scripts/python rl/arm_stack_in_scene.py --scene 20251213_204605_layout_6893f470
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import mujoco
import imageio.v2 as imageio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_mjc import is_furniture, auto_cull
from arm_demo import solve_ik, ARM, hand_ee

ROOT = Path(__file__).resolve().parent.parent
FRANKA_DIR = Path(__file__).resolve().parent / "franka"
TABLE_TOP = 0.12
ANCHOR_XY = np.array([0.52, 0.0])
REACH_R = 0.33


def find_pair(objs, prefer_type=None):
    """Two manipulands of near-identical size, both grippable (<=6.7cm narrow dim, matching the
    panda's ~8cm jaw opening) and short enough to top-down grasp without hitting the gripper body.
    Height matters more than it first looks: the palm sits ~10cm above the fingertips, so anything
    taller than ~8cm leaves almost no clearance before the palm hits the object's own rim at the
    same moment the fingers reach grasping depth (confirmed directly: a 12.3cm can stalled the
    descent 6-7cm short of a kinematically-valid, perfectly-converged IK target, consistently,
    regardless of grasp depth or approach path -- the palm was the obstruction, not the fingers).

    `prefer_type` bypasses the is_furniture() substring filter for one exact type string -- some
    real manipulands have names that happen to contain a furniture keyword (e.g. "candleshelf1"
    matches "shelf") and get wrongly excluded; this lets a caller who already knows an object is
    genuinely graspable select it directly instead of patching the shared furniture heuristic."""
    if prefer_type is not None:
        matches = [o for o in objs if o["type"] == prefer_type]
        if len(matches) >= 2:
            # closest pair by xy distance -- a scene can have more than 2 of the same type
            # scattered across different spots, and we want ones actually sitting together.
            best_pair, best_d = None, None
            for i, a in enumerate(matches):
                for b in matches[i + 1:]:
                    dx = a["position"]["x"] - b["position"]["x"]
                    dy = a["position"]["y"] - b["position"]["y"]
                    dist = (dx * dx + dy * dy) ** 0.5
                    if best_d is None or dist < best_d:
                        best_d, best_pair = dist, (a, b)
            return best_pair
    cands = [o for o in objs if not is_furniture(o)
             and o["dimensions"]["height"] <= 0.08
             and min(o["dimensions"]["width"], o["dimensions"]["length"]) <= 0.067]
    best = None
    for i, a in enumerate(cands):
        for b in cands[i + 1:]:
            da, db = a["dimensions"], b["dimensions"]
            diff = (abs(da["width"] - db["width"]) + abs(da["length"] - db["length"])
                    + abs(da["height"] - db["height"]))
            if best is None or diff < best[0]:
                best = (diff, a, b)
    return best[1], best[2]


def build(scene, config, cull_ids, bottom, top):
    layout = json.loads(next((ROOT / "data/sage/scenes" / scene).glob("layout_*.json")).read_text())
    objs = [o for r in layout["rooms"] for o in r["objects"]]
    cull_ids = set(cull_ids)
    center = np.mean([[o["position"]["x"], o["position"]["y"]] for o in objs
                       if not is_furniture(o)], axis=0)

    def obj_geom(o, name, xy, z, rgba):
        d = o["dimensions"]
        r = min(d["width"], d["length"]) / 2
        hz = d["height"] / 2
        mass = max(o.get("mass", 0.15), 0.05)
        # no contype/conaffinity override here (default 1/1) -- this script grasps via REAL
        # physical contact between the panda's fingers and the object, unlike the kinematic
        # teleport-grasp environments elsewhere in this project where contype=2/conaffinity=2 is
        # used specifically to DISABLE arm-object collision. Copy-pasting that bitmask here made
        # the fingers pass clean through every object with zero contact (confirmed directly: the
        # object never moved at all, regardless of how precisely the descent target was tuned,
        # because the fingers and the can were never colliding to begin with).
        return (f'<body name="{name}" pos="{xy[0]} {xy[1]} {z}"><freejoint/>'
                f'<geom type="cylinder" size="{r} {hz}" mass="{mass}" friction="1 0.02 0.001" '
                f'rgba="{rgba}"/></body>', r, hz)

    bottom_xy = ANCHOR_XY + np.array([0.0, -0.07])
    top_xy = ANCHOR_XY + np.array([0.0, 0.07])
    bg, br, bhz = obj_geom(bottom, "blk0", bottom_xy, TABLE_TOP + bottom["dimensions"]["height"] / 2,
                            "0.3 0.68 0.46 1")
    tg, tr, thz = obj_geom(top, "blk1", top_xy, TABLE_TOP + top["dimensions"]["height"] / 2,
                            "0.3 0.68 0.46 1")
    items = [bg, tg]
    n_nb = 0
    for o in objs:
        if o["id"] in (bottom["id"], top["id"]) or is_furniture(o):
            continue
        od = o["dimensions"]
        if od["height"] > 0.18:
            continue
        op = np.array([o["position"]["x"], o["position"]["y"]])
        off = op - center
        if np.linalg.norm(off) > REACH_R:
            continue
        ohz = od["height"] / 2
        x, y = ANCHOR_XY[0] + off[0], ANCHOR_XY[1] + off[1]
        if (np.linalg.norm([x - bottom_xy[0], y - bottom_xy[1]]) < 0.1 or
                np.linalg.norm([x - top_xy[0], y - top_xy[1]]) < 0.1):
            continue
        if config == "fixed" and o["id"] in cull_ids:
            continue
        items.append(f'<body name="nb{n_nb}" pos="{x} {y} {TABLE_TOP+ohz}"><freejoint/>'
                     f'<geom type="box" size="{od["width"]/2*0.8} {od["length"]/2*0.8} {ohz*0.9}" '
                     f'mass="{max(o.get("mass",0.15),0.05)}" rgba="0.78 0.42 0.36 1" '
                     f'contype="1" conaffinity="3"/></body>')
        n_nb += 1
    xml = f"""
<mujoco model="arm_stack_in_scene">
  <include file="panda.xml"/>
  <visual><global offwidth="640" offheight="520"/><headlight diffuse="0.5 0.5 0.5" ambient="0.4 0.4 0.4"/></visual>
  <worldbody>
    <geom type="plane" size="4 4 0.1" rgba="0.26 0.27 0.32 1" contype="1" conaffinity="3"/>
    <light pos="0.5 0.3 2.2" dir="-0.1 -0.1 -1" diffuse="0.9 0.9 0.9"/>
    <light pos="0.0 -0.6 1.6" dir="0.3 0.4 -1" diffuse="0.5 0.5 0.6"/>
    <geom type="box" pos="{ANCHOR_XY[0]} {ANCHOR_XY[1]+0.05} {TABLE_TOP/2}" size="0.34 0.4 {TABLE_TOP/2}"
          rgba="0.55 0.5 0.44 1" contype="1" conaffinity="3"/>
    {''.join(items)}
  </worldbody>
</mujoco>"""
    return xml, n_nb, br, bhz, tr, thz


def run_config(scene, config, cam, cull_ids, bottom, top):
    xml, n_nb, br, bhz, tr, thz = build(scene, config, cull_ids, bottom, top)
    (FRANKA_DIR / "_arm_stack_scene_tmp.xml").write_text(xml)
    m = mujoco.MjModel.from_xml_path(str(FRANKA_DIR / "_arm_stack_scene_tmp.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 460, 560); frames = []
    blk0 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "blk0")
    blk1 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "blk1")

    def snap():
        r.update_scene(d, cam); frames.append(r.render().copy())

    for k in range(70):
        d.ctrl[7] = 255; mujoco.mj_step(m, d)
        if k % 2 == 0:
            snap()

    c0 = d.xpos[blk1].copy()   # pick the TOP-sized item (blk1) off its spot...
    # grasp depth scales with the object's own height, same spirit as arm_in_scene.py's proven
    # "ccz - 0.06" offset for its cup, just generalized so it still makes sense for objects of
    # a different height.
    grasp_depth = min(0.06, thz * 0.9)
    q_above0 = solve_ik(m, np.array([c0[0], c0[1], c0[2] + 0.16]), d.qpos[:ARM])
    q_at0 = solve_ik(m, np.array([c0[0], c0[1], c0[2] - grasp_depth]), q_above0)
    q_lift0 = solve_ik(m, np.array([c0[0], c0[1], c0[2] + 0.30]), q_at0)
    c1 = d.xpos[blk0].copy()  # ...and place it on top of the bottom item
    stack_xy = c1[:2]
    stack_z = c1[2] + bhz + thz
    q_above1 = solve_ik(m, np.array([stack_xy[0], stack_xy[1], stack_z + 0.20]), q_lift0)
    q_place = solve_ik(m, np.array([stack_xy[0], stack_xy[1], stack_z - 0.005]), q_above1)
    q_retreat = solve_ik(m, np.array([stack_xy[0], stack_xy[1], stack_z + 0.30]), q_place)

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
    drive(q_above0, True, 110); drive(q_at0, True, 130)
    for _ in range(60):
        d.ctrl[7] = 0; mujoco.mj_step(m, d)
        if _ % 2 == 0: snap()
    drive(q_lift0, False, 130)
    drive(q_above1, False, 130)
    drive(q_place, False, 110)
    for _ in range(60):
        d.ctrl[7] = 255; mujoco.mj_step(m, d)
        if _ % 2 == 0: snap()
    drive(q_retreat, True, 110)

    p_bottom = d.xpos[blk0].copy()
    p_top = d.xpos[blk1].copy()
    stacked = (abs(p_top[2] - (p_bottom[2] + bhz + thz)) < 0.02 and
               np.linalg.norm(p_top[:2] - p_bottom[:2]) < 0.025)
    r.close()
    return frames, stacked, n_nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="20251213_204447_layout_ba962211")
    ap.add_argument("--prefer-type", default="candleshelf1")
    a = ap.parse_args()
    layout = json.loads(next((ROOT / "data/sage/scenes" / a.scene).glob("layout_*.json")).read_text())
    objs = [o for r in layout["rooms"] for o in r["objects"]]
    bottom, top = find_pair(objs, prefer_type=a.prefer_type)
    print(f"stacking pair: {bottom['type']} ({bottom['id']}) <- {top['type']} ({top['id']})",
          flush=True)
    cam = mujoco.MjvCamera(); cam.distance = 1.55; cam.azimuth = 138; cam.elevation = -22
    cam.lookat[:] = [0.45, 0.0, 0.22]
    cull_ids, _ = auto_cull(a.scene)
    print(f"critic culls {len(cull_ids)} unstable objects from the full scene", flush=True)
    halves = []
    for config in ["raw", "fixed"]:
        fr, stacked, n_nb = run_config(a.scene, config, cam, cull_ids, bottom, top)
        print(f"{config:5s}: {n_nb} neighbours, stacked={'SUCCESS' if stacked else 'FAILED'}",
              flush=True)
        halves.append(fr)
    n = min(len(halves[0]), len(halves[1]))
    bar_l = np.tile([90, 42, 42], (22, halves[0][0].shape[1], 1)).astype(np.uint8)
    bar_r = np.tile([42, 85, 55], (22, halves[1][0].shape[1], 1)).astype(np.uint8)
    pad = np.full((halves[0][0].shape[0] + 22, 8, 3), 20, np.uint8)
    comb = [np.hstack([np.vstack([bar_l, halves[0][i]]), pad, np.vstack([bar_r, halves[1][i]])])
            for i in range(n)]
    duration_ms = max(20, min(500, round(15000 / max(n, 1))))
    out_dir = ROOT / "results" / "web"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "arm_stack_raw_vs_fixed.gif"
    imageio.mimsave(str(out_path), comb, duration=duration_ms, loop=0)
    print(f"wrote {out_path.relative_to(ROOT)} ({n} frames)", flush=True)


if __name__ == "__main__":
    main()
