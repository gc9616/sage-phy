"""The payoff: a Franka arm picks a real SAGE cup, with the scene reconstructed two ways:
  RAW   = SAGE as shipped (original placement; under real physics the clutter destabilises).
  FIXED = our cull + ground (stable).
Same scripted pick on both -> side-by-side video. In FIXED the arm grasps & lifts the cup; in RAW
the unstable neighbours disrupt it.

The Franka model is origin-anchored (~0.85 m reach), so we TRANSLATE the whole SAGE scene by a
fixed offset that brings the target cup ~0.5 m in front of the arm (we don't move the robot).
Honest MuJoCo reconstruction (boxes); Franka from mujoco_menagerie.

    .venv-rl/Scripts/python rl/arm_in_scene.py --scene 20251213_150708_layout_188d1c83
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import mujoco
import imageio.v2 as imageio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_mjc import auto_cull, is_furniture
from arm_demo import solve_ik, ARM

ROOT = Path(__file__).resolve().parent.parent
FRANKA = (Path(__file__).resolve().parent / "franka" / "panda.xml").as_posix()
REACH = np.array([0.5, 0.0])          # put the target cup here, in front of the arm base


def geoms_for(layout, offset, cull, drop):
    """MJCF snippets for the scene: static furniture + dynamic manipulands, shifted by offset,
    excluding culled + the target (added separately)."""
    static, dynamic = [], []
    import math
    for r in layout["rooms"]:
        for o in r["objects"]:
            if o["id"] in cull or o["id"] == drop:
                continue
            d = o["dimensions"]; p = o["position"]
            s = 0.85
            hx, hy, hz = d["width"]/2*s, d["length"]/2*s, d["height"]/2*s
            x, y = p["x"]+offset[0], p["y"]+offset[1]
            cz = p["z"]+hz
            yaw = math.radians((o.get("rotation") or {}).get("z", 0.0))
            q = f"{math.cos(yaw/2)} 0 0 {math.sin(yaw/2)}"
            size = f"{max(hx,0.01)} {max(hy,0.01)} {max(hz,0.01)}"
            if is_furniture(o["type"]):
                static.append(f'<geom type="box" pos="{x} {y} {cz}" quat="{q}" size="{size}" rgba="0.45 0.46 0.52 1"/>')
            else:
                dynamic.append(f'<body name="{o["id"]}" pos="{x} {y} {cz}" quat="{q}"><freejoint/>'
                               f'<geom type="box" size="{size}" mass="{max(o.get("mass",0.2),0.03)}" '
                               f'rgba="0.4 0.55 0.65 1"/></body>')
    return "\n".join(static), "\n".join(dynamic)


def build(scene, config):
    layout = json.loads(next((ROOT / "data/sage/scenes" / scene).glob("layout_*.json")).read_text())
    objs = [o for r in layout["rooms"] for o in r["objects"]]
    cups = [o for o in objs if "cup" in o["type"].lower()
            and min(o["dimensions"]["width"], o["dimensions"]["length"]) < 0.10]
    target = cups[0]
    tp = np.array([target["position"]["x"], target["position"]["y"]])
    offset = REACH - tp                       # shift so target lands at REACH in front of arm
    cull = auto_cull(scene)[0] if config == "fixed" else []
    static, dynamic = geoms_for(layout, offset, cull, target["id"])
    td = target["dimensions"]; hz = td["height"]/2
    cup = (f'<body name="cup" pos="{REACH[0]} {REACH[1]} {target["position"]["z"]+hz}"><freejoint/>'
           f'<geom type="box" size="{td["width"]/2*0.8} {td["length"]/2*0.8} {hz*0.9}" '
           f'mass="{max(target.get("mass",0.2),0.05)}" rgba="0.3 0.8 0.5 1"/></body>')
    xml = f"""
<mujoco model="arm_in_scene">
  <include file="panda.xml"/>
  <visual><global offwidth="640" offheight="480"/></visual>
  <worldbody>
    <geom type="plane" size="8 8 0.1" rgba="0.2 0.21 0.25 1"/>
    <light pos="0.5 0 3" dir="0 0 -1"/>
    {static}
    {dynamic}
    {cup}
  </worldbody>
</mujoco>"""
    cz = target["position"]["z"] + hz
    return xml, cz


def pick_sequence(m, d, frames, r, cam, cz):
    cup = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cup")
    cxy = d.xpos[cup][:2].copy()

    def drive(qgoal, grip_open, steps):
        q0 = d.ctrl[:ARM].copy()
        for k in range(steps):
            a = (k+1)/steps
            d.ctrl[:ARM] = (1-a)*q0 + a*qgoal
            d.ctrl[7] = 255 if grip_open else 0
            mujoco.mj_step(m, d)
            if k % 2 == 0:
                r.update_scene(d, cam); frames.append(r.render().copy())

    q_above = solve_ik(m, np.array([cxy[0], cxy[1], cz+0.12]), d.qpos[:ARM])
    q_at    = solve_ik(m, np.array([cxy[0], cxy[1], cz+0.002]), q_above)
    q_lift  = solve_ik(m, np.array([cxy[0], cxy[1], cz+0.20]), q_at)
    d.ctrl[:ARM] = d.qpos[:ARM]
    drive(q_above, True, 120); drive(q_at, True, 100)
    for _ in range(50):
        d.ctrl[7] = 0; mujoco.mj_step(m, d)
        if _ % 2 == 0: r.update_scene(d, cam); frames.append(r.render().copy())
    drive(q_lift, False, 110)
    return float(d.xpos[cup][2] - cz)    # lift height achieved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="20251213_150708_layout_188d1c83")
    a = ap.parse_args()
    cam = mujoco.MjvCamera(); cam.distance = 1.9; cam.azimuth = 140; cam.elevation = -20
    cam.lookat[:] = [0.35, 0.0, 0.4]
    halves = []
    for config in ["raw", "fixed"]:
        xml, cz = build(a.scene, config)
        # write beside panda.xml so its relative meshdir (assets/) resolves
        tmp = Path(FRANKA).parent / "_arm_scene_tmp.xml"
        tmp.write_text(xml)
        m = mujoco.MjModel.from_xml_path(str(tmp)); d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
        r = mujoco.Renderer(m, 400, 520); frames = []
        lift = pick_sequence(m, d, frames, r, cam, cz)
        r.close()
        print(f"{config:5s}: cup lifted {lift*100:.1f} cm")
        halves.append(frames)
    n = min(len(halves[0]), len(halves[1]))
    pad = np.full((halves[0][0].shape[0], 6, 3), 20, np.uint8)
    comb = [np.hstack([halves[0][i], pad, halves[1][i]]) for i in range(n)]
    imageio.mimsave("results/web/arm_raw_vs_fixed.gif", comb, duration=0.05, loop=0)
    print(f"wrote results/web/arm_raw_vs_fixed.gif ({n} frames)")


if __name__ == "__main__":
    main()
