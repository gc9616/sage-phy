"""The 'why you can't train in SAGE' exhibit: a Franka arm performs an expert demonstration that
needs the object to ROTATE -- it pushes a tall object over. Side by side, SAGE physics vs grounded,
with the IDENTICAL scripted arm motion:

  grounded : the object topples -- a successful demonstration.
  SAGE     : the angular-velocity cap (0.5 deg/s) forbids rotation, so the identical push cannot
             tip the object; it just stands there. The demo never succeeds.

The point: to train a manipulation policy you need at least one successful rollout -- a scripted
expert demo to imitate, or one reward-achieving episode for RL. Under SAGE's physics this task
cannot be completed at all, so there is nothing to learn from. That is the training blocker, shown
on a real arm (the quantitative version is the Isaac ablation + PPO tip task: 0% under SAGE).

SAGE physics here uses rl/sage_physics.sage_step: the object's angular velocity is clamped to
0.5 deg/s (SAGE's real MaxAngularVelocity, confirmed in Isaac) BEFORE position integration, so the
clamp faithfully forbids rotation even under the arm's rigid contact (a post-hoc clamp would leak).

    .venv-rl/Scripts/python rl/arm_flip.py
"""
import sys
from pathlib import Path

import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_demo import solve_ik, ARM
from sage_physics import sage_step, object_dofs

FRANKA_DIR = Path(__file__).resolve().parent / "franka"
ROOT = Path(__file__).resolve().parent.parent
TABLE_TOP = 0.40
OBJ_XY = np.array([0.52, 0.0])
OBJ_HW = 0.03          # half width/length (6 cm footprint)
OBJ_HH = 0.085         # half height (17 cm tall -> topples readily)


def _label(img, text, sub, rgb):
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    try:
        f1 = ImageFont.truetype("arialbd.ttf", 19); f2 = ImageFont.truetype("arial.ttf", 13)
    except OSError:
        f1 = ImageFont.load_default(); f2 = ImageFont.load_default()
    bar = np.tile(rgb, (28, im.width, 1)).astype(np.uint8)
    out = Image.fromarray(np.vstack([bar, np.asarray(im)]))
    dr = ImageDraw.Draw(out)
    dr.text((10, 4), text, fill=(255, 255, 255), font=f1)
    tw = dr.textlength(sub, font=f2)
    dr.text((im.width - tw - 10, 8), sub, fill=(240, 240, 240), font=f2)
    return np.asarray(out)


def build_xml():
    return f"""
<mujoco model="arm_flip">
  <include file="panda.xml"/>
  <statistic center="0.4 0 0.45" extent="1.1"/>
  <visual><global offwidth="640" offheight="520"/>
    <headlight diffuse="0.5 0.5 0.5" ambient="0.4 0.4 0.4"/></visual>
  <worldbody>
    <light pos="0.5 0 2.2" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <light pos="0.0 -0.6 1.6" dir="0.3 0.4 -1" diffuse="0.5 0.5 0.6"/>
    <geom type="plane" size="3 3 0.1" rgba="0.2 0.21 0.25 1"/>
    <geom type="box" pos="0.5 0 0.2" size="0.26 0.36 0.2" rgba="0.52 0.47 0.42 1"/>
    <body name="obj" pos="{OBJ_XY[0]} {OBJ_XY[1]} {TABLE_TOP+OBJ_HH}">
      <freejoint/>
      <geom type="box" size="{OBJ_HW} {OBJ_HW} {OBJ_HH}" mass="0.3"
            rgba="0.30 0.68 0.46 1" friction="1 0.02 0.001"/>
    </body>
  </worldbody>
</mujoco>"""


def run(physics):
    (FRANKA_DIR / "_flip_tmp.xml").write_text(build_xml())
    m = mujoco.MjModel.from_xml_path(str(FRANKA_DIR / "_flip_tmp.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
    obj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    dofs = object_dofs(m, ["obj"])
    sage = physics == "sage"
    r = mujoco.Renderer(m, 460, 560)
    cam = mujoco.MjvCamera(); cam.distance = 1.25; cam.azimuth = 152; cam.elevation = -16
    cam.lookat[:] = [0.5, 0.0, 0.5]
    frames = []

    def step():
        if sage:
            sage_step(m, d, dofs)       # SAGE caps (0.5 deg/s), clamped before integration
        else:
            mujoco.mj_step(m, d)

    def snap():
        r.update_scene(d, cam); frames.append(r.render().copy())

    def drive(qgoal, steps):
        q0 = d.ctrl[:ARM].copy()
        for k in range(steps):
            a = (k + 1) / steps
            d.ctrl[:ARM] = (1 - a) * q0 + a * qgoal
            d.ctrl[7] = 0          # gripper closed (push with the fist)
            step()
            if k % 2 == 0:
                snap()

    # push height: near the top of the object so the push creates a toppling moment
    push_z = TABLE_TOP + 2 * OBJ_HH - 0.02
    q_app = solve_ik(m, np.array([OBJ_XY[0] - 0.17, OBJ_XY[1], push_z]), d.qpos[:ARM])
    q_push = solve_ik(m, np.array([OBJ_XY[0] + 0.11, OBJ_XY[1], push_z]), q_app)
    q_away = solve_ik(m, np.array([OBJ_XY[0] - 0.05, OBJ_XY[1], push_z + 0.22]), q_push)

    d.ctrl[:ARM] = d.qpos[:ARM]
    for _ in range(20):            # settle
        step();
        if _ % 2 == 0: snap()
    drive(q_app, 110)              # approach beside the object, near its top
    drive(q_push, 150)             # sweep through -> topple (grounded) / slide (SAGE)
    drive(q_away, 70)              # retract so a past-tipping-point object falls freely
    for _ in range(120):           # let it fall / settle
        step();
        if _ % 2 == 0: snap()

    q = d.xquat[obj]; R = np.zeros(9); mujoco.mju_quat2Mat(R, q)
    up = R.reshape(3, 3) @ np.array([0, 0, 1.0])
    tilt = float(np.degrees(np.arccos(np.clip(up[2], -1, 1))))
    r.close()
    return frames, tilt


def main():
    halves, stats = [], {}
    for physics in ["sage", "grounded"]:
        fr, tilt = run(physics)
        stats[physics] = tilt
        print(f"{physics:9s}: object tilt {tilt:5.1f} deg  "
              f"{'TOPPLED (demo succeeds)' if tilt > 60 else 'stayed up (demo FAILS)'}")
        halves.append(fr)
    n = min(len(halves[0]), len(halves[1]))
    L = [_label(halves[0][i], "SAGE physics", f"object will not rotate  ({stats['sage']:.0f}deg)",
                [150, 60, 60]) for i in range(n)]
    G = [_label(halves[1][i], "Grounded physics", f"demo succeeds  ({stats['grounded']:.0f}deg)",
                [50, 120, 70]) for i in range(n)]
    h = L[0].shape[0]
    pad = np.full((h, 10, 3), 20, np.uint8)
    comb = [np.hstack([L[i], pad, G[i]]) for i in range(n)]
    comb = comb[::2]               # subsample to keep the web gif light
    comb = comb[:-40]              # drop the tail where the arm retracts off-frame (looks like it flies off)
    out = ROOT / "results/web/arm_flip.gif"
    imageio.mimsave(out, comb, duration=0.08, loop=0)
    print(f"wrote {out} ({len(comb)} frames)  SAGE={stats['sage']:.0f}deg  grounded={stats['grounded']:.0f}deg")


if __name__ == "__main__":
    main()
