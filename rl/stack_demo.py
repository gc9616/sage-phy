"""Stacking under SAGE physics vs grounded physics -- the task that exposes SAGE's flaw.

A four-block tower is built, then an IDENTICAL disturbance (a nudge at SAGE's own 0.5 m/s velocity
cap) hits it. The nudge is byte-for-byte the same in both runs; only the scene physics differs:

  SAGE      : per-step angular + linear velocity caps (0.5) and heavy damping on every object
              (exactly what SAGE's loader bakes on). The tower CANNOT be knocked over -- the caps
              freeze the rotation a topple needs, so SAGE certifies it "stable".
  grounded  : caps lifted, light damping. The same nudge topples the tower -- the honest outcome.

Why this matters: push and pick-and-place need only translation, so they train fine under SAGE.
Stacking's whole point is balance + disturbance-resistance -- exactly what SAGE's frozen physics
fakes. Static stability is the wrong bar for embodied AI.

    .venv-rl/Scripts/python rl/stack_demo.py
"""
from pathlib import Path

import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent


def _label(img, text, sub):
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    try:
        f1 = ImageFont.truetype("arialbd.ttf", 19); f2 = ImageFont.truetype("arial.ttf", 13)
    except OSError:
        f1 = ImageFont.load_default(); f2 = ImageFont.load_default()
    dr.text((10, 3), text, fill=(255, 255, 255), font=f1)
    w = im.width
    tw = dr.textlength(sub, font=f2)
    dr.text((w - tw - 10, 7), sub, fill=(235, 235, 235), font=f2)
    return np.asarray(im)
HALF = 0.03                       # 6 cm blocks
N = 4
COLORS = ["0.30 0.68 0.46 1", "0.90 0.64 0.22 1", "0.40 0.55 0.85 1", "0.85 0.40 0.45 1"]


def build_xml():
    blocks = ""
    for i in range(N):
        z = HALF + i * (2 * HALF) + 0.0005 * i   # stacked, hair of clearance
        blocks += (f'<body name="blk{i}" pos="0 0 {z}"><freejoint/>'
                   f'<geom type="box" size="{HALF} {HALF} {HALF}" mass="0.15" '
                   f'rgba="{COLORS[i]}" friction="1 0.02 0.001"/></body>')
    return f"""
<mujoco model="stack_demo">
  <option timestep="0.004" gravity="0 0 -9.81"/>
  <statistic center="0 0 0.12" extent="0.5"/>
  <visual><global offwidth="520" offheight="560"/>
    <headlight diffuse="0.55 0.55 0.55" ambient="0.4 0.4 0.4"/></visual>
  <worldbody>
    <light pos="0.4 0.3 1.2" dir="-0.3 -0.3 -1" diffuse="0.9 0.9 0.9"/>
    <light pos="-0.4 -0.2 1.0" dir="0.4 0.2 -1" diffuse="0.4 0.4 0.5"/>
    <geom type="plane" size="2 2 0.1" rgba="0.22 0.23 0.27 1"/>
    {blocks}
  </worldbody>
</mujoco>"""


def cap_blocks(d, m, ang=0.5, lin=0.5, damp=8.0):
    """SAGE's caps + damping on every free body (all bodies here are blocks)."""
    dt = m.opt.timestep
    for i in range(0, d.qvel.shape[0] - 5, 6):
        v = d.qvel[i:i+3]; vm = np.linalg.norm(v)
        if vm > lin:
            d.qvel[i:i+3] = v * (lin / vm)
        w = d.qvel[i+3:i+6]; wm = np.linalg.norm(w)
        if wm > ang:
            d.qvel[i+3:i+6] = w * (ang / wm)
        d.qvel[i:i+6] *= max(0.0, 1.0 - damp * dt)


def run(physics):
    m = mujoco.MjModel.from_xml_string(build_xml())
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    bid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"blk{i}") for i in range(N)]
    sage = physics == "sage"
    r = mujoco.Renderer(m, 560, 520)
    cam = mujoco.MjvCamera(); cam.distance = 0.78; cam.azimuth = 142; cam.elevation = -12
    cam.lookat[:] = [0.02, 0.0, 0.13]
    frames = []

    def go(nsteps):
        for _ in range(nsteps):
            if sage:
                cap_blocks(d, m)
            mujoco.mj_step(m, d)
            if _ % 2 == 0:
                r.update_scene(d, cam); frames.append(r.render().copy())

    go(40)                                  # settle the built tower
    for b in bid[2:]:                        # identical nudge: top two blocks at the 0.5 cap
        a = m.jnt_dofadr[m.body_jntadr[b]]
        d.qvel[a] = 0.5; d.qvel[a + 1] = 0.12
    go(240)

    intact = sum(1 for i, b in enumerate(bid)
                 if abs(d.xpos[b][2] - (HALF + i * 2 * HALF)) < 0.03)
    r.close()
    return frames, intact


def main():
    halves, stats = [], {}
    for physics in ["sage", "grounded"]:
        fr, intact = run(physics)
        stats[physics] = intact
        print(f"{physics:9s}: {intact}/{N} blocks still stacked after the nudge  "
              f"{'TOWER STANDS' if intact == N else 'COLLAPSED'}")
        halves.append(fr)
    n = min(len(halves[0]), len(halves[1]))
    h, w = halves[0][0].shape[:2]
    barh = 28
    barL = _label(np.tile([150, 60, 60], (barh, w, 1)).astype(np.uint8),
                  "SAGE physics", f"tower survives  {stats['sage']}/{N}")
    barG = _label(np.tile([50, 120, 70], (barh, w, 1)).astype(np.uint8),
                  "Grounded physics", f"tower topples  {stats['grounded']}/{N}")
    pad = np.full((h + barh, 10, 3), 20, np.uint8)
    comb = [np.hstack([np.vstack([barL, halves[0][i]]), pad, np.vstack([barG, halves[1][i]])])
            for i in range(n)]
    out = ROOT / "results/web/stack_demo.gif"
    imageio.mimsave(out, comb, duration=0.05, loop=0)
    print(f"wrote {out} ({n} frames)  SAGE={stats['sage']}/{N}  grounded={stats['grounded']}/{N}")


if __name__ == "__main__":
    main()
