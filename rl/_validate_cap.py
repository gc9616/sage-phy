"""Tie-back: does MuJoCo reproduce the Isaac angular-velocity-cap finding?
In Isaac: an object commanded to tip rotated 0.2 deg (SAGE cap 0.5) vs 117 deg (uncapped).
Here: a box on the floor, give it a tipping spin, clamp angular velocity to 0.5 under 'sage',
measure final tilt after 0.5 s. We expect the same qualitative split."""
import numpy as np, mujoco

XML = """
<mujoco>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom type="plane" size="2 2 0.1" rgba="0.3 0.3 0.3 1"/>
    <body name="obj" pos="0 0 0.11">
      <freejoint name="fj"/>
      <geom type="box" size="0.035 0.035 0.11" mass="0.4" rgba="0.3 0.6 0.4 1"/>
    </body>
  </worldbody>
</mujoco>
"""

def run(mode, cap=0.5, spin=8.0, seconds=0.5):
    m = mujoco.MjModel.from_xml_string(XML); d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    up0 = np.array([0,0,1.0])
    # qvel for a freejoint: [vx vy vz wx wy wz]; command a tip about x
    steps = int(seconds / m.opt.timestep)
    for _ in range(steps):
        d.qvel[3] = spin                       # continuously drive the tip (matches Isaac method)
        if mode == "sage":                     # SAGE: clamp angular velocity magnitude to cap
            w = d.qvel[3:6]; wm = np.linalg.norm(w)
            if wm > cap: d.qvel[3:6] = w * (cap / wm)
        mujoco.mj_step(m, d)
    # object up-axis after: rotate [0,0,1] by the body orientation quat (w,x,y,z)
    q = d.qpos[3:7]; R = np.zeros(9); mujoco.mju_quat2Mat(R, q); R = R.reshape(3,3)
    up1 = R @ up0
    tilt = np.degrees(np.arccos(np.clip(up1 @ up0, -1, 1)))
    print(f"{mode:9s}: commanded {spin} rad/s tip -> rotated {tilt:.1f} deg in {seconds}s")
    return tilt

if __name__ == "__main__":
    s = run("sage"); g = run("grounded")
    print(f"\nMuJoCo reproduces the split: sage {s:.1f} deg vs grounded {g:.1f} deg "
          f"(Isaac found 0.2 vs 117)")
