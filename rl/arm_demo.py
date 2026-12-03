"""Franka pick-and-place in MuJoCo. Robust approach: solve IK OFFLINE per waypoint (kinematics
only, no dynamics -> stable), then drive the position-controlled arm smoothly to each joint
target with physics stepping. Scripted grasp sequence.

Later this runs in a SAGE-phy scene (stable) vs raw SAGE (exploding) to show the arm succeeds
only after our cull+ground fix.

    .venv-rl/Scripts/python rl/arm_demo.py
"""
from pathlib import Path

import numpy as np
import mujoco
import imageio.v2 as imageio

XML = str(Path(__file__).resolve().parent / "franka" / "arm_task.xml")
ARM = 7
GRASP = np.array([0, 0, 0.10])   # grasp point below the hand frame


def hand_ee(m, d):
    hid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")
    return d.xpos[hid] + d.xmat[hid].reshape(3, 3) @ GRASP, hid


def solve_ik(m, target, q0, iters=400, keep_down=True):
    """Offline 6-DOF IK: find arm joints placing the EE at `target` while keeping the gripper
    pointing straight down (hand z-axis = world -z), so the fingers can straddle the cube."""
    d = mujoco.MjData(m)
    d.qpos[:7] = q0
    d.qpos[7:9] = 0.04
    hid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")
    z_des = np.array([0.0, 0.0, -1.0])
    for _ in range(iters):
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        R = d.xmat[hid].reshape(3, 3)
        p = d.xpos[hid] + R @ GRASP
        perr = target - p
        # orientation error: rotate current hand z-axis onto -z (small-angle = cross product)
        oerr = np.cross(R[:, 2], z_des) if keep_down else np.zeros(3)
        err = np.concatenate([perr, 0.5 * oerr])
        if np.linalg.norm(perr) < 0.002 and (not keep_down or np.linalg.norm(oerr) < 0.01):
            break
        jacp = np.zeros((3, m.nv)); jacr = np.zeros((3, m.nv))
        mujoco.mj_jacBody(m, d, jacp, jacr, hid)
        J = np.vstack([jacp[:, :ARM], jacr[:, :ARM]])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
        d.qpos[:ARM] = np.clip(d.qpos[:ARM] + dq, m.jnt_range[:ARM, 0], m.jnt_range[:ARM, 1])
    return d.qpos[:ARM].copy()


def main():
    m = mujoco.MjModel.from_xml_path(XML)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)

    cube = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
    goal = m.site_pos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "goal")].copy()
    cxy = d.xpos[cube][:2].copy()

    r = mujoco.Renderer(m, 360, 480)
    cam = mujoco.MjvCamera(); cam.distance = 1.5; cam.azimuth = 135; cam.elevation = -22
    cam.lookat[:] = [0.45, 0.02, 0.33]
    frames = []

    def drive_to(qgoal, grip_open, steps, hold_cube=False):
        q0 = d.ctrl[:ARM].copy()
        for k in range(steps):
            alpha = (k + 1) / steps
            d.ctrl[:ARM] = (1 - alpha) * q0 + alpha * qgoal
            d.ctrl[7] = 255 if grip_open else 0
            mujoco.mj_step(m, d)
            if k % 2 == 0:
                r.update_scene(d, cam); frames.append(r.render().copy())

    cz = d.xpos[cube][2]               # cube centre height
    q_above = solve_ik(m, np.array([cxy[0], cxy[1], cz + 0.12]), d.qpos[:ARM])
    q_at    = solve_ik(m, np.array([cxy[0], cxy[1], cz + 0.002]), q_above)   # fingers around cube
    q_lift  = solve_ik(m, np.array([cxy[0], cxy[1], cz + 0.15]), q_at)
    q_gabove = solve_ik(m, np.array([goal[0], goal[1], cz + 0.15]), q_lift)
    q_gdown  = solve_ik(m, np.array([goal[0], goal[1], cz + 0.03]), q_gabove)

    d.ctrl[:ARM] = d.qpos[:ARM]
    drive_to(q_above, True, 120)       # above cube
    drive_to(q_at, True, 100)          # descend
    for _ in range(50):                # grasp
        d.ctrl[7] = 0; mujoco.mj_step(m, d)
        if _ % 2 == 0: r.update_scene(d, cam); frames.append(r.render().copy())
    drive_to(q_lift, False, 90)        # lift
    drive_to(q_gabove, False, 130)     # over goal
    drive_to(q_gdown, False, 100)      # descend
    for _ in range(40):                # release
        d.ctrl[7] = 255; mujoco.mj_step(m, d)
        if _ % 2 == 0: r.update_scene(d, cam); frames.append(r.render().copy())
    drive_to(q_gabove, True, 70)       # retreat

    dist = float(np.linalg.norm(d.xpos[cube][:2] - goal[:2]))
    imageio.mimsave("results/web/arm_pick_place.gif", frames, duration=0.05, loop=0)
    print(f"cube final dist to goal: {dist*100:.1f} cm; {'PLACED' if dist < 0.08 else 'missed'}; "
          f"{len(frames)} frames")


if __name__ == "__main__":
    main()
