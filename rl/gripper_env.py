"""A floating 6-DOF, 2-finger gripper (not a Franka -- isolates manipulation physics from arm
kinematics) for two harder, trained-not-scripted tasks:

  task="stack" : pick up two scattered blocks and build a 2-tower at a target location. Tests
                 long-horizon, sequential manipulation where the SECOND placement must balance
                 on the (dynamically-read) resting pose of the first -- not a fixed target.
  task="slot"  : pick up a block and insert it into a narrow gap between two fixed walls,
                 matching both position AND orientation. Tests precision placement, not just
                 reaching a region.

Grasp mechanic: a validated kinematic pose-copy (NOT a MuJoCo equality constraint -- those were
tried and are finicky to get exactly right; this is the same trick already used successfully in
this project for the Isaac kinematic pusher and MuJoCo hand actuators). On "close" near an
eligible block, we record the block's pose relative to the gripper ONCE, then every subsequent
step (while held) write the block's qpos to gripper_pose ∘ rel_pose and zero its qvel, before
stepping physics. On "open", we stop overriding and the block resumes free dynamics. Verified to
hold a carried block's relative offset to <1e-10 drift over a long carry in isolation.

Physics: rl.sage_physics.sage_step (faithful SAGE caps: 0.5 deg/s angular, 0.5 m/s linear, damping
10, clamped BEFORE integration) vs plain mujoco.mj_step (grounded). Only the manipulated blocks
are capped -- the gripper itself is never capped (it is the robot, not a SAGE-placed object).

    .venv-rl/Scripts/python rl/gripper_env.py   # self-test: scripted rollout, both tasks
"""
from __future__ import annotations

import sys
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sage_physics import sage_step, object_dofs

HALF = 0.025                 # 5cm cube half-size
HAND_V = 1.6                 # max gripper speed (m/s)
HAND_W = 3.0                 # max gripper yaw rate (rad/s)
CAPTURE_R = 0.05              # grasp capture radius
WORK_X, WORK_Y = (-0.25, 0.25), (-0.25, 0.25)
WORK_Z = (0.03, 0.35)


def _quat_yaw(yaw):
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def _mulpose(p1, q1, p2, q2):
    newp, newq = np.zeros(3), np.zeros(4)
    mujoco.mju_mulPose(newp, newq, p1, q1, p2, q2)
    return newp, newq


def _negpose(p, q):
    negp, negq = np.zeros(3), np.zeros(4)
    mujoco.mju_negPose(negp, negq, p, q)
    return negp, negq


class GripperEnv(gym.Env):
    def __init__(self, task="stack", physics="grounded", max_steps=150, seed=0):
        assert task in ("stack", "slot") and physics in ("sage", "grounded")
        self.task, self.physics, self.max_steps = task, physics, max_steps
        self.rng = np.random.default_rng(seed)
        self.n_blocks = 2 if task == "stack" else 1
        self.model = mujoco.MjModel.from_xml_string(self._xml())
        self.data = mujoco.MjData(self.model)
        self.hand_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self.block_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"blk{i}")
                          for i in range(self.n_blocks)]
        self.block_dofs = object_dofs(self.model, [f"blk{i}" for i in range(self.n_blocks)])
        jadr = lambda n: self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
        self.hx, self.hy, self.hz, self.hyaw = jadr("hx"), jadr("hy"), jadr("hz"), jadr("hyaw")
        self.held = None                  # index of held block, or None
        self.rel_pos = self.rel_quat = None
        self.placed = [False] * self.n_blocks
        self.htgt = np.zeros(4)           # x,y,z,yaw target (position-controlled)
        obs_dim = 6 + self.n_blocks * 7 + 4   # hand(6) + per-block relpos+relyaw(7) + goal(4)
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (5,), np.float32)   # dx,dy,dz,dyaw,grip
        self.steps = 0

    def _xml(self):
        blocks = ""
        for i in range(2):   # always define 2 bodies; stack uses both, slot uses blk0 only
            blocks += (f'<body name="blk{i}" pos="0.1 {0.1*i} {HALF}"><freejoint/>'
                       f'<geom type="box" size="{HALF} {HALF} {HALF}" mass="0.08" '
                       f'friction="1 0.02 0.001" rgba="0.3 0.68 0.46 1"/></body>')
        walls = ""
        if self.task == "slot":
            gap = HALF * 2.3   # slightly wider than the block
            wh, wt = 0.05, 0.01
            walls = (f'<body pos="0 {gap/2+wt/2} {wh/2}"><geom type="box" size="0.05 {wt/2} {wh/2}" rgba="0.5 0.3 0.3 1"/></body>'
                     f'<body pos="0 {-(gap/2+wt/2)} {wh/2}"><geom type="box" size="0.05 {wt/2} {wh/2}" rgba="0.5 0.3 0.3 1"/></body>')
        return f"""
<mujoco model="gripper_env">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual><global offwidth="520" offheight="440"/>
    <headlight diffuse="0.55 0.55 0.55" ambient="0.4 0.4 0.4"/></visual>
  <worldbody>
    <light pos="0.3 0.2 1.0" dir="-0.2 -0.2 -1" diffuse="0.9 0.9 0.9"/>
    <geom type="plane" size="1 1 0.1" rgba="0.24 0.25 0.3 1"/>
    {walls}
    {blocks}
    <body name="hand" pos="0 0 0">
      <joint name="hx" type="slide" axis="1 0 0"/>
      <joint name="hy" type="slide" axis="0 1 0"/>
      <joint name="hz" type="slide" axis="0 0 1"/>
      <joint name="hyaw" type="hinge" axis="0 0 1"/>
      <!-- Grasping is a kinematic pose-copy (see _apply_hold), not contact -- the hand's geoms are
           cosmetic only (contype/conaffinity=0). With real collision on, the 10cm-wide paddle
           (sized for a two-finger look) shoves a 5cm block sideways on approach before the
           capture radius is ever reached, regardless of how well-centered the XY approach is. -->
      <geom type="box" size="0.018 0.05 0.018" rgba="0.85 0.85 0.9 1" mass="1.5"
            contype="0" conaffinity="0"/>
      <geom type="box" pos="0 0 -0.03" size="0.012 0.012 0.015" rgba="0.6 0.6 0.65 1" mass="0.05"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="hx" kp="200" ctrlrange="{WORK_X[0]} {WORK_X[1]}"/>
    <position joint="hy" kp="200" ctrlrange="{WORK_Y[0]} {WORK_Y[1]}"/>
    <position joint="hz" kp="200" ctrlrange="{WORK_Z[0]} {WORK_Z[1]}"/>
    <position joint="hyaw" kp="40" ctrlrange="-3.2 3.2"/>
  </actuator>
</mujoco>"""

    # ---------------------------------------------------------------- grasp mechanic
    def _hand_pose(self):
        return self.data.xpos[self.hand_id].copy(), self.data.xquat[self.hand_id].copy()

    def _try_grasp(self, want_close):
        if want_close and self.held is None:
            ph, qh = self._hand_pose()
            for i, bid in enumerate(self.block_ids):
                if self.placed[i]:
                    continue
                if np.linalg.norm(self.data.xpos[bid] - ph) < CAPTURE_R:
                    pb, qb = self.data.xpos[bid].copy(), self.data.xquat[bid].copy()
                    negp, negq = _negpose(ph, qh)
                    self.rel_pos, self.rel_quat = _mulpose(negp, negq, pb, qb)
                    self.held = i
                    break
        elif not want_close and self.held is not None:
            self.held = None

    def _apply_hold(self):
        if self.held is None:
            return
        ph, qh = self._hand_pose()
        newp, newq = _mulpose(ph, qh, self.rel_pos, self.rel_quat)
        bid = self.block_ids[self.held]
        adr = self.model.jnt_qposadr[self.model.body_jntadr[bid]]
        dadr = self.model.jnt_dofadr[self.model.body_jntadr[bid]]
        self.data.qpos[adr:adr + 3] = newp
        self.data.qpos[adr + 3:adr + 7] = newq
        self.data.qvel[dadr:dadr + 6] = 0.0

    # ---------------------------------------------------------------- task setup
    def _rand_xy(self, lo=-0.16, hi=0.16):
        return self.rng.uniform(lo, hi, 2)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.held = None
        self.placed = [False] * self.n_blocks
        self.steps = 0
        self.data.qpos[self.hx] = 0.0; self.data.qpos[self.hy] = 0.0
        self.data.qpos[self.hz] = 0.22; self.data.qpos[self.hyaw] = 0.0
        self.htgt = np.array([0.0, 0.0, 0.22, 0.0])
        self.data.ctrl[0:3] = self.htgt[0:3]   # match actuator target to teleported pose --
        self.data.ctrl[3] = self.htgt[3]        # otherwise ctrl defaults to 0 and the servo yanks

        for i, bid in enumerate(self.block_ids[:self.n_blocks]):
            xy = self._rand_xy()
            adr = self.model.jnt_qposadr[self.model.body_jntadr[bid]]
            self.data.qpos[adr:adr + 3] = [xy[0], xy[1], HALF + 0.001]
            yaw0 = self.rng.uniform(-0.3, 0.3) if self.task == "slot" else 0.0
            self.data.qpos[adr + 3:adr + 7] = _quat_yaw(yaw0)
        if self.task == "stack":
            self.target_xy = np.array([0.0, -0.18])
        else:
            self.target_xy = np.array([0.0, 0.0])
        mujoco.mj_forward(self.model, self.data)
        return self._obs(), {}

    # ---------------------------------------------------------------- step
    def step(self, action):
        a = np.clip(np.asarray(action, np.float32), -1, 1)
        dt = self.model.opt.timestep
        self.htgt[0] = np.clip(self.htgt[0] + a[0] * HAND_V * dt, *WORK_X)
        self.htgt[1] = np.clip(self.htgt[1] + a[1] * HAND_V * dt, *WORK_Y)
        self.htgt[2] = np.clip(self.htgt[2] + a[2] * HAND_V * dt, *WORK_Z)
        self.htgt[3] = self.htgt[3] + a[3] * HAND_W * dt
        self.data.ctrl[0:3] = self.htgt[0:3]
        self.data.ctrl[3] = self.htgt[3]
        self._try_grasp(a[4] > 0.3)
        sage = self.physics == "sage"
        for _ in range(5):
            self._apply_hold()
            if sage:
                sage_step(self.model, self.data, self.block_dofs)
            else:
                mujoco.mj_step(self.model, self.data)
        self.steps += 1
        reward, done = self._reward_and_done()
        trunc = self.steps >= self.max_steps
        return self._obs(), reward, done, trunc, {"placed": list(self.placed)}

    def _block_pose(self, i):
        bid = self.block_ids[i]
        q = self.data.xquat[bid]
        yaw = 2 * np.arctan2(q[3], q[0])
        return self.data.xpos[bid].copy(), yaw

    def _obs(self):
        ph, qh = self._hand_pose()
        hand_yaw = self.htgt[3]
        feats = [ph[0], ph[1], ph[2], np.sin(hand_yaw), np.cos(hand_yaw), float(self.held is not None)]
        for i in range(self.n_blocks):
            p, yaw = self._block_pose(i)
            rel = p - ph
            feats += [rel[0], rel[1], rel[2], np.sin(yaw), np.cos(yaw), float(self.placed[i]), 1.0]
        if self.task == "stack":
            feats += [self.target_xy[0], self.target_xy[1], 0.0, float(all(self.placed))]
        else:
            feats += [self.target_xy[0], self.target_xy[1], 0.0, 0.0]
        return np.array(feats, np.float32)

    def _reward_and_done(self):
        ph, _ = self._hand_pose()
        if self.task == "stack":
            return self._reward_stack(ph)
        return self._reward_slot(ph)

    def _reward_stack(self, ph):
        r = -0.01
        if self.held is None and not all(self.placed):
            nxt = self.placed.index(False)
            p, _ = self._block_pose(nxt)
            r -= 0.5 * np.linalg.norm(ph - p)
        elif self.held is not None:
            i = self.held
            p, yaw = self._block_pose(i)
            if i == 0:
                tgt = np.array([self.target_xy[0], self.target_xy[1], HALF])
            else:
                base_p, _ = self._block_pose(0)
                tgt = base_p + np.array([0, 0, 2 * HALF])
            d = np.linalg.norm(p - tgt)
            r -= 1.0 * d
            if d < 0.015 and abs(ph[2] - p[2]) < 0.08:
                self.placed[i] = True
                self.held = None
                r += 3.0
        done = all(self.placed) and self.held is None
        if done:
            r += 5.0
        return r, done

    def _reward_slot(self, ph):
        r = -0.01
        i = 0
        if self.held is None and not self.placed[i]:
            p, _ = self._block_pose(i)
            r -= 0.5 * np.linalg.norm(ph - p)
        elif self.held is not None:
            p, yaw = self._block_pose(i)
            tgt = np.array([self.target_xy[0], self.target_xy[1], HALF])
            d_xy = np.linalg.norm(p[:2] - tgt[:2])
            d_z = abs(p[2] - tgt[2])
            yaw_err = abs(((yaw + np.pi) % (2 * np.pi)) - np.pi)
            r -= 1.2 * d_xy + 0.6 * d_z + 0.4 * yaw_err
            if d_xy < 0.012 and d_z < 0.02 and yaw_err < 0.15:
                self.placed[i] = True
                self.held = None
                r += 5.0
        done = self.placed[i]
        return r, done


HIGH_Z = 0.20


def _xy_then_z(ph, target_xy, target_z, xy_tol=0.012):
    """Move XY first while staying high; only descend once roughly above the target -- avoids
    the gripper's collision box nudging the block sideways while approaching at block height."""
    xy_err = target_xy - ph[:2]
    if np.linalg.norm(xy_err) > xy_tol:
        dz = np.clip((HIGH_Z - ph[2]) * 8, -1, 1)
        return np.array([*np.clip(xy_err * 8, -1, 1), dz])
    dz = np.clip((target_z - ph[2]) * 8, -1, 1)
    return np.array([*np.clip(xy_err * 8, -1, 1), dz])


def _self_test():
    print("scripted smoke test: stack")
    e = GripperEnv(task="stack", physics="grounded", seed=0)
    o, _ = e.reset()
    for _ in range(140):
        p, yaw = e._block_pose(e.placed.index(False)) if not all(e.placed) else (None, None)
        if p is None:
            a = np.zeros(5)
        else:
            ph, _ = e._hand_pose()
            if e.held is None:
                xyz = _xy_then_z(ph, p[:2], p[2] + 0.015)
                a = np.array([*xyz, 0, 1])
            else:
                i = e.held
                tgt = (np.array([e.target_xy[0], e.target_xy[1], HALF]) if i == 0
                       else e._block_pose(0)[0] + np.array([0, 0, 2 * HALF]))
                xyz = _xy_then_z(ph, tgt[:2], tgt[2])
                a = np.array([*xyz, 0, 1])
        o, r, done, trunc, info = e.step(a)
        if done:
            print("  stack success:", info); break
    else:
        print("  stack did not finish scripted test in budget, placed:", e.placed)

    print("scripted smoke test: slot")
    e = GripperEnv(task="slot", physics="grounded", seed=1)
    o, _ = e.reset()
    for _ in range(140):
        if e.placed[0]:
            break
        ph, _ = e._hand_pose()
        if e.held is None:
            p, _ = e._block_pose(0)
            xyz = _xy_then_z(ph, p[:2], p[2] + 0.015)
            a = np.array([*xyz, 0, 1])
        else:
            p, yaw = e._block_pose(0)
            tgt = np.array([e.target_xy[0], e.target_xy[1], HALF])
            d = tgt - p; dyaw = -yaw
            a = np.array([*np.clip(d[:2] * 8, -1, 1), np.clip(d[2] * 8, -1, 1), np.clip(dyaw * 2, -1, 1), 1])
        o, r, done, trunc, info = e.step(a)
        if done:
            print("  slot success:", info); break
    else:
        print("  slot did not finish scripted test in budget, placed:", e.placed)


if __name__ == "__main__":
    _self_test()
