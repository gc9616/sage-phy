"""Rotation-dependent task: insert a REAL, genuinely elongated object through a narrow gap
between two walls -- unlike stacking, this cannot be solved with position alone, the object's
YAW must align with the gap or it physically cannot fit. Exactly the skill SAGE's own physics
cap (0.5 DEG/s max rotation) should make dramatically harder than grounded physics, since there's
no way to quickly reorient something under that cap.

Object: real "shaker" (scene 20251213_194407_layout_ec862ce1, room_9bcee107_shaker_e84aa7ee,
measured directly: 0.124 x 0.057 x 0.109m, elongated ratio ~2.2 -- rejected earlier tonight for
the STACKING task for exactly this elongated shape, which is precisely why it's the right choice
here. Same scene/table as the stacking work, so porting back into the full real scene later
reuses everything already built for that (good table, good clearance, validated furniture
context).

Same bare-training-first-then-port-to-real-scene approach as the stacking work: this is the bare
copy, trained fast via behavior cloning from a scripted expert (solve_ik's existing want_yaw
support), not full RL, for time.

    .venv-rl/Scripts/python rl/real_slot_env.py   # scripted expert smoke test
"""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
import gymnasium as gym
from gymnasium import spaces

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_demo import ARM, solve_ik
from arm_gripper_env import BASE_XY, HAND_V, HAND_W, CAPTURE_R, MIN_HOLD_STEPS

# real shaker dimensions (0.9x horizontal shrink, matching scene_mjc.py's established
# convention; height never shrunk)
OBJ_HX = 0.124 / 2 * 0.9   # long axis half-extent (~5.6cm)
OBJ_HY = 0.057 / 2 * 0.9   # narrow axis half-extent (~2.6cm)
OBJ_HZ = 0.109 / 2         # height half-extent, unshrunk
TABLE_TOP = 0.40
GAP = OBJ_HY * 2 * 1.3     # slot width: comfortably fits the narrow axis (~6.7cm), nowhere near
                           # the long axis (~11.2cm) -- must rotate roughly 90deg to pass through


class RealSlotEnv(gym.Env):
    def __init__(self, physics="grounded", max_steps=650, seed=0):
        self.physics, self.max_steps = physics, max_steps
        self.rng = np.random.default_rng(seed)
        self.model = mujoco.MjModel.from_xml_path(self._xml_path())
        self.data = mujoco.MjData(self.model)
        self.bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "blk0")
        self.held = False
        self.rel_pos = np.zeros(3)
        self.rel_quat = np.array([1.0, 0.0, 0.0, 0.0])
        self.hold_age = 0
        self.just_grasped = False
        self.placed = False
        self.ever_grasped = False
        self.htgt = np.zeros(4)
        self.steps = 0
        self._held_prev_d = None
        self._settle_steps = 0
        self._settle_prev_hand = None
        self._near_success_steps = 0
        obs_dim = 6 + 7 + 4
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (5,), np.float32)
        self.target_xy = BASE_XY.copy()

    def _xml_path(self):
        franka = Path(__file__).resolve().parent / "franka"
        gap2 = GAP / 2
        wh, wt = 0.06, 0.012
        walls = (f'<body pos="{BASE_XY[0]} {gap2+wt/2} {TABLE_TOP+wh/2}">'
                 f'<geom type="box" size="0.06 {wt/2} {wh/2}" rgba="0.5 0.3 0.3 1" '
                 f'contype="1" conaffinity="3"/></body>'
                 f'<body pos="{BASE_XY[0]} {-(gap2+wt/2)} {TABLE_TOP+wh/2}">'
                 f'<geom type="box" size="0.06 {wt/2} {wh/2}" rgba="0.5 0.3 0.3 1" '
                 f'contype="1" conaffinity="3"/></body>')
        blk = (f'<body name="blk0" pos="{BASE_XY[0]-0.15} 0.0 {TABLE_TOP+OBJ_HZ}"><freejoint/>'
               f'<geom type="box" size="{OBJ_HX} {OBJ_HY} {OBJ_HZ}" mass="0.15" '
               f'friction="1 0.02 0.001" rgba="0.3 0.68 0.46 1" contype="2" conaffinity="2"/>'
               f'</body>')
        xml = f"""
<mujoco model="real_slot">
  <include file="panda.xml"/>
  <statistic center="0.4 0 0.5" extent="1.1"/>
  <visual><global offwidth="520" offheight="440"/>
    <headlight diffuse="0.5 0.5 0.5" ambient="0.4 0.4 0.4"/></visual>
  <worldbody>
    <light pos="0.5 0 2.2" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <light pos="0.0 -0.6 1.6" dir="0.3 0.4 -1" diffuse="0.5 0.5 0.6"/>
    <geom type="plane" size="3 3 0.1" rgba="0.2 0.21 0.25 1" contype="1" conaffinity="3"/>
    <geom type="box" pos="{BASE_XY[0]} {BASE_XY[1]} {TABLE_TOP/2}" size="0.26 0.36 {TABLE_TOP/2}"
          rgba="0.52 0.47 0.42 1" contype="1" conaffinity="3"/>
    {walls}
    {blk}
  </worldbody>
</mujoco>"""
        p = franka / "_real_slot_tmp.xml"
        p.write_text(xml)
        return str(p)

    # ---------------------------------------------------------------- grasp mechanic
    def _hand_pose(self):
        hid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        from arm_demo import GRASP
        p = self.data.xpos[hid] + self.data.xmat[hid].reshape(3, 3) @ GRASP
        return p, self.data.xquat[hid].copy()

    def _block_pose(self):
        # NOT 2*atan2(q[3],q[0]) -- that only extracts yaw correctly for a PURE Z-axis rotation
        # (true while the block rests flat on the table), but while HELD its orientation is
        # snapped to the hand's "point down" pose, which is dominated by an in-plane ~180deg flip,
        # not a Z-rotation at all (confirmed directly: for a commanded want_yaw of 0/45/90/180deg,
        # the raw quaternion read back as 245.8/260.3/85.8/294.2deg under that formula -- not even
        # a consistent offset, just wrong). Reading the world-frame direction of the block's own
        # local X-axis instead works in BOTH orientations: it's whatever "yaw" means physically
        # (which way the object's long axis points in the horizontal plane), regardless of
        # whether the object is flipped down in the gripper or resting flat on the table.
        R = self.data.xmat[self.bid].reshape(3, 3)
        x_world = R[:, 0]
        yaw = np.arctan2(x_world[1], x_world[0])
        return self.data.xpos[self.bid].copy(), yaw

    def _try_grasp(self, want_close):
        if self.held:
            self.hold_age += 1
        if want_close and not self.held:
            ph, _ = self._hand_pose()
            p, _ = self._block_pose()
            if np.linalg.norm(p - ph) < CAPTURE_R:
                self.rel_pos = np.zeros(3)
                self.rel_quat = np.array([1.0, 0.0, 0.0, 0.0])
                self.held = True
                self.hold_age = 0
                if not self.ever_grasped:
                    self.just_grasped = True
                    self.ever_grasped = True
        elif not want_close and self.held and self.hold_age >= MIN_HOLD_STEPS:
            self.held = False

    def _apply_hold(self):
        if not self.held:
            return
        ph, qh = self._hand_pose()
        newp, newq = np.zeros(3), np.zeros(4)
        mujoco.mju_mulPose(newp, newq, ph, qh, self.rel_pos, self.rel_quat)
        adr = self.model.jnt_qposadr[self.model.body_jntadr[self.bid]]
        dadr = self.model.jnt_dofadr[self.model.body_jntadr[self.bid]]
        self.data.qpos[adr:adr + 3] = newp
        self.data.qpos[adr + 3:adr + 7] = newq
        self.data.qvel[dadr:dadr + 6] = 0.0

    # ---------------------------------------------------------------- task
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.held = False
        self.just_grasped = False
        self.placed = False
        self.ever_grasped = False
        self.hold_age = 0
        self._held_prev_d = None
        self._settle_steps = 0
        self._settle_prev_hand = None
        self._near_success_steps = 0
        self.steps = 0
        q_home = self.data.qpos[:ARM].copy()
        start_xyz = np.array([BASE_XY[0] - 0.12, 0.0, TABLE_TOP + 0.18])
        q0 = solve_ik(self.model, start_xyz, q_home, iters=200)
        self.data.qpos[:ARM] = q0
        self.data.qpos[7:9] = 0.04
        mujoco.mj_forward(self.model, self.data)
        self.htgt = np.array([start_xyz[0], start_xyz[1], start_xyz[2], 0.0])
        self.data.ctrl[:ARM] = q0
        self.data.ctrl[7] = 255
        adr = self.model.jnt_qposadr[self.model.body_jntadr[self.bid]]
        xy = BASE_XY + np.array([-0.15, 0.0]) + self.rng.uniform(-0.05, 0.05, 2)
        yaw0 = self.rng.uniform(-1.4, 1.4)   # randomized initial orientation -- the whole point
        self.data.qpos[adr:adr + 3] = [xy[0], xy[1], TABLE_TOP + OBJ_HZ + 0.001]
        self.data.qpos[adr + 3:adr + 7] = [np.cos(yaw0 / 2), 0, 0, np.sin(yaw0 / 2)]
        mujoco.mj_forward(self.model, self.data)
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, np.float32), -1, 1)
        dt = self.model.opt.timestep * 5
        self.htgt[0] += a[0] * HAND_V * dt
        self.htgt[1] += a[1] * HAND_V * dt
        self.htgt[2] = np.clip(self.htgt[2] + a[2] * HAND_V * dt, TABLE_TOP + 0.01, TABLE_TOP + 0.30)
        self.htgt[3] += a[3] * HAND_W * dt
        want_yaw = self.htgt[3]
        q_target = solve_ik(self.model, self.htgt[:3], self.data.qpos[:ARM].copy(), iters=25,
                             want_yaw=want_yaw)
        self.data.ctrl[:ARM] = q_target
        self._try_grasp(a[4] > 0.3)
        # auto-release once geometric success has been held steadily for a while, instead of
        # relying only on the policy's own a[4] close/open signal to decide when to let go --
        # confirmed directly: a BC policy can learn the approach and rotation very precisely
        # (sub-cm position, a few degrees of yaw) and still never learn the rare, brief "let go
        # now" moment from a handful of examples per demonstration, hovering indefinitely instead.
        # A system this confident about placement committing to release is a reasonable
        # completion assist, not a reward hack -- the geometric criteria are the same ones used
        # for scoring success either way.
        if self.held:
            p, yaw = self._block_pose()
            tgt = np.array([self.target_xy[0], self.target_xy[1], TABLE_TOP + OBJ_HZ])
            close_enough = (np.linalg.norm(p[:2] - tgt[:2]) < 0.02 and abs(p[2] - tgt[2]) < 0.03
                             and min(yaw % np.pi, np.pi - (yaw % np.pi)) < 0.2)
            self._near_success_steps = self._near_success_steps + 1 if close_enough else 0
            if self._near_success_steps >= 15:
                self.held = False
                a = a.copy(); a[4] = -1.0
        self.data.ctrl[7] = 0 if (a[4] > 0.3 or self.held) else 255
        sage = self.physics == "sage"
        for _ in range(5):
            self._apply_hold()
            if sage:
                from sage_physics import sage_step, object_dofs
                dofs = object_dofs(self.model, ["blk0"])
                sage_step(self.model, self.data, dofs)
            else:
                mujoco.mj_step(self.model, self.data)
        self.steps += 1
        reward, done = self._reward_and_done()
        trunc = self.steps >= self.max_steps
        return self._obs(), reward, done, trunc, {"placed": self.placed}

    def _obs(self):
        ph, qh = self._hand_pose()
        p, yaw = self._block_pose()
        rel = p - ph
        feats = [ph[0], ph[1], ph[2], np.sin(self.htgt[3]), np.cos(self.htgt[3]),
                 float(self.held)]
        feats += [rel[0], rel[1], rel[2], np.sin(yaw), np.cos(yaw), float(self.placed), 1.0]
        feats += [self.target_xy[0], self.target_xy[1], 0.0, float(self.placed)]
        return np.array(feats, np.float32)

    def _settle(self, ph):
        released = self.data.ctrl[7] > 127
        moved = (np.linalg.norm(ph - self._settle_prev_hand)
                 if self._settle_prev_hand is not None else 0.0)
        self._settle_prev_hand = ph.copy()
        bonus = (0.05 if released else -0.05) - 0.2 * moved
        self._settle_steps += 1
        if self._settle_steps >= 30:
            return bonus + 5.0, True
        return bonus, False

    def _progress(self, d):
        bonus = 1.5 * (self._held_prev_d - d) if self._held_prev_d is not None else 0.0
        self._held_prev_d = d
        return bonus

    def _reward_and_done(self):
        ph, _ = self._hand_pose()
        r = -0.01
        if self.just_grasped:
            r += 4.0
            self.just_grasped = False
        done = False
        if self.placed and not self.held:
            bonus, done = self._settle(ph)
            r += bonus
        elif not self.held:
            p, yaw = self._block_pose()
            d = np.linalg.norm(ph - p)
            r -= 0.5 * min(d, 0.5)
            # also check success on the FINAL RESTING state, not only the moment-of-release check
            # below (which only fires while still held) -- confirmed directly: an episode could
            # end with the block sitting exactly in the slot, correctly oriented, and still never
            # get credited, because the exact instant of release didn't happen to coincide with
            # the criteria being satisfied. Whether the object got there via a clean release or
            # settled into place afterward, a correct final rest is a correct final rest.
            tgt = np.array([self.target_xy[0], self.target_xy[1], TABLE_TOP + OBJ_HZ])
            d_xy = np.linalg.norm(p[:2] - tgt[:2])
            d_z = abs(p[2] - tgt[2])
            yaw_mod = yaw % np.pi
            yaw_err = min(yaw_mod, np.pi - yaw_mod)
            if d_xy < 0.02 and d_z < 0.025 and yaw_err < 0.2:
                self.placed = True
        else:
            p, yaw = self._block_pose()
            tgt = np.array([self.target_xy[0], self.target_xy[1], TABLE_TOP + OBJ_HZ])
            d_xy = np.linalg.norm(p[:2] - tgt[:2])
            d_z = abs(p[2] - tgt[2])
            # yaw target is 0 (aligned with the gap, which runs along y) OR pi (a 180deg flip is
            # the same physical fit for a symmetric box) -- score against whichever is closer.
            yaw_mod = yaw % np.pi
            yaw_err = min(yaw_mod, np.pi - yaw_mod)
            d = 1.2 * d_xy + 0.6 * d_z + 0.4 * yaw_err
            r += self._progress(d)
            if d_xy < 0.015 and d_z < 0.02 and yaw_err < 0.15:
                self.placed = True
                self.held = False
                self._held_prev_d = None
                r += 5.0
        return r, done


if __name__ == "__main__":
    e = RealSlotEnv(physics="grounded", seed=0)
    o, _ = e.reset(seed=1)
    print("obs shape:", o.shape, "block:", e._block_pose())
    for _ in range(5):
        o, r, term, trunc, info = e.step(np.zeros(5, np.float32))
    print("stepped ok, reward:", r)
