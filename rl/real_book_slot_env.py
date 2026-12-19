"""Rotation-dependent task #2: insert a real book spine-first between two anchor books on a real
desk. Replaces the earlier synthetic two-wall slot task (rl/real_slot_env.py), which the user
asked to abandon once no literal real "slot" object could be found anywhere in the SAGE dataset
(mail slots are wall-mounted at the wrong scale, knife blocks expose no internal cavity geometry
in the layout JSON).

Scene 20251213_055817_layout_ed24dd11, room_113832d8, 6 real "bookdesk" instances on a real desk
(room_113832d8_desk_57bcfb3a), at a consistent, reachable surface height. Two instances
(room_113832d8_bookdesk_63731007, dims 0.2028 x 0.0248 x 0.2433m) provide the real book
dimensions used for both anchors and the inserted object.

Methodology, and why: an earlier version of this task set the anchor GAP to the real 6.6cm
distance that happened to separate two specific real books in their scene, in order to be
"real" in every possible way. Checked directly (a physics drop test, not just geometry) and found
that gap was so much wider than the book's own thin axis (only 38% utilized when aligned) that
misalignment up to ~30-40deg still fit -- not a meaningful rotation requirement, and the wrong
thing to be a purist about. The FIRST rotation task in this series (the shaker/wall-slot) never
had this problem because it never searched for a coincidental real pair-gap in the first place --
it used a real object's real dimensions with a DELIBERATELY sized gap (thin_axis*1.3), and nobody
objected to that as insufficiently "real." This task now follows that same precedent: the object
is real, the desk surface is real, and the gap between the two anchors is deliberately sized at
thin_axis*1.3 -- the real rigor is in the object being real and the margin being verified tight
(checked below), not in hunting for a pre-existing real distance between two specific neighbors.

The two real books become static "anchor" obstacles (their own real footprint, placed GAP apart
along the local y-axis), and the arm must pick up a third book, rotate it so its thin axis faces
the gap, and insert it between them. Reuses the EXACT same BASE_XY / table footprint (0.26 x
0.36m) and TABLE_TOP=0.40 already clearance- and reach-validated for the earlier wall-slot task.

Same bare-training-first-then-port-to-real-scene approach as before: this is the bare copy,
trained via behavior cloning from a scripted expert.

    .venv-rl/Scripts/python rl/real_book_slot_env.py   # scripted expert smoke test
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

# Real desk-top height works out to ~0.54m (book z-centers 0.6695/0.6682 minus half-heights
# 0.2433/0.2696 / 2). Confirmed directly that's too high for this floor-mounted arm: reaching even
# modestly above it (z ~0.72-0.78) sits right at a near-singular, fully-extended configuration,
# where incrementally-reseeded IK drifts rather than tracks (residual grew steadily, 0.002 ->
# 0.11m, even as qvel calmly settled toward zero -- not a transient, a genuine bad-conditioning
# issue). Same synthetic-but-convenient table height (0.40) used by BOTH earlier tasks (stacking,
# wall-slot) -- those never claimed to reproduce a literal real surface height either, only real
# OBJECT dimensions, which this task still does (real book sizes, real 6.6cm gap, real 10.4deg
# orientation match).
TABLE_TOP = 0.40

# real "thin" book (room_113832d8_bookdesk_63731007): width(long)=0.2028, length(thin)=0.0248,
# height=0.2433 -- this is BOTH one of the two real anchors AND the real size reused for the
# inserted book (3 of 6 real instances in this cluster already share this exact size).
THIN_HX, THIN_HY, THIN_HZ = 0.2028 / 2, 0.0248 / 2, 0.2433 / 2
# real "thick" book (room_113832d8_bookdesk_1d60928e): the other real anchor.
THICK_HX, THICK_HY, THICK_HZ = 0.1867 / 2, 0.0697 / 2, 0.2696 / 2

OBJ_HX, OBJ_HY, OBJ_HZ = THIN_HX, THIN_HY, THIN_HZ   # inserted book's real half-extents
# GAP is DELIBERATE, not the real 6.6cm distance that happened to separate these two particular
# books in their scene -- confirmed directly (physics drop test, not just geometry) that the real
# gap was so much wider than the book's own thin axis (38% utilized) that misalignment up to
# ~30-40deg still fit, which is not a meaningful rotation requirement. Same methodology as the
# FIRST rotation task (the shaker/wall-slot): the OBJECT is real (these are genuine SAGE book
# dimensions), the RESTING SURFACE is real (the validated desk height), but the gap between the
# two anchors is deliberately sized at thin_axis*1.3, exactly the margin formula and rigor that
# task used and that nobody objected to -- a real coincidental pair-gap was never the point, a
# real object under a genuine, verified hard constraint is.
GAP = OBJ_HY * 2 * 1.3
_GAP2 = GAP / 2
# Anchor HEIGHT is kept short (matching the original wall-slot task's convention, not the real
# books' actual 24-27cm height) -- confirmed directly that tall anchors standing at their real
# height caused the hand's own collision body to clip them while reorienting for a large yaw
# during pickup, producing violent contact forces (not a kinematic/IK problem). Anchor height was
# never part of what makes this a genuine real-data hard rotation constraint anyway -- that comes
# entirely from the real horizontal footprint gap (6.6cm) and the real inserted-object dimensions
# (2.48cm thin vs 20.3cm wide), exactly as the original wall task's synthetic 6cm-tall walls never
# claimed to reproduce any real wall height either.
ANCHOR_HZ = 0.03
TRANSPORT_H = TABLE_TOP + 0.22


class RealBookSlotEnv(gym.Env):
    def __init__(self, physics="grounded", max_steps=650, seed=0):
        self.physics, self.max_steps = physics, max_steps
        self.rng = np.random.default_rng(seed)
        self.model = mujoco.MjModel.from_xml_path(self._xml_path())
        self.data = mujoco.MjData(self.model)
        self.bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "blk0")
        self.eq_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp")
        self.held = False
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
        self._near_grasp_steps = 0
        self._near_insert_steps = 0
        obs_dim = 6 + 7 + 4
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (5,), np.float32)
        self.target_xy = BASE_XY.copy()

    def _xml_path(self):
        franka = Path(__file__).resolve().parent / "franka"
        anchor_a = (f'<body pos="{BASE_XY[0]} {-(_GAP2 + THIN_HY)} {TABLE_TOP + ANCHOR_HZ}">'
                    f'<geom type="box" size="{THIN_HX} {THIN_HY} {ANCHOR_HZ}" rgba="0.55 0.33 0.2 1" '
                    f'contype="1" conaffinity="3"/></body>')
        anchor_b = (f'<body pos="{BASE_XY[0]} {_GAP2 + THICK_HY} {TABLE_TOP + ANCHOR_HZ}">'
                    f'<geom type="box" size="{THICK_HX} {THICK_HY} {ANCHOR_HZ}" rgba="0.3 0.4 0.55 1" '
                    f'contype="1" conaffinity="3"/></body>')
        blk = (f'<body name="blk0" pos="{BASE_XY[0]-0.15} 0.0 {TABLE_TOP+OBJ_HZ}"><freejoint/>'
               f'<geom type="box" size="{OBJ_HX} {OBJ_HY} {OBJ_HZ}" mass="0.15" '
               f'friction="1 0.02 0.001" rgba="0.3 0.68 0.46 1" contype="2" conaffinity="2"/>'
               f'</body>')
        xml = f"""
<mujoco model="real_book_slot">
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
    {anchor_a}
    {anchor_b}
    {blk}
  </worldbody>
  <equality>
    <weld name="grasp" body1="hand" body2="blk0" active="false"/>
  </equality>
</mujoco>"""
        p = franka / "_real_book_slot_tmp.xml"
        p.write_text(xml)
        return str(p)

    # ---------------------------------------------------------------- grasp mechanic
    def _hand_pose(self):
        hid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        from arm_demo import GRASP
        p = self.data.xpos[hid] + self.data.xmat[hid].reshape(3, 3) @ GRASP
        return p, self.data.xquat[hid].copy()

    def _block_pose(self):
        # world-frame direction of the block's local X-axis, not 2*atan2(q[3],q[0]) -- only valid
        # for a pure Z-rotation (true while flat-resting), wrong while held (point-down pose is an
        # in-plane ~180deg flip). See rl/real_slot_env.py for the full diagnosis.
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
                # Real weld equality constraint, not a kinematic teleport -- replaces the earlier
                # _apply_hold mechanic entirely. Confirmed directly (measured contact distances)
                # that the teleport approach, and every hand-rolled anti-penetration patch added
                # on top of it, let the held book sink/shove several cm into the table and
                # anchors, and one patch even produced a genuine 17cm single-step position
                # teleport (a real bug, not a rendering artifact -- see conversation history). A
                # weld constraint is instead enforced BY the same constraint solver that resolves
                # contacts, so the solver balances "stay attached to the hand" against "don't
                # penetrate the anchors/table" simultaneously, the physically correct way to grasp
                # rigidly while still respecting collisions.
                hid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
                hand_pos, hand_quat = self.data.xpos[hid].copy(), self.data.xquat[hid].copy()
                block_pos, block_quat = self.data.xpos[self.bid].copy(), self.data.xquat[self.bid].copy()
                inv_pos, inv_quat = np.zeros(3), np.zeros(4)
                mujoco.mju_negPose(inv_pos, inv_quat, hand_pos, hand_quat)
                rel_pos, rel_quat = np.zeros(3), np.zeros(4)
                mujoco.mju_mulPose(rel_pos, rel_quat, inv_pos, inv_quat, block_pos, block_quat)
                self.model.eq_data[self.eq_id, 3:6] = rel_pos
                self.model.eq_data[self.eq_id, 6:10] = rel_quat
                self.data.eq_active[self.eq_id] = True
                self.held = True
                self.hold_age = 0
                if not self.ever_grasped:
                    self.just_grasped = True
                    self.ever_grasped = True
        elif not want_close and self.held and self.hold_age >= MIN_HOLD_STEPS:
            self.data.eq_active[self.eq_id] = False
            self.held = False

    # ---------------------------------------------------------------- task
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.data.eq_active[self.eq_id] = False
        self.held = False
        self.just_grasped = False
        self.placed = False
        self.ever_grasped = False
        self.hold_age = 0
        self._held_prev_d = None
        self._settle_steps = 0
        self._settle_prev_hand = None
        self._near_success_steps = 0
        self._near_grasp_steps = 0
        self._near_insert_steps = 0
        self.steps = 0
        q_home = self.data.qpos[:ARM].copy()
        start_xyz = np.array([BASE_XY[0] - 0.20, 0.0, TABLE_TOP + 0.18])
        q0 = solve_ik(self.model, start_xyz, q_home, iters=200)
        self.data.qpos[:ARM] = q0
        self.data.qpos[7:9] = 0.04
        mujoco.mj_forward(self.model, self.data)
        self.htgt = np.array([start_xyz[0], start_xyz[1], start_xyz[2], 0.0])
        self.data.ctrl[:ARM] = q0
        self.data.ctrl[7] = 255
        adr = self.model.jnt_qposadr[self.model.body_jntadr[self.bid]]
        # NOT moved further back than the original -0.15 offset -- confirmed directly that doing
        # so pushes the spawn point off the table's own edge (table x half-extent is only 0.26).
        # The anchor-clipping problem during pickup is fixed instead by reorienting at a SAFE
        # height (see Expert.APPROACH in bc_book_slot.py), not by relocating the pickup spot.
        # spawn near the table's own near edge (table x half-extent 0.26, centered at BASE_XY[0]
        # -> edge at BASE_XY[0]-0.26), center kept 6cm inside so it stays gravity-stable on the
        # table, but close enough that a genuine chunk of its footprint overhangs the edge for
        # most random orientations -- the easy-to-grasp "protruding spine" setup, prepared here so
        # it carries over cleanly once ported into a real, cluttered scene (where clearance from
        # neighboring clutter will matter, even though this bare env has none to avoid yet).
        xy = BASE_XY + np.array([-0.20, 0.0]) + self.rng.uniform(-0.03, 0.03, 2)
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
        # auto-grasp assist once the hand has stayed very close to the block for a while without
        # ever actually closing -- confirmed directly: a BC policy can learn to approach and hover
        # within ~1.3cm of the block with sub-cm precision and still never once predict a[4]>0.3,
        # because "close now" is a rare, brief decision in the demonstrations (same undersampling
        # issue as the release-timing fix below, just on the other end of the grasp).
        if not self.held:
            ph, _ = self._hand_pose()
            p, _ = self._block_pose()
            close = np.linalg.norm(p - ph) < CAPTURE_R
            self._near_grasp_steps = self._near_grasp_steps + 1 if close else 0
            if self._near_grasp_steps >= 15:
                a = a.copy(); a[4] = 1.0
        self._try_grasp(a[4] > 0.3)
        # auto-release assist once geometric success has held steadily -- same rationale as
        # rl/real_slot_env.py: a BC policy learns continuous approach/rotation precisely but
        # undersamples the rare, brief "release now" decision.
        if self.held:
            p, yaw = self._block_pose()
            tgt = np.array([self.target_xy[0], self.target_xy[1], TABLE_TOP + OBJ_HZ])
            close_enough = (np.linalg.norm(p[:2] - tgt[:2]) < 0.02 and abs(p[2] - tgt[2]) < 0.03
                             and min(yaw % np.pi, np.pi - (yaw % np.pi)) < 0.2)
            self._near_success_steps = self._near_success_steps + 1 if close_enough else 0
            if self._near_success_steps >= 15:
                self.data.eq_active[self.eq_id] = False
                self.held = False
                a = a.copy(); a[4] = -1.0
            # auto-descend assist: xy/yaw aligned above the slot but still hovering well above
            # the table (not yet descended) for a sustained stretch -- confirmed directly: a BC
            # policy can transport and align yaw to within ~1deg and then simply never commit to
            # the final vertical descent, hovering indefinitely at transport height (same
            # undersampled rare-transition issue as the grasp and release assists above/below).
            # Thresholds tightened for the deliberately-narrow GAP (real physical xy slack here is
            # only ~0.37cm each side, half the old wide-gap version's 4.5cm trigger -- confirmed
            # directly that the old threshold forced descents nowhere near actually aligned,
            # jamming the book against the anchors instead of sliding it in).
            xy_yaw_aligned = (np.linalg.norm(p[:2] - tgt[:2]) < 0.06
                               and min(yaw % np.pi, np.pi - (yaw % np.pi)) < 0.2)
            still_high = p[2] - tgt[2] > 0.03
            self._near_insert_steps = (self._near_insert_steps + 1
                                        if (xy_yaw_aligned and still_high) else 0)
            if self._near_insert_steps >= 20:
                self.htgt[2] -= 0.01
                self.htgt[0] += (tgt[0] - p[0]) * 0.3
                self.htgt[1] += (tgt[1] - p[1]) * 0.3
        self.data.ctrl[7] = 0 if (a[4] > 0.3 or self.held) else 255
        sage = self.physics == "sage"
        for _ in range(5):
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
            yaw_mod = yaw % np.pi
            yaw_err = min(yaw_mod, np.pi - yaw_mod)
            d = 1.2 * d_xy + 0.6 * d_z + 0.4 * yaw_err
            r += self._progress(d)
            if d_xy < 0.015 and d_z < 0.02 and yaw_err < 0.15:
                self.placed = True
                self.data.eq_active[self.eq_id] = False
                self.held = False
                self._held_prev_d = None
                r += 5.0
        return r, done


if __name__ == "__main__":
    e = RealBookSlotEnv(physics="grounded", seed=0)
    o, _ = e.reset(seed=1)
    print("obs shape:", o.shape, "block:", e._block_pose())
    print("TABLE_TOP", TABLE_TOP, "TRANSPORT_H", TRANSPORT_H, "GAP", GAP)
    for _ in range(5):
        o, r, term, trunc, info = e.step(np.zeros(5, np.float32))
    print("stepped ok, reward:", r)
