"""Same proven stack-curriculum environment as arm_gripper_env.py/pretrain_stack2.py, with ONLY
the object geometry swapped from the synthetic 5cm cube to the REAL "jar2" object dimensions
measured tonight in rl/arm_stack_full_scene.py (radius ~3cm, height ~12cm) -- table height, arm
start position, and spawn randomization range are all left identical to the already-validated
curriculum so a warm-started policy has the least possible new ground to cover. Bottom object
stays a box (flat, stable base); top (carried/placed) object is a cylinder, matching tonight's
finding that landing a box on a box with mismatched yaw is corner contact, not flush, while two
independently-placed real round objects almost never share a yaw.

Does NOT modify arm_gripper_env.py -- that file is the validated baseline other curriculum stages
still depend on. Everything size-dependent is duplicated here as instance attributes instead of
the base module's HALF/TABLE_TOP globals.

    .venv-rl/Scripts/python rl/real_stack_env.py   # scripted smoke test
"""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_demo import ARM, solve_ik
from arm_gripper_env import ArmGripperEnv, BASE_XY, HAND_V, HAND_W

# real jar2 dimensions from tonight's scene reconstruction (width=length=0.0668m, height=0.1197m,
# horizontal footprint shrunk 0.9x matching scene_mjc.py's convention): radius ~0.03, half-height
# ~0.06. Table height and arm reach point deliberately UNCHANGED from the synthetic curriculum.
OBJ_R = 0.03
OBJ_HALF_H = 0.06
TABLE_TOP = 0.40


class RealJarStackEnv(ArmGripperEnv):
    def __init__(self, physics="grounded", max_steps=None, seed=0):
        super().__init__(task="stack", physics=physics, max_steps=max_steps, seed=seed)

    def _xml_path(self):
        franka = Path(__file__).resolve().parent / "franka"
        r, hh = OBJ_R, OBJ_HALF_H
        # same contype/conaffinity split as the base env: the arm's real collision geoms must
        # NOT collide with the objects (grasping is purely the kinematic pose-copy, not contact),
        # while objects still rest on the table/each other normally.
        blk0 = (f'<body name="blk0" pos="{BASE_XY[0]} -0.08 {TABLE_TOP+hh}"><freejoint/>'
                f'<geom type="box" size="{r} {r} {hh}" mass="0.2" friction="1 0.02 0.001" '
                f'rgba="0.3 0.68 0.46 1" contype="2" conaffinity="2"/></body>')
        blk1 = (f'<body name="blk1" pos="{BASE_XY[0]} 0.08 {TABLE_TOP+hh}"><freejoint/>'
                f'<geom type="cylinder" size="{r} {hh}" mass="0.12" friction="1 0.02 0.05" '
                f'rgba="0.3 0.68 0.46 1" contype="2" conaffinity="2" condim="6"/></body>')
        xml = f"""
<mujoco model="real_jar_stack">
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
    {blk0}
    {blk1}
  </worldbody>
</mujoco>"""
        p = franka / "_real_jar_stack_tmp.xml"
        p.write_text(xml)
        return str(p)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.held = None
        self.just_grasped = False
        self.placed = [False] * self.n_blocks
        self.ever_grasped = [False] * self.n_blocks
        self._held_prev_d = None
        self._hold_age = 0
        self._settle_steps = 0
        self._settle_prev_hand = None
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
        for i, bid in enumerate(self.block_ids[:self.n_blocks]):
            xy = BASE_XY + self.rng.uniform(-0.07, 0.07, 2) + np.array([0.0, 0.08 * (1 if i else -1)])
            adr = self.model.jnt_qposadr[self.model.body_jntadr[bid]]
            self.data.qpos[adr:adr + 3] = [xy[0], xy[1], TABLE_TOP + OBJ_HALF_H + 0.001]
            self.data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
        self.target_xy = BASE_XY + np.array([0.08, -0.12])
        mujoco.mj_forward(self.model, self.data)
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, np.float32), -1, 1)
        dt = self.model.opt.timestep * 5
        self.htgt[0] += a[0] * HAND_V * dt
        self.htgt[1] += a[1] * HAND_V * dt
        self.htgt[2] = np.clip(self.htgt[2] + a[2] * HAND_V * dt, TABLE_TOP + 0.01, TABLE_TOP + 0.30)
        self.htgt[3] += a[3] * HAND_W * dt
        q_target = solve_ik(self.model, self.htgt[:3], self.data.qpos[:ARM].copy(), iters=25)
        self.data.ctrl[:ARM] = q_target
        self._try_grasp(a[4] > 0.3)
        self.data.ctrl[7] = 0 if (a[4] > 0.3 or self.held is not None) else 255
        sage = self.physics == "sage"
        for _ in range(5):
            self._apply_hold()
            if sage:
                from sage_physics import sage_step
                sage_step(self.model, self.data, self.block_dofs)
            else:
                mujoco.mj_step(self.model, self.data)
        self.steps += 1
        reward, done = self._reward_stack_real()
        trunc = self.steps >= self.max_steps
        return self._obs(), reward, done, trunc, {"placed": list(self.placed)}

    def _reward_stack_real(self):
        ph, _ = self._hand_pose()
        r = -0.01
        if self.just_grasped:
            r += 4.0
            self.just_grasped = False
        done = False
        if all(self.placed) and self.held is None:
            bonus, done = self._settle(ph)
            r += bonus
        elif self.held is None:
            nxt = self.placed.index(False)
            p, _ = self._block_pose(nxt)
            d = np.linalg.norm(ph - p)
            r -= 0.5 * d
        else:
            i = self.held
            p, yaw = self._block_pose(i)
            if i == 0:
                tgt = np.array([self.target_xy[0], self.target_xy[1], TABLE_TOP + OBJ_HALF_H])
            else:
                base_p, _ = self._block_pose(0)
                tgt = base_p + np.array([0, 0, 2 * OBJ_HALF_H])
            d = np.linalg.norm(p - tgt)
            r += self._progress(d)
            # success thresholds scaled up from the base env's (15mm/8cm, tuned for a 2.5cm-half
            # cube) in proportion to this object's larger radius (3cm) -- a fixed absolute
            # tolerance tuned for a smaller object is unnecessarily tight for a bigger one.
            if d < 0.02 and abs(ph[2] - p[2]) < 0.09:
                self.placed[i] = True
                self.held = None
                self._held_prev_d = None
                r += 3.0
        return r, done


class RealJarStartStackingEnv(RealJarStackEnv):
    """Same curriculum isolation as pretrain_stack2.py's StartStackingEnv: block0 is teleported to
    its target and marked placed, block1 is force-grasped at reset. Isolates exactly the skill we
    actually need deployed -- carry an already-held object to a position on top of another
    already-resting one -- from approach/grasp, which tonight's scripted sequence already proved
    out directly in the real scene."""

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        tgt0 = np.array([self.target_xy[0], self.target_xy[1], TABLE_TOP + OBJ_HALF_H])
        adr0 = self.model.jnt_qposadr[self.model.body_jntadr[self.block_ids[0]]]
        self.data.qpos[adr0:adr0 + 3] = tgt0
        self.data.qpos[adr0 + 3:adr0 + 7] = [1, 0, 0, 0]
        self.placed[0] = True
        self.ever_grasped[0] = True
        p1, _ = self._block_pose(1)
        q = solve_ik(self.model, p1, self.data.qpos[:7].copy(), iters=200)
        self.data.qpos[:7] = q
        mujoco.mj_forward(self.model, self.data)
        self.htgt[:3] = p1
        self._try_grasp(True)
        self.just_grasped = False
        return self._obs(), info


class RealJarCollisionStackEnv(RealJarStackEnv):
    """Same task, but the generic flat training table is replaced with a proxy sized from a REAL
    table, positioned using the SAME clearance convention the already-working bare table uses --
    NOT by reusing SAGE's own recorded coordinates for the obstacle.

    Two earlier attempts both made the same root mistake: taking the real scene's own shift
    (computed to land a specific object PAIR at the arm's reach point) and applying it to some
    OTHER nearby real object (a cabinet, then a nightstand) as if that shift meant anything for
    the obstacle too. It doesn't -- that shift was never computed with the arm's own fixed base
    in mind, so it can place a real obstacle right on top of the arm's shoulder (cabinet, 10cm
    clearance, 1.2m tall) or just barely large enough to be usable (nightstand, 0.41m clearance,
    but only 0.55x0.54m -- a nightstand, not a worktable). Confirmed directly both times: the
    cabinet made 9000+/14000 steps of every rollout collide no matter how long training ran; the
    nightstand was workable (bare policy already got 7/10 with 0.5% contact) but still cramped.

    Correct approach: take a genuinely large real TABLE's size (1.58m x 0.81m x 0.57m tall,
    scene 20251213_194407_layout_ec862ce1's room_9bcee107_table_850c0ecc -- the biggest literal
    "table" found with a round object resting on it anywhere in the dataset) and place it
    OURSELVES using the bare env's own proven clearance (0.24m from the arm's fixed base to the
    near edge), exactly as if this were simply a bigger version of the table that already works.
    Object sizes (OBJ_R/OBJ_HALF_H, from jar2) are independent of which table we pick."""

    # table's long axis (1.58m) runs side-to-side (y); its short axis (0.81m) is the depth
    # (x, toward/away from the arm) -- matches the bare env's own near-edge clearance (0.24m)
    _ARM_CLEARANCE = 0.24
    _DEPTH_HALF, _BREADTH_HALF, _HEIGHT_HALF = 0.81 / 2, 1.58 / 2, 0.57 / 2
    CAB_XY = (BASE_XY[0] - 0.5 + _ARM_CLEARANCE + _DEPTH_HALF, 0.0)
    CAB_HALF = (_DEPTH_HALF, _BREADTH_HALF, _HEIGHT_HALF)

    def _xml_path(self):
        franka = Path(__file__).resolve().parent / "franka"
        r, hh = OBJ_R, OBJ_HALF_H
        blk0 = (f'<body name="blk0" pos="{BASE_XY[0]} -0.08 {TABLE_TOP+hh}"><freejoint/>'
                f'<geom type="box" size="{r} {r} {hh}" mass="0.2" friction="1 0.02 0.001" '
                f'rgba="0.3 0.68 0.46 1" contype="2" conaffinity="2"/></body>')
        blk1 = (f'<body name="blk1" pos="{BASE_XY[0]} 0.08 {TABLE_TOP+hh}"><freejoint/>'
                f'<geom type="cylinder" size="{r} {hh}" mass="0.12" friction="1 0.02 0.05" '
                f'rgba="0.3 0.68 0.46 1" contype="2" conaffinity="2" condim="6"/></body>')
        cx, cy = self.CAB_XY
        chx, chy, chz = self.CAB_HALF
        cab_z = TABLE_TOP - chz   # top surface pinned at TABLE_TOP regardless of real-data noise
        cabinet = (f'<body name="cabinet" pos="{cx} {cy} {cab_z}">'
                   f'<geom name="cabinet_geom" type="box" size="{chx} {chy} {chz}" '
                   f'rgba="0.52 0.47 0.42 1" contype="1" conaffinity="3"/></body>')
        xml = f"""
<mujoco model="real_jar_stack_collision">
  <include file="panda.xml"/>
  <statistic center="0.4 0 0.5" extent="1.1"/>
  <visual><global offwidth="520" offheight="440"/>
    <headlight diffuse="0.5 0.5 0.5" ambient="0.4 0.4 0.4"/></visual>
  <worldbody>
    <light pos="0.5 0 2.2" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <light pos="0.0 -0.6 1.6" dir="0.3 0.4 -1" diffuse="0.5 0.5 0.6"/>
    <geom type="plane" size="3 3 0.1" rgba="0.2 0.21 0.25 1" contype="1" conaffinity="3"/>
    {cabinet}
    {blk0}
    {blk1}
  </worldbody>
</mujoco>"""
        p = franka / "_real_jar_stack_collision_tmp.xml"
        p.write_text(xml)
        return str(p)

    def _cabinet_contact_count(self):
        cab_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cabinet_geom")
        n = 0
        for ci in range(self.data.ncon):
            c = self.data.contact[ci]
            if c.geom1 == cab_gid or c.geom2 == cab_gid:
                other = c.geom2 if c.geom1 == cab_gid else c.geom1
                body = self.model.body(self.model.geom_bodyid[other]).name
                if body not in ("blk0", "blk1", "cabinet"):   # only count ARM contact, not blocks
                    n += 1
        return n

    def _reward_stack_real(self):
        r, done = super()._reward_stack_real()
        n_contact = self._cabinet_contact_count()
        if n_contact:
            r -= 0.1 * n_contact
        return r, done


class RealJarCollisionStartStackingEnv(RealJarStartStackingEnv, RealJarCollisionStackEnv):
    """RealJarStartStackingEnv's curriculum reset (block0 pre-placed, block1 pre-grasped) combined
    with RealJarCollisionStackEnv's real-cabinet-shaped obstacle + collision penalty -- MRO
    resolves _xml_path/_reward_stack_real to the collision-aware versions (RealJarStartStackingEnv
    doesn't define either) while reset() stays the curriculum-isolated one."""
    pass


if __name__ == "__main__":
    e = RealJarStackEnv(physics="grounded", seed=0)
    o, _ = e.reset(seed=1)
    print("obs shape:", o.shape, "block0:", e._block_pose(0)[0].round(3),
          "block1:", e._block_pose(1)[0].round(3), "target_xy:", e.target_xy)
    for _ in range(5):
        o, r, term, trunc, info = e.step(np.zeros(5, np.float32))
    print("stepped ok, reward:", r)
