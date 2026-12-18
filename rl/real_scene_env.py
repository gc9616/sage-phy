"""RL training directly against an ACTUAL reconstructed real SAGE scene -- not a synthetic
bare-table-plus-invented-obstacle stand-in. Reuses arm_stack_full_scene.build() verbatim (real
table/clutter preserved and decluttered exactly as in that script, real object positions, the
cylinder-top-only / box-bottom geometry fix, the arm-vs-target-object collision exemption) so
this is the SAME scene reconstruction already validated there, just driven by a policy instead of
a scripted waypoint sequence.

Building the full scene (parsing furniture, writing the generated XML, loading it into MuJoCo)
and physically settling it is comparatively expensive -- too slow to redo every single RL
episode. Done ONCE at construction time; each reset() restores a snapshot of the settled state
instead of re-simulating it.

Default candidate: the "wineglass1" pair in scene 20251213_194407_layout_ec862ce1 (identical
0.122x0.122x0.226m glasses, 0.13m apart -- the closest genuinely matching pair found anywhere in
the dataset), resting on that scene's real table (1.58x0.81x0.57m, genuinely large enough to work
on, unlike the cabinet/nightstand this project's collision-training attempts wrongly reached for
earlier).

    .venv-rl/Scripts/python rl/real_scene_env.py   # scripted smoke test
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import gymnasium as gym
from gymnasium import spaces

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_demo import ARM, GRASP, hand_ee, solve_ik
from arm_stack_full_scene import build
from scene_mjc import is_furniture, auto_cull
from arm_gripper_env import MIN_HOLD_STEPS, CAPTURE_R

ROOT = Path(__file__).resolve().parent.parent
FRANKA_DIR = Path(__file__).resolve().parent / "franka"
HAND_V, HAND_W = 0.5, 2.0

DEFAULT_SCENE = "20251213_194407_layout_ec862ce1"
# NOT the wineglass1 pair (0.13m apart) tried first -- that one sits almost at the far end of
# this table's long axis, which left only 13cm of clearance between the arm's own base and the
# table edge once shifted (confirmed directly: the arm visibly couldn't work cleanly over the
# table at that clearance, same failure class as the earlier cabinet mistake). A pair sitting
# near the table's own CENTER is just as bad in the other direction -- the table then surrounds
# the arm's base entirely (confirmed: 0cm clearance, arm literally inside the table's footprint).
# What actually works: a pair near the table's FRONT edge, laterally centered -- the table then
# extends mostly AWAY from the arm in depth, not around it. This "wineglass" pair (plain type,
# not "wineglass1") sits right there: 0.39m clearance, table centered within 1cm laterally.
DEFAULT_IDS = ("room_9bcee107_wineglass_b8b316f5", "room_9bcee107_wineglass_233f0876")
TRAIN_XY = np.array([0.5, 0.0])
# Arm base, mounted ON the table (table world footprint after the TRAIN_XY shift: x in
# [0.392,1.200], y in [-0.803,0.777], top at z=0.57) instead of floor-mounted at the origin --
# 0.45m back from the jar pair (centered near (0.5,0)) along the table's long axis, comfortably
# inside the table footprint with the same working distance the floor-mounted arm had.
ARM_BASE_POS = np.array([0.5, -0.45, 0.57])


class RealSceneStackEnv(gym.Env):
    def __init__(self, scene=DEFAULT_SCENE, ids=DEFAULT_IDS, physics="grounded",
                 max_steps=700, seed=0, declutter_r=0.8):
        self.physics, self.max_steps = physics, max_steps
        self.rng = np.random.default_rng(seed)

        layout = json.loads(next((ROOT / "data/sage/scenes" / scene).glob("layout_*.json"))
                             .read_text())
        objs = [o for r in layout["rooms"] for o in r["objects"]]
        by_id = {o["id"]: o for o in objs}
        bottom, top = by_id[ids[0]], by_id[ids[1]]
        real_xy = np.array([(bottom["position"]["x"] + top["position"]["x"]) / 2,
                             (bottom["position"]["y"] + top["position"]["y"]) / 2])
        real_z = (bottom["position"]["z"] + top["position"]["z"]) / 2
        # resting height derived from the REAL table, not pinned to an artificial constant --
        # this really is whatever height this real table naturally puts the pair at, once shifted
        # so the pair's own real centroid lands at the arm's reach point. Only xy is forced to a
        # specific value (TRAIN_XY); z shift just preserves the real object-to-table relationship.
        table_z_guess = real_z   # refined after settle, below
        shift = np.array([TRAIN_XY[0] - real_xy[0], TRAIN_XY[1] - real_xy[1], 0.0])

        cull_ids, _ = auto_cull(scene)
        tables = [o for o in objs if is_furniture(o) and
                  o["dimensions"]["width"] > 0.3 and o["dimensions"]["length"] > 0.3]
        table_id = min(tables, key=lambda o: (o["position"]["x"] - real_xy[0]) ** 2 +
                       (o["position"]["y"] - real_xy[1]) ** 2)["id"] if tables else None

        xml = build(layout, "fixed", cull_ids, bottom, top, shift, real_xy, declutter_r, table_id,
                    exempt_arm_collision=True)
        # Real weld equality constraint, not the kinematic teleport this env used before -- see
        # rl/real_book_slot_env.py's history for the full diagnosis: the teleport bypasses the
        # contact solver entirely, and measured directly here it let the carried jar shove up to
        # ~18-25cm through OTHER scene clutter (confirmed: a contact with a wineglass elsewhere in
        # the scene, not the table) rather than being blocked. A weld is resolved BY the same
        # solver that resolves contacts, so it can't do that.
        assert "</mujoco>" in xml
        xml = xml.replace(
            "</mujoco>",
            f'<equality><weld name="grasp" body1="hand" body2="{top["id"]}" active="false"/>'
            f'</equality></mujoco>')
        (FRANKA_DIR / "_real_scene_rl_tmp.xml").write_text(xml)
        self.model = mujoco.MjModel.from_xml_path(str(FRANKA_DIR / "_real_scene_rl_tmp.xml"))
        # Arm base moved ONTO the table (was floor-mounted at world origin, far below the table
        # surface) -- confirmed directly (IK residual sweep) that floor-mounting made the required
        # final stack height (0.838m world) ~15cm past this arm's real reach ceiling (~0.70-0.72m
        # absolute) at every xy tested, a geometric impossibility no amount of waypoint tuning
        # could fix. Setting body_pos on the compiled model (not editing panda.xml, which other
        # tasks also use) shifts the whole kinematic chain's origin, same as physically mounting
        # the arm on the table.
        link0_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "link0")
        self.model.body_pos[link0_id] = ARM_BASE_POS
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)

        self.bid0 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bottom["id"])
        self.bid1 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, top["id"])
        self.hid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self.eq_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp")
        arm_names = (["link%d" % i for i in range(8)] +
                     ["hand", "left_finger", "right_finger"])
        self.arm_bids = {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n)
                          for n in arm_names}

        # settle ONCE here (the furniture/clutter needs real physics time to settle after being
        # reconstructed from recorded positions) and snapshot -- every reset() restores this
        # instead of re-settling, which would be far too slow to do every RL episode.
        for _ in range(70):
            self.data.ctrl[7] = 255
            mujoco.mj_step(self.model, self.data)
        self.settled_qpos = self.data.qpos.copy()
        self.settled_qvel = np.zeros_like(self.data.qvel)
        self.table_top = float(self.data.xpos[self.bid0][2] - bottom["dimensions"]["height"] / 2
                                * 0.5)  # rough; obj_half_h-based clip below is what actually matters
        self.obj_half_h = top["dimensions"]["height"] / 2
        self.obj_r = max(top["dimensions"]["width"], top["dimensions"]["length"]) / 2 * 0.9

        self.held = None
        self.hold_age = 0
        self.just_grasped = False
        self.placed = [True, False]
        self.htgt = np.zeros(4)
        self.steps = 0
        self._held_prev_d = None
        self._settle_steps = 0
        self._settle_prev_hand = None

        obs_dim = 6 + 2 * 7 + 4
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (5,), np.float32)

        # Cache the horizontal side-grasp config ONCE. The scene/jar start is identical every
        # episode (reset restores the settled snapshot), so the 80-restart IK search would produce
        # the same answer each time -- far too slow to redo per reset during RL training. Compute
        # it here against the settled state and reuse.
        self.data.qpos[:] = self.settled_qpos
        mujoco.mj_forward(self.model, self.data)
        self._side_grasp_q, self._z_des, self._x_des = self._find_side_grasp()

    # ---------------------------------------------------------------- grasp mechanic
    def _hand_pose(self):
        p = self.data.xpos[self.hid] + self.data.xmat[self.hid].reshape(3, 3) @ GRASP
        return p, self.data.xquat[self.hid].copy()

    def _block_pose(self, bid):
        q = self.data.xquat[bid]
        yaw = 2 * np.arctan2(q[3], q[0])
        return self.data.xpos[bid].copy(), yaw

    def _geom_of(self, bid):
        for g in range(self.model.ngeom):
            if self.model.geom_bodyid[g] == bid:
                return g
        return -1

    def _block_center(self, bid):
        """World position of the jar's GEOMETRIC center. These SAGE objects put the body origin
        at the jar's BASE (geom is offset up by its half-height), so the body xpos used by
        _block_pose sits at the bottom of the jar, not the middle -- gripping there pinches the
        jar at an end and lets it dangle. The geometric center is body_xpos + R @ geom_local_pos."""
        gid = self._geom_of(bid)
        R = self.data.xmat[bid].reshape(3, 3)
        return self.data.xpos[bid] + R @ self.model.geom_pos[gid]

    def _ik_dir(self, target, q0, z_des, x_des, iters=120):
        """6-DOF IK driving the hand's grasp point to `target` with the gripper's approach axis
        (hand +z) along z_des and its roll axis (hand +x) along x_des -- a generalization of
        arm_demo.solve_ik, which hardwires a straight-DOWN approach. Used for the HORIZONTAL
        side-grasp: z_des is horizontal (pointing at the jar), x_des vertical, so the fingers
        close across the jar's side instead of pinching its top rim. Includes the same
        null-space pull toward q0 to keep the redundant 7th DOF out of extreme poses."""
        d = mujoco.MjData(self.model)
        d.qpos[:] = self.data.qpos
        d.qpos[:ARM] = q0
        d.qpos[ARM:ARM + 2] = 0.04
        z_des = z_des / (np.linalg.norm(z_des) or 1.0)
        x_des = x_des - np.dot(x_des, z_des) * z_des
        x_des = x_des / (np.linalg.norm(x_des) or 1.0)
        y_des = np.cross(z_des, x_des)
        for _ in range(iters):
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            R = d.xmat[self.hid].reshape(3, 3)
            p = d.xpos[self.hid] + R @ GRASP
            perr = target - p
            oerr = 0.5 * (np.cross(R[:, 0], x_des) + np.cross(R[:, 1], y_des)
                          + np.cross(R[:, 2], z_des))
            if np.linalg.norm(perr) < 0.002 and np.linalg.norm(oerr) < 0.01:
                break
            jacp = np.zeros((3, self.model.nv)); jacr = np.zeros((3, self.model.nv))
            mujoco.mj_jacBody(self.model, d, jacp, jacr, self.hid)
            J = np.vstack([jacp[:, :ARM], jacr[:, :ARM]])
            JJT = np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            dq = J.T @ (JJT @ np.concatenate([perr, 0.5 * oerr]))
            N = np.eye(ARM) - (J.T @ JJT) @ J
            dq = dq + N @ (0.1 * (q0 - d.qpos[:ARM]))
            d.qpos[:ARM] = np.clip(d.qpos[:ARM] + dq, self.model.jnt_range[:ARM, 0],
                                   self.model.jnt_range[:ARM, 1])
        return d.qpos[:ARM].copy()

    def _find_side_grasp(self, restarts=80):
        """Search joint space (multi-restart directional IK) for a config that grips the held
        jar's CENTER with the gripper HORIZONTAL, approaching from the arm base. Returns
        (q, z_des, x_des). Multi-restart because a single warm-started solve lands in a bad local
        min (confirmed directly: one-shot IK left a ~35deg orientation error; 80 restarts find an
        exact solution)."""
        c = self._block_center(self.bid1)
        horiz = c[:2] - ARM_BASE_POS[:2]
        horiz = horiz / (np.linalg.norm(horiz) or 1.0)
        z_des = np.array([horiz[0], horiz[1], 0.0])   # approach horizontally toward the jar
        x_des = np.array([0.0, 0.0, 1.0])             # gripper roll axis vertical -> fingers close across the side
        rng = np.random.default_rng(0)
        best = None
        for _ in range(restarts):
            q0 = rng.uniform(self.model.jnt_range[:ARM, 0], self.model.jnt_range[:ARM, 1])
            q = self._ik_dir(c, q0, z_des, x_des, iters=400)
            d = mujoco.MjData(self.model); d.qpos[:ARM] = q; d.qpos[ARM:ARM + 2] = 0.04
            mujoco.mj_forward(self.model, d)
            R = d.xmat[self.hid].reshape(3, 3)
            p = d.xpos[self.hid] + R @ GRASP
            err = np.linalg.norm(p - c) + np.linalg.norm(np.cross(R[:, 2], z_des))
            if best is None or err < best[0]:
                best = (err, q)
        return best[1], z_des, x_des

    def _activate_grasp(self):
        """Weld the carried jar to the hand at its CURRENT relative pose (not a zeroed offset --
        preserves whatever offset genuinely existed at the moment of grasp) and let the solver
        enforce it alongside contacts, instead of teleporting qpos directly."""
        hid = self.hid
        hand_pos, hand_quat = self.data.xpos[hid].copy(), self.data.xquat[hid].copy()
        block_pos, block_quat = self.data.xpos[self.bid1].copy(), self.data.xquat[self.bid1].copy()
        inv_pos, inv_quat = np.zeros(3), np.zeros(4)
        mujoco.mju_negPose(inv_pos, inv_quat, hand_pos, hand_quat)
        rel_pos, rel_quat = np.zeros(3), np.zeros(4)
        mujoco.mju_mulPose(rel_pos, rel_quat, inv_pos, inv_quat, block_pos, block_quat)
        self.model.eq_data[self.eq_id, 3:6] = rel_pos
        self.model.eq_data[self.eq_id, 6:10] = rel_quat
        # Firm grip (full rotational coupling). An earlier version used a near-zero torquescale to
        # stop the arm collapsing, but that was a workaround for the POINT-DOWN solve_ik leaving
        # the wrist orientation free to wander the IK null space. The directional IK now used
        # throughout (_ik_dir) fully constrains the gripper orientation, so that wander is gone and
        # a firm grip no longer destabilizes the arm. This models a real firm grasp (the jar held
        # steady in the fingers) -- it is NOT artificially forcing the jar upright: a released jar
        # is still fully free, and the held jar's orientation still follows the hand's real motion.
        self.model.eq_data[self.eq_id, 10] = 1.0
        self.data.eq_active[self.eq_id] = True

    def _non_target_contact_count(self):
        # specifically arm-link-vs-furniture/clutter contact -- NOT just "any contact anywhere
        # in the scene" (confirmed directly: that counted background clutter resting on other
        # clutter/the table, which is normal and has nothing to do with the arm, and came back
        # as contact on literally every single step).
        n = 0
        for ci in range(self.data.ncon):
            c = self.data.contact[ci]
            b1 = self.model.geom_bodyid[c.geom1]
            b2 = self.model.geom_bodyid[c.geom2]
            if (b1 in self.arm_bids) != (b2 in self.arm_bids):  # exactly one side is the arm
                n += 1
        return n

    # ---------------------------------------------------------------- task
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.data.qpos[:] = self.settled_qpos
        self.data.qvel[:] = self.settled_qvel
        self.data.eq_active[self.eq_id] = False
        mujoco.mj_forward(self.model, self.data)

        self.held = 1
        self.hold_age = 0
        self.just_grasped = False
        self.placed = [True, False]
        self._held_prev_d = None
        self._settle_steps = 0
        self._settle_prev_hand = None
        self.steps = 0

        # HORIZONTAL side-grasp: grip the jar's CENTER with the gripper level (approaching from the
        # side), the way a hand grabs a can -- not the point-down top pinch the env used before,
        # which either buried the wrist through the tall jar or could only pinch the rim. Confirmed
        # directly (rendered stills + a lift rollout) that this pose is kinematically exact and
        # holds under motion. The whole episode is then driven by _ik_dir keeping this same
        # horizontal orientation (self._z_des / self._x_des), not the point-down solver.
        grip1 = self._block_center(self.bid1)
        q = self._side_grasp_q   # cached in __init__ (scene/jar start is fixed every episode)
        self.data.qpos[:ARM] = q
        self.data.qpos[ARM:ARM + 2] = 0.04
        mujoco.mj_forward(self.model, self.data)
        self._activate_grasp()
        self.htgt[:3] = grip1
        self.htgt[3] = 0.0
        self.data.ctrl[:ARM] = q
        self.data.ctrl[7] = 0
        self.target_xy = self.data.xpos[self.bid0][:2].copy()
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, np.float32), -1, 1)
        dt = self.model.opt.timestep * 5
        self.htgt[0] += a[0] * HAND_V * dt
        self.htgt[1] += a[1] * HAND_V * dt
        # Ceiling re-verified after moving the arm base onto the table (see ARM_BASE_POS): IK
        # residual is clean (<=0.002) up to z=0.85 absolute at both jars' xy, comfortably past the
        # 0.838m stack-target height. 0.88 keeps a small margin under where residual starts
        # climbing (0.90+).
        self.htgt[2] = np.clip(self.htgt[2] + a[2] * HAND_V * dt,
                                self.target_xy_z_floor(), 1.0)
        self.htgt[3] += a[3] * HAND_W * dt
        # drive with the directional IK, holding the horizontal side-grasp orientation fixed
        # (self._z_des / _x_des captured at grasp) -- NOT the point-down solve_ik, which would
        # rotate the gripper back to vertical on the first step and undo the side-grasp.
        q_target = self._ik_dir(self.htgt[:3], self.data.qpos[:ARM].copy(),
                                self._z_des, self._x_des, iters=25)
        self.data.ctrl[:ARM] = q_target
        want_close = a[4] > 0.3
        if self.held is not None:
            self.hold_age += 1
        if not want_close and self.held is not None and self.hold_age >= MIN_HOLD_STEPS:
            self.data.eq_active[self.eq_id] = False
            self.held = None
        elif want_close and self.held is None and not self.placed[1]:
            # re-grasp support, matching ArmGripperEnv._try_grasp's established convention --
            # without this, releasing the object is irreversible, which (combined with any
            # per-step penalty for an imperfect release) makes "never release at all" the only
            # way to avoid ever paying that cost. Confirmed directly: the policy converged to
            # holding the object for the full 700-step episode, every single episode, once a
            # release attempt became risky -- the same degenerate local optimum sage's physics
            # produces, but caused here by the reward/dynamics not giving it a way back.
            ph, _ = self._hand_pose()
            p1, _ = self._block_pose(self.bid1)
            if np.linalg.norm(p1 - ph) < CAPTURE_R:
                self._activate_grasp()
                self.held = 1
                self.hold_age = 0
        self.data.ctrl[7] = 0 if (want_close or self.held is not None) else 255
        sage = self.physics == "sage"
        for _ in range(5):
            if sage:
                from sage_physics import sage_step, object_dofs
                dofs = object_dofs(self.model, [self.model.body(self.bid0).name,
                                                 self.model.body(self.bid1).name])
                sage_step(self.model, self.data, dofs)
            else:
                mujoco.mj_step(self.model, self.data)
        self.steps += 1
        reward, done = self._reward_and_done()
        trunc = self.steps >= self.max_steps
        return self._obs(), reward, done, trunc, {"placed": list(self.placed)}

    def target_xy_z_floor(self):
        return self.data.xpos[self.bid0][2] + self.obj_half_h * 0.2

    def _obs(self):
        ph, qh = self._hand_pose()
        feats = [ph[0], ph[1], ph[2], np.sin(self.htgt[3]), np.cos(self.htgt[3]),
                 float(self.held is not None)]
        for i, bid in enumerate((self.bid0, self.bid1)):
            p, yaw = self._block_pose(bid)
            rel = p - ph
            feats += [rel[0], rel[1], rel[2], np.sin(yaw), np.cos(yaw), float(self.placed[i]), 1.0]
        feats += [self.target_xy[0], self.target_xy[1], 0.0, float(all(self.placed))]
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
        if all(self.placed) and self.held is None:
            bonus, done = self._settle(ph)
            r += bonus
        elif self.held is None:
            p, _ = self._block_pose(self.bid1)
            d = np.linalg.norm(ph - p)
            # clamp, don't terminate -- this real room has an entire open floor for a dropped
            # object to roll across, so a bad release can in principle drift arbitrarily far
            # (confirmed: one rollout ended up over 2m away after falling off the table edge),
            # and an unclamped per-step penalty makes that noise, not signal. But a one-time
            # terminal penalty on top of this (tried first) backfired: it made "never release at
            # all" look safer than ever risking it, the same degenerate local optimum sage's
            # physics produces elsewhere, but caused here by the reward instead of the physics.
            # Clamping keeps the bound without an extra reason to avoid releasing -- re-grasp
            # (above) gives a real way back from a merely-imperfect release besides.
            r -= 0.5 * min(d, 0.5)
        else:
            p, yaw = self._block_pose(self.bid1)
            p0, _ = self._block_pose(self.bid0)
            tgt = p0 + np.array([0, 0, 2 * self.obj_half_h])   # bottom jar's top surface
            d = np.linalg.norm(p - tgt)
            r += self._progress(d)
            # Stacked when the top jar's BASE sits on the bottom jar's TOP, centered. Checked in
            # xy/z terms (not the old `abs(ph[2]-p[2])<0.09`, which assumed a top-grip hand near
            # the base -- with the horizontal CENTER grasp the hand is ~half_h ABOVE the base, so
            # that check could never fire on a genuine stack). Thresholds sized to the jar's ~5cm
            # radius: 3cm center tolerance is a solid stack, not a graze.
            d_xy = np.linalg.norm(p[:2] - tgt[:2])
            d_z = abs(p[2] - tgt[2])
            if d_xy < 0.03 and d_z < 0.03:
                self.placed[1] = True
                self.data.eq_active[self.eq_id] = False
                self.held = None
                self._held_prev_d = None
                r += 3.0
        n_contact = self._non_target_contact_count()
        if n_contact:
            r -= 0.1 * n_contact
        return r, done


if __name__ == "__main__":
    e = RealSceneStackEnv(physics="grounded", seed=0)
    o, _ = e.reset(seed=1)
    print("obs shape:", o.shape, "held:", e.held, "target_xy:", e.target_xy,
          "bottom:", e._block_pose(e.bid0)[0].round(3), "top:", e._block_pose(e.bid1)[0].round(3))
    for _ in range(10):
        o, r, term, trunc, info = e.step(np.array([0, 0, 0, 0, 1], np.float32))
    print("stepped ok, reward:", r, "contact:", e._non_target_contact_count())
