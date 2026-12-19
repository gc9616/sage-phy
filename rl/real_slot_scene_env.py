"""Slotting task INSIDE the actual reconstructed real SAGE scene (not the bare table). Same
relationship to rl/real_book_slot_env.py as rl/real_scene_env.py has to the bare stacking env:
the real scene's table + decluttered real furniture are reconstructed via
arm_stack_full_scene.build(), the arm is mounted on that table (the slotting grasp heights are
past a floor-mounted arm's reach, exactly as for stacking), and the two anchor books + the
inserted book are placed on the real table surface at the deliberately-tight gap (thin_axis*1.3,
real book dimensions) that makes the ~90deg rotation a genuine hard constraint.

The real bookdesk scene (ed24dd11) could NOT host this -- its desk is only 1.05x0.52m, too small
to mount the arm on (confirmed) -- so, as with the published stacking result, the task runs on the
same validated real table/scene the stacking task uses (ec862ce1: 1.58x0.81m, arm-on-table,
surface ~0.57m, real furniture decluttered around it).

    .venv-rl/Scripts/python rl/real_slot_scene_env.py   # scripted-expert smoke test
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
from arm_demo import ARM, GRASP, solve_ik
from arm_stack_full_scene import build
from scene_mjc import is_furniture, auto_cull
from arm_gripper_env import HAND_V, HAND_W, CAPTURE_R, MIN_HOLD_STEPS

ROOT = Path(__file__).resolve().parent.parent
FRANKA_DIR = Path(__file__).resolve().parent / "franka"

DEFAULT_SCENE = "20251213_194407_layout_ec862ce1"
DEFAULT_IDS = ("room_9bcee107_wineglass_b8b316f5", "room_9bcee107_wineglass_233f0876")
TRAIN_XY = np.array([0.5, 0.0])
ARM_BASE_POS = np.array([0.5, -0.45, 0.57])   # arm on the real table (same as stacking)

# real book dims (same as the bare slotting task), the deliberately-tight gap
THIN_HX, THIN_HY, THIN_HZ = 0.2028 / 2, 0.0248 / 2, 0.2433 / 2
OBJ_HX, OBJ_HY, OBJ_HZ = THIN_HX, THIN_HY, THIN_HZ
GAP = OBJ_HY * 2 * 1.3
_GAP2 = GAP / 2
TABLE_TOP = 0.57          # the real table's surface height in this scene

# The neighbours the book slots BETWEEN are now TALL stacks of books (not the old 6cm blocks). A
# 24cm-tall, 2.5cm-thin book standing on 6cm anchors has its centre of mass (12cm) far above any
# support, so it topples in the gap direction right after release -- that was the entire reason the
# scripted expert capped at 13/20. Tall neighbours give it a real lateral wall up past its CoM, the
# way a book stays upright wedged between others on a shelf. Two companion facts made the naive
# "just make them taller" fail before (confirmed in the bare env): (a) a tall anchor the gripper
# can touch clips the hand's collision body during the ~90deg reorient, producing violent contacts
# -- so the anchors carry the SAME contype/conaffinity (2/2) as the manipuland book, i.e. they
# support the book and rest on the table but are transparent to the arm (the identical
# simplification the welded grasp already uses on the book); and (b) a hand that grips the book's
# CENTRE sits buried among tall neighbours, so the grasp point is moved up near the book's top
# (GRASP_Z_OFF) and the hand rides above the anchors during insertion.
GRASP_Z_OFF = OBJ_HZ - 0.04      # grasp point this far ABOVE the book centre (~4cm below the top)
# Neighbour stack: a few upright books of different sizes shoulder-to-shoulder along the gap edge.
# Kept COMPACT in x (half-span ~0.067) because the reconstructed table is short along x (usable
# surface only ~0.44-0.75m, measured directly) -- a 20cm book already needs +-0.10 of that at both
# the spawn and the seated slot, so the neighbours cannot also sprawl along x or they overlap the
# book's spawn footprint and eject it. Their x-coverage (BASE +-0.067) still spans the book's
# middle, which is all the Y-topple wall needs.
ANCHOR_BOOKS = [                  # (dx along length, half_x, half_y thickness, half_z, rgba)
    (-0.045, 0.022, 0.022, 0.075, "0.55 0.33 0.20 1"),
    (0.000, 0.022, 0.028, 0.065, "0.30 0.40 0.55 1"),
    (0.045, 0.022, 0.016, 0.070, "0.45 0.50 0.30 1"),
]
# tallest neighbour ~15cm -- well above the inserted book's 12cm centre of mass (so it walls the
# Y-topple) yet low enough that the book can be lifted clear of it in transit on this short-reach
# arm. The inserted book is 24cm, so most of it still stands proud of the neighbours, as a shelved
# book does.
ANCHOR_TOP = TABLE_TOP + 2 * max(b[3] for b in ANCHOR_BOOKS)   # tallest neighbour's top

# Slotting setup position on the table. NOT the scene-shift point (TRAIN_XY, where the real
# wineglass pair was centred) -- confirmed directly that the real table is ROTATED, so its true
# footprint does not cover the book's spawn point when BASE_XY sits at the table's front edge
# (0.5,0); the book then spawns past the rotated edge and free-falls. (0.65,0) keeps both the
# insert point and the book spawn solidly on the table and both arm-reachable.
BASE_XY = np.array([0.65, 0.0])
# Book-centre heights: seated (standing between the neighbours) and in transit (lifted clear of the
# tall neighbours). Hand targets are these plus GRASP_Z_OFF because the grip is near the top.
BC_SEAT_Z = TABLE_TOP + OBJ_HZ
BC_TRANSPORT_Z = ANCHOR_TOP + OBJ_HZ + 0.08            # base ~8cm above the tallest neighbour
HAND_SEAT_Z = BC_SEAT_Z + GRASP_Z_OFF
TRANSPORT_H = BC_TRANSPORT_Z + GRASP_Z_OFF            # hand height in transit (kept name for imports)
# Spawn the book at a FIXED x on the collidable table (measured usable surface ~0.44-0.75m), far
# enough back that its +-0.10 half-length clears the neighbours' near edge (BASE-0.067) for the
# orientations that matter, but with its centre of mass well over the table so it never free-falls.
SPAWN_X = 0.47


class RealSlotSceneEnv(gym.Env):
    def __init__(self, physics="grounded", max_steps=650, seed=0, declutter_r=0.8,
                 render_clutter=False, hide_ref=False):
        self.physics, self.max_steps = physics, max_steps
        self.rng = np.random.default_rng(seed)

        layout = json.loads(next((ROOT / "data/sage/scenes" / DEFAULT_SCENE)
                                 .glob("layout_*.json")).read_text())
        objs = [o for r in layout["rooms"] for o in r["objects"]]
        by_id = {o["id"]: o for o in objs}
        bottom, top = by_id[DEFAULT_IDS[0]], by_id[DEFAULT_IDS[1]]
        real_xy = np.array([(bottom["position"]["x"] + top["position"]["x"]) / 2,
                             (bottom["position"]["y"] + top["position"]["y"]) / 2])
        shift = np.array([TRAIN_XY[0] - real_xy[0], TRAIN_XY[1] - real_xy[1], 0.0])
        tables = [o for o in objs if is_furniture(o) and
                  o["dimensions"]["width"] > 0.3 and o["dimensions"]["length"] > 0.3]
        table = min(tables, key=lambda o: (o["position"]["x"] - real_xy[0]) ** 2 +
                    (o["position"]["y"] - real_xy[1]) ** 2)
        table_id = table["id"]
        # CLEAR ONLY THE TABLE (not the whole scene -- the rest of the real scene's objects stay,
        # on their own shelves/furniture, for real-scene context). Cull the manipulands sitting ON
        # this table: confirmed directly that leftover jars on the table wedged the inserted book
        # crooked at spawn, so it was gripped tilted and toppled (the clutter-free bare env stays
        # upright 17/17). We clear the working surface for simplicity; the surrounding scene is
        # intact. "On the table" = within the table's footprint (+margin) and above its surface.
        tx, ty = table["position"]["x"], table["position"]["y"]
        thw = table["dimensions"]["width"] / 2 + 0.1
        thl = table["dimensions"]["length"] / 2 + 0.1
        ttop = table["position"]["z"] + table["dimensions"]["height"]
        cull_table = [o["id"] for o in objs if not is_furniture(o)
                      and abs(o["position"]["x"] - tx) < thw and abs(o["position"]["y"] - ty) < thl
                      and o["position"]["z"] > ttop - 0.1]
        xml = build(layout, "fixed", cull_table, bottom, top,
                    shift, real_xy, declutter_r, table_id, exempt_arm_collision=True,
                    visual_clutter=render_clutter,
                    target_rgba=("0.3 0.68 0.46 0" if hide_ref else None))

        bx = BASE_XY[0]
        # two TALL stacks of books flanking the gap -- each a few upright books of different sizes
        # standing shoulder-to-shoulder along the book's length, forming a lateral wall up past the
        # inserted book's centre of mass. contype/conaffinity 2/2 == the manipuland's own bits, so
        # they support the book and rest on the table yet are transparent to the arm (the gripper
        # can never clip them -- the failure mode that pinned the naive tall-anchor attempt).
        def _stack(side):
            out = []
            for dx, hx, hy, hz, rgba in ANCHOR_BOOKS:
                cy = side * (_GAP2 + hy)
                out.append(f'<body pos="{bx + dx} {cy} {TABLE_TOP + hz}">'
                           f'<geom type="box" size="{hx} {hy} {hz}" rgba="{rgba}" '
                           f'contype="2" conaffinity="2"/></body>')
            return "".join(out)
        aA, aB = _stack(-1), _stack(+1)
        blk = (f'<body name="slotblk" pos="{SPAWN_X} 0 {TABLE_TOP + OBJ_HZ}"><freejoint/>'
               f'<geom type="box" size="{OBJ_HX} {OBJ_HY} {OBJ_HZ}" mass="0.15" '
               f'friction="1 0.02 0.001" rgba="0.3 0.68 0.46 1" contype="2" conaffinity="2"/></body>')
        xml = xml.replace("</worldbody>", aA + aB + blk + "</worldbody>")
        xml = xml.replace("</mujoco>",
                          '<equality><weld name="grasp" body1="hand" body2="slotblk" '
                          'active="false"/></equality></mujoco>')
        (FRANKA_DIR / "_slot_scene_rl_tmp.xml").write_text(xml)
        self.model = mujoco.MjModel.from_xml_path(str(FRANKA_DIR / "_slot_scene_rl_tmp.xml"))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        l0 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "link0")
        self.model.body_pos[l0] = ARM_BASE_POS
        self.bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "slotblk")
        self.hid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self.eq_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp")
        # Stiffen the grasp weld: gripping near the book's TOP (GRASP_Z_OFF) means the weld has to
        # resist the full gravitational torque of the book hanging ~8cm below the grip, and MuJoCo's
        # default (compliant) weld lets the heavy book sag/tilt in transit -- confirmed directly it
        # reached the slot at ~34deg tilt and jammed. A fast, hard constraint holds it rigid.
        self.model.eq_solref[self.eq_id] = [0.002, 1.0]
        self.model.eq_solimp[self.eq_id] = [0.99, 0.999, 0.001, 0.5, 2]
        mujoco.mj_forward(self.model, self.data)
        for _ in range(60):   # settle furniture, snapshot
            self.data.ctrl[7] = 255
            mujoco.mj_step(self.model, self.data)
        self.settled_qpos = self.data.qpos.copy()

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
        self._near_success_steps = self._near_grasp_steps = self._near_insert_steps = 0
        self.target_xy = BASE_XY.copy()
        self.observation_space = spaces.Box(-np.inf, np.inf, (17,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (5,), np.float32)

    # ---- grasp / pose (same mechanics as real_book_slot_env)
    def _hand_pose(self):
        p = self.data.xpos[self.hid] + self.data.xmat[self.hid].reshape(3, 3) @ GRASP
        return p, self.data.xquat[self.hid].copy()

    def _block_pose(self):
        R = self.data.xmat[self.bid].reshape(3, 3)
        yaw = np.arctan2(R[:, 0][1], R[:, 0][0])
        return self.data.xpos[self.bid].copy(), yaw

    def _grasp_point(self):
        """Grip target near the TOP of the book (GRASP_Z_OFF above its centre along the book's own
        up-axis), so the hand rides above the tall neighbours during insertion instead of being
        buried among them."""
        R = self.data.xmat[self.bid].reshape(3, 3)
        return self.data.xpos[self.bid] + R[:, 2] * GRASP_Z_OFF

    def _tilt(self):
        """Angle (deg) between the book's up-axis and world up -- a slotted book must stay UPRIGHT,
        not toppled. The yaw+xy success check alone would count a fallen-over book as placed."""
        up = self.data.xmat[self.bid].reshape(3, 3)[:, 2]
        return np.degrees(np.arccos(np.clip(up[2], -1, 1)))

    def _activate_grasp(self):
        hp, hq = self.data.xpos[self.hid].copy(), self.data.xquat[self.hid].copy()
        bp, bq = self.data.xpos[self.bid].copy(), self.data.xquat[self.bid].copy()
        ip, iq = np.zeros(3), np.zeros(4); mujoco.mju_negPose(ip, iq, hp, hq)
        rp, rq = np.zeros(3), np.zeros(4); mujoco.mju_mulPose(rp, rq, ip, iq, bp, bq)
        self.model.eq_data[self.eq_id, 3:6] = rp
        self.model.eq_data[self.eq_id, 6:10] = rq
        self.data.eq_active[self.eq_id] = True

    def _try_grasp(self, want_close):
        if self.held:
            self.hold_age += 1
        if want_close and not self.held:
            ph, _ = self._hand_pose(); gp = self._grasp_point()
            if np.linalg.norm(gp - ph) < CAPTURE_R:
                self._activate_grasp(); self.held = True; self.hold_age = 0
                if not self.ever_grasped:
                    self.just_grasped = True; self.ever_grasped = True
        elif not want_close and self.held and self.hold_age >= MIN_HOLD_STEPS:
            self.data.eq_active[self.eq_id] = False; self.held = False

    # ---- task
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.data.qpos[:] = self.settled_qpos
        self.data.qvel[:] = 0
        self.data.eq_active[self.eq_id] = False
        self.held = self.just_grasped = self.placed = self.ever_grasped = False
        self.hold_age = self.steps = 0
        self._held_prev_d = None; self._settle_steps = 0; self._settle_prev_hand = None
        self._near_success_steps = self._near_grasp_steps = self._near_insert_steps = 0
        q_home = self.data.qpos[:ARM].copy()
        start = np.array([SPAWN_X, 0.0, TABLE_TOP + 0.30])
        q0 = solve_ik(self.model, start, q_home, iters=200)
        self.data.qpos[:ARM] = q0; self.data.qpos[ARM:ARM + 2] = 0.04
        mujoco.mj_forward(self.model, self.data)
        self.htgt = np.array([start[0], start[1], start[2], 0.0])
        self.data.ctrl[:ARM] = q0; self.data.ctrl[7] = 255
        adr = self.model.jnt_qposadr[self.model.body_jntadr[self.bid]]
        xy = np.array([SPAWN_X, 0.0]) + self.rng.uniform([-0.015, -0.03], [0.015, 0.03])
        yaw0 = self.rng.uniform(-1.4, 1.4)
        self.data.qpos[adr:adr + 3] = [xy[0], xy[1], TABLE_TOP + OBJ_HZ + 0.001]
        self.data.qpos[adr + 3:adr + 7] = [np.cos(yaw0 / 2), 0, 0, np.sin(yaw0 / 2)]
        mujoco.mj_forward(self.model, self.data)
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, np.float32), -1, 1)
        dt = self.model.opt.timestep * 5
        self.htgt[0] += a[0] * HAND_V * dt
        self.htgt[1] += a[1] * HAND_V * dt
        self.htgt[2] = np.clip(self.htgt[2] + a[2] * HAND_V * dt, TABLE_TOP + 0.01, TABLE_TOP + 0.50)
        self.htgt[3] += a[3] * HAND_W * dt
        q_target = solve_ik(self.model, self.htgt[:3], self.data.qpos[:ARM].copy(), iters=25,
                            want_yaw=self.htgt[3])
        self.data.ctrl[:ARM] = q_target
        if not self.held:
            ph, _ = self._hand_pose(); gp = self._grasp_point()
            self._near_grasp_steps = self._near_grasp_steps + 1 if np.linalg.norm(gp - ph) < CAPTURE_R else 0
            if self._near_grasp_steps >= 15:
                a = a.copy(); a[4] = 1.0
        self._try_grasp(a[4] > 0.3)
        if self.held:
            p, yaw = self._block_pose()
            tgt = np.array([self.target_xy[0], self.target_xy[1], TABLE_TOP + OBJ_HZ])
            close = (np.linalg.norm(p[:2] - tgt[:2]) < 0.02 and abs(p[2] - tgt[2]) < 0.03
                     and min(yaw % np.pi, np.pi - (yaw % np.pi)) < 0.2)
            self._near_success_steps = self._near_success_steps + 1 if close else 0
            if self._near_success_steps >= 15:
                self.data.eq_active[self.eq_id] = False; self.held = False
                a = a.copy(); a[4] = -1.0
            aligned = (np.linalg.norm(p[:2] - tgt[:2]) < 0.06
                       and min(yaw % np.pi, np.pi - (yaw % np.pi)) < 0.2)
            high = p[2] - tgt[2] > 0.03
            self._near_insert_steps = self._near_insert_steps + 1 if (aligned and high) else 0
            if self._near_insert_steps >= 20:
                # descent clamp: never command the grip below the book's own resting height, so when
                # the book's base reaches the table the hand stops too instead of driving down into
                # the (now blocked) book -- the arm-into-book penetration fix.
                self.htgt[2] = max(self.htgt[2] - 0.01, HAND_SEAT_Z)
                self.htgt[0] += (tgt[0] - p[0]) * 0.3
                self.htgt[1] += (tgt[1] - p[1]) * 0.3
        self.data.ctrl[7] = 0 if (a[4] > 0.3 or self.held) else 255
        sage = self.physics == "sage"
        for _ in range(5):
            if sage:
                from sage_physics import sage_step, object_dofs
                sage_step(self.model, self.data, object_dofs(self.model, ["slotblk"]))
            else:
                mujoco.mj_step(self.model, self.data)
        self.steps += 1
        reward, done = self._reward_and_done()
        return self._obs(), reward, done, self.steps >= self.max_steps, {"placed": self.placed}

    def _obs(self):
        ph, _ = self._hand_pose(); p, yaw = self._block_pose(); rel = p - ph
        f = [ph[0], ph[1], ph[2], np.sin(self.htgt[3]), np.cos(self.htgt[3]), float(self.held)]
        f += [rel[0], rel[1], rel[2], np.sin(yaw), np.cos(yaw), float(self.placed), 1.0]
        f += [self.target_xy[0], self.target_xy[1], 0.0, float(self.placed)]
        return np.array(f, np.float32)

    def _reward_and_done(self):
        ph, _ = self._hand_pose(); r = -0.01; done = False
        if self.just_grasped:
            r += 4.0; self.just_grasped = False
        if self.placed and not self.held:
            released = self.data.ctrl[7] > 127
            moved = (np.linalg.norm(ph - self._settle_prev_hand)
                     if self._settle_prev_hand is not None else 0.0)
            self._settle_prev_hand = ph.copy()
            r += (0.05 if released else -0.05) - 0.2 * moved
            self._settle_steps += 1
            if self._settle_steps >= 30:
                r += 5.0; done = True
        elif not self.held:
            p, yaw = self._block_pose(); r -= 0.5 * min(np.linalg.norm(ph - p), 0.5)
            tgt = np.array([self.target_xy[0], self.target_xy[1], TABLE_TOP + OBJ_HZ])
            ym = yaw % np.pi
            if (np.linalg.norm(p[:2] - tgt[:2]) < 0.02 and abs(p[2] - tgt[2]) < 0.025
                    and min(ym, np.pi - ym) < 0.2 and self._tilt() < 20):
                self.placed = True
        else:
            p, yaw = self._block_pose()
            tgt = np.array([self.target_xy[0], self.target_xy[1], TABLE_TOP + OBJ_HZ])
            d_xy = np.linalg.norm(p[:2] - tgt[:2]); d_z = abs(p[2] - tgt[2])
            ym = yaw % np.pi; ye = min(ym, np.pi - ym)
            d = 1.2 * d_xy + 0.6 * d_z + 0.4 * ye
            if self._held_prev_d is not None:
                r += 1.5 * (self._held_prev_d - d)
            self._held_prev_d = d
            if d_xy < 0.015 and d_z < 0.02 and ye < 0.15 and self._tilt() < 20:
                self.placed = True; self.data.eq_active[self.eq_id] = False
                self.held = False; self._held_prev_d = None; r += 5.0
        return r, done


if __name__ == "__main__":
    import numpy as np
    e = RealSlotSceneEnv(physics="grounded", seed=0)
    o, _ = e.reset(seed=0)
    print("obs", o.shape, "TABLE_TOP", TABLE_TOP, "GAP", round(GAP, 4))
    for _ in range(5):
        o, r, term, trunc, info = e.step(np.zeros(5, np.float32))
    print("stepped ok, reward", round(r, 3))
