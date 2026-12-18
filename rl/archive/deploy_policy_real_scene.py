"""Port the trained real-jar stacking policy (rl/finetune_real_stack.py's
RealJarStartStackingEnv checkpoints) into the FULL real SAGE scene, replacing the scripted
waypoint sequence from arm_stack_full_scene.py with actual policy inference.

Reuses arm_stack_full_scene.build() for the scene (every object at its true position, just
shifted, real supporting furniture preserved, declutter around the target pair) -- but shifts the
target pair to land at the SAME table height/reach point the policy was trained at (0.5, 0.0,
object-center 0.46m) rather than the lower point (0.52, 0.0, 0.12m) the scripted demo used, to
minimize how much the arm's absolute joint configuration differs from what the policy has
actually seen.

The observation/action interface exactly matches RealJarStartStackingEnv._obs()/.step() --
hand position, held flag, block0/block1 relative pose+yaw+placed, target_xy -- computed here
against the REAL scene's body ids instead of synthetic ones.

    .venv-rl/Scripts/python rl/deploy_policy_real_scene.py --phys grounded
"""
import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import imageio.v2 as imageio
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_mjc import is_furniture, auto_cull
from arm_stack_full_scene import build
from arm_demo import ARM, GRASP, hand_ee, solve_ik
from real_stack_env import OBJ_HALF_H
from arm_gripper_env import MIN_HOLD_STEPS

ROOT = Path(__file__).resolve().parent.parent
FRANKA_DIR = Path(__file__).resolve().parent / "franka"
TRAIN_XY = np.array([0.5, 0.0])           # matches RealJarStartStackingEnv's BASE_XY
TRAIN_CENTER_Z = 0.40 + OBJ_HALF_H        # matches its TABLE_TOP + OBJ_HALF_H (object center height)
HAND_V, HAND_W = 0.5, 2.0
MAX_STEPS = 700


class Deployed:
    """Minimal re-implementation of RealJarStartStackingEnv's obs/grasp/step logic, pointed at
    the real-scene model/data instead of a synthetic one. Duplicated rather than subclassed
    because the real scene's bodies aren't named blk0/blk1 and there's no gym reset() cycle here
    -- this runs one scripted "episode" against a model built once by build()."""

    def __init__(self, m, d, bottom_id_name, top_id_name, target_xy):
        self.m, self.d = m, d
        self.bid0 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bottom_id_name)
        self.bid1 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, top_id_name)
        self.target_xy = target_xy
        self.held = 1          # block1 (top) is force-grasped from the start, matching
        self.placed = [True, False]   # the curriculum this policy was fine-tuned on
        self.rel_pos = np.zeros(3)
        self.rel_quat = np.array([1.0, 0.0, 0.0, 0.0])
        self.htgt = np.zeros(4)
        self.hold_age = 0

    def _hand_pose(self):
        hid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "hand")
        p = self.d.xpos[hid] + self.d.xmat[hid].reshape(3, 3) @ GRASP
        return p, self.d.xquat[hid].copy()

    def _block_pose(self, bid):
        q = self.d.xquat[bid]
        yaw = 2 * np.arctan2(q[3], q[0])
        return self.d.xpos[bid].copy(), yaw

    def _apply_hold(self):
        if self.held is None:
            return
        ph, qh = self._hand_pose()
        newp, newq = np.zeros(3), np.zeros(4)
        mujoco.mju_mulPose(newp, newq, ph, qh, self.rel_pos, self.rel_quat)
        bid = self.bid1
        adr = self.m.jnt_qposadr[self.m.body_jntadr[bid]]
        dadr = self.m.jnt_dofadr[self.m.body_jntadr[bid]]
        self.d.qpos[adr:adr + 3] = newp
        self.d.qpos[adr + 3:adr + 7] = newq
        self.d.qvel[dadr:dadr + 6] = 0.0

    def obs(self):
        ph, qh = self._hand_pose()
        feats = [ph[0], ph[1], ph[2], np.sin(self.htgt[3]), np.cos(self.htgt[3]),
                 float(self.held is not None)]
        for i, bid in enumerate((self.bid0, self.bid1)):
            p, yaw = self._block_pose(bid)
            rel = p - ph
            feats += [rel[0], rel[1], rel[2], np.sin(yaw), np.cos(yaw), float(self.placed[i]), 1.0]
        feats += [self.target_xy[0], self.target_xy[1], 0.0, float(all(self.placed))]
        return np.array(feats, np.float32)

    def step(self, a):
        dt = self.m.opt.timestep * 5
        self.htgt[0] += a[0] * HAND_V * dt
        self.htgt[1] += a[1] * HAND_V * dt
        self.htgt[2] = np.clip(self.htgt[2] + a[2] * HAND_V * dt,
                                TRAIN_CENTER_Z - OBJ_HALF_H + 0.01, TRAIN_CENTER_Z + 0.30)
        self.htgt[3] += a[3] * HAND_W * dt
        q_target = solve_ik(self.m, self.htgt[:3], self.d.qpos[:ARM].copy(), iters=25)
        self.d.ctrl[:ARM] = q_target
        want_close = a[4] > 0.3
        self.d.ctrl[7] = 0 if (want_close or self.held is not None) else 255
        if self.held is not None:
            self.hold_age += 1
        for _ in range(5):
            self._apply_hold()
            mujoco.mj_step(self.m, self.d)
        # same MIN_HOLD_STEPS guard as the training env's _try_grasp -- without it, a transient
        # dip in the policy's close-gripper action (confirmed directly: this happened almost
        # immediately) releases the held object before any transport happens at all, and this
        # deploy script has no re-grasp logic to recover from that (unlike training, which can).
        if self.held is not None and not want_close and self.hold_age >= MIN_HOLD_STEPS:
            self.held = None
            p1, _ = self._block_pose(self.bid1)
            p0, _ = self._block_pose(self.bid0)
            d = np.linalg.norm(p1 - (p0 + np.array([0, 0, 2 * OBJ_HALF_H])))
            if d < 0.03:
                self.placed[1] = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phys", choices=["grounded", "sage"], default="grounded")
    ap.add_argument("--scene", default="20251213_203451_layout_b431ac98")
    ap.add_argument("--ids", nargs=2, default=[
        "room_52c38570_jar2_07b68cab", "room_52c38570_jar2_968771f2"])
    a = ap.parse_args()

    ckpt = ROOT / f"rl/ckpt/finetune_real_stack_{a.phys}.zip"
    policy = PPO.load(ckpt)
    print(f"loaded policy: {ckpt.relative_to(ROOT)}", flush=True)

    layout = json.loads(next((ROOT / "data/sage/scenes" / a.scene).glob("layout_*.json")).read_text())
    objs = [o for r in layout["rooms"] for o in r["objects"]]
    by_id = {o["id"]: o for o in objs}
    bottom, top = by_id[a.ids[0]], by_id[a.ids[1]]
    # training spawns block0 (bottom) at exactly zero yaw and NEVER moves it for the rest of the
    # episode -- bottom's yaw is a standing, constant feature the whole time, unlike top's (which
    # gets overwritten the instant it's grasped anyway). The real jar2 object's actual recorded
    # rotation is tens of degrees, a mismatch the policy never saw. Zero it for this deployment so
    # that invariant actually holds, same as training.
    bottom = dict(bottom)
    bottom["rotation"] = {"x": 0.0, "y": 0.0, "z": 0.0}
    real_xy = np.array([(bottom["position"]["x"] + top["position"]["x"]) / 2,
                         (bottom["position"]["y"] + top["position"]["y"]) / 2])
    real_z = (bottom["position"]["z"] + top["position"]["z"]) / 2
    # shift to the policy's TRAINING reach point/height, not the scripted demo's lower one --
    # minimizes how far the arm's absolute configuration is from what it actually trained on.
    shift = np.array([TRAIN_XY[0] - real_xy[0], TRAIN_XY[1] - real_xy[1], TRAIN_CENTER_Z - real_z])
    print(f"shift: {shift.round(3)} (target center height {TRAIN_CENTER_Z:.3f}m)", flush=True)

    cull_ids, _ = auto_cull(a.scene)
    tables = [o for o in objs if is_furniture(o) and
              o["dimensions"]["width"] > 0.3 and o["dimensions"]["length"] > 0.3]
    table_id = min(tables, key=lambda o: (o["position"]["x"] - real_xy[0]) ** 2 +
                   (o["position"]["y"] - real_xy[1]) ** 2)["id"] if tables else None
    print(f"preserving support surface: {table_id}", flush=True)

    out_dir = ROOT / "results" / "web"
    out_dir.mkdir(parents=True, exist_ok=True)
    halves = []
    for config in ["raw", "fixed"]:
        xml = build(layout, config, cull_ids, bottom, top, shift, real_xy, 0.8, table_id,
                    exempt_arm_collision=True)
        (FRANKA_DIR / "_deploy_tmp.xml").write_text(xml)
        m = mujoco.MjModel.from_xml_path(str(FRANKA_DIR / "_deploy_tmp.xml"))
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        r = mujoco.Renderer(m, 460, 560)
        cam = mujoco.MjvCamera(); cam.distance = 1.3; cam.azimuth = 140; cam.elevation = -18
        cam.lookat[:] = [TRAIN_XY[0], TRAIN_XY[1], TRAIN_CENTER_Z]
        frames = []

        # pin the arm at its keyframe pose during settle -- ctrl[:ARM] otherwise defaults to all
        # zeros, which pulls the arm away from the keyframe over 70 steps before q_home is ever
        # captured below. Training's reset() has no settle loop at all (no objects to wait on),
        # so it captures q_home immediately after the keyframe reset with zero drift possible;
        # this keeps that same guarantee here despite needing 70 steps for the real scene's many
        # objects to physically settle first.
        d.ctrl[:ARM] = d.qpos[:ARM]
        for k in range(70):
            d.ctrl[7] = 255
            mujoco.mj_step(m, d)
            if k % 2 == 0:
                r.update_scene(d, cam); frames.append(r.render().copy())

        # target_xy must equal bottom's OWN real (post-settle) position -- in training, block0 is
        # deliberately teleported to exactly target_xy, so that feature and block0's own relative-
        # position feature are ALWAYS identical throughout the whole curriculum. Using an unrelated
        # point here (the stacking-offset convention from training, which has no connection to
        # where the real bottom object actually is) broke that invariant and fed the policy a
        # "target" feature pointing at empty air -- confirmed directly: the policy released the
        # held object almost immediately every time, consistent with it homing in on that phantom
        # target_xy rather than the real object's position.
        bid0 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bottom["id"])
        real_target_xy = d.xpos[bid0][:2].copy()
        env = Deployed(m, d, bottom["id"], top["id"], real_target_xy)
        q_home = d.qpos[:ARM].copy()
        start_xyz = np.array([TRAIN_XY[0] - 0.12, 0.0, TRAIN_CENTER_Z + 0.18 - OBJ_HALF_H])
        q0 = solve_ik(m, start_xyz, q_home, iters=200)
        d.qpos[:ARM] = q0
        d.qpos[7:9] = 0.04
        mujoco.mj_forward(m, d)
        env.htgt = np.array([start_xyz[0], start_xyz[1], start_xyz[2], 0.0])
        d.ctrl[:ARM] = q0
        d.ctrl[7] = 0  # force-grasped from the start, matching training's curriculum reset

        obs = env.obs()
        for step in range(MAX_STEPS):
            action, _ = policy.predict(obs, deterministic=True)
            env.step(action)
            obs = env.obs()
            if step % 2 == 0:
                r.update_scene(d, cam); frames.append(r.render().copy())
            if step % 50 == 0:
                ph, _ = env._hand_pose()
                p1, _ = env._block_pose(env.bid1)
                print(f"  [{config}] step={step} htgt={env.htgt.round(3)} hand={ph.round(3)} "
                      f"top={p1.round(3)} held={env.held} a4={action[4]:.2f}", flush=True)
            if env.placed[1]:
                print(f"[{config}] placed at policy step {step}", flush=True)
                break
        else:
            print(f"[{config}] did not place within {MAX_STEPS} steps", flush=True)

        p0 = d.xpos[env.bid0]; p1 = d.xpos[env.bid1]
        print(f"[{config}] final bottom={p0.round(3)} top={p1.round(3)} "
              f"xy_err={np.linalg.norm(p0[:2]-p1[:2]):.3f}m "
              f"z_err={abs(p1[2]-(p0[2]+2*OBJ_HALF_H)):.3f}m", flush=True)
        r.close()
        halves.append(frames)

    n = min(len(halves[0]), len(halves[1]))
    bar_l = np.tile([90, 42, 42], (22, halves[0][0].shape[1], 1)).astype(np.uint8)
    bar_r = np.tile([42, 85, 55], (22, halves[1][0].shape[1], 1)).astype(np.uint8)
    pad = np.full((halves[0][0].shape[0] + 22, 8, 3), 20, np.uint8)
    comb = [np.hstack([np.vstack([bar_l, halves[0][i]]), pad, np.vstack([bar_r, halves[1][i]])])
            for i in range(n)]
    duration_ms = max(20, min(500, round(15000 / max(n, 1))))
    out_path = out_dir / f"deploy_policy_real_scene_{a.phys}.gif"
    imageio.mimsave(str(out_path), comb, duration=duration_ms, loop=0)
    print(f"wrote {out_path.relative_to(ROOT)} ({n} frames)", flush=True)


if __name__ == "__main__":
    main()
