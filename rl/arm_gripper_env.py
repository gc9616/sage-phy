"""Stack + slot tasks, driven by the REAL Franka Panda arm (rl/franka/panda.xml) -- the same
model and IK solver already validated in arm_demo.py / arm_in_scene.py / arm_flip.py this
session, not a floating-box abstraction.

Control: the action is an end-effector position+yaw delta. Each step, solve_ik (imported from
arm_demo.py) runs a FEW damped-least-squares iterations, warm-started from the arm's current
joint angles, to track the moving target -- full offline convergence (400 iters) isn't needed
per-step since the target only moves a little each step; this keeps RL training fast while
still commanding the real arm's joints (not teleporting a box).

Grasp mechanic: same validated kinematic pose-copy as gripper_env.py (grab = record the block's
pose relative to the real end-effector once, then every held step overwrite the block's qpos to
track the EE's current pose, zero its qvel; release = stop overriding). The grasp point is
arm_demo.ARM's GRASP offset below the hand frame, same convention as the rest of this project's
arm scripts.

    .venv-rl/Scripts/python rl/arm_gripper_env.py   # scripted waypoint smoke test, both tasks
"""
from __future__ import annotations

import sys
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_demo import ARM, GRASP, hand_ee, solve_ik
from sage_physics import sage_step, object_dofs

HALF = 0.025
TABLE_TOP = 0.40
BASE_XY = np.array([0.5, 0.0])     # table-reach centre, matches arm_task.xml's table
HAND_V = 0.5                        # EE target speed (m/s)
HAND_W = 2.0
CAPTURE_R = 0.035                     # grasp trigger radius -- was 0.06, visually too loose (block
                                      # half-size is 0.025, so 0.06 let grasps trigger with the
                                      # hand still clearly far from the block); canonical-snap
                                      # (below) keeps the hold visually clean regardless of
                                      # approach angle, so tightening just this radius (not also
                                      # re-adding an orientation gate, which killed learnability)
                                      # should buy back visual correctness without the earlier
                                      # 0/20-through-2M regression.
IK_ITERS = 25                        # per-step differential IK (not the 400-iter offline solve)
MIN_HOLD_STEPS = 20                  # ~0.2s -- a fresh/early policy's a[4] output can dip below
                                      # the close threshold on literally the very next step after
                                      # a successful grasp, releasing before any transport can
                                      # happen at all (confirmed directly: an untrained policy's
                                      # a[4] sat at -0.01, well under 0.3, releasing on step 0 of
                                      # every single episode). Real grippers don't chatter open on
                                      # a single noisy signal dip either -- require the close
                                      # command to be sustained for a bit before honoring release.
PROGRESS_COEF = 1.5                  # potential-based shaping weight for the held/transport phase
                                      # (see _reward_stack / _reward_slot). Replaced the stillness
                                      # penalty entirely: that mechanism only checked "did position
                                      # change by >1mm", not "did it move toward the target", so once
                                      # tuned strong enough to stop freezing it also made undirected
                                      # thrashing reward-optimal (confirmed: the best checkpoint
                                      # from a pretraining run still flailed in 16/20 eval episodes
                                      # -- retuning the magnitude couldn't fix a mechanism rewarding
                                      # the wrong thing). Potential-based shaping rewards actual
                                      # distance REDUCTION each step; summed over an episode it only
                                      # depends on start/end distance (Ng/Harada/Russell 1999), so
                                      # wobbling nets ~0 while steady progress accumulates real
                                      # reward the whole way -- no separate anti-freeze penalty
                                      # needed, and it can't be gamed by moving in the wrong
                                      # direction. MIN_HOLD_STEPS already closed the "release before
                                      # any of this matters" exploit, so this is the only mechanism
                                      # needed for the held phase now.
SETTLE_STEPS = 30                    # ~0.3s -- after the LAST block is placed, the episode used to
                                      # end immediately, which left "release, then stay idle"
                                      # completely untrained. Continuing to step a trained policy
                                      # past that point produced unconstrained, flailing-looking
                                      # motion (confirmed directly by tracing it). Require this many
                                      # steps of staying released and still before actually ending,
                                      # so that behavior gets trained too. Safe to reward stillness
                                      # here (unlike during active transport): there's no competing
                                      # "make progress" signal in this window, so there's nothing
                                      # for a thrashing exploit to trade off against.


def _mulpose(p1, q1, p2, q2):
    newp, newq = np.zeros(3), np.zeros(4)
    mujoco.mju_mulPose(newp, newq, p1, q1, p2, q2)
    return newp, newq


def _negpose(p, q):
    negp, negq = np.zeros(3), np.zeros(4)
    mujoco.mju_negPose(negp, negq, p, q)
    return negp, negq


class ArmGripperEnv(gym.Env):
    def __init__(self, task="stack", physics="grounded", max_steps=None, seed=0):
        assert task in ("stack", "slot") and physics in ("sage", "grounded")
        # a near-optimal scripted run takes ~500 steps for stack (2 pick-places), ~300 for slot
        # (1 pick-place + orient) -- max_steps must leave real headroom above that for a
        # still-learning policy, or no policy could ever succeed regardless of skill.
        if max_steps is None:
            max_steps = 700 if task == "stack" else 450
        self.task, self.physics, self.max_steps = task, physics, max_steps
        self.rng = np.random.default_rng(seed)
        self.n_blocks = 2 if task == "stack" else 1
        self.model = mujoco.MjModel.from_xml_path(self._xml_path())
        self.data = mujoco.MjData(self.model)
        self.hid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self.block_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"blk{i}")
                          for i in range(self.n_blocks)]
        self.block_dofs = object_dofs(self.model, [f"blk{i}" for i in range(self.n_blocks)])
        self.held = None
        self.rel_pos = self.rel_quat = None
        self.just_grasped = False
        self.placed = [False] * self.n_blocks
        self.ever_grasped = [False] * self.n_blocks
        self._held_prev_d = None
        self._hold_age = 0
        self._settle_steps = 0
        self._settle_prev_hand = None
        self.htgt = np.zeros(4)
        obs_dim = 6 + self.n_blocks * 7 + 4
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (5,), np.float32)
        self.steps = 0

    def _xml_path(self):
        franka = Path(__file__).resolve().parent / "franka"
        # Contact bitmasks: the Franka's real collision geoms (arm links, fingers, fingertip
        # pads -- all of panda.xml's "collision" class) use MuJoCo's default contype=1
        # conaffinity=1, so the robot's actual body DOES physically collide with and shove blocks
        # on any imprecise approach -- fatal for RL exploration (confirmed: 150k steps, 0 episodes
        # ever reached a single successful grasp). Grasping is handled entirely by the kinematic
        # pose-copy (_apply_hold), so the arm doesn't need real contact with blocks at all. Blocks
        # get bit 2 (contype/conaffinity=2), which the arm's bit-1 geoms don't share -- so arm vs
        # block collision is off, while floor/table/walls keep bit 1 (for the arm) AND get bit 2
        # added (conaffinity=3) so blocks still rest on them and on each other normally.
        blocks = ""
        for i in range(2):
            blocks += (f'<body name="blk{i}" pos="{BASE_XY[0]} {0.1*i} {TABLE_TOP+HALF}"><freejoint/>'
                       f'<geom type="box" size="{HALF} {HALF} {HALF}" mass="0.08" '
                       f'friction="1 0.02 0.001" rgba="0.3 0.68 0.46 1" '
                       f'contype="2" conaffinity="2"/></body>')
        walls = ""
        if self.task == "slot":
            gap = HALF * 2.3
            wh, wt = 0.05, 0.01
            walls = (f'<body pos="{BASE_XY[0]} {gap/2+wt/2} {TABLE_TOP+wh/2}">'
                     f'<geom type="box" size="0.05 {wt/2} {wh/2}" rgba="0.5 0.3 0.3 1" '
                     f'contype="1" conaffinity="3"/></body>'
                     f'<body pos="{BASE_XY[0]} {-(gap/2+wt/2)} {TABLE_TOP+wh/2}">'
                     f'<geom type="box" size="0.05 {wt/2} {wh/2}" rgba="0.5 0.3 0.3 1" '
                     f'contype="1" conaffinity="3"/></body>')
        xml = f"""
<mujoco model="arm_gripper">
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
    {blocks}
  </worldbody>
</mujoco>"""
        p = franka / "_arm_gripper_tmp.xml"
        p.write_text(xml)
        return str(p)

    # ---------------------------------------------------------------- grasp mechanic
    def _hand_pose(self):
        p, hid = hand_ee(self.model, self.data)
        return p, self.data.xquat[hid].copy()

    def _try_grasp(self, want_close):
        if self.held is not None:
            self._hold_age += 1
        if want_close and self.held is None:
            ph, qh = self._hand_pose()
            # Gating the TRIGGER on orientation+tight-position (require roughly-centered-from-
            # above) fixed the twisting artifact but made grasp acquisition dramatically harder
            # to discover -- confirmed: 0/20 grasp_ever even at 2M steps, whereas the original
            # loose spherical check reliably reached 18-20/20 by 200-300k. Decoupling instead:
            # keep the easy, fast-to-learn trigger, but fix the SYMPTOM at its source -- snap the
            # held block to a canonical pose (centered exactly on the grasp point, matching the
            # hand's own orientation) rather than preserving whatever skewed offset existed at
            # the literal moment of contact. That removes the twisting regardless of approach
            # angle, without making the trigger itself any harder to find.
            for i, bid in enumerate(self.block_ids):
                if self.placed[i]:
                    continue
                if np.linalg.norm(self.data.xpos[bid] - ph) < CAPTURE_R:
                    self.rel_pos = np.zeros(3)
                    self.rel_quat = np.array([1.0, 0.0, 0.0, 0.0])
                    self.held = i
                    self._hold_age = 0
                    self._held_prev_d = None  # fresh start for the held-phase progress shaping
                    # bonus only on this block's FIRST grasp ever -- unconditional on every
                    # grasp let a grasp-release-regrasp cycle farm it repeatedly in one episode
                    # (confirmed: ep_rew_mean climbed steadily on 'slot' while the policy's final
                    # block-to-target distance stayed completely flat across 5 straight 100k-step
                    # eval checkpoints -- reward was coming from repeated bonus farming, not from
                    # any real progress toward the task).
                    if not self.ever_grasped[i]:
                        self.just_grasped = True
                        self.ever_grasped[i] = True
                    break
        elif not want_close and self.held is not None and self._hold_age >= MIN_HOLD_STEPS:
            self.held = None
            self._held_prev_d = None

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
            self.data.qpos[adr:adr + 3] = [xy[0], xy[1], TABLE_TOP + HALF + 0.001]
            yaw0 = self.rng.uniform(-0.3, 0.3) if self.task == "slot" else 0.0
            self.data.qpos[adr + 3:adr + 7] = [np.cos(yaw0 / 2), 0, 0, np.sin(yaw0 / 2)]
        if self.task == "stack":
            self.target_xy = BASE_XY + np.array([0.08, -0.12])
        else:
            self.target_xy = BASE_XY.copy()
        mujoco.mj_forward(self.model, self.data)
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, np.float32), -1, 1)
        dt = self.model.opt.timestep * 5   # 5 substeps actually elapse per step() call
        self.htgt[0] += a[0] * HAND_V * dt
        self.htgt[1] += a[1] * HAND_V * dt
        self.htgt[2] = np.clip(self.htgt[2] + a[2] * HAND_V * dt, TABLE_TOP + 0.01, TABLE_TOP + 0.30)
        self.htgt[3] += a[3] * HAND_W * dt
        # only 'slot' scores orientation, and only it needs want_yaw wired in -- 'stack' has no
        # yaw term in its reward, so leaving its IK call untouched avoids perturbing the already-
        # validated stack curriculum checkpoints' dynamics (confirmed this was previously a no-op
        # for every task: solve_ik only ever saw htgt[:3], so a policy's yaw action never actually
        # rotated the end-effector at all -- the real bug behind slot's 0/20 plateau).
        want_yaw = self.htgt[3] if self.task == "slot" else None
        q_target = solve_ik(self.model, self.htgt[:3], self.data.qpos[:ARM].copy(), iters=IK_ITERS,
                             want_yaw=want_yaw)
        self.data.ctrl[:ARM] = q_target
        self._try_grasp(a[4] > 0.3)
        self.data.ctrl[7] = 0 if (a[4] > 0.3 or self.held is not None) else 255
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
        feats = [ph[0], ph[1], ph[2], np.sin(self.htgt[3]), np.cos(self.htgt[3]), float(self.held is not None)]
        for i in range(self.n_blocks):
            p, yaw = self._block_pose(i)
            rel = p - ph
            feats += [rel[0], rel[1], rel[2], np.sin(yaw), np.cos(yaw), float(self.placed[i]), 1.0]
        feats += [self.target_xy[0], self.target_xy[1], 0.0, float(all(self.placed))]
        return np.array(feats, np.float32)

    def _reward_and_done(self):
        ph, _ = self._hand_pose()
        return self._reward_stack(ph) if self.task == "stack" else self._reward_slot(ph)

    def _progress(self, d):
        """Potential-based shaping for the held/transport phase: reward actual distance
        REDUCTION this step, not the absolute distance. Summed over held steps this only depends
        on start/end distance, so wobbling nets ~0 while steady progress accumulates real reward
        -- see PROGRESS_COEF docstring for why this replaced the old stillness-penalty approach."""
        bonus = PROGRESS_COEF * (self._held_prev_d - d) if self._held_prev_d is not None else 0.0
        self._held_prev_d = d
        return bonus

    def _settle(self, ph):
        """Called once every block is placed and nothing is held: reward staying released and
        still for SETTLE_STEPS before actually ending the episode (see SETTLE_STEPS docstring).
        Returns (bonus, done)."""
        released = self.data.ctrl[7] > 127
        moved = (np.linalg.norm(ph - self._settle_prev_hand)
                 if self._settle_prev_hand is not None else 0.0)
        self._settle_prev_hand = ph.copy()
        bonus = (0.05 if released else -0.05) - 0.2 * moved
        self._settle_steps += 1
        if self._settle_steps >= SETTLE_STEPS:
            return bonus + 5.0, True
        return bonus, False

    def _reward_stack(self, ph):
        r = -0.01
        if self.just_grasped:
            # capping this to one-time-only (vs farmable) fixed the reward-hacking bug, but also
            # weakened the incentive to discover grasping at all -- confirmed: grasp acquisition
            # fell from reliably reaching 18-20/20 by 200k steps (measured back when the bonus
            # was still farmable) to 0-1/20 at 300k now. Raising the one-time payout compensates
            # without reopening the exploit (still only ever fires once per block per episode).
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
                tgt = np.array([self.target_xy[0], self.target_xy[1], TABLE_TOP + HALF])
            else:
                base_p, _ = self._block_pose(0)
                tgt = base_p + np.array([0, 0, 2 * HALF])
            d = np.linalg.norm(p - tgt)
            r += self._progress(d)
            if d < 0.015 and abs(ph[2] - p[2]) < 0.08:
                self.placed[i] = True
                self.held = None
                self._held_prev_d = None
                r += 3.0
        return r, done

    def _reward_slot(self, ph):
        r = -0.01
        if self.just_grasped:
            # capping this to one-time-only (vs farmable) fixed the reward-hacking bug, but also
            # weakened the incentive to discover grasping at all -- confirmed: grasp acquisition
            # fell from reliably reaching 18-20/20 by 200k steps (measured back when the bonus
            # was still farmable) to 0-1/20 at 300k now. Raising the one-time payout compensates
            # without reopening the exploit (still only ever fires once per block per episode).
            r += 4.0
            self.just_grasped = False
        i = 0
        done = False
        if self.placed[i] and self.held is None:
            bonus, done = self._settle(ph)
            r += bonus
        elif self.held is None:
            p, _ = self._block_pose(i)
            d = np.linalg.norm(ph - p)
            r -= 0.5 * d
        else:
            p, yaw = self._block_pose(i)
            tgt = np.array([self.target_xy[0], self.target_xy[1], TABLE_TOP + HALF])
            d_xy = np.linalg.norm(p[:2] - tgt[:2])
            d_z = abs(p[2] - tgt[2])
            yaw_err = abs(((yaw + np.pi) % (2 * np.pi)) - np.pi)
            d = 1.2 * d_xy + 0.6 * d_z + 0.4 * yaw_err
            r += self._progress(d)
            if d_xy < 0.012 and d_z < 0.02 and yaw_err < 0.15:
                self.placed[i] = True
                self.held = None
                self._held_prev_d = None
                r += 5.0
        return r, done


if __name__ == "__main__":
    import imageio.v2 as imageio
    e = ArmGripperEnv(task="stack", physics="grounded", seed=0)
    o, _ = e.reset()
    r_ = mujoco.Renderer(e.model, 440, 520)
    cam = mujoco.MjvCamera(); cam.distance = 1.2; cam.azimuth = 140; cam.elevation = -18
    cam.lookat[:] = [0.45, 0, 0.45]
    frames = []

    def goto(xyz, grip, steps):
        for _ in range(steps):
            d = np.array(xyz) - e.htgt[:3]
            a = np.array([*np.clip(d * 4, -1, 1), 0, grip])
            o, r, done, trunc, info = e.step(a)
            r_.update_scene(e.data, cam); frames.append(r_.render().copy())
        print(f"  -> ee={e._hand_pose()[0].round(3)} target={xyz} held={e.held} placed={e.placed}")

    p0, _ = e._block_pose(0)
    print("block0 at", p0.round(3), "ee at", e._hand_pose()[0].round(3), "target", e.target_xy)
    goto([p0[0], p0[1], TABLE_TOP + 0.15], 1, 80)        # above block
    goto([p0[0], p0[1], p0[2] + 0.01], 1, 80)             # descend, close -> grasp
    goto([p0[0], p0[1], p0[2] + 0.01], 1, 20)             # hold briefly
    goto([p0[0], p0[1], TABLE_TOP + 0.22], 1, 80)         # lift
    goto([e.target_xy[0], e.target_xy[1], TABLE_TOP + 0.22], 1, 90)        # move over target
    goto([e.target_xy[0], e.target_xy[1], TABLE_TOP + HALF + 0.015], 1, 80)  # descend to place
    goto([e.target_xy[0], e.target_xy[1], TABLE_TOP + HALF + 0.015], -1, 20)  # release
    goto([e.target_xy[0], e.target_xy[1], TABLE_TOP + 0.20], -1, 50)        # retreat
    print("final placed:", e.placed)
    b0, _ = e._block_pose(0)
    print("block0 final:", b0.round(3), " target was", [e.target_xy[0], e.target_xy[1], TABLE_TOP + HALF])
    r_.close()
    imageio.mimsave("results/web/_arm_gripper_test.gif", frames[::2], duration=0.05, loop=0)
    print(f"wrote results/web/_arm_gripper_test.gif ({len(frames[::2])} frames)")
