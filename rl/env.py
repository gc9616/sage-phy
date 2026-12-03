"""Gymnasium env for the SAGE-vs-grounded policy-learning study (MuJoCo).

Two tasks, two physics modes -- the 2x2 that tests whether SAGE's physics corrupts learned
policies, and for WHICH kind of task:

  task="push" : apply a horizontal force at the object's CENTRE; goal = reach an XY target.
                Needs translation only -> expected to train under BOTH physics modes.
  task="tip"  : apply a horizontal force at the object's TOP; goal = tilt it past ~70 deg.
                Needs rotation -> expected to train ONLY under grounded physics, because SAGE's
                angular-velocity cap throttles rotation to near-zero (validated vs Isaac).

physics="sage"     : angular velocity clamped to 0.5 + heavy damping each step (SAGE's loader).
physics="grounded" : uncapped, light damping.

MuJoCo chosen for speed + prebuilt wheels; the cap mechanism reproduces the Isaac tip finding
(see rl/_validate_cap.py). RL uses stable-baselines3 so the result rests on the physics, not our
RL code.
"""
from __future__ import annotations

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

_XML = """
<mujoco>
  <option timestep="0.004" gravity="0 0 -9.81"/>
  <worldbody>
    <geom type="plane" size="3 3 0.1" rgba="0.25 0.26 0.3 1"/>
    <body name="obj" pos="0 0 {hz}">
      <freejoint name="fj"/>
      <geom type="box" size="{hx} {hy} {hz}" mass="{mass}" rgba="0.35 0.65 0.45 1"/>
    </body>
    <!-- goal marker (visual only); repositioned each reset -->
    <site name="goal" pos="0 0 0.002" size="{goalsz} {goalsz} 0.002" type="cylinder"
          rgba="1 0.65 0.1 0.6"/>
  </worldbody>
</mujoco>
"""


class SagePolicyEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, task: str = "push", physics: str = "grounded",
                 hx=0.04, hy=0.04, hz=None, mass=0.3, force=2.5,
                 ang_cap=np.radians(0.5), lin_cap=0.5, sage_damp=10.0, grounded_damp=0.1,
                 max_steps=80, goal_radius=0.3, seed=0):
        # ang_cap is SAGE's MaxAngularVelocity = 0.5 DEG/s (not rad/s), confirmed in Isaac
        # (results/isaac/ablation.json). This is stricter than the 0.5 rad/s an earlier version
        # used; it only makes the tip task harder under SAGE (already 0%), and the push task does
        # not use the angular cap, so the reported fair_results.json numbers are unaffected.
        # task-appropriate object: a squat puck for PUSH (slides, won't tip); a tall object for
        # TIP (topples). Same force/physics otherwise, so the physics mode is the only variable.
        if hz is None:
            hz = 0.025 if task == "push" else 0.10
        # physics constants are SAGE's actual documented values (angular/linear cap 0.5,
        # damping 10); grounded lifts the caps and uses light damping. force is a gentle,
        # fixed manipulation force -- not tuned per outcome.
        assert task in ("push", "tip") and physics in ("sage", "grounded")
        self.task, self.physics = task, physics
        self.force, self.ang_cap, self.lin_cap = force, ang_cap, lin_cap
        self.sage_damp, self.grounded_damp = sage_damp, grounded_damp
        self.max_steps, self.goal_radius = max_steps, goal_radius
        self.hz = hz
        self.model = mujoco.MjModel.from_xml_string(
            _XML.format(hx=hx, hy=hy, hz=hz, mass=mass, goalsz=0.05))
        self.data = mujoco.MjData(self.model)
        self._goal_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "goal")
        self.substeps = 12                      # sim steps per env step
        self.rng = np.random.default_rng(seed)
        # action: 2D horizontal force direction (scaled to `force`)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        # obs: [obj_xy(2), tilt(1), goal_vec(2)] -> 5
        self.observation_space = spaces.Box(-np.inf, np.inf, (5,), np.float32)
        self.goal = np.zeros(2)
        self.steps = 0

    # ---- helpers ----
    def _tilt(self):
        q = self.data.qpos[3:7]
        R = np.zeros(9); mujoco.mju_quat2Mat(R, q)
        up = R.reshape(3, 3) @ np.array([0, 0, 1.0])
        return float(np.degrees(np.arccos(np.clip(up[2], -1, 1))))

    def _obs(self):
        xy = self.data.qpos[:2].copy()
        return np.array([xy[0], xy[1], self._tilt() / 90.0,
                         self.goal[0] - xy[0], self.goal[1] - xy[1]], np.float32)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[2] = self.hz
        mujoco.mj_forward(self.model, self.data)
        ang = self.rng.uniform(0, 2 * np.pi); r = self.rng.uniform(0.15, self.goal_radius)
        self.goal = np.array([r * np.cos(ang), r * np.sin(ang)])
        self.model.site_pos[self._goal_sid][:2] = self.goal   # show the goal marker
        self.steps = 0
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, np.float32), -1, 1)
        n = np.linalg.norm(a)
        fdir = (a / n) if n > 1e-6 else a
        # apply the force at the centre (push) or at the top (tip) of the object
        h = 0.0 if self.task == "push" else self.hz * 0.9
        for _ in range(self.substeps):
            self.data.qfrc_applied[:] = 0.0
            # world-frame force at a body-local point -> use xfrc_applied (force+torque at com)
            # force
            self.data.xfrc_applied[1, :3] = [fdir[0] * self.force, fdir[1] * self.force, 0.0]
            # torque from applying that force at height h above com: tau = r x F, r=[0,0,h]
            self.data.xfrc_applied[1, 3:] = [-h * fdir[1] * self.force,
                                             h * fdir[0] * self.force, 0.0]
            dt = self.model.opt.timestep
            if self.physics == "sage":
                w = self.data.qvel[3:6]; wm = np.linalg.norm(w)   # angular cap
                if wm > self.ang_cap:
                    self.data.qvel[3:6] = w * (self.ang_cap / wm)
                v = self.data.qvel[:3]; vm = np.linalg.norm(v)    # linear cap
                if vm > self.lin_cap:
                    self.data.qvel[:3] = v * (self.lin_cap / vm)
                self.data.qvel[:6] *= max(0.0, 1.0 - self.sage_damp * dt)
            else:
                self.data.qvel[:6] *= max(0.0, 1.0 - self.grounded_damp * dt)
            mujoco.mj_step(self.model, self.data)
        self.data.xfrc_applied[:] = 0.0
        self.steps += 1

        xy = self.data.qpos[:2]
        dist = float(np.linalg.norm(self.goal - xy))
        tilt = self._tilt()
        if self.task == "push":
            reached = dist < 0.05 and tilt < 25
            reward = -dist - 0.01 + (1.0 if reached else 0.0)
        else:   # tip
            reached = tilt > 70
            reward = tilt / 90.0 - 0.01 + (2.0 if reached else 0.0)
        done = reached or self.steps >= self.max_steps
        return self._obs(), float(reward), bool(reached), self.steps >= self.max_steps, \
            {"dist": dist, "tilt": tilt, "reached": reached}
