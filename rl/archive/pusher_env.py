"""Embodied-pusher gym env: a visible 'hand' the policy drives in the vertical x-z plane pushes a
box. One embodiment, graded tasks by how much they depend on rotation:

  task="push"  : move the box to a target x. TRANSLATION -> works under both physics.
  task="tip"   : tip the box past ~70 deg. FULL ROTATION -> only grounded; SAGE's angular cap forbids.
  task="reorient": bring the box to a target tilt angle. PARTIAL ROTATION -> degrades under SAGE.

physics="grounded" : mujoco.mj_step (uncapped, light damping).
physics="sage"     : rl.sage_physics.sage_step on the box -- angular velocity clamped to 0.5 deg/s
                     BEFORE integration (faithful PhysX), so the hand cannot mechanically bulldoze
                     the box over. This is why the embodiment is honest: a SAGE policy genuinely
                     cannot rotate the object, no matter how it pushes.

Unlike the abstract force env (env.py), the agent drives a real body that must make contact -- no
invisible force. The hand is never capped (it is the robot); only the box obeys SAGE's caps.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import gymnasium as gym
import mujoco
from gymnasium import spaces

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sage_physics import sage_step, object_dofs

HAND_V = 2.2          # max hand speed (m/s) the action commands
HX_RANGE = (-0.12, 0.40)
HZ_RANGE = (0.02, 0.30)


def _xml(task):
    # tall thin box tips easily (tip/reorient); squat box slides without tipping (push)
    if task == "push":
        hw, hh = 0.045, 0.030
    else:
        hw, hh = 0.028, 0.085
    return f"""
<mujoco model="pusher">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual><global offwidth="520" offheight="420"/>
    <headlight diffuse="0.5 0.5 0.5" ambient="0.4 0.4 0.4"/></visual>
  <worldbody>
    <light pos="0.2 -0.3 1.0" dir="-0.1 0.3 -1" diffuse="0.9 0.9 0.9"/>
    <geom type="plane" size="2 2 0.1" rgba="0.24 0.25 0.3 1"/>
    <body name="obj" pos="0.22 0 {hh}"><freejoint/>
      <geom type="box" size="{hw} 0.05 {hh}" mass="0.3" friction="1 0.02 0.001"
            rgba="0.30 0.68 0.46 1"/></body>
    <body name="hand" pos="-0.05 0 0.07">
      <joint name="hx" type="slide" axis="1 0 0"/>
      <joint name="hz" type="slide" axis="0 0 1"/>
      <geom type="box" size="0.02 0.06 0.05" rgba="0.85 0.85 0.9 1" mass="3"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="hx" kp="120" ctrlrange="{HX_RANGE[0]} {HX_RANGE[1]}"/>
    <position joint="hz" kp="120" ctrlrange="{HZ_RANGE[0]} {HZ_RANGE[1]}"/>
  </actuator>
</mujoco>"""


class PusherEnv(gym.Env):
    def __init__(self, task="push", physics="grounded", max_steps=90, seed=0):
        assert task in ("push", "tip", "reorient") and physics in ("sage", "grounded")
        self.task, self.physics = task, physics
        self.max_steps = max_steps
        self.model = mujoco.MjModel.from_xml_string(_xml(task))
        self.data = mujoco.MjData(self.model)
        self.obj = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obj")
        self.dofs = object_dofs(self.model, ["obj"])
        self.hx0 = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "hx")]
        self.hz0 = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "hz")]
        self.substeps = 5
        self.rng = np.random.default_rng(seed)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (9,), np.float32)
        self.htgt = np.array([-0.05, 0.07])
        self.goal = 0.0
        self.steps = 0

    def _pitch(self):
        q = self.data.xquat[self.obj]
        R = np.zeros(9); mujoco.mju_quat2Mat(R, q)
        up = R.reshape(3, 3) @ np.array([0, 0, 1.0])
        return float(np.degrees(np.arccos(np.clip(up[2], -1, 1))))

    def _obs(self):
        o = self.data.xpos[self.obj]
        pitch = self._pitch()
        return np.array([self.htgt[0], self.htgt[1], o[0], o[2], np.sin(np.radians(pitch)),
                         np.cos(np.radians(pitch)), self.data.cvel[self.obj][3],
                         self.goal, self.goal - (o[0] if self.task == "push" else pitch / 90.0)],
                        np.float32)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.hx0] = -0.05; self.data.qpos[self.hz0] = 0.07
        mujoco.mj_forward(self.model, self.data)
        self.htgt = np.array([-0.05, 0.07])
        if self.task == "push":
            self.goal = float(self.rng.uniform(0.33, 0.42))      # target x ahead of start 0.22
        elif self.task == "reorient":
            self.goal = float(self.rng.uniform(0.45, 0.65))      # target tilt fraction (~40-58 deg)
        else:
            self.goal = 1.0                                       # tip: as far as possible
        self.steps = 0
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, np.float32), -1, 1)
        dt = self.model.opt.timestep * self.substeps
        self.htgt = self.htgt + a * HAND_V * dt
        self.htgt[0] = np.clip(self.htgt[0], *HX_RANGE)
        self.htgt[1] = np.clip(self.htgt[1], *HZ_RANGE)
        self.data.ctrl[0] = self.htgt[0]; self.data.ctrl[1] = self.htgt[1]
        for _ in range(self.substeps):
            if self.physics == "sage":
                sage_step(self.model, self.data, self.dofs)
            else:
                mujoco.mj_step(self.model, self.data)
        self.steps += 1

        ox = float(self.data.xpos[self.obj][0]); pitch = self._pitch()
        if self.task == "push":
            d = abs(ox - self.goal)
            upright = pitch < 25
            reached = d < 0.03 and upright
            reward = -d - 0.3 * (pitch / 90.0) - 0.01 + (1.0 if reached else 0.0)
        elif self.task == "reorient":
            tgt = self.goal * 90.0
            d = abs(pitch - tgt)
            reached = d < 8
            reward = -d / 90.0 - 0.01 + (1.0 if reached else 0.0)
        else:  # tip
            reached = pitch > 70
            reward = pitch / 90.0 - 0.01 + (2.0 if reached else 0.0)
        done = reached or self.steps >= self.max_steps
        return self._obs(), float(reward), bool(reached), self.steps >= self.max_steps, \
            {"reached": reached, "pitch": pitch, "obj_x": ox}
