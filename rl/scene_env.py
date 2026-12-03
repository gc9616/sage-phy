"""Train a manipulation policy IN a real SAGE scene, to test whether SAGE-as-shipped is trainable.

Task: push a chosen target manipuland to a goal on its support surface. Three configs isolate
each half of our fix:

  "raw_sage"  : SAGE as shipped -- original placement (interpenetrating) + SAGE params
                (velocity caps 0.5 + damping). Expected: the scene explodes and/or the object is
                frozen -> training fails.
  "culled"    : our cull (stable placement) but STILL SAGE params. Isolates the params effect.
  "fixed"     : our full fix -- culled + grounded params. Expected: trainable.

Built on scene_mjc (MuJoCo reconstruction of the layout). MuJoCo is the fast proxy for RL + video;
Isaac is the faithful anchor (scripts/confirm_pinned.py, grounded_settle).
"""
from __future__ import annotations

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from scene_mjc import apply_sage_caps, build_xml, auto_cull
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CONFIGS = {
    "raw_sage": dict(cull=False, physics="sage"),
    "culled":   dict(cull=True,  physics="sage"),
    "fixed":    dict(cull=True,  physics="grounded"),
}


class SceneManipEnv(gym.Env):
    def __init__(self, scene: str, config: str = "fixed", target: str | None = None,
                 force=3.0, max_steps=60, goal_dist=0.25, seed=0):
        cfg = CONFIGS[config]
        self.config = config
        self.physics = cfg["physics"]
        self.force, self.max_steps, self.goal_dist = force, max_steps, goal_dist
        layout = json.loads(next((ROOT / "data/sage/scenes" / scene).glob("layout_*.json")).read_text())
        cull = auto_cull(scene)[0] if cfg["cull"] else []
        xml, dyn = build_xml(layout, cfg["physics"], cull=cull)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.dyn = dyn
        # choose a target manipuland (default: the one closest to the scene centre, on the floor-plan)
        self.target = target or dyn[len(dyn) // 2]
        self.tid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.target)
        self.tqadr = self.model.body_jntadr[self.tid]            # qpos address of its freejoint
        self.tvadr = self.model.body_dofadr[self.tid]
        self.substeps = 10
        self.rng = np.random.default_rng(seed)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (5,), np.float32)
        self.goal = np.zeros(2)
        self.start = np.zeros(2)
        self.steps = 0

    def _tpos(self):
        return self.data.xpos[self.tid][:2].copy()

    def _obs(self):
        p = self._tpos()
        return np.array([p[0], p[1], 0.0, self.goal[0] - p[0], self.goal[1] - p[1]], np.float32)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.start = self._tpos()
        ang = self.rng.uniform(0, 2 * np.pi)
        self.goal = self.start + self.goal_dist * np.array([np.cos(ang), np.sin(ang)])
        self.steps = 0
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, np.float32), -1, 1)
        n = np.linalg.norm(a)
        fdir = (a / n) if n > 1e-6 else a
        for _ in range(self.substeps):
            self.data.xfrc_applied[self.tid, :3] = [fdir[0] * self.force, fdir[1] * self.force, 0]
            if self.physics == "sage":
                apply_sage_caps(self.data, self.model)
            mujoco.mj_step(self.model, self.data)
        self.data.xfrc_applied[:] = 0
        self.steps += 1
        p = self._tpos()
        dist = float(np.linalg.norm(self.goal - p))
        drift = float(np.linalg.norm(p - self.start))
        reached = dist < 0.05
        reward = -dist - 0.01 + (1.0 if reached else 0.0)
        done = reached or self.steps >= self.max_steps
        return self._obs(), reward, bool(reached), self.steps >= self.max_steps, \
            {"dist": dist, "drift": drift, "reached": reached}
