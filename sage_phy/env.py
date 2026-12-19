"""A push-to-target environment over a (grounded, verified-stable) scene object.

This is the "trainable scene" artifact: once the critic has culled unstable objects, the
remaining objects are safe to learn on. The task is simple and fast so a policy can train in
seconds: push an object across a surface to a goal region.

The point of the env is that the object's *response to a push* depends on the physics preset:
  - 'grounded' (plausible friction, no damping): a push slides the object a sensible distance.
  - 'shipped'  (SAGE's friction 1e20 + damping 10): a push barely moves it.
So a policy trained under one preset and run under the other mis-predicts the dynamics -- the
headline result that ungrounded training environments corrupt learned policies.

The dynamics use the closed-form push model (no GPU), so training is instant; the same policy
can be rolled out and rendered on the Isaac backend for the showcase.
"""
from __future__ import annotations

import math

import numpy as np

from . import closed_form as cf

PRESETS = {
    # mu_object, support friction, linear damping, max push speed (m/s)
    "grounded": dict(mu_object=0.5, mu_support=0.5, damping=0.0, max_v=0.6),
    "shipped":  dict(mu_object=1e20, mu_support=0.5, damping=10.0, max_v=0.5),
}


class PushToTarget:
    """Gym-style: reset() -> obs; step(action) -> (obs, reward, done, info).

    action: a 2-vector giving the push direction and speed (its norm, clipped to max_v). The
    object slides along that direction by the closed-form push displacement for the preset.
    obs: the goal position relative to the object, [gx - ox, gy - oy].
    """

    def __init__(self, preset: str = "grounded", stroke: float = 0.03, goal_tol: float = 0.03,
                 max_steps: int = 20, reach: float = 0.3, seed: int = 0):
        p = PRESETS[preset]
        self.preset = preset
        self.mu_e = cf.effective_mu(p["mu_object"], p["mu_support"])
        self.damping = p["damping"]
        self.max_v = p["max_v"]
        self.stroke = stroke
        self.goal_tol = goal_tol
        self.max_steps = max_steps
        self.reach = reach
        self.rng = np.random.default_rng(seed)
        self.obj = np.zeros(2)
        self.goal = np.zeros(2)
        self.steps = 0

    def reset(self, goal=None) -> np.ndarray:
        self.obj = np.zeros(2)
        if goal is not None:
            self.goal = np.asarray(goal, float)
        else:
            ang = self.rng.uniform(0, 2 * math.pi)
            r = self.rng.uniform(0.5 * self.reach, self.reach)
            self.goal = np.array([r * math.cos(ang), r * math.sin(ang)])
        self.steps = 0
        return self._obs()

    def _obs(self) -> np.ndarray:
        return (self.goal - self.obj).astype(np.float32)

    def _slide(self, speed: float) -> float:
        """Closed-form displacement for a push at `speed` under this preset's physics."""
        return cf.push_displacement(self.stroke, speed, self.mu_e, self.damping, self.max_v)

    def step(self, action):
        action = np.asarray(action, float)
        speed = float(min(np.linalg.norm(action), self.max_v))
        d0 = float(np.linalg.norm(self.goal - self.obj))
        if speed > 1e-6:
            direction = action / (np.linalg.norm(action) + 1e-9)
            self.obj = self.obj + direction * self._slide(speed)
        d1 = float(np.linalg.norm(self.goal - self.obj))
        self.steps += 1
        reward = (d0 - d1) - 0.01                      # progress, small step cost
        done = d1 < self.goal_tol or self.steps >= self.max_steps
        if d1 < self.goal_tol:
            reward += 1.0
        return self._obs(), reward, done, {"dist": d1, "slide_per_push": self._slide(self.max_v)}

    # ---- a reference scripted policy: push straight at the goal at a tuned speed ----
    @staticmethod
    def proportional_policy(gain: float):
        """Push toward the goal; commanded speed = gain * distance. A controller 'tuned' under
        one preset uses a gain calibrated to that preset's slide-per-push."""
        def pi(obs):
            d = np.linalg.norm(obs)
            if d < 1e-6:
                return np.zeros(2)
            return (obs / d) * (gain * d)
        return pi


def rollout(env: PushToTarget, policy, max_steps: int | None = None):
    """Run a policy to termination; return (positions, total_reward, reached)."""
    obs = env.reset()
    positions = [env.obj.copy()]
    total = 0.0
    for _ in range(max_steps or env.max_steps):
        obs, r, done, info = env.step(policy(obs))
        positions.append(env.obj.copy())
        total += r
        if done:
            break
    return np.array(positions), total, info["dist"] < env.goal_tol
