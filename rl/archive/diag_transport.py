"""Curriculum isolation test: every attempt at the full task (approach -> grasp -> transport ->
place) shows reliable grasping but a persistent freeze once holding -- despite dense reward that
should reward moving the block toward the target, and despite a much stronger escalating
stillness penalty. Standard protocol for "a known-rewarding behavior isn't being discovered": test
the suspect sub-skill in isolation. Here, every episode starts with the block ALREADY grasped
(skip approach entirely) so this purely tests "does the policy learn to carry a held block to the
target," with zero confound from the approach/grasp phase.

    .venv-rl/Scripts/python rl/diag_transport.py
"""
import sys
import time
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_demo import solve_ik
from arm_gripper_env import ArmGripperEnv

ROOT = Path(__file__).resolve().parent.parent
SEED = 2
STEPS = 500_000
LOG_EVERY = 25_000
EVAL_EVERY = 100_000
GIF_DIR = ROOT / "results/web/rollouts"


class StartHeldEnv(ArmGripperEnv):
    """Same stack env, but reset() force-grasps block0 immediately so every episode begins
    already holding it -- isolates the transport sub-skill from approach/grasp."""

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        p0, _ = self._block_pose(0)
        q = solve_ik(self.model, p0, self.data.qpos[:7].copy(), iters=200)
        self.data.qpos[:7] = q
        mujoco.mj_forward(self.model, self.data)
        self.htgt[:3] = p0
        self._try_grasp(True)
        self.just_grasped = False  # don't farm the one-time bonus every reset
        return self._obs(), info


def render_rollout(m, vecnorm, step):
    GIF_DIR.mkdir(parents=True, exist_ok=True)
    e = StartHeldEnv(task="stack", physics="grounded", seed=SEED)
    r = mujoco.Renderer(e.model, 240, 320)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 1.2, 140, -18
    cam.lookat[:] = [0.45, 0, 0.45]
    o, _ = e.reset(seed=7000)
    frames, d, n = [], False, 0
    while not d and n < 700:
        a, _ = m.predict(vecnorm.normalize_obs(o), deterministic=True)
        o, _, term, trunc, info = e.step(a)
        d = term or trunc
        n += 1
        if n % 3 == 0:
            r.update_scene(e.data, cam)
            frames.append(r.render().copy())
    r.close()
    path = GIF_DIR / f"diag_transport2_{step:07d}.gif"
    imageio.mimsave(path, frames, duration=0.05, loop=0)
    return path


def diag_eval(m, vecnorm, n=20):
    e = StartHeldEnv(task="stack", physics="grounded")
    placed0 = 0
    final_d = []
    for i in range(n):
        o, _ = e.reset(seed=9000 + i); d = False
        while not d:
            a, _ = m.predict(vecnorm.normalize_obs(o), deterministic=True)
            o, r, term, trunc, info = e.step(a); d = term or trunc
        placed0 += e.placed[0]
        p, _ = e._block_pose(0)
        tgt = np.array([e.target_xy[0], e.target_xy[1], 0.425])
        final_d.append(float(np.linalg.norm(p - tgt)))
    return placed0, np.mean(final_d)


class Tracker(BaseCallback):
    def __init__(self, vecnorm):
        super().__init__()
        self.vecnorm = vecnorm
        self.ep_rewards = []
        self.cur = 0.0
        self.last_log = 0
        self.last_eval = 0
        self.t0 = time.time()

    def _on_step(self):
        self.cur += self.locals["rewards"][0]
        if self.locals["dones"][0]:
            self.ep_rewards.append(self.cur)
            self.cur = 0.0
        if self.num_timesteps - self.last_log >= LOG_EVERY:
            self.last_log = self.num_timesteps
            recent = self.ep_rewards[-20:] if self.ep_rewards else [float("nan")]
            print(f"[{time.time()-self.t0:5.0f}s step={self.num_timesteps:>7}] "
                  f"ep_rew_mean20={np.mean(recent):7.2f}", flush=True)
        if self.num_timesteps - self.last_eval >= EVAL_EVERY:
            self.last_eval = self.num_timesteps
            placed0, mean_d = diag_eval(self.model, self.vecnorm)
            path = render_rollout(self.model, self.vecnorm, self.num_timesteps)
            print(f"    -> placed0={placed0}/20  mean_final_dist={mean_d*100:.1f}cm  "
                  f"rollout -> {path.relative_to(ROOT)}", flush=True)
        return True


def main():
    venv = DummyVecEnv([lambda: StartHeldEnv(task="stack", physics="grounded", seed=SEED)])
    vecnorm = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)
    m = PPO("MlpPolicy", vecnorm, verbose=0, n_steps=1024, batch_size=256, gamma=0.98,
            gae_lambda=0.95, ent_coef=0.0, learning_rate=3e-4, seed=SEED)
    m.learn(total_timesteps=STEPS, callback=Tracker(vecnorm))


if __name__ == "__main__":
    main()
