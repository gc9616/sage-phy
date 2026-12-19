"""Validate the ent_coef + progress-shaping fix before re-running the full 8-cell study: the
observed failure was the arm approaching, attempting a grasp, then freezing there for the rest of
the episode. Tracks loss/reward/partial-progress like diag_loss.py did, AND renders a rollout GIF
at each main checkpoint so the fix can be judged by eye, not just by numbers.

    .venv-rl/Scripts/python rl/diag_stack2.py
"""
import sys
import time
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_gripper_env import ArmGripperEnv

ROOT = Path(__file__).resolve().parent.parent
TASK, PHYS, SEED = "stack", "grounded", 2
STEPS = 1_000_000
LOG_EVERY = 50_000
EVAL_EVERY = 200_000
GIF_DIR = ROOT / "results/web/rollouts"


def render_rollout(m, step):
    GIF_DIR.mkdir(parents=True, exist_ok=True)
    e = ArmGripperEnv(task=TASK, physics=PHYS, seed=SEED)
    r = mujoco.Renderer(e.model, 240, 320)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 1.2, 140, -18
    cam.lookat[:] = [0.45, 0, 0.45]
    o, _ = e.reset(seed=7000)
    frames, d, n = [], False, 0
    while not d and n < 700:
        a, _ = m.predict(o, deterministic=True)
        o, _, term, trunc, info = e.step(a)
        d = term or trunc
        n += 1
        if n % 3 == 0:
            r.update_scene(e.data, cam)
            frames.append(r.render().copy())
    r.close()
    path = GIF_DIR / f"diag11_{TASK}_{PHYS}_seed{SEED}_{step:07d}.gif"
    imageio.mimsave(path, frames, duration=0.05, loop=0)
    return path


def diag_eval(m, n=20):
    e = ArmGripperEnv(task=TASK, physics=PHYS)
    g = placed0 = both = 0
    for i in range(n):
        o, _ = e.reset(seed=9000 + i); d = False
        grasped = False
        while not d:
            a, _ = m.predict(o, deterministic=True)
            o, r, term, trunc, info = e.step(a); d = term or trunc
            if e.held is not None:
                grasped = True
        g += grasped; placed0 += e.placed[0]; both += all(e.placed)
    return g, placed0, both


class Tracker(BaseCallback):
    def __init__(self):
        super().__init__()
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
            n2v = self.model.logger.name_to_value
            print(f"[{time.time()-self.t0:5.0f}s step={self.num_timesteps:>8}] "
                  f"ep_rew_mean20={np.mean(recent):7.2f}  "
                  f"entropy_loss={n2v.get('train/entropy_loss', float('nan')):7.3f}", flush=True)
        if self.num_timesteps - self.last_eval >= EVAL_EVERY:
            self.last_eval = self.num_timesteps
            g, placed0, both = diag_eval(self.model)
            path = render_rollout(self.model, self.num_timesteps)
            print(f"    -> grasp_ever={g}/20 placed0={placed0}/20 both={both}/20  "
                  f"rollout -> {path.relative_to(ROOT)}", flush=True)
        return True


def main():
    env = ArmGripperEnv(task=TASK, physics=PHYS, seed=SEED)
    m = PPO("MlpPolicy", env, verbose=0, n_steps=1024, batch_size=256, gamma=0.98,
            gae_lambda=0.95, ent_coef=0.001, learning_rate=3e-4, seed=SEED)
    m.learn(total_timesteps=STEPS, callback=Tracker())


if __name__ == "__main__":
    main()
