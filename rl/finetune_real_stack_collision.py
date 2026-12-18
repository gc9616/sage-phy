"""Fine-tune the real-jar stacking policy (rl/finetune_real_stack.py's already-adapted
checkpoint, 16/20 on the bare-table real-jar task) further onto a scene where the generic flat
training table is replaced by a proxy matching the REAL cabinet's actual footprint/position
(rl/real_stack_env.py's RealJarCollisionStartStackingEnv) -- the arm now has to navigate around
an obstacle shaped/positioned like the one it will actually face when deployed into the real
scene, with a collision penalty added on top of the unchanged stacking reward.

Warm-starts from the real-jar checkpoint (not the original synthetic-cube one) since that's the
smaller remaining domain shift -- the stacking skill itself is already adapted, only the
surrounding obstacle geometry is new.

    .venv-rl/Scripts/python rl/finetune_real_stack_collision.py --phys grounded
"""
import argparse
import sys
import time
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real_stack_env import RealJarCollisionStartStackingEnv, OBJ_HALF_H, TABLE_TOP

ROOT = Path(__file__).resolve().parent.parent

_ap = argparse.ArgumentParser()
_ap.add_argument("--phys", choices=["sage", "grounded"], default="grounded")
_ap.add_argument("--seed", type=int, default=2)
_ap.add_argument("--steps", type=int, default=400_000)
_args = _ap.parse_args()

PHYS, SEED, STEPS = _args.phys, _args.seed, _args.steps
LOG_EVERY = 25_000
EVAL_EVERY = 50_000
GIF_DIR = ROOT / "results/web/rollouts"
SOURCE_CKPT = ROOT / f"rl/ckpt/finetune_real_stack_{PHYS}.zip"
CKPT_PATH = ROOT / f"rl/ckpt/finetune_real_stack_collision_{PHYS}.zip"
LATEST_PATH = ROOT / f"rl/ckpt/finetune_real_stack_collision_{PHYS}_latest.zip"


def render_rollout(m, step):
    GIF_DIR.mkdir(parents=True, exist_ok=True)
    e = RealJarCollisionStartStackingEnv(physics=PHYS, seed=SEED)
    r = mujoco.Renderer(e.model, 240, 320)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 1.3, 140, -18
    cam.lookat[:] = [0.4, -0.1, 0.4]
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
    path = GIF_DIR / f"finetune_real_stack_collision_{PHYS}_{step:07d}.gif"
    duration_ms = max(20, min(500, round(15000 / max(len(frames), 1))))
    imageio.mimsave(path, frames, duration=duration_ms, loop=0)
    return path


def diag_eval(m, n=20):
    e = RealJarCollisionStartStackingEnv(physics=PHYS)
    placed1 = 0
    errs = []
    contacts = 0
    for i in range(n):
        o, _ = e.reset(seed=9000 + i)
        d = False
        while not d:
            a, _ = m.predict(o, deterministic=True)
            o, r, term, trunc, info = e.step(a)
            d = term or trunc
            if e._cabinet_contact_count():
                contacts += 1
        placed1 += e.placed[1]
        p1, _ = e._block_pose(1)
        p0, _ = e._block_pose(0)
        errs.append(float(np.linalg.norm(p1 - (p0 + np.array([0, 0, 2 * OBJ_HALF_H])))))
    return placed1, np.mean(errs), contacts


class Tracker(BaseCallback):
    def __init__(self, init_best=-1e9):
        super().__init__()
        self.ep_rewards = []
        self.cur = 0.0
        self.last_log = 0
        self.last_eval = 0
        self.best = init_best
        self.t0 = time.time()

    def _on_step(self):
        self.cur += self.locals["rewards"][0]
        if self.locals["dones"][0]:
            self.ep_rewards.append(self.cur)
            self.cur = 0.0
        if self.num_timesteps - self.last_log >= LOG_EVERY:
            self.last_log = self.num_timesteps
            recent = self.ep_rewards[-20:] if self.ep_rewards else [float("nan")]
            print(f"[{time.time()-self.t0:5.0f}s step={self.num_timesteps:>8}] "
                  f"ep_rew_mean20={np.mean(recent):7.2f}", flush=True)
        if self.num_timesteps - self.last_eval >= EVAL_EVERY:
            self.last_eval = self.num_timesteps
            placed1, mean_err, contacts = diag_eval(self.model)
            path = render_rollout(self.model, self.num_timesteps)
            self.model.save(LATEST_PATH)
            score = placed1 * 100 - mean_err * 100
            if score > self.best:
                self.best = score
                self.model.save(CKPT_PATH)
                print(f"    -> placed1={placed1}/20  mean_err={mean_err*100:.2f}cm  "
                      f"cabinet_contact_steps={contacts}  NEW BEST, saved -> "
                      f"{CKPT_PATH.relative_to(ROOT)}  rollout -> {path.relative_to(ROOT)}",
                      flush=True)
            else:
                print(f"    -> placed1={placed1}/20  mean_err={mean_err*100:.2f}cm  "
                      f"cabinet_contact_steps={contacts}  rollout -> {path.relative_to(ROOT)}",
                      flush=True)
        return True


def main():
    env = RealJarCollisionStartStackingEnv(physics=PHYS, seed=SEED)
    resume_path = LATEST_PATH if LATEST_PATH.exists() else (CKPT_PATH if CKPT_PATH.exists() else None)
    init_best = -1e9
    if resume_path is not None:
        m = PPO.load(resume_path, env=env)
        print(f"resuming from {resume_path.relative_to(ROOT)} at {m.num_timesteps} steps", flush=True)
        if CKPT_PATH.exists():
            placed1, mean_err, _ = diag_eval(PPO.load(CKPT_PATH))
            init_best = placed1 * 100 - mean_err * 100
    elif SOURCE_CKPT.exists():
        m = PPO.load(SOURCE_CKPT, env=env)
        m.num_timesteps = 0
        print(f"warm-starting from {SOURCE_CKPT.relative_to(ROOT)} (bare-table real-jar policy), "
              f"fine-tuning with the real cabinet obstacle + collision penalty", flush=True)
        placed1, mean_err, contacts = diag_eval(m)
        print(f"  pre-finetune: placed1={placed1}/20 mean_err={mean_err*100:.2f}cm "
              f"cabinet_contact_steps={contacts}", flush=True)
    else:
        print(f"WARNING: {SOURCE_CKPT.name} not found, training from scratch", flush=True)
        m = PPO("MlpPolicy", env, verbose=0, n_steps=1024, batch_size=256, gamma=0.98,
                gae_lambda=0.95, ent_coef=0.0, learning_rate=3e-4, seed=SEED)
    remaining = max(STEPS - m.num_timesteps, 0)
    m.learn(total_timesteps=remaining, callback=Tracker(init_best=init_best), reset_num_timesteps=False)


if __name__ == "__main__":
    main()
