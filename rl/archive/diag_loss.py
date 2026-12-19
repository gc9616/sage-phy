"""Diagnostic: track SB3's own value/policy loss and episode-reward trend over a full training
budget for one (task, physics) cell, without touching the live arm_gripper_study.py run. Answers:
is the optimizer actually converging (loss down, reward up) even though end-task success is still
low -- in which case it's a "needs more steps / harder task" story -- or is it flat/stuck, which
would mean a real bug.

    .venv-rl/Scripts/python rl/diag_loss.py
"""
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_gripper_env import ArmGripperEnv

TASK, PHYS, SEED = "stack", "grounded", 2
STEPS = 2_000_000
LOG_EVERY = 50_000
EVAL_EVERY = 200_000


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
            vl = n2v.get("train/value_loss", float("nan"))
            pl = n2v.get("train/policy_gradient_loss", float("nan"))
            ent = n2v.get("train/entropy_loss", float("nan"))
            print(f"[{time.time()-self.t0:5.0f}s step={self.num_timesteps:>8} n_ep={len(self.ep_rewards):>5}] "
                  f"ep_rew_mean20={np.mean(recent):7.2f}  value_loss={vl:8.4f}  "
                  f"policy_loss={pl:8.5f}  entropy_loss={ent:8.4f}", flush=True)
        if self.num_timesteps - self.last_eval >= EVAL_EVERY:
            self.last_eval = self.num_timesteps
            grasp, place0, both = success_diag(self.model)
            print(f"    -> grasp_ever={grasp}/20 placed_block0={place0}/20 placed_both={both}/20", flush=True)
        return True


def success_diag(m, n=20):
    e = ArmGripperEnv(task=TASK, physics=PHYS)
    g = p0 = both = 0
    for i in range(n):
        o, _ = e.reset(seed=9000 + i); d = False
        grasped = False
        while not d:
            a, _ = m.predict(o, deterministic=True)
            o, r, term, trunc, info = e.step(a); d = term or trunc
            if e.held is not None:
                grasped = True
        g += grasped; p0 += e.placed[0]; both += all(e.placed)
    return g, p0, both


def main():
    env = ArmGripperEnv(task=TASK, physics=PHYS, seed=SEED)
    m = PPO("MlpPolicy", env, verbose=0, n_steps=1024, batch_size=256, gamma=0.98,
            gae_lambda=0.95, ent_coef=0.0, learning_rate=3e-4, seed=SEED)
    m.learn(total_timesteps=STEPS, callback=Tracker())


if __name__ == "__main__":
    main()
