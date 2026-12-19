"""Diagnostic for 'slot' mirroring diag_loss.py's approach for 'stack': the full 2x2 PPO study
just finished at 0% everywhere, and unlike stack (which did intermittently place one block), slot
never registered a single success in any periodic quick-eval across any of its 4 cells -- worth
checking whether that's "genuinely hard" or an analogous reward-shaping issue to stack's grasp
cliff. Tracks loss/reward AND partial progress (position vs orientation error separately, not
just the binary placed flag) to see where the gap actually is.

    .venv-rl/Scripts/python rl/diag_slot.py
"""
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_gripper_env import ArmGripperEnv, HALF, TABLE_TOP

TASK, PHYS, SEED = "slot", "grounded", 3
STEPS = 1_000_000
LOG_EVERY = 50_000
EVAL_EVERY = 100_000


def diag_eval(m, n=20):
    e = ArmGripperEnv(task=TASK, physics=PHYS)
    g = placed = 0
    d_xy_final, d_z_final, yaw_final = [], [], []
    grasp_ever_list = []
    for i in range(n):
        o, _ = e.reset(seed=9000 + i); d = False
        grasped = False
        while not d:
            a, _ = m.predict(o, deterministic=True)
            o, r, term, trunc, info = e.step(a); d = term or trunc
            if e.held is not None:
                grasped = True
        g += grasped
        placed += e.placed[0]
        p, yaw = e._block_pose(0)
        tgt = np.array([e.target_xy[0], e.target_xy[1], TABLE_TOP + HALF])
        d_xy_final.append(float(np.linalg.norm(p[:2] - tgt[:2])))
        d_z_final.append(float(abs(p[2] - tgt[2])))
        yaw_final.append(float(abs(((yaw + np.pi) % (2 * np.pi)) - np.pi)))
    return (g, placed, np.mean(d_xy_final), np.mean(d_z_final), np.mean(yaw_final))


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
            print(f"[{time.time()-self.t0:5.0f}s step={self.num_timesteps:>8} n_ep={len(self.ep_rewards):>5}] "
                  f"ep_rew_mean20={np.mean(recent):7.2f}  value_loss={vl:8.4f}  policy_loss={pl:8.5f}",
                  flush=True)
        if self.num_timesteps - self.last_eval >= EVAL_EVERY:
            self.last_eval = self.num_timesteps
            g, placed, dxy, dz, yaw = diag_eval(self.model)
            print(f"    -> grasp_ever={g}/20 placed={placed}/20  "
                  f"mean_final: d_xy={dxy*100:.1f}cm d_z={dz*100:.1f}cm yaw_err={np.degrees(yaw):.1f}deg  "
                  f"(need d_xy<1.2cm d_z<2cm yaw<8.6deg)", flush=True)
        return True


def main():
    env = ArmGripperEnv(task=TASK, physics=PHYS, seed=SEED)
    m = PPO("MlpPolicy", env, verbose=0, n_steps=1024, batch_size=256, gamma=0.98,
            gae_lambda=0.95, ent_coef=0.0, learning_rate=3e-4, seed=SEED)
    m.learn(total_timesteps=STEPS, callback=Tracker())


if __name__ == "__main__":
    main()
