"""Embodied-pusher 2x2 study: train a PPO policy that drives a visible hand (no invisible force) on
each task under each physics, then cross-evaluate. Mirrors fair_study.py but with the embodied env
and the faithful SAGE physics (rl.sage_physics). Writes rl/pusher_results.json.

    .venv-rl/Scripts/python rl/pusher_study.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pusher_env import PusherEnv

ROOT = Path(__file__).resolve().parent.parent
TASKS = ["push", "tip"]
PHYS = ["sage", "grounded"]
SEEDS = [0, 1]
STEPS = 60000


def train(task, phys, seed):
    env = PusherEnv(task=task, physics=phys, seed=seed)
    m = PPO("MlpPolicy", env, verbose=0, n_steps=1024, batch_size=256, gamma=0.98,
            gae_lambda=0.95, ent_coef=0.0, learning_rate=3e-4, seed=seed)
    m.learn(total_timesteps=STEPS)
    return m


def success(m, task, phys, n=50):
    e = PusherEnv(task=task, physics=phys)
    s = 0
    for i in range(n):
        o, _ = e.reset(seed=5000 + i); d = False
        while not d:
            a, _ = m.predict(o, deterministic=True)
            o, r, term, trunc, info = e.step(a); d = term or trunc
        s += info["reached"]
    return s / n


def main():
    t0 = time.time()
    out = {}
    for task in TASKS:
        out[task] = {}
        for tr in PHYS:
            cells = {ev: [] for ev in PHYS}
            for seed in SEEDS:
                m = train(task, tr, seed)
                for ev in PHYS:
                    cells[ev].append(success(m, task, ev))
                print(f"[{time.time()-t0:5.0f}s] {task} train={tr} seed={seed} "
                      f"-> sage {np.mean(cells['sage']):.2f} grounded {np.mean(cells['grounded']):.2f}")
            out[task][tr] = {ev: {"mean": round(float(np.mean(v)), 3),
                                  "std": round(float(np.std(v)), 3)} for ev, v in cells.items()}
    (ROOT / "rl/pusher_results.json").write_text(json.dumps(out, indent=1))
    print("\n=== embodied-pusher 2x2 (success rate) ===")
    for task in TASKS:
        print(f"\n{task.upper()}            eval:sage  eval:grounded")
        for tr in PHYS:
            c = out[task][tr]
            print(f"  train {tr:9s}  {c['sage']['mean']*100:5.0f}%     {c['grounded']['mean']*100:5.0f}%")
    print(f"\nwrote rl/pusher_results.json  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
