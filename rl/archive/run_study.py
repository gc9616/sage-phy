"""Train PPO policies under SAGE vs grounded physics, then CROSS-EVALUATE on a shared battery.

For each task (push, tip) we train a policy under each physics mode, then evaluate every policy
under BOTH physics modes on the same fixed set of eval seeds. The 2x2 (train x eval) success
rates show whether a policy trained on SAGE's physics transfers to realistic (grounded) physics.
We make no prior claim -- we report whatever the 2x2 shows.

    .venv-rl/Scripts/python rl/run_study.py --steps 80000
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env import SagePolicyEnv  # noqa: E402

EVAL_SEEDS = list(range(100, 150))   # fixed shared eval battery (same for every policy)


def make_env(task, physics, seed=0):
    return lambda: SagePolicyEnv(task=task, physics=physics, seed=seed)


def train(task, physics, steps, seed=0):
    venv = DummyVecEnv([make_env(task, physics, seed)])
    model = PPO("MlpPolicy", venv, verbose=0, seed=seed,
                n_steps=1024, batch_size=256, gae_lambda=0.95, gamma=0.99,
                learning_rate=3e-4, ent_coef=0.01)
    model.learn(total_timesteps=steps, progress_bar=False)
    return model


def evaluate(model, task, physics):
    env = SagePolicyEnv(task=task, physics=physics)
    succ, metric = 0, []
    for s in EVAL_SEEDS:
        obs, _ = env.reset(seed=s)
        while True:
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            if term or trunc:
                break
        succ += info["reached"]
        metric.append(info["tilt"] if task == "tip" else info["dist"])
    return succ / len(EVAL_SEEDS), float(np.mean(metric))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=80000)
    ap.add_argument("--tasks", nargs="*", default=["push", "tip"])
    ap.add_argument("--out", default="rl/results_rl.json")
    a = ap.parse_args()

    report = {}
    for task in a.tasks:
        print(f"\n===== TASK: {task} =====")
        models = {}
        for train_phys in ("sage", "grounded"):
            print(f"  training under {train_phys} physics ({a.steps} steps)...")
            models[train_phys] = train(task, train_phys, a.steps)
        grid = {}
        hdr = "train\\eval"
        print(f"  {hdr:14s} {'eval=sage':>12s} {'eval=grounded':>14s}")
        for tr in ("sage", "grounded"):
            row = {}
            cells = []
            for ev in ("sage", "grounded"):
                sr, m = evaluate(models[tr], task, ev)
                row[ev] = {"success": round(sr, 3), "metric": round(m, 3)}
                cells.append(f"{sr*100:5.0f}%")
            grid[tr] = row
            print(f"  train={tr:10s} {cells[0]:>12s} {cells[1]:>14s}")
        report[task] = grid

    Path(a.out).write_text(json.dumps(report, indent=1))
    print(f"\n-> {a.out}")
    # transfer gap summary
    for task, grid in report.items():
        d = grid["grounded"]["grounded"]["success"]      # train & eval on real physics
        off = grid["sage"]["grounded"]["success"]        # trained on SAGE, run on real physics
        print(f"[{task}] trained-on-real {d*100:.0f}% vs trained-on-SAGE-run-on-real "
              f"{off*100:.0f}%  (transfer gap {(d-off)*100:+.0f} pts)")


if __name__ == "__main__":
    main()
