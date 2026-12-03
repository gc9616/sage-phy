"""Fair, per-task RL study with multi-seed training and a 'usable scenes only' cut.

For each task (push, tip) we train PPO under SAGE vs grounded physics (N seeds each), then
cross-evaluate on a shared battery. We report, per task:
  - full success 2x2 (train x eval), mean +/- std over seeds
  - the FAIR statistic: success restricted to eval episodes whose object stays stable (does not
    fly away) -- so we don't blame scene instability on the policy; we compare learning on the
    objects that are actually manipulable.

This isolates 'is the policy any good on usable cases' from 'the scene exploded'.

    .venv-rl/Scripts/python rl/fair_study.py --steps 100000 --seeds 3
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

EVAL_SEEDS = list(range(200, 250))
EXPLODE = 1.0   # m: object drift beyond this = scene/object "exploded" (unusable), excluded from fair stat


def train(task, physics, steps, seed):
    venv = DummyVecEnv([lambda: SagePolicyEnv(task=task, physics=physics, seed=seed)])
    model = PPO("MlpPolicy", venv, verbose=0, seed=seed, n_steps=1024, batch_size=256,
                learning_rate=3e-4, ent_coef=0.01)
    model.learn(total_timesteps=steps)
    return model


def evaluate(model, task, physics):
    env = SagePolicyEnv(task=task, physics=physics)
    succ, succ_stable, n_stable = 0, 0, 0
    for s in EVAL_SEEDS:
        obs, _ = env.reset(seed=s)
        start = env.data.qpos[:2].copy() if hasattr(env, "data") else None
        info = {}
        while True:
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            if term or trunc:
                break
        reached = info["reached"]
        succ += reached
        # "stable" = the object didn't fly away (for push use dist sanity; tip always stable here)
        drift = info.get("drift", 0.0)
        exploded = drift > EXPLODE
        if not exploded:
            n_stable += 1
            succ_stable += reached
    full = succ / len(EVAL_SEEDS)
    fair = (succ_stable / n_stable) if n_stable else 0.0
    return full, fair, n_stable / len(EVAL_SEEDS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tasks", nargs="*", default=["push", "tip"])
    ap.add_argument("--out", default="rl/fair_results.json")
    a = ap.parse_args()

    report = {}
    for task in a.tasks:
        print(f"\n===== TASK: {task} =====")
        cells = {tr: {ev: {"full": [], "fair": [], "usable": []}
                      for ev in ("sage", "grounded")} for tr in ("sage", "grounded")}
        for seed in range(a.seeds):
            models = {ph: train(task, ph, a.steps, seed) for ph in ("sage", "grounded")}
            for tr in ("sage", "grounded"):
                for ev in ("sage", "grounded"):
                    full, fair, usable = evaluate(models[tr], task, ev)
                    cells[tr][ev]["full"].append(full)
                    cells[tr][ev]["fair"].append(fair)
                    cells[tr][ev]["usable"].append(usable)
            print(f"  seed {seed} done")
        # aggregate
        grid = {}
        for tr in ("sage", "grounded"):
            grid[tr] = {}
            for ev in ("sage", "grounded"):
                c = cells[tr][ev]
                grid[tr][ev] = {
                    "full_mean": round(float(np.mean(c["full"])), 3),
                    "full_std": round(float(np.std(c["full"])), 3),
                    "fair_mean": round(float(np.mean(c["fair"])), 3),
                    "usable_frac": round(float(np.mean(c["usable"])), 3),
                }
        report[task] = grid
        print(f"  {'train/eval':16s} {'full success (mean±std)':>26s} {'fair (stable only)':>20s}")
        for tr in ("sage", "grounded"):
            for ev in ("sage", "grounded"):
                g = grid[tr][ev]
                print(f"  train={tr:8s} eval={ev:8s} "
                      f"{g['full_mean']*100:5.0f}% ± {g['full_std']*100:3.0f}   "
                      f"{g['fair_mean']*100:5.0f}%  (usable {g['usable_frac']*100:.0f}%)")

    Path(a.out).write_text(json.dumps(report, indent=1))
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
