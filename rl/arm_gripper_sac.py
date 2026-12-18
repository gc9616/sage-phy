"""SAC fallback for the 'stack' task specifically. PPO (arm_gripper_study.py) triangulated across 3
independent seeds to the same ceiling: reliable grasping, intermittent single-block placement
(~0-20%), but never a reliable full 2-block stack within a 2M-step budget, in EITHER physics
condition -- loss/reward curves are healthy throughout (not a stall), so this reads as "vanilla
on-policy PPO needs more signal per step than this compound, long-horizon task gives it" rather
than a bug. SAC is off-policy (reuses every transition via a replay buffer many times instead of
once), which is usually far more sample-efficient on exactly this kind of continuous manipulation
task -- worth a shot at the SAME step budget before concluding the task itself needs redesigning.

Fairness: identical step budget, identical SAC hyperparameters, identical seeds, identical eval
protocol for sage vs grounded -- the only axis that differs is the `physics` flag, same as the
PPO study. (Fairness is about sage vs grounded getting the same treatment, not about matching
PPO's exact step count -- benchmarked SAC at ~29 steps/s with gradient_steps=1/train_freq=1 on
this machine, 24x slower than PPO's ~690 steps/s, so matching PPO's literal 2M-step budget would
take ~19h/cell. train_freq=4 below trades some per-step sample efficiency for ~4x throughput to
keep this in a feasible wall-clock range this week.)

    .venv-rl/Scripts/python rl/arm_gripper_sac.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_gripper_env import ArmGripperEnv

ROOT = Path(__file__).resolve().parent.parent
TASK = "stack"
PHYS = ["sage", "grounded"]
SEEDS = [0, 1]
STEPS = 600_000
CHUNK = 50_000
RAW_PATH = ROOT / "rl/arm_gripper_sac_raw.json"
OUT_PATH = ROOT / "rl/arm_gripper_sac_results.json"
CKPT_DIR = ROOT / "rl/ckpt_sac"
BEST_SCORES_PATH = CKPT_DIR / "best_scores.json"


def success(m, phys, n=20, seed0=9000):
    e = ArmGripperEnv(task=TASK, physics=phys)
    s = 0
    for i in range(n):
        o, _ = e.reset(seed=seed0 + i); d = False
        while not d:
            a, _ = m.predict(o, deterministic=True)
            o, r, term, trunc, info = e.step(a); d = term or trunc
        s += all(info["placed"])
    return s / n


def load_best_scores():
    return json.loads(BEST_SCORES_PATH.read_text()) if BEST_SCORES_PATH.exists() else {}


def save_best_scores(d):
    BEST_SCORES_PATH.write_text(json.dumps(d, indent=1))


def train(phys, seed):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    key = f"{TASK}_{phys}_{seed}"
    ckpt = CKPT_DIR / f"{key}.zip"
    best_ckpt = CKPT_DIR / f"{key}_best.zip"
    env = ArmGripperEnv(task=TASK, physics=phys, seed=seed)
    best_scores = load_best_scores()
    best = best_scores.get(key, -1.0)
    if ckpt.exists():
        m = SAC.load(ckpt, env=env)
        done = m.num_timesteps
        print(f"    resuming {key} from {done} steps (best so far {best:.2f})", flush=True)
    else:
        m = SAC("MlpPolicy", env, verbose=0, buffer_size=300_000, batch_size=256,
                learning_starts=10_000, train_freq=4, gradient_steps=1, gamma=0.98,
                tau=0.005, learning_rate=3e-4, ent_coef="auto", seed=seed)
        done = 0
    while done < STEPS:
        chunk = min(CHUNK, STEPS - done)
        m.learn(total_timesteps=chunk, reset_num_timesteps=False)
        done += chunk
        m.save(ckpt)
        score = success(m, phys, n=10, seed0=5000)
        if score > best:
            best = score
            m.save(best_ckpt)
            best_scores[key] = best
            save_best_scores(best_scores)
            print(f"      [{done} steps] new best {key}: {best:.2f}", flush=True)
    if best_ckpt.exists():
        m = SAC.load(best_ckpt, env=env)
    return m


def load_raw():
    return json.loads(RAW_PATH.read_text()) if RAW_PATH.exists() else {}


def save_raw(raw):
    RAW_PATH.write_text(json.dumps(raw, indent=1))


def main():
    t0 = time.time()
    raw = load_raw()
    total = len(PHYS) * len(SEEDS)
    if raw:
        print(f"resuming: {len(raw)}/{total} cells already done", flush=True)
    for tr in PHYS:
        for seed in SEEDS:
            key = f"{TASK}|{tr}|{seed}"
            if key in raw:
                continue
            m = train(tr, seed)
            raw[key] = {ev: success(m, ev) for ev in PHYS}
            save_raw(raw)
            print(f"[{time.time()-t0:5.0f}s] ({len(raw)}/{total}) SAC {TASK} train={tr} seed={seed} "
                  f"-> sage {raw[key]['sage']:.2f} grounded {raw[key]['grounded']:.2f}", flush=True)

    print("\n=== SAC stack 2x2 (success rate) ===")
    cells = {ev: {tr: [] for tr in PHYS} for ev in PHYS}
    for tr in PHYS:
        for seed in SEEDS:
            r = raw.get(f"{TASK}|{tr}|{seed}")
            if r:
                for ev in PHYS:
                    cells[ev][tr].append(r[ev])
    out = {tr: {ev: round(float(np.mean(cells[ev][tr])) * 100, 1) if cells[ev][tr] else None
                for ev in PHYS} for tr in PHYS}
    OUT_PATH.write_text(json.dumps(out, indent=1))
    print(f"             eval:sage  eval:grounded")
    for tr in PHYS:
        s, g = out[tr]["sage"], out[tr]["grounded"]
        print(f"  train {tr:9s}  {s if s is not None else '--':>5}%     {g if g is not None else '--':>5}%")
    print(f"\nwrote {OUT_PATH.relative_to(ROOT)}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
