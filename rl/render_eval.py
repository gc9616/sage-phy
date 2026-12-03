"""Render trained policies acting, so the SAGE-vs-grounded difference is visible.

Trains a short policy per (task, physics), then rolls it out with rendering and saves a
side-by-side GIF (SAGE physics | grounded physics) per task. Uses a simple side camera on the
single-object env.

    .venv-rl/Scripts/python rl/render_eval.py --steps 100000
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import mujoco
import imageio.v2 as imageio
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env import SagePolicyEnv  # noqa: E402


def train(task, physics, steps, seed=0):
    venv = DummyVecEnv([lambda: SagePolicyEnv(task=task, physics=physics, seed=seed)])
    m = PPO("MlpPolicy", venv, verbose=0, seed=seed, n_steps=1024, batch_size=256,
            learning_rate=3e-4, ent_coef=0.01)
    m.learn(total_timesteps=steps)
    return m


def rollout_frames(model, task, physics, seed=207, steps=60):
    env = SagePolicyEnv(task=task, physics=physics)
    obs, _ = env.reset(seed=seed)
    r = mujoco.Renderer(env.model, 300, 380)
    cam = mujoco.MjvCamera(); cam.distance = 0.9; cam.elevation = -15; cam.azimuth = 90
    cam.lookat[:] = [0, 0, 0.08]
    frames, info = [], {}
    for _ in range(steps):
        a, _ = model.predict(obs, deterministic=True)
        obs, rew, term, trunc, info = env.step(a)
        r.update_scene(env.data, cam); frames.append(r.render().copy())
        if term or trunc:
            break
    r.close()
    return frames, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--tasks", nargs="*", default=["push", "tip"])
    a = ap.parse_args()
    for task in a.tasks:
        halves, labels = [], []
        for physics in ["sage", "grounded"]:
            model = train(task, physics, a.steps)       # train under this physics
            fr, info = rollout_frames(model, task, physics)  # evaluate under the SAME physics
            halves.append(fr)
            ok = "reached" if info.get("reached") else "FAILED"
            labels.append(f"{physics}: {ok}")
            print(f"{task} {physics}: {ok} (tilt {info.get('tilt',0):.0f}, dist {info.get('dist',0):.2f})")
        n = min(len(halves[0]), len(halves[1]))
        # pad shorter to n by repeating last frame
        def padto(fr): return fr + [fr[-1]] * (n - len(fr)) if len(fr) < n else fr[:n]
        L, R = padto(halves[0]), padto(halves[1])
        bar_l = np.tile([80, 40, 40], (20, L[0].shape[1], 1)).astype(np.uint8)
        bar_r = np.tile([40, 75, 50], (20, R[0].shape[1], 1)).astype(np.uint8)
        pad = np.full((L[0].shape[0] + 20, 6, 3), 20, np.uint8)
        comb = [np.hstack([np.vstack([bar_l, L[i]]), pad, np.vstack([bar_r, R[i]])]) for i in range(n)]
        out = f"results/web/eval_{task}.gif"
        imageio.mimsave(out, comb, duration=0.07, loop=0)
        print(f"wrote {out}  (left=SAGE, right=grounded)")


if __name__ == "__main__":
    main()
