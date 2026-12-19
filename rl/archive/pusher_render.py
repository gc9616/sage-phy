"""Render the embodied-pusher policies in action: train on grounded physics, then roll the SAME
policy out under grounded vs SAGE physics, side by side, so you watch a real (visible) hand do the
task -- succeeding under grounded, and (for tip) failing under SAGE because the box cannot rotate.

    .venv-rl/Scripts/python rl/pusher_render.py --task tip
    .venv-rl/Scripts/python rl/pusher_render.py --task push
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pusher_env import PusherEnv

ROOT = Path(__file__).resolve().parent.parent


def _bar(w, text, sub, rgb):
    im = Image.fromarray(np.tile(rgb, (26, w, 1)).astype(np.uint8)); dr = ImageDraw.Draw(im)
    try:
        f1 = ImageFont.truetype("arialbd.ttf", 16); f2 = ImageFont.truetype("arial.ttf", 12)
    except OSError:
        f1 = f2 = ImageFont.load_default()
    dr.text((8, 4), text, fill=(255, 255, 255), font=f1)
    dr.text((w - dr.textlength(sub, font=f2) - 8, 7), sub, fill=(235, 235, 235), font=f2)
    return np.asarray(im)


def rollout(model, task, phys):
    e = PusherEnv(task=task, physics=phys)
    r = mujoco.Renderer(e.model, 380, 460)
    cam = mujoco.MjvCamera(); cam.distance = 1.15; cam.azimuth = 92; cam.elevation = -12
    cam.lookat[:] = [0.26, 0, 0.09]
    o, _ = e.reset(seed=7)
    frames, done, reached = [], False, False
    while not done:
        a, _ = model.predict(o, deterministic=True)
        o, rw, term, trunc, info = e.step(a); done = term or trunc; reached = info["reached"]
        r.update_scene(e.data, cam); frames.append(r.render().copy())
    # hold the final frame
    frames += [frames[-1]] * 12
    r.close()
    return frames, reached, info["pitch"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="tip", choices=["push", "tip", "reorient"])
    ap.add_argument("--steps", type=int, default=120000)
    a = ap.parse_args()
    env = PusherEnv(task=a.task, physics="grounded", seed=0)
    model = PPO("MlpPolicy", env, verbose=0, n_steps=1024, batch_size=256, gamma=0.98,
                gae_lambda=0.95, ent_coef=0.0, seed=0)
    print(f"training {a.task} on grounded for {a.steps} steps...")
    model.learn(total_timesteps=a.steps)

    gf, gok, gp = rollout(model, a.task, "grounded")
    print(f"grounded: reached={gok} pitch={gp:.0f}")
    w = gf[0].shape[1]
    verb = "tips the box over" if a.task == "tip" else "reaches the goal"
    barG = _bar(w, "Our fix (grounded physics)", f"policy {verb}  ({gp:.0f}°)", [50, 120, 70])
    single = [np.vstack([barG, f]) for f in gf]
    out = ROOT / f"results/web/pusher_{a.task}_grounded.gif"
    imageio.mimsave(out, single, duration=0.05, loop=0)
    print(f"wrote {out} ({len(single)} frames)")


if __name__ == "__main__":
    main()
