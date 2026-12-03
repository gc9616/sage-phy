"""Render every downloaded SAGE scene as a side-by-side GIF: LEFT = SAGE (raw placement under real
physics, unstable objects fall/explode) vs RIGHT = SAGE-phy (our cull+ground, stable). A wall of
these is the demo-day centrepiece.

  .venv-rl/Scripts/python rl/batch_render.py [--limit 50]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import mujoco
import imageio.v2 as imageio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_mjc import load_scene, auto_cull

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/web/gifs"


def scene_cam(layout, model):
    objs = [o for r in layout["rooms"] for o in r["objects"]]
    P = np.array([[o["position"]["x"], o["position"]["y"],
                   o["position"]["z"] + o["dimensions"]["height"] / 2] for o in objs])
    lo, hi = P.min(0), P.max(0)
    ctr = (lo + hi) / 2
    diag = float(np.linalg.norm(hi - lo))
    cam = mujoco.MjvCamera()
    cam.lookat[:] = ctr
    cam.distance = max(diag * 1.1, 2.0)
    cam.elevation = -22
    cam.azimuth = 52
    return cam


def settle_frames(scene, cull, cam, steps=80, w=300, h=240):
    m, d, dyn = load_scene(scene, "grounded", cull=cull)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, h, w)
    frames = []
    for _ in range(steps):
        for _ in range(5):
            mujoco.mj_step(m, d)
        r.update_scene(d, cam)
        frames.append(r.render().copy())
    r.close()
    return frames


def render_scene(scene) -> bool:
    layout = json.loads(next((ROOT / "data/sage/scenes" / scene).glob("layout_*.json")).read_text())
    m, _, dynamic = load_scene(scene, "grounded")
    if not dynamic:
        return False
    cam = scene_cam(layout, m)
    cull, _ = auto_cull(scene)
    raw = settle_frames(scene, [], cam)
    fixed = settle_frames(scene, cull, cam)
    bar_sage = np.tile([90, 40, 40], (22, raw[0].shape[1], 1)).astype(np.uint8)
    bar_phy = np.tile([40, 80, 55], (22, fixed[0].shape[1], 1)).astype(np.uint8)
    pad = np.full((raw[0].shape[0] + 22, 6, 3), 20, np.uint8)
    comb = [np.hstack([np.vstack([bar_sage, a]), pad, np.vstack([bar_phy, b])])
            for a, b in zip(raw, fixed)]
    OUT.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(OUT / f"{scene}.gif", comb, duration=0.06, loop=0)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=60)
    a = ap.parse_args()
    scenes = sorted(p.name for p in (ROOT / "data/sage/scenes").iterdir() if p.is_dir())
    done = 0
    for s in scenes:
        if done >= a.limit:
            break
        if (OUT / f"{s}.gif").exists():
            done += 1
            continue
        try:
            if render_scene(s):
                done += 1
                print(f"[{done}] rendered {s}")
            else:
                print(f"skip {s}: no dynamic objects")
        except Exception as e:
            print(f"skip {s}: {type(e).__name__} {str(e)[:70]}")
    print(f"done: {done} GIFs -> {OUT}")


if __name__ == "__main__":
    main()
