"""Render PLAIN (no tint) and HIGHLIGHTED (confirmed pair in red) stills for several confirmed
interpenetrating pairs, in ONE Isaac Sim session (load_scene is called again per job, avoiding a
full re-boot per example). Camera is placed on the line from the room's center through the pair's
midpoint, pulled back toward the center -- guarantees the eye stays on the room-interior side of
any wall the pair sits against (the issue that broke the first attempt at this).

    OMNI_KIT_ACCEPT_EULA=YES .venv/Scripts/python scripts/render_interp_batch.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sage_phy.backends.isaac import IsaacBackend
from sage_phy.config import load_config
from render import add_lighting_and_camera, highlight_red

ROOT = Path(__file__).resolve().parent.parent
RESULTS = json.loads((ROOT / "results/interpenetration.json").read_text())
OUT = ROOT / "results/isaac"

JOBS = [  # (scene, type1, type2, depth_cm) -- just enough to find the exact confirmed pair
    ("20251213_205224_layout_fc816c91", "candleholdersideboard", "shelf", 10.0),
    ("20251214_012458_layout_37228db6", "counter", "board", 3.12),
    ("20251213_164001_layout_c5b9f636", "vase1", "shelf", 1.74),
    ("20251213_230912_layout_118646b9", "bench", "pillowbench2", 1.23),
]


def find_pair_and_room(scene, t1, t2, depth):
    layout = json.loads(next((ROOT / "data/sage/scenes" / scene).glob("layout_*.json")).read_text())
    pair = next(p for p in RESULTS[scene]["confirmed_interpenetrating_pairs"]
                if abs(p["depth_cm"] - depth) < 0.01 and p["type1"] == t1 and p["type2"] == t2)
    for r in layout["rooms"]:
        ids = {o["id"] for o in r["objects"]}
        if pair["id1"] in ids and pair["id2"] in ids:
            objs = {o["id"]: o for o in r["objects"]}
            return pair, r, objs[pair["id1"]], objs[pair["id2"]]
    raise ValueError("pair objects not in the same room")


def camera_for(room, o1, o2):
    cx = room["position"]["x"] + room["dimensions"]["width"] / 2
    cy = room["position"]["y"] + room["dimensions"]["length"] / 2
    tx = (o1["position"]["x"] + o2["position"]["x"]) / 2
    ty = (o1["position"]["y"] + o2["position"]["y"]) / 2
    tz = (o1["position"]["z"] + o2["position"]["z"]) / 2
    d = np.array([tx - cx, ty - cy]); dist = float(np.linalg.norm(d)); u = d / max(dist, 1e-6)
    setback = min(1.3, dist * 0.6)
    ex, ey = np.array([cx, cy]) + u * (dist - setback)
    ez = max(1.0, min(2.3, tz + 0.65))
    return (float(ex), float(ey), ez), (tx, ty, tz)


def snap_still(be, cam_path, warmup=18):
    from isaacsim.sensors.camera import Camera
    cam = Camera(prim_path=cam_path, resolution=(960, 540))
    cam.initialize()
    frame = None
    for _ in range(warmup):
        be.sim.step(render=True)
        cam.get_current_frame()
        be.app.update()
        r = cam.get_rgba()
        if r is not None and getattr(r, "size", 0):
            frame = np.asarray(r)[..., :3].astype(np.uint8)
    return frame


def main():
    import imageio.v2 as imageio
    cfg = load_config()
    be = IsaacBackend(cfg)
    for scene, t1, t2, depth in JOBS:
        pair, room, o1, o2 = find_pair_and_room(scene, t1, t2, depth)
        eye, target = camera_for(room, o1, o2)
        layout_path = f"data/sage/scenes/{scene}/layout_{scene.split('_')[-1]}.json"
        be.load_scene(layout_path, fresh=True)
        cam_path = add_lighting_and_camera(be.stage, eye, target)
        be.sim.stop(); be.sim.play()

        stem = f"interp_{scene}_{t1}_{t2}_{depth:.1f}cm"
        plain = snap_still(be, cam_path)
        imageio.imwrite(OUT / f"{stem}_PLAIN.png", plain)
        print(f"wrote {stem}_PLAIN.png")

        be.sim.stop()
        highlight_red(be.stage, [f"/World/{pair['id1']}", f"/World/{pair['id2']}"])
        be.sim.play()
        hi = snap_still(be, cam_path)
        imageio.imwrite(OUT / f"{stem}_HIGHLIGHT.png", hi)
        print(f"wrote {stem}_HIGHLIGHT.png  (confirmed depth {pair['depth_cm']} cm)")
    be.close()


if __name__ == "__main__":
    main()
