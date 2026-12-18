"""Render a confirmed interpenetrating pair in Isaac Sim, camera aimed from Isaac's OWN
world-space readback of the two prims (not a layout-JSON guess) -- so the framing is always
correct regardless of any per-room/global offset the SAGE loader applies.

    OMNI_KIT_ACCEPT_EULA=YES .venv/Scripts/python scripts/render_interp_isaac.py \
        --layout data/sage/scenes/<s>/layout_<id>.json --id1 <prim_id> --id2 <prim_id> --out <name>
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sage_phy.backends.isaac import IsaacBackend
from sage_phy.config import load_config
from render import add_lighting_and_camera, highlight_red, Capturer   # reuse proven helpers


def tight_world_bounds(stage, prim_path):
    from pxr import Usd, UsdGeom
    prim = stage.GetPrimAtPath(prim_path)
    pts = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
    m = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    w = pts @ m[:3, :3] + m[3, :3]
    return w.min(axis=0), w.max(axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True)
    ap.add_argument("--id1", required=True)
    ap.add_argument("--id2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=8)
    a = ap.parse_args()

    be = IsaacBackend(load_config())
    be.load_scene(a.layout)

    lo1, hi1 = tight_world_bounds(be.stage, f"/World/{a.id1}")
    lo2, hi2 = tight_world_bounds(be.stage, f"/World/{a.id2}")
    lo, hi = np.minimum(lo1, lo2), np.maximum(hi1, hi2)
    center = (lo + hi) / 2
    radius = float(np.linalg.norm(hi - lo)) / 2 + 0.05
    dist = max(radius * 3.0, 0.4)
    eye = center + np.array([dist * 0.75, -dist * 0.75, dist * 0.6])
    print(f"readback center={center} radius={radius:.3f} eye={eye}")

    cam_path = add_lighting_and_camera(be.stage, tuple(eye), tuple(center))
    be.sim.stop()
    highlight_red(be.stage, [f"/World/{a.id1}", f"/World/{a.id2}"])
    be.sim.play()
    cap = Capturer(be, cam_path)
    be.sim.reset()
    for i in range(a.frames * 2):
        be.sim.step(render=True)
        if i % 2 == 0:
            cap.grab()
    cap.save(a.out)
    be.close()


if __name__ == "__main__":
    main()
