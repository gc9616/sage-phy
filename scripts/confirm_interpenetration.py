"""Deterministic, physics-free proof of mesh-level object interpenetration in SAGE scenes.

Why not use physics (e.g. "does the object fly up when simulated")? That signal is NOT reliable
proof of interpenetration: SAGE's velocity caps alone can make loosely-placed (but NOT
interpenetrating) objects drift or fly once unpinned, and physics-engine behavior is sensitive to
solver order, timestep, and contact-resolution heuristics -- not a deterministic, repeatable test.
An object can also interpenetrate WITHOUT ever being flagged by physics, if its mass/placement
happens to keep it from visibly moving once settled.

This script instead asks the only question that can be answered with certainty: do the ACTUAL
triangle meshes of two placed objects, at their exact authored world transform (position + yaw,
straight from the layout JSON -- no simulation, no physics step), occupy overlapping volume?

Method: EVERY pair of placed objects in a scene is checked with EXACT triangle-mesh collision via
FCL (the collision library behind ROS/MoveIt), through trimesh.collision.CollisionManager -- no
bounding-box pre-filter of any kind, so there is no shortcut to question. This gives a boolean
verdict plus the exact penetration depth per pair, and the method is validated against known
synthetic cases (see the inline self-test) before being trusted on real meshes.

This is a pure geometry query on static meshes: same input -> same output, every time. No
randomness, no physics stepping, no thresholds borrowed from a settle test. (An earlier version of
this script pre-filtered candidate pairs with a world-space mesh bounding box computed from the
real vertices -- provably safe, since a mesh can never extend outside its own bounding box -- but
it was dropped so the result rests on zero shortcuts of any kind.)

    .venv/Scripts/python scripts/confirm_interpenetration.py             # all local scenes
    .venv/Scripts/python scripts/confirm_interpenetration.py --scene <id>
"""
import argparse
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent.parent
SCENES_DIR = ROOT / "data/sage/scenes"
OUT = ROOT / "results/interpenetration.json"


def sage_transform(o: dict) -> np.ndarray:
    """SAGE's own placement convention (data/sage/kits/tex_utils_local.py): full XYZ Euler,
    combined as Rz @ Ry @ Rx, then translated. A yaw-only transform is WRONG for any object with
    nonzero rotation.x/y (378/4874 objects across 47/55 scenes have this -- confirmed by checking
    the layout data directly)."""
    rot = o.get("rotation") or {}
    rx, ry, rz = (math.radians(rot.get(k, 0.0)) for k in ("x", "y", "z"))
    Rx = trimesh.transformations.rotation_matrix(rx, [1, 0, 0])
    Ry = trimesh.transformations.rotation_matrix(ry, [0, 1, 0])
    Rz = trimesh.transformations.rotation_matrix(rz, [0, 0, 1])
    R = Rz @ Ry @ Rx
    p = o["position"]
    T = trimesh.transformations.translation_matrix([p["x"], p["y"], p["z"]])
    return T @ R


def self_test():
    """Validate the exact-collision method against known synthetic ground truth before trusting
    it on real meshes. Must pass every time (deterministic) or this script refuses to run."""
    box = trimesh.creation.box(extents=[1, 1, 1])

    def check(Ta, Tb):
        cm = trimesh.collision.CollisionManager()
        cm.add_object("a", box, Ta)
        cm.add_object("b", box, Tb)
        is_col, _, data = cm.in_collision_internal(return_names=True, return_data=True)
        return is_col, max((d.depth for d in data), default=0.0)

    I = np.eye(4)
    overlap = I.copy(); overlap[0, 3] = 0.7          # known 0.3 overlap
    sep = I.copy(); sep[0, 3] = 2.0                  # known separated
    touch = I.copy(); touch[0, 3] = 1.0              # known exactly touching (boundary)

    r1a, r1b = check(I, overlap), check(I, overlap)  # run twice -> must match (determinism)
    assert r1a == r1b, "FCL collision check is non-deterministic -- aborting"
    assert r1a[0] and abs(r1a[1] - 0.3) < 1e-4, f"known-overlap case failed: {r1a}"
    assert check(I, sep)[0] is False, "known-separated case falsely flagged as colliding"
    assert check(I, touch)[0] is False, "known-touching (boundary) case falsely flagged"
    print("self-test passed: exact collision method verified against synthetic ground truth")


def scene_objects(scene_dir):
    layout = json.loads(next(scene_dir.glob("layout_*.json")).read_text())
    return [o for r in layout["rooms"] for o in r["objects"]]


def audit_scene(scene_dir, mesh_cache):
    objs = scene_objects(scene_dir)
    entries = []
    for o in objs:
        sid = o.get("source_id")
        path = scene_dir / "objects" / f"{sid}.ply"
        if not path.exists():
            continue
        if sid not in mesh_cache:
            mesh_cache[sid] = trimesh.load(str(path), process=False)
        T = sage_transform(o)
        entries.append((o["id"], o["type"], mesh_cache[sid], T))

    pairs = list(itertools.combinations(entries, 2))   # every pair, no pre-filter of any kind

    confirmed = []
    for (id1, t1, m1, T1), (id2, t2, m2, T2) in pairs:
        cm = trimesh.collision.CollisionManager()
        cm.add_object("a", m1, T1)
        cm.add_object("b", m2, T2)
        is_col, _, data = cm.in_collision_internal(return_names=True, return_data=True)
        if is_col:
            depth = max((d.depth for d in data), default=0.0)
            confirmed.append({"id1": id1, "type1": t1, "id2": id2, "type2": t2,
                              "depth_cm": round(depth * 100, 2)})
    return len(objs), len(pairs), confirmed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=None)
    a = ap.parse_args()
    self_test()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(OUT.read_text()) if OUT.exists() else {}   # resume: keep prior scenes
    if results:
        print(f"resuming: {len(results)} scene(s) already done, skipping those", flush=True)

    scenes = [SCENES_DIR / a.scene] if a.scene else sorted(p for p in SCENES_DIR.iterdir() if p.is_dir())
    mesh_cache = {}
    t0 = time.time()
    for sd in scenes:
        if sd.name in results:
            continue
        try:
            n_obj, n_pairs, confirmed = audit_scene(sd, mesh_cache)
        except Exception as e:
            print(f"  skip {sd.name}: {type(e).__name__} {str(e)[:80]}", flush=True)
            continue
        results[sd.name] = {"n_objects": n_obj, "n_pairs_checked": n_pairs,
                            "confirmed_interpenetrating_pairs": confirmed}
        OUT.write_text(json.dumps(results, indent=1))   # flush to disk after EVERY scene (resumable)
        flag = f"<<< {len(confirmed)} CONFIRMED" if confirmed else ""
        print(f"[{time.time()-t0:6.1f}s] {sd.name}: {n_obj} objs, {n_pairs} pairs checked exactly, "
              f"{len(confirmed)} exact-mesh interpenetrations {flag}", flush=True)

    scenes_with = [s for s, r in results.items() if r["confirmed_interpenetrating_pairs"]]
    print(f"\n{len(scenes_with)} / {len(results)} scenes have at least one confirmed exact-mesh "
          f"interpenetration.", flush=True)
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
