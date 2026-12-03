"""Export a SAGE scene to a compact .glb for the browser viewer, colour-coded by the critic's
verdict so that exploring the scene shows the critic's decisions:

  grey  = furniture / fixtures         green = stable manipulands (usable)
  red   = objects the critic culls (slide / tilt under real physics)

SAGE's per-object .ply meshes are baked at world positions; they carry only a flat grey colour
(real appearance is in separate textures), so we overwrite vertex colours by role. --cull drops
objects (the 'after' scene); --highlight colours them red (the 'before' scene).

    python scripts/export_glb.py --scene <s> --highlight <source_id ...> --out before
    python scripts/export_glb.py --scene <s> --cull <source_id ...> --out after
"""
import argparse
import glob
import math
import json
from pathlib import Path

import numpy as np
import trimesh

from sage_phy import critic

ROOT = Path(__file__).resolve().parent.parent
GREY = [150, 152, 160, 255]
GREEN = [90, 200, 120, 255]
RED = [230, 70, 70, 255]

# a tabletop manipuland for colouring: small graspable object resting on an open surface. Stricter
# than critic.is_furniture (which only screens fixtures), so big appliances/decor stay grey.
GRASP_MAX = 0.12   # m, grasp-axis
OPEN = ("countertop", "counter", "island", "table", "dining", "desk", "sideboard", "bench")


def is_manipuland(o: dict, by_sid: dict) -> bool:
    if critic.is_furniture(o.get("type", "")):
        return False
    if o.get("place_id") in ("wall", "ceiling"):   # wall art / clocks / sconces are fixtures, grey
        return False
    d = o.get("dimensions", {})
    gw = min(d.get("width", 9), d.get("length", 9))
    parent = by_sid.get(o.get("place_id"))  # place_id is an object id, not source_id
    return gw <= GRASP_MAX


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--max-faces", type=int, default=1000)
    ap.add_argument("--cull", nargs="*", default=[], help="source_ids to drop")
    ap.add_argument("--highlight", nargs="*", default=[], help="source_ids to colour red")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    scene_dir = ROOT / "data/sage/scenes" / a.scene
    layout = json.loads(next(scene_dir.glob("layout_*.json")).read_text())
    objects = [o for r in layout["rooms"] for o in r["objects"]]
    by_sid = {}
    for o in objects:
        by_sid.setdefault(o.get("source_id"), o)
    cull, hi = set(a.cull), set(a.highlight)

    # The .ply meshes are ORIGIN-LOCAL (base at z=0, centred on x=y=0); the real placement is in
    # layout.json. We must apply each object's position + yaw, like SAGE's loader does -- otherwise
    # every mesh piles at the origin. Iterate over layout OBJECTS (not ply files) so duplicated
    # meshes (several objects sharing one source_id) get placed at each of their positions.
    cache = {}  # source_id -> decimated base mesh

    def base_mesh(sid, path):
        if sid not in cache:
            m = trimesh.load(path, process=False)
            if len(m.faces) > a.max_faces:
                try:
                    m = m.simplify_quadric_decimation(face_count=a.max_faces)
                except Exception:
                    pass
            cache[sid] = m
        return cache[sid].copy()

    sc = trimesh.Scene()
    kept = dropped = 0
    for o in objects:
        sid = o.get("source_id")
        path = scene_dir / "objects" / f"{sid}.ply"
        if sid in cull:
            dropped += 1
            continue
        if not path.exists():
            continue
        m = base_mesh(sid, str(path))
        # place: yaw about z, then translate to the layout position (position.z = base height)
        yaw = math.radians((o.get("rotation") or {}).get("z", 0.0))
        T = trimesh.transformations.rotation_matrix(yaw, [0, 0, 1])
        p = o.get("position", {})
        # +3mm z nudge for manipulands so they don't z-fight / visually sink into tabletops
        # (positions are correct; this is purely to avoid coincident faces in the static render)
        zlift = 0.003 if is_manipuland(o, by_sid) else 0.0
        T[:3, 3] = [p.get("x", 0.0), p.get("y", 0.0), p.get("z", 0.0) + zlift]
        m.apply_transform(T)
        color = RED if sid in hi else (GREEN if is_manipuland(o, by_sid) else GREY)
        m.visual = trimesh.visual.ColorVisuals(
            m, vertex_colors=np.tile(color, (len(m.vertices), 1)))
        sc.add_geometry(m)
        kept += 1

    # a floor plane to ground the view (SAGE generates walls/floor procedurally, not as plys)
    if sc.geometry:
        b = np.array([g.bounds for g in sc.geometry.values()])
        lo, hi = b[:, 0, :].min(axis=0), b[:, 1, :].max(axis=0)
        cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
        sx, sy = (hi[0] - lo[0]) * 1.15 + 0.3, (hi[1] - lo[1]) * 1.15 + 0.3
        floor = trimesh.creation.box(extents=[sx, sy, 0.02])
        floor.apply_translation([cx, cy, -0.01])
        floor.visual = trimesh.visual.ColorVisuals(
            floor, vertex_colors=np.tile([55, 57, 66, 255], (len(floor.vertices), 1)))
        sc.add_geometry(floor)

    out_dir = ROOT / "results/web"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = a.out or a.scene
    data = sc.export(file_type="glb")
    (out_dir / f"{name}.glb").write_bytes(data)
    print(f"{a.scene}: kept {kept}, dropped {dropped} -> results/web/{name}.glb ({len(data)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
