"""Render confirmed interpenetrations from results/interpenetration.json for visual proof.

For each confirmed pair, renders TWO images:
  1. A plain, opaque render of the scene at that location -- what a normal viewer would see.
     Tests the hypothesis that plain visual inspection doesn't reliably reveal interpenetration
     (small or internal overlaps can be invisible even though they are geometrically confirmed).
  2. An annotated proof render: the two confirmed-colliding objects in red/blue, one drawn
     semi-transparent so the hidden overlap becomes visible, everything else grey for context.

    .venv/Scripts/python scripts/render_interpenetration.py --scene <id> --pair <idx>
    .venv/Scripts/python scripts/render_interpenetration.py --top 5   # the 5 deepest overall
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
import pyrender
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm_interpenetration import sage_transform   # full XYZ Euler, SAGE's own convention

ROOT = Path(__file__).resolve().parent.parent
RESULTS = json.loads((ROOT / "results/interpenetration.json").read_text())
OUT = ROOT / "results/interpenetration_renders"


def load_layout(scene):
    return json.loads(next((ROOT / "data/sage/scenes" / scene).glob("layout_*.json")).read_text())


def world_mesh(scene_dir, o, cache):
    sid = o.get("source_id")
    path = scene_dir / "objects" / f"{sid}.ply"
    if sid not in cache:
        cache[sid] = trimesh.load(str(path), process=False)
    m = cache[sid].copy()
    m.apply_transform(sage_transform(o))
    return m


def render_scene(meshes_colors, center, radius, out_path, w=720, h=600):
    scene = pyrender.Scene(bg_color=[20, 21, 26, 255], ambient_light=[0.35, 0.35, 0.38])
    for m, color, alpha in meshes_colors:
        mat = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=[*color, alpha], alphaMode="BLEND" if alpha < 1.0 else "OPAQUE")
        pm = pyrender.Mesh.from_trimesh(m, material=mat, smooth=False)
        scene.add(pm)
    cam = pyrender.PerspectiveCamera(yfov=np.radians(45))
    dist = max(radius * 2.6, 0.5)
    eye = np.array(center) + np.array([dist * 0.8, -dist * 0.8, dist * 0.65])
    fwd = (np.array(center) - eye); fwd /= np.linalg.norm(fwd)
    up = np.array([0, 0, 1.0])
    right = np.cross(fwd, up); right /= np.linalg.norm(right)
    up2 = np.cross(right, fwd)
    camT = np.eye(4)
    camT[:3, 0], camT[:3, 1], camT[:3, 2], camT[:3, 3] = right, up2, -fwd, eye
    scene.add(cam, pose=camT)
    for off in [(dist, dist, dist * 1.5), (-dist, -dist, dist)]:
        lt = np.eye(4); lt[:3, 3] = np.array(center) + np.array(off)
        scene.add(pyrender.DirectionalLight(intensity=3.0), pose=lt)
    r = pyrender.OffscreenRenderer(w, h)
    color, _ = r.render(scene, flags=pyrender.RenderFlags.RGBA)
    r.delete()
    Image.fromarray(color).save(out_path)


def render_pair(scene, pair, idx):
    layout = load_layout(scene)
    objs = {o["id"]: o for r in layout["rooms"] for o in r["objects"]}
    scene_dir = ROOT / "data/sage/scenes" / scene
    cache = {}
    o1, o2 = objs[pair["id1"]], objs[pair["id2"]]
    m1, m2 = world_mesh(scene_dir, o1, cache), world_mesh(scene_dir, o2, cache)
    center = ((m1.bounds[0] + m1.bounds[1]) / 2 + (m2.bounds[0] + m2.bounds[1]) / 2) / 2
    radius = max(np.linalg.norm(m1.bounds[1] - m1.bounds[0]),
                 np.linalg.norm(m2.bounds[1] - m2.bounds[0])) / 2 + 0.15

    # neighbourhood context: other objects within render radius, opaque grey
    context = []
    for o in objs.values():
        if o["id"] in (pair["id1"], pair["id2"]):
            continue
        p = np.array([o["position"]["x"], o["position"]["y"], o["position"]["z"]])
        if np.linalg.norm(p - center) < radius * 2.2:
            sid = o.get("source_id")
            path = scene_dir / "objects" / f"{sid}.ply"
            if path.exists():
                context.append(world_mesh(scene_dir, o, cache))

    OUT.mkdir(parents=True, exist_ok=True)
    stem = f"{scene}_{idx:02d}_{pair['type1']}_{pair['type2']}_{pair['depth_cm']:.1f}cm"

    # 1) plain render -- what a normal viewer sees
    plain = [(m, [0.65, 0.62, 0.55], 1.0) for m in context]
    plain += [(m1, [0.62, 0.60, 0.56], 1.0), (m2, [0.62, 0.60, 0.56], 1.0)]
    render_scene(plain, center, radius, OUT / f"{stem}_PLAIN.png")

    # 2) annotated proof -- confirmed pair highlighted, one semi-transparent to reveal overlap
    proof = [(m, [0.4, 0.4, 0.45], 0.35) for m in context]
    proof += [(m1, [0.85, 0.2, 0.2], 1.0), (m2, [0.2, 0.55, 0.95], 0.55)]
    render_scene(proof, center, radius, OUT / f"{stem}_PROOF.png")
    print(f"  {stem}: depth {pair['depth_cm']} cm -> {stem}_PLAIN.png / _PROOF.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=None)
    ap.add_argument("--top", type=int, default=None, help="render the N deepest pairs overall")
    a = ap.parse_args()

    if a.top:
        rows = []
        for scene, v in RESULTS.items():
            for p in v["confirmed_interpenetrating_pairs"]:
                rows.append((p["depth_cm"], scene, p))
        rows.sort(reverse=True, key=lambda r: r[0])
        for depth, scene, p in rows[:a.top]:
            render_pair(scene, p, 0)
    elif a.scene:
        for i, p in enumerate(RESULTS[a.scene]["confirmed_interpenetrating_pairs"]):
            render_pair(a.scene, p, i)
    else:
        raise SystemExit("pass --scene <id> or --top N")


if __name__ == "__main__":
    main()
