"""Confirm or deny the critic's object-object 'overlap' against ACTUAL mesh geometry.

The critic uses a conservative square box (0.5*max(w,l) in both axes), which over-counts
adjacency as overlap. Here we read each manipuland's TIGHT world AABB from its real mesh
vertices and measure the true interpenetration depth between every pair, so we can say whether
objects actually sit inside one another or merely near one another."""
import itertools

import numpy as np

from sage_phy.backends.isaac import IsaacBackend
from sage_phy import critic
from sage_phy.config import load_config
import json

LAYOUT = "data/sage/scenes/20251213_033758_layout_cf6c1dfd/layout_cf6c1dfd.json"

be = IsaacBackend(load_config())
be.load_scene(LAYOUT)
from pxr import Usd, UsdGeom

L = json.load(open(LAYOUT))
ids = [o["id"] for r in L["rooms"] for o in r["objects"] if not critic.is_furniture(o["type"])]
types = {o["id"]: o["type"] for r in L["rooms"] for o in r["objects"]}


def tight_aabb(prim_path):
    prim = be.stage.GetPrimAtPath(prim_path)
    pts = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
    m = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    w = pts @ m[:3, :3] + m[3, :3]
    return w.min(axis=0), w.max(axis=0)

boxes = {i: tight_aabb(f"/World/{i}") for i in ids}


def penetration(a, b):
    """Per-axis overlap of two AABBs; min over axes = interpenetration depth (negative = gap)."""
    (alo, ahi), (blo, bhi) = a, b
    ov = np.minimum(ahi, bhi) - np.maximum(alo, blo)   # >0 on an axis = they overlap there
    return float(ov.min())                              # all axes must overlap to interpenetrate

# critic's conservative count
v = critic.scene_verdicts(L)
conservative = sum(x.overlapping for x in v)

real = []
for i, j in itertools.combinations(ids, 2):
    p = penetration(boxes[i], boxes[j])
    if p > 0:   # tight AABBs actually interpenetrate
        real.append((types[i], types[j], p * 100))

print(f"critic conservative-box overlaps flagged: {conservative} objects")
print(f"TIGHT mesh-AABB interpenetrating pairs: {len(real)}")
for t1, t2, depth in sorted(real, key=lambda x: -x[2]):
    print(f"   {t1:14s} <-> {t2:14s}  interpenetration depth {depth:.1f} cm")
if not real:
    print("   (no pair's real mesh boxes interpenetrate -- the flagged overlaps are adjacency)")
be.close()
