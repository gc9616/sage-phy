"""Manipulation-readiness critic for generated scenes.

SAGE certifies *static stability* under its own non-physical physics (friction 1e20, damping
10, a 0.5 m/s cap). That physics freezes everything, so the critic passes scenes whose objects
interpenetrate their supports or each other -- defects that only surface under realistic
physics. Manipulation-readiness is a stricter, physical criterion with two tiers:

  metadata tier (free, CPU):   an object has a *physics defect* if its base is embedded below
                               its support's top surface, or its bounding box overlaps another
                               manipuland. Cheap, and a proxy for the expensive signal below.
  physics tier (grounded, GPU): ground truth -- under realistic physics (plausible friction, no
                               damping, no velocity cap), a ready object stays put; an embedded
                               or overlapping one depenetrates and drifts / tilts / falls.

We report both so the cheap proxy can be *validated* against the expensive one (precision /
recall): the project's claim is that a free metadata check predicts what SAGE's expensive
physics critic should have caught.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Horizontal surfaces an object can rest ON with clearance (a good manipulation target).
OPEN_SURFACES = ("countertop", "counter", "island", "table", "dining", "desk",
                 "nightstand", "sideboard", "coffee", "bench")
# Fixtures / furniture never treated as a graspable manipuland. Plain substring match is safe for
# these -- no compounding-name collision found (verified across all 222 scenes' distinct type
# strings).
FURNITURE = ("cabinet", "fridge", "dishwasher", "oven", "stove", "sink", "trashbin", "stool",
             "chair", "chandelier", "floor", "wall", "ceiling", "door", "window", "sideboard",
             "sofa", "bed", "lamp", "rug")

# These 7 keywords are NOT safe as plain substrings: SAGE's naming convention frequently compounds
# a small manipuland with a nearby furniture surface into one type string with no separator
# ("bookdesk" = a book ON a desk, "tablet" = an electronic tablet, "shelfbook", "cupcounter",
# "wineglassisland", "bookbench", "booknightstand2" ...). Confirmed directly: 310 objects
# dataset-wide were being silently excluded from manipuland analysis as "furniture" through
# "desk" alone, with the same pattern on table/shelf/bench/island/counter/stand. A keyword match
# must ALSO clear a per-keyword size gate (max horizontal dimension) found by locating the
# natural gap between the manipuland cluster (typically <0.3m) and the real-furniture cluster in
# each keyword's actual size distribution across the dataset.
SIZE_GATED_KEYWORDS = {
    "desk": 0.50, "table": 0.46, "shelf": 0.33, "bench": 0.44,
    "island": 0.39, "counter": 0.44, "stand": 0.49,
}

EMBED_TOL = 0.01     # object base this far below support top counts as embedded (m)
OVERLAP_TOL = 0.005  # AABB interpenetration this deep counts as overlap (m)


def is_furniture(o: dict) -> bool:
    t = (o.get("type") or "").lower()
    if any(f in t for f in FURNITURE):
        return True
    d = o.get("dimensions") or {}
    max_dim = max(d.get("width", 0.0), d.get("length", 0.0))
    for kw, thresh in SIZE_GATED_KEYWORDS.items():
        if kw in t:
            return max_dim >= thresh
    return False


def _hbox(o: dict):
    """Tight horizontal AABB of the object's (w x l) footprint rotated by its yaw, + z base/top.
    SAGE places objects with position.z at the BASE. Using the real footprint (not a
    0.5*max(w,l) square) matters: the square over-counts adjacent objects as overlapping --
    verified against actual mesh bounding boxes."""
    p = o.get("position") or {}
    d = o.get("dimensions", {})
    cx, cy, zb = p.get("x", 0.0), p.get("y", 0.0), p.get("z", 0.0)
    w, l = d.get("width", 0.0), d.get("length", 0.0)
    yaw = math.radians((o.get("rotation") or {}).get("z", 0.0))
    hx = 0.5 * (abs(w * math.cos(yaw)) + abs(l * math.sin(yaw)))   # AABB of a rotated rectangle
    hy = 0.5 * (abs(w * math.sin(yaw)) + abs(l * math.cos(yaw)))
    return (np.array([cx - hx, cy - hy]), np.array([cx + hx, cy + hy]), zb, zb + d.get("height", 0.0))


def _xy_overlap(a, b, slack) -> bool:
    (alo, ahi, *_), (blo, bhi, *_) = a, b
    return bool(np.all(ahi - slack > blo) and np.all(bhi - slack > alo))


def _z_overlap(a, b, slack) -> bool:
    return a[3] - slack > b[2] and b[3] - slack > a[2]


@dataclass
class ObjectVerdict:
    id: str
    type: str
    on: str
    grasp_w: float
    embedded: bool                 # base below the support's top surface
    overlapping: bool              # AABB interpenetrates another manipuland
    on_open_surface: bool
    # physics-tier ground truth (filled by grounded_settle); None until measured
    drift_m: float | None = None
    tilt_deg: float | None = None

    @property
    def metadata_ready(self) -> bool:
        """Cheap prediction: no physics defect."""
        return not (self.embedded or self.overlapping)

    def physics_ready(self, max_drift: float = 0.02, max_tilt: float = 10.0) -> bool | None:
        """Ground truth: stayed put under grounded physics. None if not measured."""
        if self.drift_m is None:
            return None
        return self.drift_m <= max_drift and (self.tilt_deg or 0.0) <= max_tilt

    def reasons(self) -> list[str]:
        r = []
        if self.embedded:
            r.append("embedded-in-support")
        if self.overlapping:
            r.append("overlaps-another-object")
        return r


def scene_verdicts(layout: dict, graspable_max: float = 0.10) -> list[ObjectVerdict]:
    """Metadata-tier verdict for every manipuland in a layout."""
    manip = []
    for room in layout.get("rooms", []):
        byid = {o["id"]: o for o in room.get("objects", [])}
        for o in room.get("objects", []):
            if is_furniture(o):
                continue
            parent = byid.get(o.get("place_id", ""))
            ptype = parent["type"] if parent else (o.get("place_id") or "floor")
            box = _hbox(o)
            embedded = bool(parent) and box[2] < _hbox(parent)[3] - EMBED_TOL
            d = o.get("dimensions", {})
            manip.append([o, ptype, box, embedded, min(d.get("width", 9), d.get("length", 9))])
    out = []
    for o, ptype, box, embedded, gw in manip:
        overlapping = any(oo[0]["id"] != o["id"] and _xy_overlap(box, oo[2], OVERLAP_TOL)
                          and _z_overlap(box, oo[2], OVERLAP_TOL) for oo in manip)
        out.append(ObjectVerdict(
            id=o["id"], type=o["type"], on=ptype, grasp_w=round(gw, 3),
            embedded=embedded, overlapping=overlapping,
            on_open_surface=any(s in ptype.lower() for s in OPEN_SURFACES)))
    return out


def unstable_ids(verdicts: list[ObjectVerdict]) -> list[str]:
    """Ids of objects that failed the grounded-physics tier (slid or tilted). Needs
    grounded_settle to have run first."""
    return [v.id for v in verdicts if v.physics_ready() is False]


def cull_unstable(layout: dict, ids) -> dict:
    """The critic's action: return a layout copy with the given objects removed. We don't delete
    the scene or move anything (moving crammed objects just creates new collisions); we discard
    the objects that slide/tilt under grounded physics -- they are hazards for a robot and
    corrupt training. The remaining objects are all grounded-physics-stable."""
    import copy
    ids = set(ids)
    L = copy.deepcopy(layout)
    for room in L.get("rooms", []):
        room["objects"] = [o for o in room.get("objects", []) if o["id"] not in ids]
    return L


def scene_summary(verdicts: list[ObjectVerdict]) -> dict:
    """Aggregate a scene's metadata verdicts."""
    n = len(verdicts)
    ready = sum(v.metadata_ready for v in verdicts)
    return {
        "n_manipulands": n,
        "n_metadata_ready": ready,
        "n_embedded": sum(v.embedded for v in verdicts),
        "n_overlapping": sum(v.overlapping for v in verdicts),
        "metadata_ready_frac": (ready / n) if n else None,
        # targets usable for a clean push/lift: ready + graspable + on an open surface
        "n_usable_targets": sum(v.metadata_ready and v.on_open_surface and v.grasp_w <= 0.10
                                for v in verdicts),
    }


# ---------------------------------------------------------------- physics tier (ground truth)
def _usd_centroid_and_up(stage, prim_path: str):
    """Geometry centroid (world) and the object's up-axis (world), read straight from USD --
    robust and stateless. Measure this way, not via the tensor view: the backend's _pose()
    re-derives a body->centroid offset on each call, which drifts between before/after and
    inflates the measured motion (verified against this against a side-by-side render)."""
    from pxr import Usd, UsdGeom
    prim = stage.GetPrimAtPath(prim_path)
    pts = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
    m = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    world = pts @ m[:3, :3] + m[3, :3]
    centroid = 0.5 * (world.min(axis=0) + world.max(axis=0))
    up = m[2, :3] / (np.linalg.norm(m[2, :3]) or 1.0)   # local +z mapped to world
    return centroid, up


def grounded_settle(backend, layout_path: str, verdicts: list[ObjectVerdict],
                    seconds: float = 1.0) -> list[ObjectVerdict]:
    """Ground-truth manipulation-readiness: load the scene, strip SAGE's pinning (plausible
    friction, no damping, no velocity cap), let it settle, and record how far each object's
    geometry centroid drifts and how far it tilts -- all measured from USD, not the tensor view
    (see _usd_centroid_and_up). Fills drift_m / tilt_deg on each verdict."""
    import math

    backend.load_scene(layout_path)
    stage = backend.stage
    from pxr import UsdPhysics, PhysxSchema

    backend.sim.stop()
    for prim in stage.Traverse():      # strip SAGE's non-physical pinning -> realistic physics
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            rb.CreateLinearDampingAttr(0.0)
            rb.CreateAngularDampingAttr(0.0)
            rb.CreateMaxLinearVelocityAttr(1e8)
            rb.CreateMaxAngularVelocityAttr(1e8)
        if prim.HasAPI(UsdPhysics.MaterialAPI):
            m = UsdPhysics.MaterialAPI(prim)
            m.GetStaticFrictionAttr().Set(0.5)
            m.GetDynamicFrictionAttr().Set(0.5)
    backend.sim.play()
    backend.sim.step(render=False)     # initialise physics

    before = {v.id: _usd_centroid_and_up(stage, f"/World/{v.id}") for v in verdicts}
    for _ in range(int(seconds / backend.dt)):
        backend.sim.step(render=False)

    for v in verdicts:
        c1, up1 = _usd_centroid_and_up(stage, f"/World/{v.id}")
        c0, up0 = before[v.id]
        v.drift_m = float(np.linalg.norm(c1 - c0))
        v.tilt_deg = math.degrees(math.acos(float(np.clip(up1 @ up0, -1, 1))))
    return verdicts
