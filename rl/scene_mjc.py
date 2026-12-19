"""Reconstruct a real SAGE scene in MuJoCo from its layout JSON, to test training IN the scene.

Each SAGE object becomes a box at its world position (dims + mass from the layout). Furniture is
static (support surfaces); small graspable objects are dynamic rigid bodies. Two knobs let us
compare SAGE-as-shipped vs our fix:

  physics = "sage"     : per-step angular + linear velocity caps (0.5) and heavy damping, exactly
                         what SAGE's loader bakes onto every object.
            "grounded" : caps lifted, light damping (our grounding fix).
  cull    = list of object ids to DROP (our critic's cull; the hazards that interpenetrate/slide).

This is a reconstruction (boxes, not meshes) using the real layout positions + SAGE's real
params, cross-validated against Isaac. It lets us (a) reproduce the training blocker and (b) show
the fix enables learning -- fast enough for RL + video, which Isaac is not.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

FURNITURE = ("cabinet", "fridge", "refrigerator", "dishwasher", "oven", "stove", "sink",
             "trashbin", "stool", "chair", "booth", "chandelier", "floor", "wall", "ceiling",
             "door", "window", "sideboard", "sofa", "bed", "lamp", "rug", "jukebox", "fountain",
             "plant", "lightfixture", "menuboard", "sign", "neonsign", "poster", "walldecor",
             "condimentholder")

# NOT safe as plain substrings -- see sage_phy/critic.py's SIZE_GATED_KEYWORDS for the full
# story: SAGE compounds small-manipuland + furniture-surface names with no separator
# ("bookdesk", "tablet", "shelfbook", "cupcounter", "wineglassisland", "bookbench",
# "booknightstand2" ...). A keyword match must also clear a per-keyword size gate.
SIZE_GATED_KEYWORDS = {
    "desk": 0.50, "table": 0.46, "shelf": 0.33, "bench": 0.44,
    "island": 0.39, "counter": 0.44, "stand": 0.49,
}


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


# SAGE places wall/ceiling-mounted items (paintings, artwork, clocks, mirrors, sconces, tapestries)
# with place_id "wall"/"ceiling". In the real scene they are fixed to the wall; our box
# reconstruction has no wall joint, so if left dynamic they fall under gravity and get miscounted as
# "unstable". They are static fixtures -- treat them as such (they are ~20% of all objects).
WALL_MOUNTS = ("wall", "ceiling")


def is_static(o: dict) -> bool:
    """A scene object that should NOT be a free rigid body: furniture/fixtures, or anything mounted
    on a wall or ceiling (place_id)."""
    return is_furniture(o) or o.get("place_id") in WALL_MOUNTS


def yaw_quat(deg):
    a = math.radians(deg) / 2
    return f"{math.cos(a)} 0 0 {math.sin(a)}"


def _axis_quat(a, axis):
    c, s = math.cos(a / 2), math.sin(a / 2)
    return (c, s * axis[0], s * axis[1], s * axis[2])


def _qmul(q1, q2):
    w1, x1, y1, z1 = q1; w2, x2, y2, z2 = q2
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def sage_quat(o: dict) -> str:
    """SAGE's full XYZ-Euler orientation (data/sage/kits/tex_utils_local.py: R = Rz @ Ry @ Rx),
    as a MuJoCo "w x y z" quaternion. yaw_quat (z-only) silently dropped x/y tilt -- wrong for the
    ~8% of objects with real roll/pitch (confirmed: 378/4874 objects, 47/55 scenes). Verified exact
    (<1e-15 matrix error) against trimesh's rotation_matrix composition, the convention the
    interpenetration audit and Isaac's own renderer both agree on."""
    rot = o.get("rotation") or {}
    rx, ry, rz = (math.radians(rot.get(k, 0.0)) for k in ("x", "y", "z"))
    qx, qy, qz = _axis_quat(rx, (1, 0, 0)), _axis_quat(ry, (0, 1, 0)), _axis_quat(rz, (0, 0, 1))
    w, x, y, z = _qmul(qz, _qmul(qy, qx))
    return f"{w} {x} {y} {z}"


def build_xml(layout: dict, physics: str, cull=(), dynamic_only=False,
              box_scale: float = 0.9) -> tuple[str, list]:
    """Return (mjcf_xml, dynamic_ids). dynamic_ids lists the manipuland body names in order.
    box_scale<1 shrinks collision boxes so adjacency isn't counted as interpenetration (boxes
    over-estimate the real mesh footprint)."""
    cull = set(cull)
    objs = [o for r in layout["rooms"] for o in r["objects"]]
    damp = 0.08 if physics == "grounded" else 8.0
    static, dynamic, dyn_ids = [], [], []
    for o in objs:
        if o["id"] in cull:
            continue
        d = o["dimensions"]
        s = box_scale
        hx, hy, hz = d["width"] / 2 * s, d["length"] / 2 * s, d["height"] / 2 * s
        p = o["position"]
        # body at SAGE's exact position with the FULL orientation; the box's half-height offset
        # is applied in the body's LOCAL frame (geom pos), so it rotates correctly too -- putting
        # the offset in world z (old code) was only right for pure yaw.
        q = sage_quat(o)
        size = f"{max(hx,0.01)} {max(hy,0.01)} {max(hz,0.01)}"
        if is_static(o):
            if dynamic_only:
                continue
            static.append(
                f'<body pos="{p["x"]} {p["y"]} {p["z"]}" quat="{q}">'
                f'<geom type="box" pos="0 0 {hz}" size="{size}" rgba="0.45 0.46 0.52 1"/></body>')
        else:
            mass = max(o.get("mass", 0.2), 0.02)
            dyn_ids.append(o["id"])
            dynamic.append(
                f'<body name="{o["id"]}" pos="{p["x"]} {p["y"]} {p["z"]}" quat="{q}">'
                f'<freejoint/><geom type="box" pos="0 0 {hz}" size="{size}" mass="{mass}" '
                f'rgba="0.35 0.7 0.5 1"/></body>')
    xml = f"""
<mujoco>
  <option timestep="0.004" gravity="0 0 -9.81"/>
  <visual><global offwidth="640" offheight="480"/></visual>
  <worldbody>
    <geom type="plane" size="8 8 0.1" rgba="0.2 0.21 0.25 1"/>
    <light pos="3 3 4" dir="-1 -1 -1.5"/><light pos="-2 1 4" dir="1 -0.5 -1.5"/>
    {''.join(static)}
    {''.join(dynamic)}
  </worldbody>
</mujoco>"""
    return xml, dyn_ids


def load_scene(scene: str, physics: str, cull=(), dynamic_only=False):
    layout = json.loads(next((ROOT / "data/sage/scenes" / scene).glob("layout_*.json")).read_text())
    xml, dyn = build_xml(layout, physics, cull, dynamic_only)
    model = mujoco.MjModel.from_xml_string(xml)
    return model, mujoco.MjData(model), dyn


def auto_cull(scene: str, drift_cm: float = 15.0, max_iters: int = 6):
    """Our critic's action, in MuJoCo: settle under real physics, cull any object that drifts past
    the threshold, repeat until the scene is stable. Returns (cull_ids, history)."""
    layout = json.loads(next((ROOT / "data/sage/scenes" / scene).glob("layout_*.json")).read_text())
    cull, history = [], []
    for _ in range(max_iters):
        xml, dyn = build_xml(layout, "grounded", cull=cull)
        m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        bid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in dyn]
        p0 = np.array([d.xpos[b].copy() for b in bid])
        for _ in range(int(1.5 / m.opt.timestep)):
            mujoco.mj_step(m, d)
        drift = np.linalg.norm(np.array([d.xpos[b] for b in bid]) - p0, axis=1) * 100
        history.append({"n_dynamic": len(dyn), "max_drift_cm": round(float(drift.max()), 1),
                        "n_unstable": int((drift > drift_cm).sum())})
        bad = [dyn[i] for i in np.where(drift > drift_cm)[0]]
        if not bad:
            break
        cull += bad
    return cull, history


def apply_sage_caps(data, model, ang_cap=0.5, lin_cap=0.5, damp=8.0):
    """SAGE's per-step velocity caps + damping on every free body (call each sim step)."""
    dt = model.opt.timestep
    nv = data.qvel.shape[0]
    for i in range(0, nv - 5, 6):     # each freejoint contributes 6 dofs [v(3), w(3)]
        v = data.qvel[i:i+3]; vm = np.linalg.norm(v)
        if vm > lin_cap:
            data.qvel[i:i+3] = v * (lin_cap / vm)
        w = data.qvel[i+3:i+6]; wm = np.linalg.norm(w)
        if wm > ang_cap:
            data.qvel[i+3:i+6] = w * (ang_cap / wm)
        data.qvel[i:i+6] *= max(0.0, 1.0 - damp * dt)
