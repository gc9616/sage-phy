"""Cheap, fast pre-check: for a batch of candidate (scene, object type) pairs, build the full
scene with the arm added (same logic as arm_stack_full_scene.py), run ONLY the settle phase (no
grasp attempt -- that's slow and only worth doing on candidates that are actually stable), and
report whether the table/furniture collapsed or the target pair fell/moved far from where it was
placed. Lets us screen many candidates quickly before spending time on the full render+grasp test.

    .venv-rl/Scripts/python rl/check_scene_stability.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_mjc import is_static, sage_quat, auto_cull

ROOT = Path(__file__).resolve().parent.parent
FRANKA_DIR = Path(__file__).resolve().parent / "franka"
ARM_REACH_Z = 0.12

CANDIDATES = [
    ("20251213_203451_layout_b431ac98", "jar2"),
    ("20251214_002134_layout_e1d927fa", "spicejar"),
    ("20251213_101034_layout_0c657c62", "pillbottle"),
    ("20251213_101034_layout_0c657c62", "pillbottle2"),
    ("20251213_224146_layout_ede0171d", "saltshaker"),
    ("20251213_204605_layout_6893f470", "metalcan"),
]


def find_pair(objs, prefer_type):
    matches = [o for o in objs if o["type"] == prefer_type]
    best_pair, best_d = None, None
    for i, a in enumerate(matches):
        for b in matches[i + 1:]:
            dx = a["position"]["x"] - b["position"]["x"]
            dy = a["position"]["y"] - b["position"]["y"]
            dist = (dx * dx + dy * dy) ** 0.5
            if best_d is None or dist < best_d:
                best_d, best_pair = dist, (a, b)
    return best_pair, best_d


def build(objs, cull_ids, bottom, top, shift, centroid, declutter_r, table_id, config):
    cull_ids = set(cull_ids)
    bodies = []
    bottom_id, top_id = bottom["id"], top["id"]
    for o in objs:
        if config == "fixed" and o["id"] in cull_ids and o["id"] not in (bottom_id, top_id):
            continue
        is_target = o["id"] in (bottom_id, top_id)
        if not is_target and o["id"] != table_id:
            dx = o["position"]["x"] - centroid[0]
            dy = o["position"]["y"] - centroid[1]
            if (dx * dx + dy * dy) ** 0.5 < declutter_r:
                continue
        d = o["dimensions"]
        hx, hy, hz = d["width"] / 2 * 0.9, d["length"] / 2 * 0.9, d["height"] / 2
        p = o["position"]
        x, y, z = p["x"] + shift[0], p["y"] + shift[1], p["z"] + shift[2]
        q = sage_quat(o)
        size = f"{max(hx,0.01)} {max(hy,0.01)} {max(hz,0.01)}"
        rgba = "0.3 0.68 0.46 1" if is_target else "0.62 0.58 0.52 1"
        if is_static(o):
            bodies.append(f'<body pos="{x} {y} {z}" quat="{q}">'
                          f'<geom type="box" pos="0 0 {hz}" size="{size}" rgba="{rgba}" '
                          f'contype="1" conaffinity="3"/></body>')
        else:
            mass = max(o.get("mass", 0.2), 0.05)
            bodies.append(f'<body name="{o["id"]}" pos="{x} {y} {z}" quat="{q}"><freejoint/>'
                          f'<geom type="box" pos="0 0 {hz}" size="{size}" mass="{mass}" '
                          f'friction="1 0.02 0.001" rgba="{rgba}"/></body>')
    xml = f"""
<mujoco model="stability_check">
  <include file="panda.xml"/>
  <worldbody>
    <geom type="plane" size="8 8 0.1"/>
    <light pos="3 3 4" dir="-1 -1 -1.5"/>
    {''.join(bodies)}
  </worldbody>
</mujoco>"""
    return xml


def check(scene, prefer_type):
    layout = json.loads(next((ROOT / "data/sage/scenes" / scene).glob("layout_*.json")).read_text())
    objs = [o for r in layout["rooms"] for o in r["objects"]]
    pair, dist = find_pair(objs, prefer_type)
    if pair is None:
        return f"{prefer_type:15s} {scene}: no pair found"
    bottom, top = pair
    if abs(bottom["position"]["z"] - top["position"]["z"]) > 0.1:
        return f"{prefer_type:15s} {scene}: pair on different surfaces (z diff too big), skip"
    real_xy = np.array([(bottom["position"]["x"] + top["position"]["x"]) / 2,
                         (bottom["position"]["y"] + top["position"]["y"]) / 2])
    real_z = (bottom["position"]["z"] + top["position"]["z"]) / 2
    target_xy = np.array([0.52, 0.0])
    shift = np.array([target_xy[0] - real_xy[0], target_xy[1] - real_xy[1], ARM_REACH_Z - real_z])
    tables = [o for o in objs if o.get("type") == "table"]
    table_id = min(tables, key=lambda o: (o["position"]["x"] - real_xy[0]) ** 2 +
                   (o["position"]["y"] - real_xy[1]) ** 2)["id"] if tables else None
    cull_ids, _ = auto_cull(scene)

    results = []
    for config in ["raw", "fixed"]:
        xml = build(objs, cull_ids, bottom, top, shift, real_xy, 0.8, table_id, config)
        (FRANKA_DIR / "_stability_tmp.xml").write_text(xml)
        m = mujoco.MjModel.from_xml_path(str(FRANKA_DIR / "_stability_tmp.xml"))
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
        blk0 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bottom["id"])
        blk1 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, top["id"])
        p0_start = d.xpos[blk0].copy()
        for k in range(70):
            d.ctrl[7] = 255
            mujoco.mj_step(m, d)
        p0_end = d.xpos[blk0].copy()
        z_drop = p0_start[2] - p0_end[2]
        xy_drift = np.linalg.norm(p0_start[:2] - p0_end[:2])
        has_nan = not np.all(np.isfinite(d.qpos))
        results.append((config, round(z_drop, 3), round(xy_drift, 3), has_nan,
                        round(float(p0_end[2]), 3)))
    verdict = "OK" if all(not r[3] and r[1] < 0.03 and r[2] < 0.03 for r in results) else "UNSTABLE"
    return (f"{prefer_type:15s} {scene}  dist={dist:.2f}  table={table_id or 'NONE':30s}  "
            f"{verdict:8s}  {results}")


if __name__ == "__main__":
    for scene, t in CANDIDATES:
        try:
            print(check(scene, t), flush=True)
        except Exception as e:
            print(f"{t:15s} {scene}: ERROR {e}", flush=True)
