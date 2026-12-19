"""Regenerate ALL hard numbers backing the report into structured data files under
results/report_data/. Reproducible: every table/stat in docs/findings_summary.md traces to a row
here. Run with no args for everything, or pass a section name (audit|explosion|manip|physics).

    .venv-rl/Scripts/python scripts/collect_report_data.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "report_data"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rl"))


def _w_csv(name, rows, header):
    with open(OUT / name, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header)
        for r in rows:
            w.writerow(r)
    print(f"  wrote {name} ({len(rows)} rows)", flush=True)


def _w_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=1))
    print(f"  wrote {name}", flush=True)


# ---------------------------------------------------------------- 1. dataset audit (222 scenes)
def audit():
    import statistics as st
    from sage_phy import critic
    rows = []
    tot = dict(obj=0, ov=0, emb=0, usable=0)
    for d in sorted((ROOT / "data/sage/scenes").iterdir()):
        lf = list(d.glob("layout_*.json"))
        if not lf:
            continue
        layout = json.loads(lf[0].read_text())
        rooms = ";".join(sorted({r.get("room_type", "?") for r in layout.get("rooms", [])}))
        v = critic.scene_verdicts(layout)
        s = critic.scene_summary(v)
        rows.append([d.name, rooms, s["n_manipulands"], s["n_overlapping"], s["n_embedded"],
                     s["n_usable_targets"],
                     round(s["n_overlapping"] / s["n_manipulands"], 4) if s["n_manipulands"] else 0,
                     round(s["n_embedded"] / s["n_manipulands"], 4) if s["n_manipulands"] else 0])
        tot["obj"] += s["n_manipulands"]; tot["ov"] += s["n_overlapping"]
        tot["emb"] += s["n_embedded"]; tot["usable"] += s["n_usable_targets"]
    _w_csv("audit_per_scene.csv", rows,
           ["scene", "room_types", "n_manipulands", "n_overlapping", "n_embedded",
            "n_usable_targets", "frac_overlapping", "frac_embedded"])
    n = len(rows)
    summary = {
        "n_scenes": n, "total_manipulands": tot["obj"],
        "pct_overlapping": round(100 * tot["ov"] / tot["obj"], 2),
        "pct_embedded": round(100 * tot["emb"] / tot["obj"], 2),
        "pct_usable_targets": round(100 * tot["usable"] / tot["obj"], 2),
        "scenes_with_zero_usable": int(sum(1 for r in rows if r[5] == 0)),
        "mean_manipulands_per_scene": round(tot["obj"] / n, 1),
    }
    _w_json("audit_summary.json", summary)
    return summary


# ------------------------------------------------ 2. interpenetration -> explosion (grounded settle)
def explosion(n_scenes=40, settle_steps=400):
    from sage_phy import critic
    import scene_mjc
    rows = []
    scene_rows = []
    for d in sorted((ROOT / "data/sage/scenes").iterdir())[:n_scenes]:
        lf = list(d.glob("layout_*.json"))
        if not lf:
            continue
        layout = json.loads(lf[0].read_text())
        verds = {v.id: v for v in critic.scene_verdicts(layout)}
        try:
            xml, dyn = scene_mjc.build_xml(layout, "grounded", box_scale=0.98)
            m = mujoco.MjModel.from_xml_string(xml)
        except Exception:
            continue
        data = mujoco.MjData(m); mujoco.mj_forward(m, data)
        start = {}
        for oid in dyn:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, oid)
            if bid >= 0:
                start[oid] = data.xpos[bid].copy()
        for _ in range(settle_steps):
            mujoco.mj_step(m, data)
        n_explode = 0
        for oid in dyn:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, oid)
            if bid < 0 or oid not in start:
                continue
            disp = float(np.linalg.norm(data.xpos[bid] - start[oid]))
            v = verds.get(oid)
            flagged = int(bool(v and (v.embedded or v.overlapping)))
            rows.append([d.name, oid, v.type if v else "?", flagged, round(disp * 100, 2)])
            if disp > 0.5:
                n_explode += 1
        scene_rows.append([d.name, len(start), n_explode])
    _w_csv("explosion_per_object.csv", rows,
           ["scene", "object_id", "type", "interpenetrating_flag", "settle_disp_cm"])
    _w_csv("explosion_per_scene.csv", scene_rows, ["scene", "n_dynamic", "n_flew_over_0.5m"])
    fl = np.array([r[4] for r in rows if r[3] == 1], float)
    cl = np.array([r[4] for r in rows if r[3] == 0], float)
    summary = {
        "n_scenes": len(scene_rows),
        "scenes_with_explosion": int(sum(1 for r in scene_rows if r[2] > 0)),
        "interpenetrating": {"n": len(fl), "mean_disp_cm": round(float(fl.mean()), 2) if len(fl) else None,
                             "median_disp_cm": round(float(np.median(fl)), 2) if len(fl) else None,
                             "frac_over_10cm": round(float((fl > 10).mean()), 3) if len(fl) else None},
        "clean": {"n": len(cl), "mean_disp_cm": round(float(cl.mean()), 2) if len(cl) else None,
                  "median_disp_cm": round(float(np.median(cl)), 2) if len(cl) else None,
                  "frac_over_10cm": round(float((cl > 10).mean()), 3) if len(cl) else None},
    }
    _w_json("explosion_summary.json", summary)
    return summary


# ---------------------------------------------- 3. manipulation per-seed (expert + BC, both physics)
def manip(n=20):
    import torch
    from real_scene_env import RealSceneStackEnv
    from script_real_scene_stack import Expert as StackExpert
    from bc_stack import BCPolicy as StackBC
    from real_book_slot_env import RealBookSlotEnv
    from bc_book_slot import Expert as SlotExpert, BCPolicy as SlotBC

    rows = []  # task, physics, policy, seed, placed, yaw_err_deg

    # ---- stacking
    for phys in ("grounded", "sage"):
        env = RealSceneStackEnv(physics=phys)
        for seed in range(9000, 9000 + n):   # expert
            o, _ = env.reset(seed=seed)
            lift = min(env._block_center(env.bid0)[2] + 2 * env.obj_half_h + 0.02, 1.0)
            ex = StackExpert(lift); d, k = False, 0
            while not d and k < 700:
                a = ex.act(env); o, r, term, tr, info = env.step(a); d = term or tr; k += 1
            rows.append(["stack", phys, "expert", seed, int(info["placed"][1]), ""])
        sd = torch.load(ROOT / f"rl/ckpt/bc_stack_{phys}.pt")
        pol = StackBC(sd["obs_mean"].shape[0], 5); pol.load_state_dict(sd)
        for seed in range(9000, 9000 + n):   # BC
            o, _ = env.reset(seed=seed); d, k = False, 0
            while not d and k < 700:
                a, _ = pol.predict(o); o, r, term, tr, info = env.step(a); d = term or tr; k += 1
            rows.append(["stack", phys, "bc", seed, int(info["placed"][1]), ""])
        print(f"  stack {phys} done", flush=True)

    # ---- slotting
    for phys in ("grounded", "sage"):
        for seed in range(n):                 # expert
            e = RealBookSlotEnv(physics=phys, seed=seed); o, _ = e.reset(seed=seed)
            ex = SlotExpert(); d, k = False, 0
            while not d and k < 650:
                a = ex.act(e); o, r, term, tr, info = e.step(a); d = term or tr; k += 1
            _, yaw = e._block_pose()
            yerr = float(np.degrees(min(abs(yaw % np.pi), np.pi - abs(yaw % np.pi))))
            rows.append(["slot", phys, "expert", seed, int(e.placed), round(yerr, 1)])
        sd = torch.load(ROOT / f"rl/ckpt/bc_book_slot_{phys}.pt")
        pol = SlotBC(sd["obs_mean"].shape[0], 5); pol.load_state_dict(sd)
        for seed in range(9000, 9000 + n):    # BC
            e = RealBookSlotEnv(physics=phys); o, _ = e.reset(seed=seed); d, k = False, 0
            while not d and k < 650:
                a, _ = pol.predict(o); o, r, term, tr, info = e.step(a); d = term or tr; k += 1
            _, yaw = e._block_pose()
            yerr = float(np.degrees(min(abs(yaw % np.pi), np.pi - abs(yaw % np.pi))))
            rows.append(["slot", phys, "bc", seed, int(e.placed), round(yerr, 1)])
        print(f"  slot {phys} done", flush=True)

    _w_csv("manipulation_per_seed.csv", rows,
           ["task", "physics", "policy", "seed", "placed", "yaw_err_deg"])
    # aggregate
    agg = {}
    for task, phys, pol, seed, placed, yerr in rows:
        key = f"{task}_{phys}_{pol}"
        a = agg.setdefault(key, {"placed": 0, "n": 0, "yerr": []})
        a["placed"] += placed; a["n"] += 1
        if yerr != "":
            a["yerr"].append(yerr)
    for k, a in agg.items():
        a["success_rate"] = f"{a['placed']}/{a['n']}"
        a["mean_yaw_err_deg"] = round(float(np.mean(a["yerr"])), 1) if a["yerr"] else None
        del a["yerr"]
    _w_json("manipulation_summary.json", agg)
    return agg


# ------------------------------------- 4. physics micro-measurements (rotation-achieved, contact shove)
def physics(n=10):
    import torch
    from real_book_slot_env import RealBookSlotEnv
    from bc_book_slot import Expert as SlotExpert
    from real_scene_env import RealSceneStackEnv
    from bc_stack import BCPolicy as StackBC

    rot_rows = []
    for phys in ("grounded", "sage"):
        for seed in range(n):
            e = RealBookSlotEnv(physics=phys, seed=seed); o, _ = e.reset(seed=seed)
            ex = SlotExpert(); _, yprev = e._block_pose(); total = 0.0
            for t in range(650):
                a = ex.act(e); o, r, term, tr, info = e.step(a)
                _, y = e._block_pose(); total += abs(((y - yprev + np.pi) % (2 * np.pi)) - np.pi); yprev = y
                if term or tr:
                    break
            rot_rows.append([phys, seed, round(float(np.degrees(total)), 1)])
    _w_csv("rotation_achieved_per_seed.csv", rot_rows, ["physics", "seed", "rotation_deg_achieved"])

    shove_rows = []
    for phys in ("grounded", "sage"):
        sd = torch.load(ROOT / f"rl/ckpt/bc_stack_{phys}.pt")
        pol = StackBC(sd["obs_mean"].shape[0], 5); pol.load_state_dict(sd)
        for seed in range(9000, 9000 + n):
            e = RealSceneStackEnv(physics=phys); o, _ = e.reset(seed=seed)
            p0s, _ = e._block_pose(e.bid0); mx = 0.0; peak_pen = 0.0; d, k = False, 0
            while not d and k < 700:
                a, _ = pol.predict(o); o, r, term, tr, info = e.step(a); d = term or tr; k += 1
                p0, _ = e._block_pose(e.bid0); mx = max(mx, float(np.linalg.norm(p0[:2] - p0s[:2])))
                for c in range(e.data.ncon):
                    con = e.data.contact[c]
                    b = {e.model.geom_bodyid[con.geom1], e.model.geom_bodyid[con.geom2]}
                    if b == {e.bid0, e.bid1} and con.dist < peak_pen:
                        peak_pen = con.dist
            shove_rows.append([phys, seed, round(mx * 100, 2), round(-peak_pen * 100, 2)])
    _w_csv("contact_shove_per_seed.csv", shove_rows,
           ["physics", "seed", "bottom_jar_slide_cm", "peak_interpen_cm"])

    rg = {p: [r[2] for r in rot_rows if r[0] == p] for p in ("grounded", "sage")}
    sh = {p: [r[2] for r in shove_rows if r[0] == p] for p in ("grounded", "sage")}
    _w_json("physics_micro_summary.json", {
        "rotation_achieved_deg_mean": {p: round(float(np.mean(rg[p])), 1) for p in rg},
        "bottom_jar_slide_cm_mean": {p: round(float(np.mean(sh[p])), 1) for p in sh},
    })


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "audit"):
        print("[audit]", flush=True); print(audit(), flush=True)
    if which in ("all", "explosion"):
        print("[explosion]", flush=True); print(explosion(), flush=True)
    if which in ("all", "manip"):
        print("[manip]", flush=True); print(manip(), flush=True)
    if which in ("all", "physics"):
        print("[physics]", flush=True); physics()
    print("DONE -> results/report_data/", flush=True)
