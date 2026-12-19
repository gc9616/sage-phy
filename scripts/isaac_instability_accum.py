"""Accumulating, resumable version of scripts/isaac_instability.py for paced overnight runs.

Each invocation starts a fresh Isaac process, processes the next --count scenes NOT already present
in results/report_data/isaac_instability_per_object.csv, APPENDS their rows, and recomputes the
summary from the full accumulated set. Fresh process per batch = Isaac is fully closed between
batches (the outer driver sleeps in between), so the machine actually rests.

    OMNI_KIT_ACCEPT_EULA=YES .venv/Scripts/python scripts/isaac_instability_accum.py --count 10
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "report_data"
OBJ_CSV = OUT / "isaac_instability_per_object.csv"
SCENE_CSV = OUT / "isaac_instability_per_scene.csv"
SUMMARY = OUT / "isaac_instability_summary.json"


def read_existing():
    rows, done = [], set()
    if OBJ_CSV.exists():
        with open(OBJ_CSV, newline="") as f:
            for r in csv.reader(f):
                if r and r[0] != "scene":
                    rows.append(r)
                    done.add(r[0])
    scene_rows = []
    if SCENE_CSV.exists():
        with open(SCENE_CSV, newline="") as f:
            for r in csv.reader(f):
                if r and r[0] != "scene":
                    scene_rows.append(r)
    return rows, scene_rows, done


def _stats(drift, tilt):
    # Robust stats: a handful of objects get solver-ejected to metre scale (no valid support / severe
    # embedding) and blow up the MEAN -- report the MEDIAN as the typical case, plus fractions and an
    # explicit "catastrophic flier" (>1 m) count for the physically-invalid placements. (The metre
    # magnitudes are a solver-ejection artifact, same caveat class as the MuJoCo box explosions; the
    # robust signal is the median + the fraction that move.)
    if not len(drift):
        return {"n": 0}
    return {
        "n": len(drift),
        "median_drift_cm": round(float(np.median(drift)), 3),
        "mean_drift_cm": round(float(drift.mean()), 2),          # outlier-sensitive; do not headline
        "p90_drift_cm": round(float(np.percentile(drift, 90)), 2),
        "frac_drift_over_1cm": round(float((drift > 1).mean()), 3),
        "frac_drift_over_10cm": round(float((drift > 10).mean()), 3),
        "frac_flier_over_1m": round(float((drift > 100).mean()), 3),
        "median_tilt_deg": round(float(np.median(tilt)), 2),
        "mean_tilt_deg": round(float(tilt.mean()), 1),
        "frac_tilt_over_20deg": round(float((tilt > 20).mean()), 3),
    }


def recompute_summary(rows, scene_rows):
    fl = np.array([float(r[4]) for r in rows if r[3] == "1"], float)
    cl = np.array([float(r[4]) for r in rows if r[3] == "0"], float)
    flt = np.array([float(r[5]) for r in rows if r[3] == "1"], float)
    clt = np.array([float(r[5]) for r in rows if r[3] == "0"], float)
    return {
        "engine": "isaac_sim_real_meshes",
        "n_scenes": len(scene_rows),
        "note": "report MEDIAN (typical case) + fractions; mean is dragged by metre-scale "
                "solver-ejection fliers (physically-invalid placements), not citable as a magnitude.",
        "flagged": _stats(fl, flt),
        "clean": _stats(cl, clt),
    }


def write_all(rows, scene_rows):
    with open(OBJ_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scene", "object_id", "type", "interpenetrating_flag", "drift_cm", "tilt_deg"])
        w.writerows(rows)
    with open(SCENE_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scene", "n_objects", "n_unstable"])
        w.writerows(scene_rows)
    SUMMARY.write_text(json.dumps(recompute_summary(rows, scene_rows), indent=1))


LOCK = OUT / "_isaac_accum.lock"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--seconds", type=float, default=1.5)
    a = ap.parse_args()

    # single-flight guard: never let two Isaac processes run at once (the user explicitly does not
    # want the machine driven over the edge). A fresh lock (<30 min) means a batch is already running.
    if LOCK.exists() and (time.time() - LOCK.stat().st_mtime) < 1800:
        print(f"[accum] another batch running (lock age {time.time()-LOCK.stat().st_mtime:.0f}s); "
              f"skipping this trigger.", flush=True)
        return
    LOCK.write_text(str(time.time()))
    try:
        _run(a)
    finally:
        try:
            LOCK.unlink()
        except FileNotFoundError:
            pass


def _run(a):
    rows, scene_rows, done = read_existing()
    all_scenes = sorted((ROOT / "data/sage/scenes").iterdir())
    todo = [d for d in all_scenes if d.name not in done][:a.count]
    print(f"[accum] already done: {len(done)} scenes; processing {len(todo)} more "
          f"(remaining after: {len([d for d in all_scenes if d.name not in done]) - len(todo)})",
          flush=True)
    if not todo:
        print("[accum] nothing left to do.", flush=True)
        return

    from sage_phy.config import load_config
    from sage_phy.backends import get_backend
    from sage_phy import critic

    cfg = load_config()
    be = get_backend("isaac", cfg)
    print("[accum] Isaac backend started", flush=True)

    for d in todo:
        t0 = time.time()
        lf = list(d.glob("layout_*.json"))
        if not lf:
            # still mark as done (empty) so we don't retry forever
            scene_rows.append([d.name, 0, 0])
            write_all(rows, scene_rows)
            continue
        layout = json.loads(lf[0].read_text())
        verds = critic.scene_verdicts(layout)
        try:
            critic.grounded_settle(be, str(lf[0]), verds, seconds=a.seconds)
        except Exception as ex:
            print(f"[accum] skip {d.name}: {ex}", flush=True)
            scene_rows.append([d.name, 0, 0])
            write_all(rows, scene_rows)
            continue
        n_explode = 0
        n_obj = 0
        for v in verds:
            if v.drift_m is None:
                continue
            n_obj += 1
            flagged = int(v.embedded or v.overlapping)
            rows.append([d.name, v.id, v.type, str(flagged), round(v.drift_m * 100, 2),
                         round(v.tilt_deg or 0.0, 1)])
            if v.drift_m > 0.1 or (v.tilt_deg or 0) > 20:
                n_explode += 1
        scene_rows.append([d.name, n_obj, n_explode])
        write_all(rows, scene_rows)   # checkpoint after every scene
        print(f"[accum] {d.name}: {n_obj} objs, {n_explode} unstable ({time.time()-t0:.0f}s)",
              flush=True)

    be.close()
    s = json.loads(SUMMARY.read_text())
    print(f"[accum] DONE batch. total scenes={s['n_scenes']} "
          f"flagged n={s['flagged']['n']} drift={s['flagged']['mean_drift_cm']}cm "
          f"clean drift={s['clean']['mean_drift_cm']}cm", flush=True)


if __name__ == "__main__":
    main()
