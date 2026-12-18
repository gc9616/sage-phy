"""Measure interpenetration -> instability in ISAAC SIM with REAL MESHES (not MuJoCo box proxies).

For each scene: load it in Isaac, strip SAGE's non-physical pinning (friction 1e20 -> 0.5, lift the
velocity caps + damping), settle under realistic physics, and record how far each object's geometry
centroid drifts and how far it tilts (critic.grounded_settle). Cross-tabulate against the cheap
metadata flag (embedded / overlapping) to show the flag predicts the real-mesh instability.

This is the FAITHFUL version of the MuJoCo explosion result -- real SAGE meshes, SAGE's own Isaac
backend. Run in the Isaac venv:

    OMNI_KIT_ACCEPT_EULA=YES .venv/Scripts/python scripts/isaac_instability.py --n 8
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "report_data"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=1.5)
    a = ap.parse_args()

    from sage_phy.config import load_config
    from sage_phy.backends import get_backend
    from sage_phy import critic

    cfg = load_config()
    be = get_backend("isaac", cfg)
    print("Isaac backend started", flush=True)

    scenes = sorted((ROOT / "data/sage/scenes").iterdir())[:a.n]
    rows = []
    scene_rows = []
    for d in scenes:
        lf = list(d.glob("layout_*.json"))
        if not lf:
            continue
        layout = json.loads(lf[0].read_text())
        verds = critic.scene_verdicts(layout)
        try:
            critic.grounded_settle(be, str(lf[0]), verds, seconds=a.seconds)
        except Exception as ex:
            print(f"skip {d.name}: {ex}", flush=True)
            continue
        n_explode = 0
        for v in verds:
            if v.drift_m is None:
                continue
            flagged = int(v.embedded or v.overlapping)
            rows.append([d.name, v.id, v.type, flagged, round(v.drift_m * 100, 2),
                         round(v.tilt_deg or 0.0, 1)])
            if v.drift_m > 0.1 or (v.tilt_deg or 0) > 20:
                n_explode += 1
        scene_rows.append([d.name, len([v for v in verds if v.drift_m is not None]), n_explode])
        print(f"{d.name}: {n_explode} unstable", flush=True)

    with open(OUT / "isaac_instability_per_object.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["scene", "object_id", "type", "interpenetrating_flag",
                                       "drift_cm", "tilt_deg"]); w.writerows(rows)
    with open(OUT / "isaac_instability_per_scene.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["scene", "n_objects", "n_unstable"]); w.writerows(scene_rows)

    fl = np.array([r[4] for r in rows if r[3] == 1], float)
    cl = np.array([r[4] for r in rows if r[3] == 0], float)
    flt = np.array([r[5] for r in rows if r[3] == 1], float)
    clt = np.array([r[5] for r in rows if r[3] == 0], float)
    summary = {
        "engine": "isaac_sim_real_meshes",
        "n_scenes": len(scene_rows),
        "flagged": {"n": len(fl),
                    "mean_drift_cm": round(float(fl.mean()), 2) if len(fl) else None,
                    "frac_drift_over_10cm": round(float((fl > 10).mean()), 3) if len(fl) else None,
                    "mean_tilt_deg": round(float(flt.mean()), 1) if len(flt) else None},
        "clean": {"n": len(cl),
                  "mean_drift_cm": round(float(cl.mean()), 2) if len(cl) else None,
                  "frac_drift_over_10cm": round(float((cl > 10).mean()), 3) if len(cl) else None,
                  "mean_tilt_deg": round(float(clt.mean()), 1) if len(clt) else None},
    }
    (OUT / "isaac_instability_summary.json").write_text(json.dumps(summary, indent=1))
    print("SUMMARY:", json.dumps(summary), flush=True)
    be.close()


if __name__ == "__main__":
    main()
