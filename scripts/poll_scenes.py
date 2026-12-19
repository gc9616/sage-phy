"""Poll many SAGE scenes for the dataset-wide manipulation-readiness picture, to check the
placement-defect finding generalizes. Reuses the canonical critic (critic.scene_verdicts) and
the HTTP range reader (fetch_scenes.read_layout) -- no new scoring logic, no full downloads.

    python scripts/poll_scenes.py --scan 150 --rooms kitchen dining
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from fetch_scenes import list_scenes, read_layout
from sage_phy import critic

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", type=int, default=150)
    ap.add_argument("--rooms", nargs="*", default=["kitchen", "dining"])
    ap.add_argument("--out", default="results/poll_scenes.json")
    a = ap.parse_args()

    scenes = []
    tot_obj = tot_overlap = tot_embed = tot_usable = 0
    for i, e in enumerate(list_scenes(a.scan)):
        key = Path(e["path"]).stem
        try:
            layout = read_layout(e)
        except Exception as ex:
            print(f"skip {key}: {ex}")
            continue
        rooms = [r.get("room_type", "").lower() for r in layout.get("rooms", [])]
        if a.rooms != ["all"] and not any(w in r for r in rooms for w in a.rooms):
            continue
        v = critic.scene_verdicts(layout)
        s = critic.scene_summary(v)
        scenes.append(s)
        tot_obj += s["n_manipulands"]
        tot_overlap += s["n_overlapping"]
        tot_embed += s["n_embedded"]
        tot_usable += s["n_usable_targets"]
        print(f"[{len(scenes)}] {key}: {s['n_manipulands']} objs, "
              f"{s['n_overlapping']} overlap, {s['n_usable_targets']} usable")

    n = len(scenes) or 1
    import statistics as st
    usable_frac = [s["n_usable_targets"] / s["n_manipulands"] if s["n_manipulands"] else 0
                   for s in scenes]
    report = {
        "n_scenes": len(scenes), "total_objects": tot_obj,
        "pct_overlapping": round(100 * tot_overlap / (tot_obj or 1), 1),
        "pct_embedded": round(100 * tot_embed / (tot_obj or 1), 1),
        "pct_usable_targets": round(100 * tot_usable / (tot_obj or 1), 1),
        "mean_objects_per_scene": round(tot_obj / n, 1),
        "mean_usable_per_scene": round(tot_usable / n, 1),
        "median_usable_fraction": round(st.median(usable_frac), 3) if usable_frac else 0,
        "scenes_with_0_usable": sum(1 for s in scenes if s["n_usable_targets"] == 0),
    }
    (ROOT / a.out).write_text(json.dumps({"summary": report, "scenes": scenes}, indent=1))
    print("\n===== poll over SAGE kitchen/dining scenes =====")
    for k, val in report.items():
        print(f"  {k}: {val}")
    print(f"-> {a.out}")
    print("\n(note: object-object OVERLAP is the reliable metadata defect; 'embedded' over-flags "
          "because a support's bbox-top sits above its real surface -- see the investigation.)")


if __name__ == "__main__":
    main()
