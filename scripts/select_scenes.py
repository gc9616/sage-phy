"""Rank SAGE kitchen/dining scenes by suitability for the push/lift experiments, and flag
the failure mode found in the book2 investigation: small objects crammed in overlapping
clusters on tall cabinet tops, which only look stable under SAGE's pinned physics
(friction 1e20 + damping 10) and shove apart / tumble under realistic physics.

Signals, all computed cheaply from the layout JSON over an HTTP range read (no download):
  - graspable manipulands (not furniture) resting on OPEN surfaces (counter/island/table)
  - low object-object AABB overlap among manipulands (interpenetration proxy)

    python scripts/select_scenes.py --scan 120 --top 10
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fetch_scenes import list_scenes, read_layout

ROOT = Path(__file__).resolve().parent.parent

OPEN_SURFACES = ("countertop", "counter", "island", "table", "dining", "desk",
                 "nightstand", "sideboard", "coffee", "bench")
FURNITURE = ("cabinet", "countertop", "counter", "island", "table", "fridge",
             "dishwasher", "oven", "stove", "sink", "trashbin", "stool", "chair",
             "chandelier", "floor", "wall", "ceiling", "door", "window", "shelf",
             "sideboard", "desk", "nightstand", "bench", "sofa", "bed", "lamp", "rug")


def is_furniture(t: str) -> bool:
    t = t.lower()
    return any(f in t for f in FURNITURE)


def hbox(o: dict):
    """Horizontal AABB (rotation-agnostic, conservative) + z base/top.
    SAGE places objects with position.z at the object's BASE (bottom at z=0 canonical)."""
    p = o.get("position") or {}
    d = o.get("dimensions", {})
    cx, cy, zb = p.get("x", 0.0), p.get("y", 0.0), p.get("z", 0.0)
    r = 0.5 * max(d.get("width", 0.0), d.get("length", 0.0))  # conservative, ignores yaw
    return (np.array([cx - r, cy - r]), np.array([cx + r, cy + r]),
            zb, zb + d.get("height", 0.0))


def xy_overlap(a, b, slack=0.0) -> bool:
    (alo, ahi, *_), (blo, bhi, *_) = a, b
    return bool(np.all(ahi[:2] - slack > blo[:2]) and np.all(bhi[:2] - slack > alo[:2]))


def score_layout(layout: dict) -> dict:
    manip, embedded = [], 0
    for room in layout.get("rooms", []):
        byid = {o["id"]: o for o in room.get("objects", [])}
        for o in room.get("objects", []):
            if is_furniture(o["type"]):
                continue
            parent = byid.get(o.get("place_id", ""))
            ptype = parent["type"] if parent else (o.get("place_id") or "floor")
            d = o.get("dimensions", {})
            grasp_w = min(d.get("width", 9), d.get("length", 9))
            box = hbox(o)
            base_z = box[2]
            # support-embedding: object base sits >1cm BELOW the support's top surface
            emb = False
            if parent:
                _, _, pzb, pzt = hbox(parent)
                emb = base_z < pzt - 0.01
            if emb:
                embedded += 1
            manip.append({"id": o["id"], "type": o["type"], "on": ptype,
                          "grasp_w": round(grasp_w, 3), "mass": o.get("mass"),
                          "open": any(s in ptype.lower() for s in OPEN_SURFACES),
                          "embedded": emb, "box": box})
    # object-object overlap among manipulands (interpenetration proxy)
    n_overlap = 0
    for i in range(len(manip)):
        for j in range(i + 1, len(manip)):
            if xy_overlap(manip[i]["box"], manip[j]["box"], 0.005):
                # only an interpenetration if their z spans also overlap
                if manip[i]["box"][3] - 0.005 > manip[j]["box"][2] and \
                   manip[j]["box"][3] - 0.005 > manip[i]["box"][2]:
                    n_overlap += 1
    clean_good = []
    for m in manip:
        if not (m["open"] and m["grasp_w"] <= 0.10) or m["embedded"]:
            continue
        clash = any(o["id"] != m["id"] and xy_overlap(m["box"], o["box"], 0.005) and
                    m["box"][3] - 0.005 > o["box"][2] and o["box"][3] - 0.005 > m["box"][2]
                    for o in manip)
        if not clash:
            clean_good.append({k: m[k] for k in ("id", "type", "on", "grasp_w", "mass")})
    by_surface = {}
    for m in clean_good:
        by_surface[m["on"]] = by_surface.get(m["on"], 0) + 1
    return {"rooms": [r.get("room_type", "?") for r in layout.get("rooms", [])],
            "n_manipulands": len(manip), "n_embedded": embedded, "n_overlap": n_overlap,
            "n_clean_open": len(clean_good), "by_surface": by_surface, "clean_good": clean_good}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", type=int, default=120)
    ap.add_argument("--rooms", nargs="*", default=["kitchen", "dining"])
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--out", default="data/sage/scene_selection.json")
    a = ap.parse_args()

    results = []
    for i, e in enumerate(list_scenes(a.scan)):
        key = Path(e["path"]).stem
        try:
            layout = read_layout(e)
        except Exception as ex:
            print(f"skip {key}: {ex}")
            continue
        rooms = [r.get("room_type", "").lower() for r in layout.get("rooms", [])]
        if not any(w in r for r in rooms for w in a.rooms):
            continue
        s = score_layout(layout)
        s["scene"], s["path"] = key, e["path"]
        results.append(s)
        print(f"[{i}] {key} clean_open={s['n_clean_open']} overlaps={s['n_overlap']} "
              f"surfaces={s['by_surface']}")

    # best = most clean graspable objects on open surfaces, fewest overlaps
    results.sort(key=lambda r: (r["n_clean_open"], -r["n_overlap"]), reverse=True)
    (ROOT / a.out).write_text(json.dumps(results, indent=1))
    print(f"\n== top {a.top} usable scenes ==")
    for r in results[:a.top]:
        print(f"  {r['scene']}  clean_open={r['n_clean_open']}  overlaps={r['n_overlap']}  "
              f"surfaces={r['by_surface']}")
    print(f"\n{len(results)} matching scenes -> {a.out}")


if __name__ == "__main__":
    main()
