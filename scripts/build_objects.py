"""Build configs/objects.json for the experiment objects.

Takes the clean objects that scripts/select_scenes.py found (graspable, on open surfaces, not
embedded, non-overlapping) in the downloaded good scenes, hand-labels each with an ABO category
and a SceneSmith material class (the proposal hand-labels the ~20 experiment objects rather than
trusting the keyword maps), and computes:
  - mass_range  = ABO density percentiles (P5/P50/P95) x the object's bounding-box volume
  - friction_range = the material class's friction (lo/median/hi) from data/materials.csv

Writes each object's prim path (/World/<id>), its support prim, and a train/test split.

    python scripts/build_objects.py            # writes configs/objects.json
"""
from __future__ import annotations

import json
from pathlib import Path

from sage_phy.plausibility import plausible_mass

ROOT = Path(__file__).resolve().parent.parent

# Hand labels for the object TYPES our selector surfaced (normalized by substring).
# category -> ABO product type (must exist in data/abo_densities.json)
# material -> one of SceneSmith's 19 classes in data/materials.csv
LABELS = [
    # (type substring, ABO category, material class)
    ("cup", "DRINKING_CUP", "ceramic"),
    ("mug", "DRINKING_CUP", "ceramic"),
    ("winebottle", "WINE", "glass"),
    ("wine", "DRINKING_CUP", "glass"),       # wine glass (checked after winebottle)
    ("bottle", "JAR", "glass"),
    ("glass", "DRINKING_CUP", "glass"),
    ("cutlery", "DISHWARE_PLACE_SETTING", "steel"),
    ("utensil", "DISHWARE_PLACE_SETTING", "steel"),
    ("plate", "DISHWARE_PLATE", "ceramic"),
    ("bowl", "DISHWARE_BOWL", "ceramic"),
    ("vase", "VASE", "ceramic"),
    ("jar", "JAR", "glass"),
]


def label_for(obj_type: str):
    t = obj_type.lower()
    for sub, cat, mat in LABELS:
        if sub in t:
            return cat, mat
    return None, None


def main():
    densities = json.loads((ROOT / "data/abo_densities.json").read_text())
    materials = {}
    import csv
    with open(ROOT / "data/materials.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            materials[row["material_class"]] = row

    selection = json.loads((ROOT / "data/sage/scene_selection.json").read_text())
    have = {p.name for p in (ROOT / "data/sage/scenes").iterdir() if p.is_dir()}

    objects, skipped = [], []
    for sc in selection:
        scene = sc["scene"]
        if scene not in have or not sc["clean_good"]:
            continue
        layout_path = next((ROOT / "data/sage/scenes" / scene).glob("layout_*.json"))
        layout = json.loads(layout_path.read_text())
        byid = {o["id"]: o for r in layout["rooms"] for o in r["objects"]}
        for g in sc["clean_good"]:
            o = byid[g["id"]]
            cat, mat = label_for(o["type"])
            if cat is None or cat not in densities or mat not in materials:
                skipped.append((o["type"], cat, mat))
                continue
            d = o["dimensions"]
            vol = d["width"] * d["length"] * d["height"]
            mass_range = list(plausible_mass(densities[cat], vol))
            m = materials[mat]
            friction_range = [float(m["friction_lo"]), float(m["friction_median"]), float(m["friction_hi"])]
            objects.append({
                "id": o["id"],
                "scene": scene,
                "prim_path": f"/World/{o['id']}",
                "split": None,                       # filled below
                "category": cat,
                "material_class": mat,
                "layout_mass": o.get("mass", 1.0),
                "collision_volume": round(vol, 6),
                "mass_range": [round(x, 4) for x in mass_range],
                "friction_range": friction_range,
                "layout": str(layout_path.relative_to(ROOT)).replace("\\", "/"),
                "support_prim": f"/World/{o['place_id']}",
                "push_axis": [1.0, 0.0],
            })

    # Deterministic train/test split (alternate), ~half each.
    objects.sort(key=lambda o: o["id"])
    for i, o in enumerate(objects):
        o["split"] = "train" if i % 2 == 0 else "test"

    out = {"_note": "Built by scripts/build_objects.py from selected clean objects; "
                    "category/material hand-labelled, ranges from ABO densities + materials.csv.",
           "objects": objects}
    (ROOT / "configs/objects.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {len(objects)} objects to configs/objects.json "
          f"({sum(o['split']=='train' for o in objects)} train / "
          f"{sum(o['split']=='test' for o in objects)} test)")
    if skipped:
        print("skipped (no label/category/material):", skipped)
    from collections import Counter
    print("by type:", dict(Counter(byid[o["id"]]["type"] if o["id"] in byid else o["category"] for o in objects)))
    print("by category:", dict(Counter(o["category"] for o in objects)))


if __name__ == "__main__":
    main()
