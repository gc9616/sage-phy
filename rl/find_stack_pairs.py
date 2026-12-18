"""Comprehensive, CORRECT scene search: for every scene, for every object type, only consider
objects that individually pass the grippable/stackable size-and-shape filter, THEN look for the
closest same-type pair among those survivors. (Earlier search picked the closest same-type pair
first and validated size second -- as cheaply as it sounds, this is wrong: a pair can look "close"
only because one of the two objects is actually a mislabeled, oversized asset that happens to sit
near a valid one. Confirmed directly in scene 20251213_224146_layout_ede0171d: the closest
"saltshaker" pair (0.145m apart) paired a correctly-sized 11cm salt shaker against an obviously
mislabeled 26cm-tall object also tagged "saltshaker" -- not stackable at all. The only pair of
genuinely valid-sized saltshakers in that scene turned out to be 0.60m apart, too far for a single
static arm base to carry between in one reach.)

    .venv-rl/Scripts/python rl/find_stack_pairs.py
"""
import json
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent
CANDLE_BAN = "candle"


def valid_shape(o):
    d = o["dimensions"]
    small = min(d["width"], d["length"])
    h = d["height"]
    if not (0.035 <= small <= 0.07 and 0.035 <= h <= 0.14):
        return False
    ratio = h / small if small > 0 else 99
    return 0.5 <= ratio <= 2.0


def main():
    results = []
    scene_dirs = sorted((ROOT / "data/sage/scenes").iterdir())
    for sd in scene_dirs:
        layout_files = list(sd.glob("layout_*.json"))
        if not layout_files:
            continue
        try:
            layout = json.loads(layout_files[0].read_text())
        except Exception:
            continue
        objs = [o for r in layout.get("rooms", []) for o in r["objects"]]
        by_type = defaultdict(list)
        for o in objs:
            t = o.get("type", "")
            if CANDLE_BAN in t.lower():
                continue
            if valid_shape(o):
                by_type[t].append(o)
        tables = [o for o in objs if o.get("type") == "table"]
        for t, cands in by_type.items():
            if len(cands) < 2:
                continue
            for i, a in enumerate(cands):
                for b in cands[i + 1:]:
                    if abs(a["position"]["z"] - b["position"]["z"]) > 0.06:
                        continue  # not genuinely co-located (same surface)
                    dx = a["position"]["x"] - b["position"]["x"]
                    dy = a["position"]["y"] - b["position"]["y"]
                    dist = (dx * dx + dy * dy) ** 0.5
                    if dist > 0.35:  # too far apart to be a sensible single-reach stacking task
                        continue
                    # footprints must also be comparably SIZED to each other, not just each
                    # individually valid -- a genuinely square 6x6cm object and an elongated
                    # 12.4x5.7cm object can both pass the individual filter yet make a bad stack,
                    # because one's reported bounding box doesn't land the way the other's real,
                    # possibly off-center mesh actually supports it (confirmed directly: this
                    # exact mismatch, in scene ec862ce1's "shaker" pair, kept producing a few-cm
                    # lateral miss on placement no matter which one was put on the bottom).
                    da, db = a["dimensions"], b["dimensions"]
                    fa = max(da["width"], da["length"]) / min(da["width"], da["length"])
                    fb = max(db["width"], db["length"]) / min(db["width"], db["length"])
                    if max(fa, fb) / min(fa, fb) > 1.3:
                        continue
                    nearest_table = None
                    if tables:
                        nearest_table = min(
                            (((a["position"]["x"] - tb["position"]["x"]) ** 2 +
                              (a["position"]["y"] - tb["position"]["y"]) ** 2) ** 0.5, tb["id"])
                            for tb in tables)
                    results.append((dist, sd.name, t, a["id"], b["id"],
                                     nearest_table[0] if nearest_table else None,
                                     nearest_table[1] if nearest_table else None))
    results.sort(key=lambda r: (r[5] is None or r[5] > 1.0, r[0]))
    print(f"{len(results)} valid-size, co-located, close-enough, similarly-shaped same-type "
          f"pairs found\n")
    for dist, scene, t, aid, bid, tdist, tid in results[:40]:
        near = f"table~{tdist:.2f}m" if tdist is not None else "NO TABLE"
        print(f"{dist:.3f}m  {t:16s} {scene:40s} {aid:35s} {bid:35s} {near}")


if __name__ == "__main__":
    main()
