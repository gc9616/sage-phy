# Demo report — SAGE scene quality, and a physics-pipeline fix

Two findings, both with visual evidence.

## 1. SAGE-10k scene quality varies widely (and we select for it)

| File | What it shows |
|---|---|
| `01_BAD_scene_display-room_objects-buried-in-cabinets.png` | SAGE's own preview of a scene labelled "kitchen" that is really an ornate display room. All small objects are crammed on tall cabinet tops in overlapping clusters. Measured from metadata: **all 19 manipulands embedded in their support** (object base below the cabinet's top surface) and **11 object–object overlaps**. 0 objects usable for a clean push/lift. |
| `02_GOOD_scene_objects-spaced-on-open-tables.png` | A scene the selector ranked high: cups/plates/bowls spaced on open tables. 4 clean graspable objects, **0 overlaps**. |
| `03_GOOD_scene_dining.png` | Second high-ranked scene (6 clean objects on tables, 1 overlap). |
| `04_RENDERED_bad-placement_objects-crammed-on-cabinets.png` | Our own Isaac Sim render (D3D12, headless) — close-up of the bad scene's cluttered cabinet tops. |

`scripts/select_scenes.py` scores every kitchen/dining scene for embedding and object–object
overlap and keeps only graspable objects on open surfaces. Across 120 scanned scenes → 17
kitchen/dining; median embedding 12%, but the bad scene was 100%. Best scenes: `188d1c83`,
`d106e755`, `afd3c670`.

## 2. A physics-pipeline bug — found, fixed, and visually verified

SAGE builds every object with world-space-baked vertices and an **identity rigid-body frame at
the world origin** (`kits/isaacsim_utils.py`). Our Isaac backend assumed the body frame *was*
the object, which broke two things:
- the **push**: the pusher was positioned from the body frame (≈origin) and never touched the object;
- the **reset**: the ±3° pose-jitter rotated the object about the distant origin, flinging its
  geometry **24 cm** (verified) — the "explosions" we first saw.

Fixed by working in the object's geometry frame (centroid + orientation). After the fix the
reset moves the object **0.7 cm** (the intended ±5 mm jitter), and the push genuinely contacts
and slides the cup.

| File | What it shows |
|---|---|
| `05_push_validation_before-after.png` | Before/after of the real push primitive on a selected cup: pusher contacts at COM height, cup slides **+x ~12.6 cm** and stays upright. |
| `06_push_validation.gif` | The same push, animated (Isaac Sim, D3D12, headless). |

Validated F0 (four-setting friction test) on that cup, post-fix — all physical:
`a_shipped 0.112 m`, `b_bound_0.5 0.107 m`, `c_bound_1e20 0.114 m`, `d_no_damping 0.163 m`.
Verdict **"indistinguishable"**: under SAGE's damping of 10, friction cannot be distinguished —
damping dominates sliding (supports hypothesis H2c). Removing damping (`d`) lets the cup slide
furthest, into the success band.

Full regression check after the fix: **23/23 unit tests pass, G4 analytic gate passes.**
