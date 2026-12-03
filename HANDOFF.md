# Handoff: current project state

Read this first in a new session, with `README.md`, `TESTING.md`, `docs/isaac_setup.md`, and
the proposal (`docs/proposal.pdf`).

## Project
CS 6672 final project "Grounding SAGE's Physics". The question: SAGE-10k ships non-physical
physics (friction 1e20, damping 10, velocity caps 0.5 m/s and 0.5 deg/s, VLM-guessed mass).
Does grounding mass and friction from ABO and SceneSmith's materials change whether push and
lift controllers succeed and transfer? Push is the Tier-1 headline; lift and ablations extend it.

## Environment is up and working
Isaac Sim 5.0.0.0 runs **headless on the D3D12 backend** on the GPU laptop (RTX 4060 Laptop,
Windows). Everything lives in a `.venv/` (Python 3.11) inside the repo folder so the machine
can be wiped by deleting it. The non-obvious install/launch fixes are in `docs/isaac_setup.md`
— read it before touching the Isaac side.

## Done and validated
- **Analytic framework** in `sage_phy/`, 23 tests passing; runs every experiment without a GPU.
- **G1** (`scripts/check_isaac.py`): Isaac Sim runs headless, cube rests at z≈0.05 m.
- **Stage-1 audit readback** on a real scene: `results/isaac/readback.json` confirms
  `direct_static`=1e20, `linear_damping`=10, caps 0.5 — SAGE's non-physical params, as claimed.
- **F0** runs end-to-end on a selected object and gives physical results.
- **G4** analytic gate passes.
- `data/abo_densities.json`: density percentiles for 163 ABO categories, committed.
- `data/materials.csv`: SceneSmith's 19 material frictions (from their repo's `materials.yaml`),
  restitution partly from Rocscience + estimates — sourcing documented in `data/README.md`.
- **Scene/object selection** (`scripts/select_scenes.py`): scores support-embedding and
  object-object overlap; picked good scenes `188d1c83`, `d106e755`, `afd3c670`.
  `configs/objects.json` currently holds one selected cup for pipeline validation.

## Bug found and fixed (important — it had invalidated push results)
The Isaac backend assumed the rigid-body frame was the object, but SAGE bakes geometry into
world-space verts with an **identity body frame at the origin**. Effects: the pusher was placed
near the origin and never contacted the object; the reset-jitter rotated the object about the
distant origin, flinging it ~24 cm (the "explosions"). Also `BBoxCache` trusted SAGE's ±100
placeholder extent. All fixed in `sage_phy/backends/isaac.py` by working in the geometry frame
(`_extent_along`, `_pose`, `_set_object_pose`, `_reset_object`; details in `docs/isaac_setup.md`).
Post-fix: reset moves 0.7 cm, a push slides a cup ~12.6 cm, F0 is physical. Visual proof in
`report/`. **Any Isaac push/lift result produced before this fix is invalid and must be re-run.**

## Thesis and findings (current — supersedes earlier pivots)
**Why are SAGE's scenes statically stable (98%) but barely interactable (11.5%, per ScIntBench)?**
We find and verify two causes:

1. **The angular-velocity cap (headline, rock-solid).** SAGE's loader sets `MaxAngularVelocity=0.5`
   on every object. Unlike friction=1e20 (which PhysX silently clamps away — verified), the
   velocity cap is honored. Ablation (`scripts/ablate_physics.py`): under shipped physics an object
   commanded to tip rotates **0.2°**; remove only the angular cap and it rotates **117°** (a 500x
   effect; removing damping or the linear cap does nothing). So objects physically cannot tip,
   reorient, roll, or settle into a grasp. The setting that makes scenes "stable" is what makes them
   un-manipulable.
2. **Real object interpenetration (supporting, rate under-nailed).** Objects genuinely sit inside
   one another — mesh-geometry check (`scripts/_check_overlap.py`) found pairs interpenetrating up to
   **5.5 cm**. Our cheap metadata overlap flag (`critic.scene_verdicts`, now a rotation-aware tight
   box) over-reports: the dataset poll (`scripts/poll_scenes.py`, 130 scenes / 6860 objects) shows
   ~37% "overlapping", but mesh-level is lower (~20-25%). Quote the qualitative mesh-confirmed fact,
   not 37%, until we mesh-sample more scenes.

**The fix (cheap, black-box):** `critic.grounded_settle` + `critic.cull_unstable` (remove objects
that slide/tilt under real physics) + ground the physics (lift caps/damping). `scripts/test_pipeline.py`
checks: culls correctly / adds physics / usable. Dead ends we ruled out by testing, so don't revisit:
friction (clamped), force-controlled push (object still moves), policy-corruption (push trains fine
under both — the kinematic/force pusher always moves the object).

## Demo (what we need) — interactive, browser-based
Goal: a scene you can **explore with the mouse** (orbit/look around) and, as a stretch, **pick up /
throw objects** — with toggles that make our findings hands-on: *SAGE physics* (objects frozen,
can't be tipped — the angular cap) vs *grounded* (tip/throw freely), and *before/after cull*
(hazard objects removed).

Why a web (three.js) viewer, not live Isaac: runs in any laptop browser with **zero GPU/crash risk**
on demo day. Isaac is used offline to produce the scene export and the pre-rendered clips.

Components — status:
1. **DONE `scripts/export_glb.py`** — SAGE scene `objects/*.ply` (world-positioned) → decimated,
   colour-coded `.glb` (~0.3-1.2 MB). Adds a floor plane (SAGE makes walls/floor procedurally, not
   plys). Colours objects by role: grey furniture, green manipuland (small + graspable), red culled
   hazard. `--highlight <source_id>` reds the movers; `--cull <source_id>` drops them. Note: SAGE's
   `place_id` is an object id, meshes are keyed by `source_id`.
2. **DONE (MVP works) `scripts/build_viewer.py` → `results/web/viewer.html`** — self-contained
   (three.js r128 + glbs inlined base64, no server/internet). 6-scene dropdown gallery, OrbitControls
   (orbit/zoom/pan), legend, fit-to-view camera. **Verified in Chrome: loads, switches, orbits.**
3. **LIMITATION — untextured.** The plys are flat grey; real appearance is in per-face UV texcoords
   (non-standard `texcoord`/`texcoord_indices` ply layout trimesh doesn't auto-read) + separate
   `_texture.png`. To texture: read via `plyfile`, unweld to per-corner verts, attach UVs + image as
   `trimesh.visual.TextureVisuals`, export glb. Do this for the ONE workable scene first.
4. **TODO — browser physics (the interactive payoff):** rapier.js / cannon-es rigid bodies, mouse
   grab → pick up / throw, and a *SAGE-cap vs grounded* toggle (cap angular velocity so you feel
   objects won't tip — the headline finding, hands-on).
5. **Fallbacks (pre-rendered, in `report/`):** cull before/after, red-movers GIF, push clip.

Priority (per user): get ONE scene fully workable (texture + physics interact) BEFORE polishing 5.
Then the 5 "nice" scenes last (likely Isaac-rendered turntables — prettiest, lowest risk).

Assets ready: scenes `188d1c83`(clean), `d106e755`, `afd3c670`, `e5955e50`, `cf6c1dfd`(cluttered);
glbs in `results/web/`; cull result `results/isaac/cull_*.json`; ablation `results/isaac/ablation.json`;
poll `results/poll_all_rooms.json`; `report/` images+gifs.

## Pipeline acceptance (scripts/test_pipeline.py) — current
On `cf6c1dfd`: **culls correctly PASS** (removes the 6 movers), **usable PASS** (culled scene has 0
movers of 13 remaining). **adds-physics FAIL** is a test-wiring quirk, not a real failure: the check
reads friction from a readback that didn't capture the grounded value — `grounded_settle` strips
damping (confirmed) but the friction read-back path needs fixing in the acceptance script (the ground
step itself works; see `physics_usd.apply_props`). Fix the check, then it's 3/3.

## Notes
- Every path resolves against the repo root (`config.repo_path`).
- No AI co-author lines on commits.
- Git-ignored, re-download on a new machine: `data/abo/`, `data/sage/kits`, `data/sage/scenes`,
  and the `.venv/` (reinstall per `docs/isaac_setup.md`).
