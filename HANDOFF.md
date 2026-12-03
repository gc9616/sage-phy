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

## Demo-day website — BUILT (`results/web/`, served on localhost:8777)
Self-contained pages (inlined three.js; no internet), nav-linked (Results · Scene gallery ·
Instability wall). Serve with `cd results/web && python serve_nocache.py` (file:// is blocked by the
browser automation tool). Use `serve_nocache.py`, NOT `python -m http.server` — the stock server lets
the browser cache same-named GIFs, so a re-rendered clip looks stale (wall/instability GIFs keep
their filenames across re-renders). `serve_nocache.py` sends `Cache-Control: no-store`.
1. **results.html** (home) — led by the **task battery**: the honest framing that SAGE's frozen
   physics is fine for *translation* tasks (push trains, pick&place executes) but breaks *balance/
   orientation* tasks (stacking is fake-stable, tip-over impossible). Exhibits: **stack_demo.gif**
   (four blocks + an identical nudge → SAGE tower stands, grounded topples) and the real-arm
   training-blocker **arm_flip.gif** (same scripted arm push, SAGE leaves the object upright /
   grounded topples it → "no successful demonstration can be collected in SAGE, so there is nothing
   to train on"). Then the PPO 2×2 tables (the quantitative backing), the usability arm clips
   (`arm_scene.gif` = grasping a real SAGE shaker, `arm_pick_place.gif`), and scaled instability
   stats. Built by `rl/build_results_page.py`. The old invisible-force PPO eval gifs
   (`eval_push.gif`, `eval_tip.gif`) were DROPPED from the page (user: unintuitive); the arm clips are
   the embodied, visible version of the same results. `render_eval.py` still produces them if needed.
2. **viewer.html** — interactive 3D gallery, real SAGE meshes **coloured by the critic**: green =
   graspable manipuland, **red = culled** (drift >15 cm under real physics), grey = furniture and
   wall/ceiling fixtures. Drag to orbit, dropdown to switch scenes. GLBs by
   `scripts/build_viewer_glbs.py` — it runs `scene_mjc.auto_cull` (in `.venv-rl`) to get the cull set,
   maps object ids → mesh source_ids, and shells out to `scripts/export_glb.py` (with the `.venv`
   interpreter, which has trimesh) passing them as `--highlight`. Page by `scripts/build_viewer.py`.
   Wall/ceiling fixtures are grey here too (export_glb `is_manipuland` excludes `place_id`
   wall/ceiling), consistent with the instability fix. Re-run both after any cull/classifier change.
3. **wall.html** — the 50-scene instability wall: each scene settled under real physics, SAGE
   (falls) vs our fix (stable), side by side. GIFs in `results/web/gifs/` (`rl/batch_render.py`);
   page by `rl/build_gif_wall.py`.
The old cannon.js **physics.html** sandbox was DROPPED on request (replaced by the viewer);
`scripts/build_physics_demo.py` remains but is unused.

**The stacking exhibit (`rl/stack_demo.py`).** The demonstration that a stability critic run under
SAGE's physics certifies the impossible. A 4-block tower takes an identical 0.5 m/s nudge: under
SAGE's physics the tower cannot be knocked over (4/4 blocks hold); under grounded the same nudge
topples it (1/4). SAGE physics comes from `rl/sage_physics.sage_step` — angular velocity clamped to
**0.5 deg/s** (SAGE's real `MaxAngularVelocity`, confirmed in Isaac), linear to 0.5 m/s, damping 10,
**clamped before position integration** (faithful PhysX order). The blocks physically cannot rotate
fast enough to topple. Tuning note: 0.5 m/s is the minimum impulse that topples the *grounded* tower
by rotation; gentler bumps leave it standing, and higher friction makes the nudged block drag its
neighbour *linearly* (which SAGE permits), so 0.5 m/s @ friction 1.0 is the clean operating point.
Honest note: the arm cannot cheaply build a precarious stack via IK (tried, too fragile), so the
tower is pre-built and the demo is the physics *response* to the disturbance, not the stacking motion.

**Critical correctness fix (`rl/sage_physics.py`).** An earlier version of every MuJoCo demo clamped
angular velocity to 0.5 **rad/s** (57× too lenient) and applied the clamp *after* `mj_step` (which
leaks rotation — a rigid pusher mechanically rotates the object before the clamp). Both were wrong.
The real cap is 0.5 **deg/s** and PhysX clamps *before* integrating position. `sage_physics.sage_step`
fixes both; `stack_demo.py` and `arm_flip.py` use it. The force-based PPO env (`env.py`) also had the
0.5-rad/s value (now corrected); this only makes the tip task harder under SAGE (already 0%) and does
not touch push, so `fair_results.json` is unaffected. The rigorous rotation proof is the Isaac
ablation (`results/isaac/ablation.json`: 0.18° at shipped vs 117° with only the angular cap removed).

## RL (isolated `.venv-rl`; see memory run-heavy-jobs-serially)
Kept out of the Isaac venv so it can't break Isaac's pins. stable-baselines3 + gymnasium + mujoco
(pybullet needs a C++ compiler we don't have — use mujoco). Franka from mujoco_menagerie in
`rl/franka/`. Key files: `rl/env.py` (abstract single-object push/tip env, SAGE vs grounded
physics), `rl/fair_study.py` (3-seed cross-eval -> `rl/fair_results.json`), `rl/render_eval.py`
(eval videos), `rl/scene_mjc.py` (MuJoCo scene from a SAGE layout + `auto_cull`), `rl/arm_demo.py`
(Franka pick-place via offline 6-DOF IK — orientation-locked, works), `rl/arm_in_scene.py`
(tabletop arm + real SAGE cup; `arm_scene.gif` is its grounded panel), `rl/stack_demo.py` (the
stacking exhibit: tower + identical nudge, SAGE stands vs grounded topples), `rl/arm_flip.py` (the
training-blocker exhibit: arm pushes a tall object, SAGE won't rotate it / grounded topples — same
scripted motion, only the object's freejoint is velocity-capped under SAGE),
`rl/instability_stats.py` (53-scene settle → 21.5% of objects fall).

**Wall-fixture fix (important for the instability number).** `scene_mjc.is_static` now treats any
object with `place_id` "wall"/"ceiling" (paintings, artwork, clocks, mirrors, sconces — ~20% of all
objects) as a static fixture, not a free rigid body. They are bolted to the wall in the real scene;
leaving them dynamic made them fall in the box reconstruction and inflated the instability rate.
This dropped the scaled number from 38% to **21.5%** (median per scene 40%→20%, bad scenes
40/54→16/53). Re-run `rl/instability_stats.py`, `rl/batch_render.py` (wall GIFs), then the page
builders after any change here.
Validation anchor: `rl/_validate_cap.py` shows MuJoCo reproduces the Isaac angular-cap split.

## Faithful Isaac scripts (the defensible anchor, serial GPU)
`scripts/ablate_physics.py` (which setting breaks which motion — angular cap), `scripts/tip_battery.py`
(controller-independent tip impossibility), `scripts/critic_masks.py` (SAGE's critic certifies
objects that then topple), `scripts/confirm_pinned.py` (as-shipped = frozen), `scripts/poll_scenes.py`
(metadata over 130 scenes), `scripts/_check_overlap.py` (mesh-level overlap truth).

## Pipeline acceptance (scripts/test_pipeline.py)
On `cf6c1dfd`: culls correctly PASS, usable PASS. The "adds-physics" check is a test-wiring quirk
(reads friction from a readback that didn't capture the grounded value) — the grounding step works
(`physics_usd.apply_props`); fix the check to get 3/3.

## Notes
- Every path resolves against the repo root (`config.repo_path`).
- No AI co-author lines on commits.
- Git-ignored, re-download on a new machine: `data/abo/`, `data/sage/kits`, `data/sage/scenes`,
  and the `.venv/` (reinstall per `docs/isaac_setup.md`).
