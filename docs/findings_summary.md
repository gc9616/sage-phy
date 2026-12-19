# Grounding SAGE's Physics — Consolidated Findings & Numbers

Reference for the final report. Each number is tagged with **where it was measured**
(Isaac = SAGE's native backend, faithful; MuJoCo = our fast experimentation layer) and whether
it is **citable-as-faithful** or **caveated**.

---

## Core thesis
SAGE's shipped physics specifically cripples **rotation-dependent** manipulation while leaving
**translation-dependent** manipulation intact — because of a 0.5 °/s angular-velocity cap baked
onto every object. Separately, the scenes SAGE certifies as "stable" are largely **not
manipulation-ready**: objects interpenetrate, are embedded in supports, and lack reach clearance.

---

## A. Dataset audit (Isaac-faithful — pure SAGE geometry, simulator-agnostic)
Manipulation-readiness critic over **all 222 local scenes** (after fixing an `is_furniture`
substring bug that had been misclassifying ~1,628 small objects — `bookdesk`, `tablet`,
`shelfbook`, `cupcounter`, etc. — as furniture; the fix *strengthened* the finding):

| metric | value |
|---|---|
| manipulands analyzed | 13,993 across 63 room types |
| overlap another object | **42.6 %** |
| embedded in support | **23.6 %** |
| "usable targets" (graspable, clear, open surface) | **2.5 %** |
| scenes with **zero** usable targets | **105 / 222 (47 %)** |

- Objects are authored interpenetrating by measurable mesh depth: **max 2.9 cm** across the 10
  mesh-audited scenes (`results/report_data/interpenetration.json`), with individual rendered+measured cases
  ranging **1.2 → 10.0 cm** (the worst being a candle-holder embedded in a shelf;
  `results/isaac/interp_*_{1.2,1.7,3.1,10.0}cm_*.png`).
- Under realistic physics (SAGE's pinning removed — friction 1e20 + heavy damping), embedded /
  overlapping objects depenetrate and **drift / tilt / fall** (Isaac `grounded_settle`).
- These are pure geometry, so MuJoCo and Isaac agree by construction.

**Data:** `results/report_data/audit_summary.json`, `audit_per_scene.csv` (222 rows),
`audit_by_room_type.csv` (52 room types); mesh interpenetration in `results/report_data/interpenetration.json`
and the labelled renders in `results/isaac/interp_*`. Reproduce: `scripts/collect_report_data.py`.

### A.1 Does SAGE handle some room contexts better? (room-context breakdown)
Usable-target rate broken down over all **52 room types** (`audit_by_room_type.csv`). There is a
real spread, and it is **semantically sensible** — simpler, flatter-surface rooms fare better than
dense kitchens — but **no room type is manipulation-ready**:

| grouping | usable targets | scenes |
|---|---|---|
| best single type (laundromat) | **14.3 %** | 1 |
| bedrooms (teen + master, weighted) | **3.7 %** | 18 |
| kitchens (all kitchen types, weighted) | **1.3 %** | 29 |
| worst single type (bar/pub) | **0.0 %** | — |

- Bedrooms are **~3× more usable than kitchens** (3.7 % vs 1.3 %) — consistent with the paper's
  nicer-looking bedroom renders — but even the *best* whole category tops out at ~14 %, and the
  headline kitchen/dining rooms (the bulk of the corpus) sit near 1 %. The context effect is real
  but second-order; the manipulation-readiness deficit is corpus-wide.

**Data:** `results/report_data/audit_by_room_type.csv` (per-room-type n_scenes, n_objects,
pct_overlap, pct_embedded, pct_usable).

## B. SAGE physics mechanism (Isaac-validated — the faithful core)
SAGE's exact per-object parameters, from its loader `data/sage/kits/isaacsim_utils.py` (lines
198–226):

| parameter | SAGE value | we model it? |
|---|---|---|
| MaxAngularVelocity | **0.5 °/s** | **yes — faithful, the headline mechanism** |
| MaxLinearVelocity | 0.5 m/s | yes |
| Linear / Angular Damping | 10.0 / 10.0 | yes |
| MaxDepenetrationVelocity | 50.0 | **no (we cap at 0.5)** — see §E |
| Static / Dynamic friction | 1e20 | no (we use realistic ~1.0) |
| ContactOffset | 0.005 | n/a |

- Isaac ablation (`results/report_data/ablation.json`): commanding 8 rad/s (458 °/s) produces only
  **0.18° in 0.5 s** under shipped physics; lifting *only* the angular cap → **117°** (vs 120° fully
  grounded). Removing the linear cap or damping alone leaves it frozen (0.18°) — so the angular cap
  is the sole culprit. A 90° turn under shipped physics takes ~3 minutes.
- MuJoCo reproduction of the angular cap is cross-validated against Isaac (`rl/archive/_validate_cap.py`).
- **The two parameters we don't model faithfully (depenetration 50, friction 1e20) both make real
  SAGE *more* frozen than our reproduction**, not less: real SAGE separates overlaps faster AND
  forbids sliding (1e20 friction ≈ no slide). So our SAGE results are a **conservative lower bound**
  on how unusable SAGE physics is — real SAGE is at least this bad, probably worse.

**Data:** `results/report_data/ablation.json` (shipped / −damping / −lin_cap / −ang_cap / grounded, each
[final angular vel, degrees rotated in 0.5 s]); SAGE parameters in `data/sage/kits/isaacsim_utils.py`
(lines 198–226); MuJoCo-vs-Isaac cap cross-validation in `rl/archive/_validate_cap.py`.

### B.1 Mass & friction audit (the proposal's original RQ1 — two honest NULL-ish results)
These are the audit deliverables from the original proposal (friction F0 test + ABO mass
plausibility). Both came back **against** the proposal's own hypotheses — which is *why* the project
pivoted to the velocity caps: mass and the friction-vs-damping question turned out not to be the
dominant problem.

- **F0 — is the 10²⁰ friction even applied? Damping masks it (Isaac, `results/report_data/f0.jsonl`).**
  One object, the sliding push under 4 settings:
  shipped **11.18 cm**, bound μ=0.5 **10.66 cm**, bound μ=10²⁰ **11.44 cm**, no-damping **16.25 cm**.
  All three friction conditions land within ~0.8 cm of each other: at the 0.5 m/s velocity cap +
  damping 10, **damping dominates and friction barely matters** (slide ≈ v/c regardless). Only
  removing damping changes the slide. So the "is 10²⁰ friction live?" question is *moot for sliding*
  — the caps/damping suppress the slide before friction can matter. (n=1 object, a spot-check, not a
  headline; the headline mechanism is the angular cap, §B.)
- **Mass plausibility — SAGE's masses are mostly fine (`results/report_data/plausibility_summary.json`,
  20 objects).** Shipped mass is **within** the ABO 5th–95th-percentile plausible range for **19/20
  (95%)** objects; only **1/20 (5%)** is out of range. The proposal's H1c predicted **>25% out of
  range** — **not supported.** Typical error is real but modest (median APE 54%, median ALDE 0.496),
  and SAGE's VLM mass is actually *better* than a uniform-density default baseline (ALDE 0.496 vs
  0.605). **Takeaway: mass estimation is not SAGE's manipulation problem** — the non-physical
  *velocity caps + friction/damping pinning* are. This null result redirects the critique to §A/§B/§I.

**Data:** `results/report_data/f0.jsonl` (F0, 4 conditions), `results/report_data/plausibility_summary.json`
(per-object + summary), ABO ranges in `data/abo_densities.json`, per-object masses/ranges in
`configs/objects.json`. Modules: `sage_phy/plausibility.py`, `sage_phy/abo.py`.

## C. Manipulation results (MuJoCo, under a faithful reproduction of the cap)
Behavior cloning from a scripted expert. grounded = realistic physics; sage = SAGE's caps. Two
environments per task: a controlled **bare-table** version and the **in-scene** version ported into
a real reconstructed SAGE scene (real table + decluttered furniture, arm mounted on the table).

**Bare-table tasks** (`manipulation_summary.json`):

| task | BC grounded | BC sage | scripted expert (g / s) |
|---|---|---|---|
| **Stacking** (translation) | **20 / 20** | **20 / 20** | 20/20 / 20/20 |
| **Slotting** (rotation, ~90°) | **12 / 20** (6.5° yaw err) | **1 / 20** (29.9° yaw err) | 17/20 (1.7°) / 1/20 (38.6°) |

**In-scene slotting — the fully-matched headline** (`slotscene_summary.json`): identical arm, real
reconstructed scene, BC pipeline **and training budget** (200 demo episodes w/ DART noise, 600
epochs) for *both* physics — only the backend differs:

| in-scene slot (real SAGE scene) | scripted expert | BC (learned) |
|---|---|---|
| **grounded physics** | **19 / 20** (3.9° yaw err) | **19 / 20** (4.2° yaw err) |
| **SAGE physics** | **2 / 20** (29.7°) | **0 / 20** (30.3°) |

- Strongest statement of the thesis: same everything, only the physics differs → grounded is fully
  solvable *and learnable* (19/20), SAGE is **unsolvable even for the hand-scripted expert** (2/20)
  and therefore unlearnable (0/20). More compute does not help: because the *expert itself* only
  clears 2/20 under the cap, scaling demo collection just produces more failed rotations to clone
  from — doubling the training budget (80→200 ep) moved grounded BC 10→19/20 but left sage BC at
  0–1/20. (The task
  itself: slot a real 24×2.5 cm book into a tight gap between two tall stacked-book neighbours, which
  requires a ~90° reorientation — the neighbours provide the lateral support that keeps the slotted
  book upright; see the Methods note on the tall-neighbour rebuild.)

**Direct mechanism measurement** — with the bare-env expert commanding the same ~90° turn, the book
actually rotates **47.8° (grounded) vs 1.2° (sage)** over the episode (~40× collapse)
(`rotation_achieved_per_seed.csv`, `physics_micro_summary.json`).

**Data:** `results/report_data/manipulation_per_seed.csv` (160 rows) + `manipulation_summary.json`
(bare tasks); `results/report_data/slotscene_per_seed.csv` (80 rows) + `slotscene_summary.json`
(in-scene slot); `rotation_achieved_per_seed.csv` + `physics_micro_summary.json` (rotation
mechanism). Reproduce: `scripts/collect_report_data.py` (bare) and `scripts/collect_slotscene_data.py`
(in-scene). Renders: `results/slotscene_rebuild/seed9000_strip.png` (grounded success) vs
`seed9000_sage_strip.png` (SAGE failure).

## D. "Training under SAGE gives much less signal / is a worse choice" — the evidence
Same conclusion as the earlier PPO work, now confirmed for BC via a second mechanism:

| evidence | grounded | sage |
|---|---|---|
| book rotation achieved (expert commands ~90°) | 47.8° | **1.2°** |
| scripted-expert ceiling — bare slot | 17/20 | **1/20** |
| scripted-expert ceiling — in-scene slot | 19/20 | **2/20** |
| BC learned-policy — bare slot | 12/20 | **1/20** |
| BC learned-policy — in-scene slot (matched budget) | 19/20 | **0/20** |
| final yaw error (slotting) | 1.7–6.5° | **29.7–38.6°** |
| stacking (translation control) | 20/20 | 20/20 |

Synthesis: an imitation learner is bounded by expert success (SAGE caps it at 1/20 for rotation);
an RL learner gets a degraded reward signal (earlier PPO finding); SAGE makes the rotation task
**genuinely unsolvable within the time budget**, so there is no useful gradient *or* demonstration
to learn from. Translation tasks are unaffected → the deficit is rotation-specific, not general.

- Methodological note: from-scratch **PPO failed on stacking (0/20 after 750k steps)** — pure
  exploration failure, which is *why* we use BC + a scripted expert. Not a physics finding.

**Data:** all rows draw from the §C files — `manipulation_summary.json` (bare),
`slotscene_summary.json` (in-scene), `rotation_achieved_per_seed.csv` + `physics_micro_summary.json`
(rotation), all in `results/report_data/`.

### D.1 Ablation — the velocity cap's effect is TRAINING-METHOD specific
The cap hurts different training methods through different channels. Shown on **stacking, a pure
translation task** (no rotation), so any degradation is the *linear* cap + damping, not the angular
cap. Figure: `results/report_data/stack_training_curves.png`; data: `stack_training_curves.csv`.

| training method | channel the cap attacks | stacking (translation) outcome under SAGE |
|---|---|---|
| **PPO (reinforcement learning)** | the **reward signal** — capped/damped objects barely respond, so the reward gradient is starved | **degraded**: reward never crosses 0 (plateaus ≈ −2 vs grounded's **+2.9**); success ceiling **18/20 at 1.2 M steps, noisy** (bounces 11–18) and never reaches 20, vs grounded **20/20 by 750 k, stable** |
| **BC (imitation)** | **demo availability** — cloning a scripted expert needs no reward | **unaffected for translation**: loss converges under both; stacking BC **20/20 under both physics** |

So for *translation*, RL is hurt (reward starved) but BC is not (it just clones demos). For
*rotation* (slotting, §C), **both** methods fail under SAGE — BC too, but for a different reason: the
scripted expert itself only clears 2/20 under the cap, so there are **no successful demos to clone**
(in-scene BC 0/20). Net framing: **the angular cap makes rotation physically impossible for any
method; the linear cap additionally starves the RL reward signal even on translation, while BC stays
robust on translation and fails on rotation only because the expert can't demonstrate it.**

**Caveats (state in the report):** the PPO curves are **single-run** curriculum logs (one seed per
condition) — a large, consistent gap, not a variance-controlled n=3 result. The BC panel is
**imitation loss (MSE), not reward** — BC has no reward signal; the point is that it converges under
both. Both panels are the *stacking* (translation) task.

**Data:** `results/report_data/stack_training_curves.{png,csv}` (PPO reward + BC loss, grounded vs
sage); raw logs `results/curriculum_stageA_stack_{grounded,sage}.log` and
`results/bc_stack_{grounded,sage}.log` (git-ignored, on-disk). BC forward-rollout media in git:
`results/slotscene_rebuild/seed9000{,_sage}.gif`+`_strip.png`, `policy_fullscene_grounded.gif`
(slotting); stacking BC rollout embedded in `results/web/bc_stack.html`.

## E. The rubber-banding / contact question (IMPORTANT caveat for the report)
Investigated rigorously (position + tilt + interpenetration + per-step velocity traced):

| | grounded | sage |
|---|---|---|
| bottom-jar horizontal slide (real `xpos`) | 1.6 cm | **7.7 cm** |
| tilt change | 0.0° | 0.0° (stays upright) |
| peak jar-to-jar interpenetration | 0.29 cm | **2.48 cm** |
| velocity sign reversal (recoil) | no | **yes** (small, ~1–2 mm position amplitude) |

- The bottom jar **genuinely translates** (real `xpos`, ~7.7 cm) and does **not** tilt or topple.
- There **is a real within-sim recoil**: the jar is shoved forward by the lifted jar dragging past
  it, then its velocity reverses sign as the contact finally releases — a genuine back-then-forward
  motion, not merely the GIF loop. (An earlier coarse position-sampling missed it because the
  recoil's *position* amplitude is tiny even though velocity clearly flips; the GIF loop adds a
  second snap on top.)
- It shoves ~5× more than grounded (7.7 vs 1.6 cm) and overshoots/recoils because our stepper's
  single velocity cap **also throttles the push-apart (depenetration) velocity**, so contacts
  resolve slowly (2.48 cm overlap vs 0.29 cm) instead of a clean bounce-off.
- **DO NOT cite this as SAGE behavior.** Real SAGE sets `MaxDepenetrationVelocity = 50` and would
  resolve like grounded (~1.6 cm, no overshoot). Our contact-depenetration is a **non-faithful
  artifact of the simplified stepper** (same class as the documented "phasing through" caveat in
  `rl/sage_physics.py`). The **rotation cap is faithful; contact-penetration is not.**

**Does the depenetration omission weaken any conclusion? No — proven by isolation.** Re-ran the
slotting task with a variant stepper that caps **only angular** velocity (linear + depenetration
cap removed entirely): still **1/20** (vs 1/20 with the full caps). The rotation findings depend
**purely on the angular cap**, which is faithful and Isaac-validated. The depenetration/linear
behavior affects only the cosmetic stacking shove (already excluded) and never a success rate, the
topple result (no interpenetration there), the audit, or the explosion test (both use grounded
physics). So the simplification is assessed, bounded, and conclusion-neutral.

**Data:** slide + interpenetration magnitudes in `results/report_data/contact_shove_per_seed.csv`
(1.61/0.29 cm grounded vs 7.69/2.48 cm sage) and `physics_micro_summary.json`. The velocity-sign
reversal (recoil) and the angular-only isolation re-run (1/20) are **traced diagnostics** confirmed
in-session from per-step `qvel`/success logs, not persisted as standalone CSVs — they are
corroborating detail, not headline numbers; the cited conclusion (exclude the shove, keep the cap)
stands on the file-backed magnitudes above.

## F. MuJoCo vs Isaac — exactly what to say
- **Isaac Sim is the faithful anchor.** All of (A) and (B) are measured in / cross-validated
  against SAGE's native backend — these *are* SAGE's real physics.
- **MuJoCo is the fast experimentation layer** for the arm manipulation (C, D) — Isaac is too slow
  for RL/BC and no arm pipeline was built there. MuJoCo reproduces SAGE's shipped parameters
  (angular + linear caps, damping); the angular cap is cross-validated against Isaac.
- **Why the engine gap is small / why this is a fair bridge:** SAGE generates *simulator-agnostic*
  scenes (geometry, not solver behavior), so scene-level findings transfer regardless of engine.
  The only SAGE-specific *physics* is the velocity caps, reproduced faithfully and anchored to
  Isaac. MuJoCo is fast enough for RL and faithful on the thing that matters.
- **The exclusion:** contact / depenetration behavior (see E) — not faithful, not to be cited
  across engines.

One-sentence version:
> The scene-geometry and rotation-cap findings are measured in or cross-validated against SAGE's
> native Isaac Sim backend; the manipulation-policy experiments run in MuJoCo under a faithful
> reproduction of SAGE's velocity caps, with contact-depenetration behavior explicitly excluded as
> a non-faithful artifact of the simplified stepper.

## G. Engineering findings worth a methods/appendix mention
- **Grasp mechanic: kinematic teleport → MuJoCo weld equality constraint.** The teleport bypassed
  the contact solver and let held objects shove up to **18–25 cm** through scene clutter; the weld
  (solved alongside contacts) cut this to **< 1 cm**. Applies to both tasks.
- **Reach ceiling → arm mounted on the table.** Floor-mounting put the required stack height ~15 cm
  past the arm's reach; the teleport grasp had hidden this (it force-placed the object regardless
  of the arm). Confirmed via IK residual sweep.
- **Horizontal side-grasp** for the fat jar (grabs the side like a hand on a can) vs a point-down
  pinch; the thin book keeps a natural point-down grasp.
- **BC on a deterministic env collapses** (stacking: 0/20 despite ~0 training MSE) — fixed with
  **DART-style noise injection** (execute perturbed action, label the clean expert action) → 20/20.
  The bare yaw-randomized slotting env did not need it; the **in-scene** slot does (0/20 → 10/20 at
  80 ep, → 19/20 at 200 ep) because its tight gap is far less forgiving of off-path drift.
- **In-scene slot rebuild — tall stacked-book neighbours.** The original short (6 cm) anchors let
  the 24 cm book topple sideways after release (scripted expert capped ~13/20). Replacing them with
  tall (~15 cm) stacked-book neighbours that wall the Y-direction lifted the expert to **19/20**.
  Three coupled changes were required (each diagnosed by rendering, not guessing): neighbours made
  *arm-transparent* (same `contype/conaffinity` as the manipuland) so the gripper can't jam on them;
  grip moved near the book's **top** so the hand rides above the neighbours; and the grasp **weld
  stiffened** (`eq_solref=[0.002,1]`) so a top-gripped book doesn't sag under its own gravitational
  torque. Env: `rl/real_slot_scene_env.py`; expert/BC: `rl/bc_slot_scene.py`.
- `is_furniture` substring bug (A) — a real classifier defect, fixed in `sage_phy/critic.py` and
  `rl/scene_mjc.py`.

**Data / code:** grasp-weld, arm-mount, side-grasp in `rl/real_scene_env.py` & `rl/arm_demo.py`;
DART in `rl/bc_stack.py` / `rl/bc_slot_scene.py`; classifier fix in `sage_phy/critic.py`.

## H. Pointers for an improved SAGE scene generator (the "closing the loop" extension)
Our critic → cull → ground pipeline is a *post-hoc* fix. A better generator should bake
manipulation-readiness into **generation**:
1. **Certify under realistic physics, not pinned physics.** SAGE passes scenes because friction
   1e20 + the velocity caps freeze everything. Require objects to stay put (drift < ε, tilt < ε)
   with the pinning removed.
2. **No interpenetration / embedding at placement time** (AABB or mesh check). This alone fixes the
   42.6 % overlap / 23.6 % embedding that cause explosions under real physics.
3. **Enforce reach clearance and ≥ N graspable targets per scene** (47 % currently have zero) —
   open surface + a robot-reach radius free of clutter around at least one graspable object.
4. **Use the cheap metadata proxy + expensive physics ground-truth** two-tier check (as in
   `sage_phy/critic.py`) so readiness can be filtered at generation time without a full sim per
   candidate.
5. **Don't let the velocity caps mask instability** — generate scenes that are stable *without* the
   caps, so they transfer to any downstream simulator / real robot.

This closes the loop: SAGE generates + certifies (under pinned physics) → our extension shows those
scenes fail for manipulation → an improved generator produces scenes that pass a
manipulation-readiness criterion.

---

## I. Interpenetration → instability (CITE THE ISAAC REAL-MESH NUMBERS, not the MuJoCo box ones)
Settled real scenes under **realistic physics** (SAGE's pinning removed), measured per-object drift
and tilt. Measured in BOTH engines — and they disagree in magnitude, which matters:

**Isaac Sim, REAL MESHES (faithful — cite this), `isaac_instability_*.csv`, 189 / 222 scenes,
11,434 objects.** Report the MEDIAN (typical object) and fractions — a handful of objects get
solver-ejected to metre scale and wreck the mean (see caveat), so means are not citable magnitudes:

| | interpenetrating (flagged), n=5,988 | clean, n=5,446 | ratio |
|---|---|---|---|
| **median drift** | **0.23 cm** | **0.01 cm** | ~23× |
| frac drift > 1 cm | **25.5 %** | 8.7 % | ~2.9× |
| frac tilt > 20° | **10.4 %** | 4.4 % | ~2.4× |
| frac "flier" > 1 m | **4.4 %** | 1.9 % | ~2.3× |

**MuJoCo, BOX proxies (DO NOT cite the magnitudes — box-proxy artifact):** flagged objects showed
mean 51 cm, 47 % flying > 10 cm, peak velocity ~40 m/s. Real meshes overlap far less than blocky
box reconstructions, so the box version **dramatically over-states** the violence. The MuJoCo
"explosion" (objects flying) is largely an artifact of the box reconstruction, not SAGE.

**What's robust (cite):** across **189 scenes / ~11.4 k objects (85 % of the corpus)**, flagged
(interpenetrating) objects are **2.4–2.9× more likely to move, tilt, or fly off** than clean ones
under realistic physics, in SAGE's own Isaac backend with real meshes — and the cheap metadata flag
predicts it, including the catastrophic fliers (4.4 % vs 1.9 %). But the *typical* object is stable
(median drift 0.01–0.23 cm):
this is **not a wholesale explosion** — most placements hold, a meaningful interpenetrating minority
destabilize. Two distinct failure modes: (a) graded drift/tilt the flag predicts, and (b) a few-%
tail of objects with no valid support that fly metres (a solver-ejection artifact in magnitude, but
a real count of physically-invalid placements). Frame it as "interpenetrating objects destabilize at
2.5–3× the rate and the cheap flag predicts it," anchored to these medians + fractions.

(Caveat: Isaac ran with a Warp/CUDA driver fallback on this laptop (CPU path); treat it as a
best-available faithful estimate. The clean-vs-flagged contrast is unambiguous and held dead-steady
from 8 → 189 scenes. The remaining 33 / 222 scenes were not run (Isaac hit repeated CPU-path memory
crashes on this laptop; 85 % coverage with a stationary result makes the rest immaterial). The
metre-scale drifts are a solver-ejection artifact — reported as a *count* of invalid placements
(frac > 1 m), never as a magnitude. This is why we report medians, not means.)

**Data:** Isaac real-mesh (cite these) — `results/report_data/isaac_instability_summary.json`
(robust stats: median, fractions, flier count), `isaac_instability_per_object.csv` (11,434 rows),
`isaac_instability_per_scene.csv` (189 scenes). The 6-scene pilot is preserved at
`results/report_data/_bak_isaac_*`. Reproduce / extend: `scripts/isaac_instability_accum.py`
(resumable, checkpoints per scene). MuJoCo box-proxy (do NOT cite magnitudes) — `explosion_summary.json`,
`explosion_per_object.csv` (1,616 rows), `explosion_per_scene.csv` (32 scenes). MuJoCo via
`scripts/collect_report_data.py`.

## J. Method vetting — what is robust vs. setup-dependent (report honestly)
**Robust findings (NOT artifacts of our setup):**
- Dataset geometry audit (§A) — pure SAGE layout geometry, no physics, no arm. Engine-agnostic.
- Interpenetration → explosion (§I) — realistic physics, standard solver, not our caps.
- Angular cap 0.5 °/s and its effect (§B) — SAGE's actual parameter, Isaac-validated.
- The *qualitative contrast* that rotation degrades while translation does not (§C/D) — holds
  regardless of the exact arm/grasp, because it follows directly from the angular cap.

**Setup-dependent (report as "under our pipeline", not as universal constants):**
- Exact manipulation success rates (20/20, 12/20, 1/20) — depend on our arm, grasp mechanic, BC
  pipeline, task geometry. The *contrast* is robust; the *numbers* are pipeline-specific.
- Anything about contact separation / the 7.7 cm shove / "rubber-band" recoil (§E) — a real sim
  event but a **non-faithful artifact** of the simplified stepper's single velocity cap. Never a
  universal or SAGE claim.

## K. Everything that made the original scenes unusable → critic/generator requirements
What we had to fix falls in two categories. Only the first are *scene* defects a critic should enforce.

**Scene-readiness requirements (true scene defects — a critic/generator SHOULD enforce these):**
1. **No interpenetration / embedding.** 42.6 % overlap, 23.6 % embedded (§A); interpenetrating
   objects destabilize under realistic physics (§I — Isaac real meshes, 189 scenes: flagged objects
   drift/tilt/fly at **2.4–2.9× the rate** of clean ones; median drift 0.23 cm vs 0.01 cm, frac tilt
   >20° 10.4 % vs 4.4 %). *Requirement: objects must not start overlapping each other or embedded in
   supports.*
2. **Stability under realistic physics, not pinned physics.** SAGE certifies stability with friction
   1e20 + velocity caps that freeze everything; remove the pinning and objects drift/tilt/fall.
   *Requirement: an object must stay put (drift < ε, tilt < ε) with the caps/pinning removed.*
3. **Reach clearance + ≥1 graspable target.** 47 % of scenes have zero usable targets (§A).
   *Requirement: at least one graspable object on an open surface with a clear robot-reach radius.*
4. **A valid, adequate support surface.** Objects must rest on a real stable surface large enough to
   host the manipulation (we repeatedly hit scenes whose only nearby surface was too small/cluttered
   to work over). *Requirement: a support surface of sufficient size + clearance for the task.*

**Our-experiment engineering (methods to run the study — NOT scene defects, do not attribute to SAGE):**
- Weld-constraint grasp (our grasp mechanic; the teleport that preceded it was our bug).
- Arm mounted on the table (forced by THIS arm's reach envelope, not a scene property).
- Horizontal side-grasp, DART noise injection, BC-vs-PPO choice.
These belong in Methods/Appendix; they are how we measured, not what SAGE got wrong.

## L. Controlled topple test — SAGE objects cannot fall over (FAITHFUL, citable)
A single tall jar on a floor, given the same sideways shove, stepped under realistic physics vs.
the real `sage_step` (0.5 °/s angular cap). Unlike §E this **is** faithful SAGE behavior (uses the
cap we validated, not the depenetration simplification), so it IS citable.

| shove (m/s) | grounded max tilt | SAGE max tilt |
|---|---|---|
| 0.4 | 5.7° | 0.0° |
| 0.6 | 76.7° (topples) | 0.0° |
| 0.8 | 92.9° (falls flat) | 0.0° |
| 1.0 | 93.1° | 0.0° |
| 1.2 | 93.2° | 0.0° |
| 1.5 | 93.7° | 0.0° |
| 2.0 | 92.7° | 0.0° |

Data: `results/report_data/topple_vs_shove.csv`. **SAGE physics cannot topple an object at any
shove magnitude** — the angular cap forbids the rotation. This is the rotation-cap thesis shown on
the simplest everyday event, and it is the cleanest single illustration of why SAGE's shipped
physics is unsuitable for anything involving object dynamics or manipulation.

---

## Data manifest — every claim → its file

**`results/report_data/`** (reproducible via `scripts/collect_report_data.py` unless noted):
| file | rows | backs |
|---|---|---|
| `audit_summary.json` + `audit_per_scene.csv` | 222 | §A dataset audit |
| `audit_by_room_type.csv` | 52 | §A.1 room-context breakdown |
| `isaac_instability_summary.json` + `_per_object.csv` + `_per_scene.csv` | 11,434 / 189 | §I (Isaac real-mesh, **cite these**: median + fractions) · via `scripts/isaac_instability_accum.py` |
| `explosion_summary.json` + `_per_object.csv` + `_per_scene.csv` | 1,616 / 32 | §I (MuJoCo box-proxy — magnitudes **not** citable) |
| `manipulation_summary.json` + `manipulation_per_seed.csv` | 160 | §C/D bare-table stacking + slotting |
| `slotscene_summary.json` + `slotscene_per_seed.csv` | 80 | §C/D **in-scene slotting** · via `scripts/collect_slotscene_data.py` |
| `rotation_achieved_per_seed.csv` | 20 | §C/D rotation mechanism (47.8° vs 1.2°) |
| `contact_shove_per_seed.csv` + `physics_micro_summary.json` | 20 | §E slide / interpenetration |
| `topple_vs_shove.csv` | 14 | §L controlled topple test |
| `plausibility_summary.json` | 20 | §B.1 mass plausibility (5 % out of range; ALDE/APE) · via `sage_phy/plausibility.py` |

**Other locations:**
- `results/report_data/ablation.json` — §B angular-cap ablation (0.18° → 117°).
- `results/report_data/f0.jsonl` — §B.1 F0 friction test (4 conditions, slide distance).
- `configs/objects.json` + `data/abo_densities.json` — §B.1 per-object masses/ranges + ABO density percentiles.
- `data/sage/kits/isaacsim_utils.py` (L198–226) — §B SAGE's exact physics parameters (source of truth).
- `results/report_data/interpenetration.json` + `results/isaac/interp_*` renders — §A mesh interpenetration (max 2.9 cm; worst rendered 10 cm).
- `rl/archive/_validate_cap.py` — §B MuJoCo-vs-Isaac cap cross-validation.
- `results/slotscene_rebuild/seed9000_strip.png` (grounded ✓) & `seed9000_sage_strip.png` (SAGE ✗) — §C in-scene renders.

**Traced diagnostics (in-session, not persisted as CSVs — corroborating, not headline):** the §E
velocity-recoil sign-flip and the angular-only-cap isolation re-run (still 1/20); the §G 18–25 cm
teleport-penetration and reach-ceiling measurements. Each is reproducible from the cited env/script
but was a diagnostic step, not a reported number.

---

# M. Methods — how every result was actually produced (detailed)

This is the full procedure behind each number above, with exact parameters and file pointers, so the
report's Methods section can be written from it directly. Two engines are used: **Isaac Sim 5.0**
(SAGE's native backend — the faithful anchor) and **MuJoCo** (fast layer for the arm/RL work). What
runs where is stated per item.

## M.1 Source of SAGE's physics parameters
All "SAGE physics" values are read directly from SAGE's shipped Isaac loader
`data/sage/kits/isaacsim_utils.py` (per-object, L198–226): `MaxAngularVelocity=0.5` (deg/s),
`MaxLinearVelocity=0.5` (m/s), `Linear/AngularDamping=10.0`, `MaxDepenetrationVelocity=50.0`,
static/dynamic friction `1e20`, `ContactOffset=0.005`. Doors/frames instead get friction `2.0`
(L330, L418) and a joint-drive `TargetVelocity` path (L183) — i.e. SAGE already splits "interactive"
parts (realistic) from free manipulands (pinned). No flag, config, or README anywhere in
`data/sage/` removes the caps; SAGE's own demo loader (`load_isaacsim_demo.py`) inherits them and
reports a "stability ratio" computed under them.

## M.2 Scene manipulation-readiness audit (§A, §A.1) — Isaac-agnostic geometry, CPU
Implemented in `sage_phy/critic.py`, run over all 222 local SAGE layouts.
- **Parsing.** Each layout JSON is flattened to per-object records (id, type, position, bbox
  dimensions, parent/support). Furniture vs manipuland is decided by `is_furniture(o)`: a keyword
  set, where size-ambiguous keywords (desk/table/shelf/bench/island/counter/stand) must ALSO exceed
  a per-keyword horizontal size gate — this fixed a substring bug that had misclassified ~1,628
  small objects (`bookdesk`, `tablet`, `shelfbook`, …) as furniture. The fix *strengthened* the
  audit (more small objects correctly counted as manipulands).
- **Metadata tier (free, CPU):** an object has a *physics defect* if (a) **embedded** — its bbox base
  sits more than `EMBED_TOL = 0.01 m` below its support's top surface; or (b) **overlapping** — its
  AABB interpenetrates another manipuland's by more than `OVERLAP_TOL = 0.005 m` in BOTH the xy and z
  tests (`_xy_overlap`/`_z_overlap`). A **usable target** = defect-free AND graspable
  (`grasp_w ≤ 0.10 m`) AND resting on an open horizontal surface. (The AABB overlap metric
  over-reports vs true mesh overlap — stated as a caveat; Isaac real meshes in §I are the faithful
  check.)
- **Outputs:** `audit_per_scene.csv` (222), `audit_summary.json`, `audit_by_room_type.csv` (52 room
  types, weighted by object count). Reproduce: `scripts/collect_report_data.py`.
- **Headline numbers:** 13,993 manipulands; 42.6 % overlap, 23.6 % embedded, 2.5 % usable, 105/222
  scenes with zero usable targets. Room context: bedrooms 3.7 % vs kitchens 1.3 % usable (weighted).

## M.3 Angular-velocity-cap mechanism (§B) — Isaac (faithful) + MuJoCo (reproduction)
- **Isaac ablation (`results/report_data/ablation.json`).** A single rigid body is given a velocity-drive
  command of 8 rad/s (458 deg/s) and stepped 0.5 s under five configs: shipped; −damping; −lin_cap;
  −ang_cap; fully grounded. Recorded = [final angular velocity, degrees actually rotated in 0.5 s].
  Result: shipped rotates **0.18°**; removing the angular cap alone → **117°** (grounded 120°);
  removing damping or the linear cap alone leaves it frozen (0.18°). ⇒ the **angular cap is the sole
  cause**, and a 90° reorientation needs ~3 min under shipped physics.
- **MuJoCo reproduction (`rl/sage_physics.py`).** `sage_step` post-processes `qvel` each substep:
  clip linear speed to `LIN_CAP = 0.5`, clip angular speed to `ANG_CAP = radians(0.5)`, then apply
  damping `qvel *= max(0, 1 − ANG_DAMP·dt)` with `ANG_DAMP = 10`. Cross-validated against Isaac in
  `rl/archive/_validate_cap.py`. This is the exact stepper used for all MuJoCo "sage" conditions below.
- **Faithfulness boundary:** the angular cap is faithful (Isaac-validated). Our single-cap stepper
  also throttles contact depenetration (real SAGE uses 50), so contact-separation behavior is NOT
  faithful (see §E) — excluded from all cited magnitudes.

## M.4 Mass & friction audit (§B.1) — Isaac (F0) + CPU (plausibility)
- **F0 (`results/report_data/f0.jsonl`).** One real SAGE cup performs a scripted sliding push (kinematic
  pusher, stroke s=0.1 m, release speed v=0.5 m/s) under 4 physics settings: (a) shipped, (b) bound
  material μ=0.5, (c) bound material μ=1e20, (d) shipped friction with damping+cap removed. Final
  slide: a 11.18, b 10.66, c 11.44, d 16.25 cm → a/b/c indistinguishable ⇒ damping dominates,
  friction is moot for sliding under the caps. (n=1, spot-check.)
- **ABO densities (`data/abo_densities.json`, `sage_phy/abo.py`).** From the Amazon Berkeley Objects
  listings, for each product category with ≥30 listings reporting both weight and item dimensions,
  compute effective density = weight / (w·l·h bbox); keep the 5th/50th/95th percentiles.
- **Plausibility (`sage_phy/plausibility.py`, `configs/objects.json` → `plausibility_summary.json`).**
  20 hand-mapped SAGE objects (10 train / 10 test), each with its SAGE layout mass and an ABO-derived
  plausible mass range = ρ-percentiles × the object's bbox volume. Classify shipped mass below/within/
  above; score error with Gen2Physics metrics ALDE = |ln m − ln m̃| and APE = |m − m̃|/m̃ vs the range
  median. Result: 19/20 within range (5 % out, vs H1c's predicted >25 %); median APE 54 %, ALDE 0.496;
  uniform-density default baseline is worse (ALDE 0.605). ⇒ mass is not the problem.

## M.5 Arm manipulation — stacking & slotting (§C, §D) — MuJoCo
Common rig (built from a Franka Panda in `rl/`):
- **Scene.** Bare-table envs use a synthetic table; in-scene envs reconstruct a real SAGE scene
  (`20251213_194407_layout_ec862ce1`) via `arm_stack_full_scene.build()` — real table + furniture,
  decluttered, with the arm **mounted on the table** (`ARM_BASE_POS`, because a floor-mount cannot
  reach the task height). For slotting we additionally clear only the manipulands on the working
  table surface ("for simplicity"; the rest of the scene stays).
- **Grasp mechanic.** A **MuJoCo weld equality constraint** between hand and object, activated when
  the grasp point is within `CAPTURE_R = 0.035 m` and the gripper is closing. The relative pose is
  captured via `mju_negPose`/`mju_mulPose` so the object is held rigidly *by the contact solver*
  (balanced against collisions) — this replaced an earlier kinematic teleport that let held objects
  penetrate clutter by 18–25 cm. Stacking uses a horizontal **side-grasp** (directional IK,
  `_find_side_grasp`); slotting grips near the **top** of the book with a **stiffened** weld
  (`eq_solref=[0.002,1]`) so the tall book does not sag under gravity torque.
- **Physics conditions.** `grounded` = `mujoco.mj_step` (realistic); `sage` = `sage_step` (M.3).
  Everything else identical between the two — only the stepper differs.
- **Scripted experts** (`rl/script_real_scene_stack.py`, `rl/bc_slot_scene.py::Expert`): phase state
  machines (approach → descend → grasp → lift → transport → insert/stack → release → retreat) driving
  a 5-D action (3 hand-velocity, 1 yaw, 1 gripper) through incremental IK.
- **Behavior cloning.** MLP (128-128, tanh), obs z-scored, trained on expert (obs→action) pairs with
  **DART-style noise injection**: execute `expert_action + N(0, 0.15)` on the motion channels but
  label the clean expert action for the perturbed state actually visited. Essential on these
  (near-)deterministic envs — without it BC matches the expert along its own path (mse≈0.004) yet
  scores 0/20 driving itself, because it never sees off-path recovery. In-scene slotting needed 200
  demo episodes × 600 epochs to reach ceiling.
- **Slotting task design.** Insert a real 24×2.5 cm book into a tight gap (`GAP = thin_axis·1.3`)
  between two tall stacked-book neighbours — the gap forces a ~90° reorientation, the tall neighbours
  wall the book against toppling after release. Neighbours are made arm-transparent (same
  contype/conaffinity as the manipuland) so the gripper cannot jam on them.
- **Eval protocol.** 20 fixed seeds; success = object placed within position+yaw tolerance AND
  upright (`_tilt() < 20°`, added so a toppled book is not scored as placed). Outputs:
  `manipulation_summary.json` (bare), `slotscene_summary.json` (in-scene), via
  `scripts/collect_report_data.py` and `scripts/collect_slotscene_data.py`.
- **Results.** Stacking (translation): 20/20 both physics. Slotting (rotation): bare BC 12/20 vs
  1/20; in-scene BC 19/20 vs 0/20, scripted 19/20 vs 2/20. Rotation achieved when commanding 90°:
  47.8° grounded vs 1.2° sage.
- **Why BC, not PPO.** From-scratch PPO failed even on stacking (0/20 after 750k steps) — an
  exploration failure, not a physics one — so a scripted expert + BC is the clean instrument. (The
  proposal had listed learned policies as out-of-scope/future work; see §N.)

## M.6 Interpenetration → instability (§I) — Isaac real meshes (faithful)
`sage_phy/critic.py::grounded_settle`, driven by the resumable `scripts/isaac_instability_accum.py`.
- **Procedure per scene.** Load the real-mesh scene in Isaac; **strip SAGE's pinning** on every rigid
  body — `Linear/AngularDamping→0`, `Max Linear/AngularVelocity→1e8`, static/dynamic friction→0.5;
  `play`, one init step, record each object's USD geometry-centroid + up-axis; step `seconds/dt`
  (seconds=1.5); re-measure. `drift_m` = centroid displacement, `tilt_deg` = angle between before/
  after up-axes. Centroid is read from USD geometry (not the tensor view), which avoids a
  body→centroid offset drift bug.
- **Flag.** Each object is tagged flagged (interpenetrating = embedded or overlapping, from the
  metadata tier M.2) vs clean, so the result tests whether the cheap flag predicts real instability.
- **Robust stats.** A few objects with no valid support get solver-ejected to metre scale and wreck
  the mean, so the summary reports the **median** + fractions (frac drift >1 cm, >10 cm, flier >1 m;
  frac tilt >20°) — never the mean as a magnitude. Checkpointed after every scene; accumulates across
  runs; a lockfile prevents two Isaac processes at once.
- **Coverage & result.** 189/222 scenes, 11,434 objects (the sweep was paced in small batches with
  rest between to protect the laptop; it stopped at 85 % when Isaac began failing to allocate memory
  on boot — the result was stationary from scene 8, so the remaining 33 are immaterial). Flagged
  objects move/tilt/fly at **2.4–2.9×** the clean rate; flagged median drift 0.23 cm vs 0.01 cm,
  frac tilt >20° 10.4 % vs 4.4 %, flier >1 m 4.4 % vs 1.9 %. The *typical* object is stable (median
  ~0) — not a wholesale explosion; a meaningful interpenetrating minority destabilizes.
- **MuJoCo box-proxy counterpart (`explosion_*`, `scripts/collect_report_data.py`):** same idea on a
  box reconstruction; magnitudes are inflated by the blocky geometry and are **not** cited — only the
  Isaac real-mesh numbers are.
- **Engine caveat.** Isaac ran on the CPU/Warp fallback (no CUDA driver on this laptop); treated as a
  best-available faithful estimate. The clean-vs-flagged contrast held steady 8 → 189 scenes.

## M.7 Controlled topple test (§L) — MuJoCo, faithful cap
A single tall jar on a plane gets an identical sideways shove at 7 magnitudes (0.4–2.0 m/s), stepped
under grounded `mj_step` vs `sage_step`. Max tilt recorded. Grounded topples at ≥0.6 m/s (up to 93°);
SAGE stays 0.0° at every magnitude — the angular cap forbids the rotation. This uses only the
faithful angular cap (no contact depenetration), so it **is** citable. Data: `topple_vs_shove.csv`.

## M.8 The rubber-banding / depenetration caveat (§E) — MuJoCo, NON-faithful
During stacking the bottom jar visibly shoves and recoils. Traced: it genuinely translates (~7.7 cm
sage vs 1.6 cm grounded) and the velocity sign genuinely reverses (real recoil, not a GIF loop), but
the magnitude is a **non-faithful artifact** of our single-cap stepper throttling depenetration
(real SAGE uses MaxDepenetrationVelocity=50 and would resolve cleanly). Proven conclusion-neutral: an
angular-cap-only stepper (linear+depenetration removed) still gives slotting 1/20. So the omission
never touches a success rate, the topple test, the audit, or the instability result. **Never cited as
SAGE behavior.**

# N. Coverage vs. the original proposal (what we did, swapped, and dropped)
The executed project **followed the audit's evidence and pivoted** from the proposal's mass/friction
+ push/lift + transfer-gap plan to a velocity-cap + scene-readiness + stacking/slotting + instability
plan. The report should frame this as "the audit redirected the study," because the two Tier-1 audit
results (§B.1) came back against the proposal's own hypotheses: friction is moot for sliding (damping
dominates) and SAGE's masses are 95 % plausible — so the dominant non-physical setting is the
**angular velocity cap**, which the proposal had listed only as one audited parameter.

| Proposal deliverable (tier) | Status in this project |
|---|---|
| Audit: intended vs applied params + F0 (RQ1, T1) | **Done** — §B, §B.1, §M.1/M.3/M.4; `ablation.json`, `f0.jsonl` |
| Plausibility: in-range share, ALDE/APE (RQ1 H1c, T1) | **Done** — §B.1; `plausibility_summary.json` (null result: 5 % out, not >25 %) |
| Property assigner / ABO ranges / annotated objects (Stage 2, T1) | **Done** — `sage_phy/{abo,plausibility,assigner}.py`, `configs/objects.json`, `data/abo_densities.json` |
| Physics "loader" that grounds a scene (Stage 2, T1) | **Done, repurposed** — `grounded_settle` unpins a scene to realistic physics (§M.6); not the full per-source material-binding loader |
| Validation vs closed form (gate G4, T1) | **Partial** — angular cap Isaac-validated (§B); F0 slide recorded; the push slide-vs-v²/2μg gate not written up |
| E1 tolerance regions (RQ2, T1/2) | **Replaced** — by the task battery (translation survives, rotation does not) |
| E2 transfer gap, 4 property sources (RQ3, headline, T1) | **Replaced** — headline is the angular-cap rotation collapse + grounded-vs-sage learning contrast (§C/D), not a 4-source push transfer gap |
| E2 ablations (RQ4, T2) | **Reframed** — the Isaac `ablation.json` isolates which *cap* matters (angular), not which property source |
| Failure categories / force margin (T2) | **Partial** — slotting failure modes described (topple/grasp-miss/jam); no force-margin table |
| Learned policies | Proposal: out of scope / future work. **Now central** (BC) — must be re-scoped in the report |
| Scene-readiness audit, interpenetration→instability, topple | **New** — not in the proposal; now core results (§A, §I, §L) |

**Net:** the audit (RQ1) is fully covered and then some; the consequence experiments were replaced by
a stronger, more direct line (an entire task category is physically impossible under the cap, shown
end-to-end). The push/lift tolerance+transfer-gap sweeps (E1/E2) and a force-margin table are the
genuine omissions — defensible given the pivot, but the report must say so plainly rather than imply
the proposal plan was executed.
