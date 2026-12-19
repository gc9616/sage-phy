# Project history — how "Grounding SAGE's Physics" evolved

A chronological record of the project, written so the reasoning behind each pivot is preserved rather
than silently overwritten. This consolidates the former `docs/demo_plan.md` and `docs/HANDOFF.md`.

- **Current results, numbers, methods, data locations:** `docs/findings_summary.md` (canonical).
- **Setup / bring-up / testing:** `docs/setup.md`.
- **The original plan:** `docs/proposal.pdf`.

Each phase below is tagged **[CURRENT]** or **[SUPERSEDED]**. Superseded phases are kept because they
explain *why* the project is where it is; their specific numbers should **not** be cited — use
`findings_summary.md`.

---

## Phase 0 — The proposal  [SUPERSEDED as the plan; audit portion survives]
*(docs/proposal.pdf, Nov 2026)*

The proposal framed a three-stage study: **Audit** the physics a SAGE scene actually runs with →
**Ground** it with ABO-derived mass/friction ranges → measure the **Consequence** via two primitives
(a sliding push, a parallel-jaw lift), mapping tolerance regions (E1) and a controller **transfer gap**
across four property sources + three ablations (E2). The headline was to be the push transfer gap; a
closed-form validity gate (G4) had to pass first. Learned policies were explicitly out of scope.

**Why we moved on:** the audit (Phase 1) came back *against* the proposal's own hypotheses — mass is
mostly plausible and friction is moot for sliding — so the mass/friction + transfer-gap framing was
not where the signal was. See `findings_summary.md` §N for the full proposal-vs-executed mapping. The
`sage_phy` package (`experiments.py`, `sources.py`, `physics_usd.py`, `closed_form.py`, E1/E2 CLI)
still implements this pipeline and the audit stage genuinely ran.

---

## Phase 1 — "Grounding + cull", PPO demo era  [SUPERSEDED]
*(the former demo_plan.md + HANDOFF.md, early–mid Dec 2026)*

The thesis sharpened to: SAGE certifies scenes with a **static-stability critic run under its own
non-physical physics** (friction 1e20, damping 10, velocity caps 0.5), which (a) makes manipulation
policies hard to train and (b) masks real instability. The proposed fix: a cheap **cull-unstable +
ground-the-physics** pipeline (`sage_phy/critic.py`: `grounded_settle`, `cull_unstable`).

Key engineering milestones from this phase (still valid):
- **Isaac backend geometry-frame bug fix.** SAGE bakes geometry into world-space verts with an
  identity body frame; the backend had assumed the body frame was the object, which placed the pusher
  at the origin and flung objects ~24 cm (false "explosions"). Fixed in `sage_phy/backends/isaac.py`;
  details in `docs/setup.md`. *Any Isaac push result before this fix is invalid.*
- **Stage-1 audit readback** (`results/isaac/readback.json`): confirmed friction 1e20, damping 10,
  caps 0.5 are what SAGE runs.
- **The angular-cap ablation** (`scripts/ablate_physics.py`, `results/isaac/ablation.json`): shipped
  physics rotates an object 0.18°; removing *only* the angular cap → 117°. This became the headline
  mechanism and carried through to [CURRENT].

**Results reported in this phase — SUPERSEDED, do not cite:**
- A PPO study (abstract single-object MuJoCo env, `rl/archive/env.py`, `rl/archive/fair_study.py`):
  push train-SAGE 15 % vs train-grounded 79 %; tip-over 0 % (SAGE) vs 100 % (grounded).
- An embodied-pusher PPO cross-eval (`rl/archive/pusher_*`): tip 100 % grounded vs ~50 % SAGE-trained.
- A scaled **MuJoCo box-reconstruction** instability number: 21.5 % of objects fall across 53 scenes.
- A 3-page demo-day website (`results/web/`: `results.html`, `viewer.html`, `wall.html`) led by a
  "task battery" (translation survives SAGE's caps, balance/orientation does not), the stacking
  disturbance exhibit, and arm-usability clips.

**Why we moved on from the Phase-1 numbers:**
- **PPO → behaviour cloning.** From-scratch PPO was an exploration gamble (it failed outright on
  stacking, 0/20 after 750k steps). A scripted expert + BC is a cleaner, more direct instrument for
  "is this task achievable under the physics at all," so the final manipulation evidence is BC.
- **MuJoCo box-proxy → Isaac real meshes.** The 53-scene / 21.5 % instability number used a blocky box
  reconstruction that over-penetrates and inflates magnitudes. It was replaced by a faithful **Isaac
  real-mesh** sweep (189 scenes) reporting medians + fractions. The box numbers are explicitly *not*
  citable (findings §I).
- **Abstract single-object env → in-scene tasks.** The final tasks run in a real reconstructed SAGE
  scene (arm on the table, real furniture), not an abstract one-object env.

The demo website still exists and is pushed (`results/web/`), but its PPO tables reflect Phase-1
numbers; treat the *mechanism* exhibits (stacking disturbance, tip impossibility) as current and the
PPO tables as historical.

---

## Phase 2 — The pivot  [CURRENT rationale]
*(mid Dec 2026)*

Two audit results, run late, settled the direction (findings §B.1):
- **F0 (friction):** under the 0.5 velocity cap + damping 10, an object slides ~11 cm whether friction
  is 0.5, 1e20, or anything else — **damping dominates, friction is moot for sliding.** The whole
  "is 1e20 friction applied?" question is immaterial to outcomes.
- **Mass plausibility:** SAGE's VLM masses are within the ABO 5–95 % plausible range for **19/20**
  objects (proposal predicted >25 % out; actual 5 %), and beat a uniform-density baseline.

So mass and friction were **not** the problem. The one non-physical setting that demonstrably changes
what a robot can do is the **0.5 °/s angular-velocity cap**. The project refocused on characterizing
*its* consequence, plus the scene-readiness and instability evidence.

---

## Phase 3 — Final results  [CURRENT]
*(late Dec 2026 — full detail in `docs/findings_summary.md`)*

- **Scene manipulation-readiness audit**, all 222 scenes (§A): 42.6 % of manipulands overlap, 23.6 %
  embedded, only 2.5 % usable targets, 47 % of scenes have zero. Room-context: bedrooms ~3× kitchens,
  none ready (§A.1).
- **Angular-cap mechanism** (§B), Isaac-validated; MuJoCo reproduction in `rl/sage_physics.py`.
- **Mass & friction audit** (§B.1) — the two null results above.
- **Behaviour-cloned manipulation** (§C/D): stacking (translation) 20/20 under both physics; slotting
  (rotation, ~90°) — bare 12/20 vs 1/20; **in-scene 19/20 grounded vs 0/20 SAGE**, identical pipeline
  and budget, only the backend differs. The tall-neighbour slotting rebuild is in §G/§M.5.
- **Interpenetration → instability** in Isaac with real meshes (§I/§M.6): 189/222 scenes, 11,434
  objects; flagged (interpenetrating) objects drift/tilt/fly at 2.4–2.9× the clean rate; the typical
  object is stable (not a wholesale explosion).
- **Detailed methods** per result: §M. **Proposal coverage / deviations:** §N.

### Current repository state
- Live manipulation code: 12 modules in `rl/` (envs, scripted experts, BC, scene reconstruction).
- Abandoned experiments archived in `rl/archive/` (PPO env/studies, pushers, old renderers, diag
  scripts) — see `rl/archive/README.md`.
- The `sage_phy/` package: `critic.py` (audit + grounded_settle + cull), `abo.py`, `plausibility.py`,
  `backends/` (analytic + isaac), plus the proposal-era E1/E2 pipeline (kept, not the final evidence).
- Report data: `results/report_data/`; figures: `results/report_figures_isaac/`,
  `results/slotscene_rebuild/`; demo site: `results/web/`.
- Known hardware limit (Isaac boot on this 15.6 GB laptop) documented in `docs/setup.md`.

---

## Dead ends ruled out by testing (don't revisit)
- **Friction as the cause** — PhysX clamps/ignores it and damping dominates sliding anyway.
- **Force-controlled push "fixes" training** — the object still moves; not the blocker.
- **Policy-corruption framing for push** — push trains fine under both physics (translation is
  unaffected by the cap); the deficit is rotation-specific.
- **PPO from scratch** — exploration failure, not a physics finding; use BC + scripted expert.
- **Arm building a precarious stack via IK** — too fragile; the stacking exhibit pre-builds the tower
  and shows the physics *response* to a disturbance.
