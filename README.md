# sage-phy: Manipulation-Readiness for Agentic Scene Generation

CS 6672 final project.

> ## ⚠️ Status (Dec 2026) — read this first
> **The project pivoted from the original proposal plan, and the repo was reorganized.** The
> single source of truth for current results, numbers, methods, and data locations is
> **[docs/findings_summary.md](docs/findings_summary.md)** (§M = detailed methods, §N = exactly what
> changed vs. the proposal and why).
>
> **Why we moved on from the plan described below:** the proposal centered on an ABO mass/friction
> grounding + push/lift **transfer-gap** study (E1/E2). The Stage-1 audit then came back *against*
> its own hypotheses — SAGE's masses are 95 % plausible and friction is moot for sliding (damping
> dominates) — so **mass/friction were not the problem.** The dominant non-physical setting is the
> **0.5 °/s angular-velocity cap**, so the work pivoted to: a scene manipulation-readiness audit
> (222 scenes), the angular-cap mechanism (Isaac-validated), **behaviour-cloned stacking vs. slotting**
> (translation survives the cap, rotation is impossible), and an **Isaac real-mesh instability** sweep
> (189 scenes). The `sage_phy` E1/E2/push-lift pipeline and the PPO results below were **not the final
> line of evidence**; they are retained here for history, not deleted.
>
> **Repo reorg (Dec 2026):** `rl/` was pruned from 53 to the 12 live modules; the ~41 abandoned
> experiment scripts now live in **`rl/archive/`** (see its README); abandoned PPO `.zip` checkpoints
> and scratch/backups were removed (recoverable from git history). The former `HANDOFF.md`,
> `demo_plan.md`, `TESTING.md`, and `isaac_setup.md` were **consolidated** into
> **[docs/project_history.md](docs/project_history.md)** (narrative) and **[docs/setup.md](docs/setup.md)**
> (bring-up). Current file layout is in **[Layout](#layout)** below.

> **Direction (demo day) — original framing, superseded by findings_summary.md:** SAGE generates simulation-ready scenes cheaply and certifies them
> with a **static-stability critic** — but that critic runs under SAGE's own non-physical physics
> (friction 10²⁰, damping 10, a 0.5 m/s cap), which freezes everything and passes scenes whose
> objects are interpenetrating. **Static stability is the wrong bar for embodied AI.** We define
> *manipulation-readiness*, build a cheap critic + repair that catches what SAGE's misses (no API
> cost), and show that training a policy in an ungrounded scene silently corrupts it. The full
> plan is in **[docs/project_history.md](docs/project_history.md)** (Phase 1).

The three stages below are the supporting evidence (audit → ground → consequence); the critic,
repair, and trainable env built on top are the contribution. SAGE-10k ships **non-physical**
physics — friction 10²⁰, damping 10, a 0.5 m/s velocity cap, mass a single VLM guess — and we ask
what grounding mass and friction in real data changes for a robot. A validity gate (G4) must pass
before any number is trusted.

| Stage | Question it answers | What we do | Code |
|---|---|---|---|
| 1. Audit | *What physics does a SAGE scene actually run with?* | Read back the applied parameters in Isaac Sim. Run **F0** (a four-setting friction test) to learn whether PhysX even honours the 10²⁰ friction. Compare SAGE masses to ABO-derived plausible ranges. | `physics_usd.read_back_all`, `experiments.f0_episodes`, `abo`, `plausibility` |
| 2. Ground | *What is a physically plausible alternative for the same scene?* | A property assigner attaches mass/friction/restitution ranges to each object; a physics loader binds materials, sets mass, and verifies by read-back. | `assigner`, `physics_usd`, `sources` |
| 3. Consequence | *What changes for a robot between shipped and grounded physics?* | **E1**: map where a push/lift succeeds over mass × friction. **E2**: tune controllers under 4 property sources (+3 ablations) and measure the transfer gap. | `experiments`, `runner`, `analysis`, `stats` |
| Validity | *Is the simulator applying the parameters we set?* | Gate **G4**: the push and lift must match closed-form Coulomb predictions before any experiment runs. | `closed_form`, `gates` |

The two primitives are chosen to **separate physical causes**: a sliding push depends on
friction and damping but not mass (mass is a built-in negative control); a parallel-jaw lift
holds or slips on the ratio of mass to friction. See `docs/proposal.pdf` for the full design.

## Layout

Current structure (after the Dec 2026 reorg). Read top-to-bottom: docs → package → RL code →
scripts → data/configs → results.

```
docs/
  findings_summary.md   CANONICAL results, numbers, methods (§M), proposal-coverage (§N)
  project_history.md    chronological narrative: proposal → PPO/demo era → pivot → current
  setup.md              Isaac Sim 5.0 install, pins, D3D12, geometry-frame, gates G1–G4, HW caveat
  improved_harness.md   design: a manipulation-readiness MCP critic for SAGE (closing the loop)
  proposal.pdf          the original research proposal (immutable)

sage_phy/               the audit/critic package (Python 3.11 / .venv)
  critic.py        manipulation-readiness critic: metadata tier + grounded_settle (Isaac) + cull
  abo.py           ABO listings → density P5/P50/P95 per category
  plausibility.py  SAGE mass vs ABO range: below/within/above, ALDE/APE
  backends/        analytic (closed form, no GPU) and isaac (Isaac Sim 5.0)
  (sources.py, physics_usd.py, assigner.py, experiments.py, runner.py, analysis.py,
   closed_form.py — the proposal-era E1/E2 pipeline; kept, not the final evidence — see history)

rl/                     MuJoCo arm/BC code (.venv-rl) — 12 LIVE modules:
  real_slot_scene_env.py / bc_slot_scene.py   in-scene slotting task + scripted expert + BC
  real_scene_env.py / script_real_scene_stack.py / bc_stack.py   in-scene stacking
  real_book_slot_env.py / bc_book_slot.py     bare-table slotting
  arm_stack_full_scene.py   reconstruct a real SAGE scene in MuJoCo (+ visual_clutter render mode)
  scene_mjc.py              SAGE layout → MuJoCo (is_furniture, auto_cull)
  sage_physics.py           faithful reproduction of SAGE's velocity caps (sage_step)
  arm_demo.py / arm_gripper_env.py   Franka IK + grasp constants
  ckpt/*.pt                 BC checkpoints (LFS)
  franka/                   Franka assets (meshes, LFS)
  archive/                  ~41 abandoned experiments (PPO, pushers, diag, old renderers) — see its README

scripts/                collect_report_data.py, collect_slotscene_data.py, isaac_instability_accum.py,
                        build_slotscene_contrast.py, check_isaac.py, select_scenes.py, render.py, …

configs/                default.toml (constants), objects.json (20 selected objects + ABO ranges)
data/                   abo_densities.json, materials.csv, README.md  (inputs; data/sage/* git-ignored)
results/
  report_data/          all report CSVs/JSONs (the numbers)
  report_figures_isaac/ curated faithful Isaac real-mesh figures + captions
  slotscene_rebuild/    policy/task renders (grounded success, SAGE fail, full-scene)
  web/                  self-contained demo-day site (10 pages, LFS)
tests/                  unit + end-to-end (analytic backend; USD loader test needs usd-core)
```

Every path resolves against the **repo root**. `data/sage/kits` and `data/sage/scenes` are fetched by
`scripts/fetch_scenes.py` and git-ignored; `SAGE_KITS` overrides the kits location.

## Setup

**Any machine** — analysis and the analytic backend, no GPU:
```bash
pip install -e .[dev]
pytest                         # unit + end-to-end on the analytic backend
python -m sage_phy plan        # episode counts by tier
python -m sage_phy g4          # gate G4 against the closed-form reference
```

**GPU desktop** — Isaac Sim 5.0, headless. The install and its non-obvious fixes (Python 3.11
venv, `pypi.nvidia.com` wheels, dependency pins, D3D12 vs Vulkan, EULA env var, the xatlas
import-order crash) are documented in **[docs/setup.md](docs/setup.md)**; the
step-by-step checklist is in **[docs/setup.md](docs/setup.md)**.

## Run order (and why each step gates the next)

```bash
# Stage 1 — audit: establish what SAGE actually runs with, before proposing an alternative.
python scripts/select_scenes.py --scan 120           # pick usable scenes/objects first (see note)
python -m sage_phy abo-densities                      # plausible-mass input for the audit
python -m sage_phy --backend isaac readback --layout <layout.json>   # applied parameters
python -m sage_phy --backend isaac f0 --object <id>   # is 10²⁰ friction applied / ignored?

# Validity — nothing downstream is trusted until the simulator matches textbook physics.
python -m sage_phy g4

# Stage 3 — consequence (push is Tier 1, the headline; lift and ablations extend it).
python -m sage_phy --backend isaac calibrate --primitive push        # gate G3
python -m sage_phy --backend isaac e1 --primitive push               # where success holds
python -m sage_phy --backend isaac e2 --primitive push --sources comparison   # the transfer gap
python -m sage_phy --backend isaac e2 --primitive push --sources ablations    # which setting causes it
python -m sage_phy --backend isaac calibrate --primitive lift && \
    python -m sage_phy --backend isaac e1 --primitive lift
python -m sage_phy --backend isaac e2 --primitive lift --sources all
```

Results go to `results/<backend>/*.jsonl`, one line per episode; a re-launched run skips
episodes already done. **Only `isaac`-backend results are reported** — the analytic backend
exists to exercise the whole pipeline and to provide the G4 reference.

**Why select scenes first.** Many SAGE "kitchen" scenes cram small objects onto cabinet tops,
embedded in their supports and overlapping each other; they pass SAGE's stability critic only
because its pinned physics (friction 10²⁰ + damping 10) freezes them in place. Such objects are
useless for a clean push/lift. `scripts/select_scenes.py` scores support-embedding and
object-object overlap and keeps graspable objects on open surfaces. See `report/` for the
visual before/after.

## Results &mdash; SUPERSEDED (PPO/demo era; see [docs/findings_summary.md](docs/findings_summary.md) for current)

**Headline (PPO, 3 seeds): grounding SAGE's physics makes scenes trainable.**
- Push (position task): train-on-SAGE 15% vs train-on-grounded **79%** under real physics (~5×).
- Tip-over (orientation task): **0% under SAGE for any policy** (the angular cap forbids it) vs
  100% grounded.
- Faithful Isaac confirms: tip battery 6° (SAGE) vs 178° (grounded); SAGE's critic certifies
  objects that topple 46–60° under real physics; as-shipped scenes are frozen (1.9 cm drift)
  but 6/19 objects fly up to 64 cm once unpinned.
- Scaled: 21.5% of objects (53 scenes) fall under real physics (wall/ceiling-mounted fixtures held
  static, as they are in the real scene); the fix culls the fallers + grounds params.

**Validated on Isaac Sim 5.0 (D3D12, headless):** G1 gate; Stage-1 readback audit (friction 10²⁰,
damping 10, caps 0.5); push physical after the geometry-frame fix (`docs/setup.md`); 23 tests.

**Demo-day website** (`results/web/`, 3 nav-linked self-contained pages): `results.html` (the
task battery — translation tasks survive SAGE, stacking/tip-over do not — led by the stacking
disturbance exhibit, plus the PPO tables, eval/arm videos, stats), `viewer.html` (interactive 3D
gallery of the grounded scenes, real SAGE meshes), `wall.html` (50-scene instability wall).

**Deferred to the report:** textured web scenes, a dramatic arm-in-full-scene failure, more PPO
seeds, the full E1/E2 property-source sweeps and the lift primitive.

## Design notes

- **Average friction combine mode.** Effective friction is μe = (μ_object + μ_other)/2. Against
  a support at μ = 0.5, no object friction yields μe < 0.25; so the E1 friction sweep sets the
  support to the same μ as the object, making μe equal the swept level exactly.
- **Range sampling.** Mass is log-uniform over [P5, P95] (it spans orders of magnitude);
  friction is uniform over the material-class range.
- **What SAGE's loader does** (`kits/isaacsim_utils.py`, `convert_mesh_to_usd`): friction 10²⁰
  applied with `MaterialAPI` directly on each mesh prim (no bound material), damping 10,
  velocity caps 0.5 m/s and 0.5 **deg/s**. It also bakes geometry into world-space verts with
  an identity body frame — the convention the backend has to account for
  (`docs/setup.md`). The grounded loader binds a material and overwrites the direct value.
- **Shared test set.** Every E2 source is evaluated on the same held-out objects, sampled with
  seeds that don't depend on the source, so the comparison is fair.
