# sage-phy: Manipulation-Readiness for Agentic Scene Generation

CS 6672 final project.

> **Direction (demo day):** SAGE generates simulation-ready scenes cheaply and certifies them
> with a **static-stability critic** — but that critic runs under SAGE's own non-physical physics
> (friction 10²⁰, damping 10, a 0.5 m/s cap), which freezes everything and passes scenes whose
> objects are interpenetrating. **Static stability is the wrong bar for embodied AI.** We define
> *manipulation-readiness*, build a cheap critic + repair that catches what SAGE's misses (no API
> cost), and show that training a policy in an ungrounded scene silently corrupts it. The full
> plan is in **[docs/demo_plan.md](docs/demo_plan.md)**.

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

```
configs/default.toml          all constants (shipped params, push/lift bands, E1/E2 grids)
configs/objects.example.json  synthetic objects for analytic pipeline tests
configs/objects.json          real selected SAGE objects (built via scripts/select_scenes.py)
sage_phy/
  closed_form.py   reference physics: d = s + v²/(2·μe·g); damped slide ≤ v/c; 2·μe·F ≥ m(g+a)
  sources.py       the 7 property sources and how each resolves an object's mass/friction
  physics_usd.py   physics loader: bind material, set mass/damping, read back, verify
  abo.py           ABO listings → density P5/P50/P95 per category
  plausibility.py  below/within/above a range; ALDE and APE mass-error metrics
  assigner.py      write a layout copy annotated with material_class, mass_range, friction, ...
  primitives.py    push / lift scoring and failure categories
  experiments.py   F0, calibration, E1, E2 episode generation + controller selection
  runner.py        resumable JSONL episode runner (re-launch skips finished episodes)
  analysis.py      E1 share outside the success region (Wilson); E2 gaps (bootstrap over objects)
  backends/        analytic (closed form, no GPU) and isaac (Isaac Sim 5.0)
scripts/check_isaac.py    gate G1: Isaac Sim runs headless
scripts/fetch_scenes.py   download SAGE kits + scenes by room type (range-reads layout JSON to search)
scripts/select_scenes.py  rank scenes / pick objects: reject support-embedding + object overlap
scripts/render.py         render stills/clips of a scene or a push (visual checks + demo)
docs/isaac_setup.md       Isaac Sim 5.0 on Windows: install, pins, D3D12, SAGE's frame convention
docs/proposal.pdf         the full research proposal and 12-day plan
report/                   demo images: scene quality + the push-pipeline fix, with a README
TESTING.md                desktop checklist, gate by gate
HANDOFF.md                current project state and next steps
tests/                    unit + end-to-end tests (analytic backend; USD loader test needs usd-core)
```

Every path in the code, configs and object files resolves against the **repo root**, whatever
the working directory. `data/sage/kits` (SAGE's loader) and `data/sage/scenes` are fetched by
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
import-order crash) are documented in **[docs/isaac_setup.md](docs/isaac_setup.md)**; the
step-by-step checklist is in **[TESTING.md](TESTING.md)**.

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

## Results (see [docs/demo_plan.md](docs/demo_plan.md))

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
damping 10, caps 0.5); push physical after the geometry-frame fix (`docs/isaac_setup.md`); 23 tests.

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
  (`docs/isaac_setup.md`). The grounded loader binds a material and overwrites the direct value.
- **Shared test set.** Every E2 source is evaluated on the same held-out objects, sampled with
  seeds that don't depend on the source, so the comparison is fair.
