# Project direction and demo-day plan

## The reframe: static stability is the wrong bar for embodied AI

SAGE (CVPR 2026) shows that an LLM agent can generate simulation-ready indoor scenes **cheaply**
and certifies them with a **static-stability critic** (reject an object that moves > 0.2 m or
rotates > 8° in 120 steps). The cheap generation is the paper's contribution; the critic is its
validation step — and the critic is the weak link.

SAGE's critic runs under SAGE's own **non-physical** parameters (friction 10²⁰, damping 10, a
0.5 m/s velocity cap). That physics *freezes everything*, so the critic certifies scenes whose
objects are interpenetrating their supports and overlapping each other — defects that only
surface under realistic physics. We measured a "kitchen" scene where **all 19 manipulands were
embedded in their supports**, yet it passed.

**Our thesis:** passing a static-stability critic is necessary but nowhere near sufficient for
*manipulation-readiness*, and the gap is invisible because the critic uses non-physical physics.
We define manipulation-readiness, show SAGE scenes fail it despite passing, and show that
training a policy in an ungrounded scene **silently corrupts** what it learns — all with a
critic + repair layer that costs **no API money** (SAGE pays to generate; our validation is free
metadata + local simulation).

## What we build (reuses everything so far)

1. **`sage_phy/critic.py` — manipulation-readiness criterion.** Two tiers:
   - *metadata (free, CPU):* support-embedding, object–object overlap, ABO mass-plausibility
     (promoted from `scripts/select_scenes.py`).
   - *grounded-physics settle (local Isaac, free):* apply realistic params, step ~1 s, measure
     drift / tilt / fall. This is the ground-truth manipulation-readiness signal.
   Emits per-object pass/fail + reason — a drop-in shape for SAGE's critic. Compared against
   SAGE's own verdict (its demo loader's stability ratio; 94.87% on the bad scene).
2. **`sage_phy/repair.py` — re-seat + convergence.** Geometrically re-seat flagged objects (base
   to support top; nudge out of overlap), then re-run the critic until defects → 0. Closes the
   agentic loop: generate → critic → repair → re-critic.
3. **`sage_phy/env.py` — a trainable environment.** Gym-style push-to-target over a grounded +
   repaired scene (`reset`/`step`/`reward`), running on the analytic backend (fast training) and
   the Isaac backend (rendered showcase). This is the "scenes you can train in" artifact.

## Headline result: ungrounded scenes corrupt policy learning

Train a simple policy in an **ungrounded** (SAGE-physics) scene vs. a **grounded + repaired**
scene; show the ungrounded-trained policy **fails under real physics** while the grounded one
works. That is the project's teeth: generated training environments sabotage learned policies
unless their physics is grounded.

## Supporting evidence (already have the pieces)

- **Audit:** readback confirms SAGE's non-physical parameters on real scenes.
- **Grounding:** ABO mass + SceneSmith friction, cheap table lookups (no model calls).
- **Scale:** run the critic over 50–100 scenes → aggregate "% SAGE passed that fail readiness."
- **Manipulation works after repair:** the push primitive (validated, ~12.6 cm controlled slide)
  is the manipulation-readiness test.

## Demo day (Thursday) — everything pre-rendered, no live-GPU risk

- **Tier 1 (commit):** before/after critic+repair clip; the critic report across scenes
  ("SAGE passed all; ours flags N"); the env with a scripted agent interacting.
- **Tier 2 (headline, if time):** the policy-corruption result — reward curves (ungrounded vs
  grounded) + a rendered rollout of each policy under real physics.
- **Tier 3 (optional polish):** a self-contained three.js viewer (HTML) of a scene with a
  recorded trajectory, to orbit/click through on a laptop with zero GPU.

The env runs on both backends, so we **train fast (analytic)** and **show pretty (Isaac)**, and
render all clips the night before.

## Deferred to the post-demo report

The full E1/E2 statistical sweeps (tolerance regions, transfer gap across 7 property sources with
bootstrap CIs) and the lift primitive are deferred. A scoped transfer gap (shipped-tuned vs.
grounded success, with CIs) and an optional learned manipulation-readiness predictor are the
rigor pillars for the written report.
