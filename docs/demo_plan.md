# Project findings and demo-day plan (final)

## Thesis
SAGE (CVPR 2026) generates simulation-ready indoor scenes cheaply and certifies them with a
**static-stability critic** run under SAGE's own **non-physical** parameters (friction 1e20,
damping 10, linear + angular velocity caps 0.5). That frozen physics is self-defeating:

1. **It makes manipulation policies untrainable.** The velocity caps + damping starve the learning
   signal (objects barely respond), and the angular cap makes whole task categories physically
   impossible.
2. **It masks real instability.** The same freezing lets the critic certify scenes whose objects
   interpenetrate and would fall under realistic physics.

**Our fix (cheap, drop-in):** cull the objects that fall/slide under real physics, then ground the
parameters (lift the caps/damping, realistic friction). This makes scenes trainable.

## Results (what we proved)

**Policy learning (PPO, 3 seeds, abstract single-object MuJoCo env):** success rate, train × eval
physics.

| task | train SAGE → eval real | train grounded → eval real |
|---|---|---|
| push (position) | **15% ± 4** | **79% ± 7**  (~5× better) |
| tip-over (orientation) | **0% ± 0** (impossible) | **100% ± 0** |

Tip-over is 0% under SAGE for *any* policy (random/scripted/trained): the 0.5 **deg/s** angular cap
physically forbids the motion (confirmed in Isaac — commanding 8 rad/s yields 0.18° in 0.5 s).

**Faithful Isaac Sim confirmation (not the proxy):**
- Tip battery (12 efforts, 12 directions) on a real SAGE cup: max tilt **6°** under SAGE vs
  **178°** grounded; 0/12 vs 11/12 reach the tip goal. Controller-independent.
- SAGE's own critic (0.2 m / 8° over 120 steps, under capped physics) certifies objects that then
  topple **46–60°** under real physics. The critic masks instability.
- As shipped, a scene is frozen (1.9 cm max drift over 2 s); unpinned, 6/19 objects drift up to
  64 cm — the catch-22, both sides.

**Scaled instability (MuJoCo reconstruction, 53 scenes / 2268 objects):** 21.5% of objects
fall/fly under real physics; median 20% per scene; 16/53 scenes have ≥25% unstable.
(Wall/ceiling-mounted fixtures — paintings, artwork, clocks, mirrors, sconces: place_id "wall",
~20% of objects — are held static as in the real scene, not dropped as free bodies. Box
reconstruction still over-penetrates slightly → mild upper bound; Isaac is the faithful anchor.)

**Scaled metadata (critic, 53 scenes / 3118 objects):** 48% of objects overlap a neighbour
(box metric, over-reports), only ~2% are clean usable targets, 45% of scenes have zero usable.

## Demo-day website (3 pages, `results/web/`, self-contained, served on localhost)
- **results.html** (home) — led by the **task battery**: which tasks survive SAGE's physics?
  Translation (push trains 15%→79%; pick&place executes) survives; balance/orientation does not —
  **stacking is fake-stable, tip-over impossible**. Two exhibits: (a) a 4-block tower takes an
  identical nudge → SAGE tower stands (caps forbid the topple), grounded topples; (b) **arm_flip** —
  the same scripted arm push on a tall object, SAGE leaves it upright / grounded topples it, framed as
  the training blocker ("no successful demonstration can even be collected in SAGE"). Then the PPO
  2×2 tables (quantitative backing) and an **embodied-pusher** version (a visible hand the policy
  drives, faithful SAGE physics; `pusher_tip.gif` + a tip 2×2: train-grounded→grounded 100%,
  train-SAGE→grounded 50%±50, 0% deployed under SAGE), the usability arm clips (real SAGE shaker
  grasp + pick&place), and instability stats. The old invisible-force PPO eval gifs were dropped.
- **viewer.html** — interactive 3D gallery of the grounded scenes (real SAGE meshes, green
  manipulands / grey furniture; drag to orbit, dropdown to switch).
- **wall.html** — the 50-scene instability wall: each scene settled under real physics, SAGE
  (objects fall) vs our fix (stable), side by side.

Nav links all three. The old cannon.js physics-toggle sandbox was dropped in favour of the viewer.

**Why the task battery (the honest premise).** The flaw is not uniform across tasks, and saying so
is more defensible than a blanket "SAGE is broken." Translation-only tasks tolerate SAGE's caps;
tasks that need an object to rotate, balance, or settle do not — because the angular-velocity cap
throttles exactly that motion. Stacking makes it visceral: SAGE certifies a tower that real physics
collapses. (A true fix is better scenes; grounding the physics is the cheap drop-in that makes the
existing ones usable.)

## Honesty notes (stated on the site)
- The PPO study uses an abstract single-object env to isolate the physics effect.
- The scaled instability numbers use a MuJoCo box reconstruction that over-penetrates, so they
  are an upper bound; Isaac Sim (faithful meshes) confirms the phenomenon.
- The overlap metadata metric is box-based and over-reports; true interpenetration is lower.

## Deferred (beyond demo day)
Textured web scenes; more PPO seeds; the full E1/E2 property-source sweeps and lift primitive for
the written report. A dramatic raw-vs-fixed *arm* failure was ruled out as dishonest — grippable
SAGE objects do not happen to sit next to unstable ones, so forcing the arm to fail would require
culling stable objects. The task battery (stacking vs translation) carries that contrast honestly
instead; the arm clips stand as proof of usability, not as a raw-vs-fixed comparison.
