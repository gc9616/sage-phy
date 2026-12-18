# A manipulation-readiness MCP critic for SAGE (design)

**Status: design / formulation only — not implemented.** This specifies how SAGE's generation-time
critic should be changed so it stops certifying scenes that look stable but cannot be manipulated.
The *criterion and the repair logic already exist and are validated* in `sage_phy/critic.py`
(`scene_verdicts`, `grounded_settle`, `cull_unstable`); this doc formulates how to wire that logic
into SAGE's agentic loop as a drop-in/augmented critic. It is the "closing the loop" contribution:
SAGE generates + certifies → our evidence shows those scenes fail for manipulation → an improved
critic generates scenes that pass a *manipulation-readiness* bar.

---

## 1. What SAGE does today, and why it's the wrong bar
SAGE is an agentic pipeline: a language-model agent builds a scene by calling placement tools, and
critics review each edit. Its **physics critic** (SAGE's MCP extension, `isaac_sim_mcp_extension/
usd_utils.py`) simulates the scene in Isaac Sim and **rejects any object that moves > 0.2 m or
rotates > 8° within 120 steps** — but it runs that check under SAGE's shipped loader physics:
**friction 1e20, linear/angular damping 10, velocity caps 0.5, a 1 kg mass default.**

Three consequences, each measured in this project (`docs/findings_summary.md`):
1. The check is run under physics that **freeze everything** — friction 1e20 + the caps mean almost
   nothing can move, so the stability test is nearly vacuous. (§B: a 90° reorientation takes ~3 min
   under the cap; §L: objects cannot topple at any shove.)
2. It is **mass-scale invariant and contact-free under applied force** — the regime manipulation
   lives in is never exercised.
3. It checks only *static settling*, never **manipulation-readiness**: whether a robot could actually
   reach and grasp anything. Result: 42.6 % of objects interpenetrate, 23.6 % are embedded, only
   2.5 % are usable targets, and 47 % of scenes have **zero** usable targets (§A) — all while passing
   SAGE's critic.

**One-line diagnosis:** SAGE certifies *static stability under pinned physics*; it should certify
*manipulation-readiness under realistic physics*.

---

## 2. The improved criterion (two tiers, both already implemented)
The critic answers one question per candidate scene/edit: **"Is there at least one object a robot
could manipulate, and will the scene hold together under the physics the scene will actually be used
in?"** It is evaluated in two tiers so the cheap one can run on every edit and the expensive one only
at checkpoints.

### Tier A — metadata tier (free, CPU, runs on every placement)
Pure geometry over the layout JSON — no simulator. From `critic.scene_verdicts`:
- **No interpenetration:** an object's AABB must not overlap another manipuland's by more than
  `OVERLAP_TOL = 0.5 cm`.
- **No embedding:** an object's base must not sit more than `EMBED_TOL = 1 cm` below its support's top.
- **Graspable + open surface:** at least one manipuland with grasp width ≤ 10 cm resting on an open
  horizontal surface with a clear reach radius.
This tier is what makes the critic cheap enough to run inside the agentic loop (no GPU per edit).

### Tier B — grounded-physics tier (GPU, runs at scene finalize / periodically)
The decisive change from SAGE: run the settle check **with the pinning removed** —
`critic.grounded_settle` strips SAGE's non-physical parameters (friction → 0.5, damping → 0, velocity
caps → off) and lets the scene settle under realistic physics, then measures per-object centroid
**drift** and **tilt**. An object is *ready* if `drift ≤ 2 cm` and `tilt ≤ 10°` (`ObjectVerdict.
physics_ready`). This is SAGE's own stability idea, but under the physics a downstream robot (or any
other simulator) will see — so it no longer passes scenes that only hold because they are frozen.

**Why this is the crux:** our 189-scene Isaac sweep (§I) shows interpenetrating objects drift/tilt/fly
at 2.4–2.9× the clean rate once unpinned; the metadata flag predicts it. Tier A catches most of it
for free; Tier B is the ground truth.

---

## 3. Where it hooks into SAGE's agentic loop
Replace SAGE's static-stability critic call with the readiness critic; keep the agent/edit/critic
loop otherwise unchanged.

```
agent proposes an edit (place / move / rotate an object)
        │
        ▼
 Tier A metadata critic  ──reject──►  return reason to the agent:
 (scene_verdicts, free)              "object X overlaps Y by 3 cm" / "X embedded in shelf"
        │ pass                        / "no graspable target on an open surface"
        ▼
 accept edit; continue building
        ...
 at scene finalize (or every k edits):
        ▼
 Tier B grounded-physics critic (grounded_settle, GPU)
        │
   drift/tilt per object
        ├── all ready  ─────────────►  CERTIFY scene
        └── some unready  ──►  REPAIR (choose cheapest):
               • reposition: hand the unready object + its drift vector back to the agent to re-place
               • respace:    nudge apart the specific overlapping pair (Tier-A guided)
               • cull:       drop the object (critic.cull_unstable) if it has no valid support
            then re-run Tier B; certify when ready AND ≥ N usable targets remain
```

The agent already speaks "move object to pose"; the critic's job is only to **gate** edits and to
return an *actionable reason* (which object, which defect, how far off) so the agent can fix it — the
same closed loop SAGE already runs, with a stricter, physically-honest bar.

---

## 4. Acceptance thresholds (fixed before use)
| check | tier | threshold |
|---|---|---|
| object–object AABB overlap | A | ≤ 0.5 cm (else reject/respace) |
| embedding below support top | A | ≤ 1 cm |
| usable targets per scene | A | **≥ N** (e.g. N = 1 for a task scene; raise for a benchmark) |
| drift under realistic physics | B | ≤ 2 cm |
| tilt under realistic physics | B | ≤ 10° |
| catastrophic flier | B | 0 objects with drift > 1 m (no-support placements) |

These are the same tolerances used to produce the audit and instability numbers, so a scene that
passes this critic would, by construction, not have shown up as a defect in §A/§I.

---

## 5. What's reused vs. what SAGE would need to add
- **Reused, already working (`sage_phy/`):** `critic.scene_verdicts` (Tier A), `critic.grounded_settle`
  (Tier B, the unpinning + settle + drift/tilt measurement), `critic.cull_unstable` (the repair),
  `ObjectVerdict.physics_ready` (the thresholds), and the Isaac backend that loads a SAGE layout with
  real meshes.
- **SAGE would add:** (1) swap the critic call in its MCP extension to the readiness critic; (2) run
  Tier B with pinning *removed* (one-line change to the loader's parameter block —
  `isaacsim_utils.py` L202–225 — for the critic pass only, not the shipped asset); (3) feed the
  per-object defect/drift back to the agent as a structured repair prompt; (4) the usable-target count
  as a generation objective, not just a pass/fail.

The only genuinely new engineering is the agent-feedback plumbing (3); everything physical exists.

---

## 6. Why not just "fix the numbers" (mass/friction)?
Because the audit showed mass/friction are **not** the problem (findings §B.1): SAGE's VLM masses are
95 % plausible, and friction is moot for sliding under the caps. Grounding mass/friction would not
make a frozen, interpenetrating scene manipulable. The fix has to be at the **certification** step —
certify under realistic physics and require reachable targets — which is exactly what this critic
does.

---

## 7. Limitations / honest scope
- The physics tier needs a GPU and ~1–2 s/scene to settle; it belongs at finalize/checkpoints, not
  every edit (hence the cheap Tier A on every edit). On under-spec hardware Isaac is fragile (see
  `docs/setup.md`).
- "Usable target / reach clearance" uses a simple open-surface + grasp-width heuristic, not a full
  arm-reachability solve; a production critic could swap in an IK-reachability check.
- Thresholds (2 cm / 10° / N targets) are task-dependent; they are stated, not universal.
- This certifies *readiness*, not task *success* — a scene can be ready and a specific manipulation
  still hard. The project's manipulation results (§C/D) are the separate evidence that readiness is
  necessary.

---

## 8. Evidence this critic is needed (all in findings_summary.md)
- §A — 2.5 % usable targets, 47 % of scenes with zero, under SAGE's current critic.
- §B — the angular cap makes the current stability check near-vacuous.
- §I — interpenetrating objects (which the current critic passes) destabilize 2.4–2.9× under real
  physics across 189 scenes.
- §B.1 — mass/friction are fine, so the fix must be at certification, not parameter grounding.
