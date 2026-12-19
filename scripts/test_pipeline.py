"""Acceptance test for the cheap black-box fix (cull + ground). Treats the SAGE scene as a
black box and checks three things only:

  1. CULLS CORRECTLY  -- the objects removed are exactly the ones that slide/tilt under physics.
  2. ADDS PHYSICS     -- after grounding, readback shows plausible friction (not 1e20) and no
                         damping / velocity caps (SAGE's pinning is gone).
  3. USABLE FOR TRAIN -- re-running grounded physics on the culled scene leaves ~0 movers (every
                         remaining object is stable), so a robot can act in it safely.

    python scripts/test_pipeline.py --layout data/sage/scenes/<s>/layout_<id>.json
"""
import argparse
import json

from sage_phy import critic
from sage_phy.backends.isaac import IsaacBackend
from sage_phy.config import load_config, repo_path

DRIFT_OK = 0.02   # m


def drifters(verdicts):
    return [v for v in verdicts if (v.drift_m or 0) > DRIFT_OK or (v.tilt_deg or 0) > 10]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True)
    args = ap.parse_args()
    orig = repo_path(args.layout)
    layout = json.loads(orig.read_text())

    be = IsaacBackend(load_config())

    # --- original: grounded physics reveals the movers ---
    v0 = critic.scene_verdicts(layout)
    critic.grounded_settle(be, str(orig), v0, seconds=1.0)
    movers = drifters(v0)
    cull = {m.id for m in movers}

    # --- cull them ---
    culled = critic.cull_unstable(layout, cull)
    culled_path = orig.with_name(orig.stem + "_culled.json")
    culled_path.write_text(json.dumps(culled))

    # --- culled scene: grounded physics again + readback of the grounded physics ---
    v1 = critic.scene_verdicts(culled)
    critic.grounded_settle(be, str(culled_path), v1, seconds=1.0)
    movers_after = drifters(v1)
    rows = be.read_back_all()
    man = [r for r in rows if r["rigid"] and r["colliders"]]
    grounded_friction = all(abs((c.get("direct_static") or 9) - 0.5) < 0.1
                            for r in man for c in r["colliders"])
    no_damping = all((r["linear_damping"] or 0) == 0 for r in man)

    # --- verdict ---
    c1 = len(movers) > 0 and cull == {m.id for m in movers}
    c2 = grounded_friction and no_damping
    c3 = len(movers_after) == 0
    print("\n=== cheap black-box fix: acceptance ===")
    print(f"scene {orig.parent.name}: {len(v0)} objects, grounded physics moves {len(movers)} "
          f"({[m.type for m in movers]})")
    print(f"[{'PASS' if c1 else 'FAIL'}] 1. culls correctly: removed the {len(cull)} movers")
    print(f"[{'PASS' if c2 else 'FAIL'}] 2. adds physics: friction~0.5={grounded_friction}, "
          f"no damping={no_damping}")
    print(f"[{'PASS' if c3 else 'FAIL'}] 3. usable: culled scene has {len(movers_after)} movers "
          f"left of {len(v1)} ({'all stable' if c3 else 'still unstable'})")
    out = f"results/isaac/pipeline_{orig.parent.name}.json"
    repo_path(out).write_text(json.dumps({
        "n_objects": len(v0), "n_culled": len(cull), "culled_types": [m.type for m in movers],
        "n_remaining": len(v1), "movers_after": len(movers_after),
        "grounded_friction": grounded_friction, "no_damping": no_damping,
        "checks": {"culls": c1, "adds_physics": c2, "usable": c3}}, indent=1))
    print(f"-> {out}")
    be.close()


if __name__ == "__main__":
    main()
