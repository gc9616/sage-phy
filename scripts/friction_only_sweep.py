"""Does PhysX actually use the friction coefficient, once damping/caps aren't masking it?

F0 (results/isaac/f0.jsonl) swept friction 0.5 -> 1e20 WITH the shipped damping (10) still on, and
found almost no difference -- but that's ambiguous: either (a) damping ate the push before friction
got a chance to matter, or (b) PhysX itself ignores/clamps the extreme friction value regardless.

This sweeps friction ALONE (sage_phy.experiments._clean: damping=0, velocity caps off) across many
orders of magnitude, same cup, same push, so the two explanations are distinguishable:
  - displacement responds normally to friction here  -> (a) was right, damping was the mask.
  - displacement stays flat here too                 -> (b) PhysX is ignoring the value itself.

    .venv/Scripts/python -m sage_phy  # (env check)
    python scripts/friction_only_sweep.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sage_phy.config import load_config, repo_path
from sage_phy.backends import get_backend
from sage_phy.experiments import episode, _clean
from sage_phy.runner import run

cfg = load_config()
objs = json.loads(repo_path("configs/objects.json").read_text())["objects"]
obj = next(o for o in objs if o["id"] == "room_0ffef53d_cup3ef15c6e_a9bfd2be")
m = obj["layout_mass"]
params = {"s": 0.10, "v": 0.5}

FRICTIONS = [0.01, 0.1, 0.5, 2.0, 10.0, 100.0, 1e4, 1e8, 1e14, 1e20]
eps = [episode("friction_only", "push", obj, f"mu={mu:g}", _clean(m, mu), mu, params, seed=0,
               loader="clean_no_damping")
       for mu in FRICTIONS]

be = get_backend("isaac", cfg)
res = run(eps, be, cfg, repo_path("results/isaac/friction_only.jsonl"))
be.close()

print(f"{'friction':>10s}  {'slide_cm':>9s}  {'tilt_deg':>9s}")
for mu, r in zip(FRICTIONS, res):
    print(f"{mu:10.3g}  {r['d']*100:9.2f}  {r['tilt_deg']:9.2f}")
