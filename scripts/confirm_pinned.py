"""Confirm: with SAGE's scene AS SHIPPED (unmodified loader, shipped params intact), is everything
pinned down? Load, play physics ~2s WITHOUT stripping anything, measure each object's drift.
Near-zero drift => objects are frozen by SAGE's caps/damping (passes stability critic, useless for
manipulation). Contrast with grounded_settle, which strips the pinning."""
import sys, json, math
import numpy as np
from sage_phy.backends.isaac import IsaacBackend
from sage_phy.config import load_config
from sage_phy import critic

SCENE = sys.argv[1] if len(sys.argv) > 1 else "data/sage/scenes/20251213_033758_layout_cf6c1dfd/layout_cf6c1dfd.json"

be = IsaacBackend(load_config())
be.load_scene(SCENE)                     # SAGE's unmodified loader; shipped params intact
layout = json.loads(open(SCENE).read())
ids = [o["id"] for r in layout["rooms"] for o in r["objects"] if not critic.is_furniture(o["type"])]

be.sim.play()
be.sim.step(render=False)
before = {i: critic._usd_centroid_and_up(be.stage, f"/World/{i}")[0] for i in ids}
for _ in range(int(2.0 / be.dt)):        # 2 s of physics, NOTHING stripped
    be.sim.step(render=False)
drift = []
for i in ids:
    c1 = critic._usd_centroid_and_up(be.stage, f"/World/{i}")[0]
    drift.append(float(np.linalg.norm(c1 - before[i])) * 100)
drift = np.array(drift)
print(f"AS SHIPPED ({len(ids)} objects): max drift {drift.max():.2f} cm, mean {drift.mean():.2f} cm, "
      f"{(drift>2).sum()} moved >2cm")
print("verdict:", "PINNED (frozen)" if drift.max() < 2 else f"NOT fully pinned ({(drift>2).sum()} move)")
be.close()
