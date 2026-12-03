"""Airtight test of the thesis: does SAGE's stability critic (run under CAPPED physics) pass
objects that are actually unstable under REAL physics? For each object, settle 120 steps (SAGE's
critic window) under (a) SAGE-capped physics and (b) grounded, measuring drift + rotation. SAGE's
critic rejects >0.2m or >8deg. An object UNDER those thresholds when capped but OVER them when
grounded is one SAGE certifies stable but that actually topples."""
import json, math
import numpy as np
from sage_phy.backends.isaac import IsaacBackend, _quat_up
from sage_phy.config import load_config
from sage_phy import critic

SCENE = "data/sage/scenes/20251213_033758_layout_cf6c1dfd/layout_cf6c1dfd.json"
MOVE_THRESH, ROT_THRESH, STEPS = 0.20, 8.0, 120     # SAGE's critic criteria

be = IsaacBackend(load_config())
layout = json.loads(open(SCENE).read())
ids = [o["id"] for r in layout["rooms"] for o in r["objects"] if not critic.is_furniture(o["type"])]

def settle_measure(mode):
    be.load_scene(SCENE, fresh=True)
    from pxr import UsdPhysics, PhysxSchema
    be.sim.stop()
    if mode == "grounded":
        for prim in be.stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
                rb.CreateLinearDampingAttr(0.0); rb.CreateAngularDampingAttr(0.0)
                rb.CreateMaxLinearVelocityAttr(1e8); rb.CreateMaxAngularVelocityAttr(1e8)
    be.sim.play(); be.sim.step(render=False)
    pos0, up0 = {}, {}
    for i in ids:
        c, u = critic._usd_centroid_and_up(be.stage, f"/World/{i}"); pos0[i], up0[i] = c, u
    for _ in range(STEPS): be.sim.step(render=False)
    out = {}
    for i in ids:
        c, u = critic._usd_centroid_and_up(be.stage, f"/World/{i}")
        drift = float(np.linalg.norm(c - pos0[i]))
        rot = math.degrees(math.acos(np.clip(u @ up0[i], -1, 1)))
        out[i] = (drift, rot)
    return out

capped = settle_measure("sage")
real = settle_measure("grounded")
masked = []
for i in ids:
    dc, rc = capped[i]; dr, rr = real[i]
    sage_pass = dc < MOVE_THRESH and rc < ROT_THRESH          # SAGE certifies stable
    real_fail = dr >= MOVE_THRESH or rr >= ROT_THRESH          # actually unstable
    if sage_pass and real_fail:
        masked.append((i.split("_",2)[-1], round(dc*100,1), round(rc,1), round(dr*100,1), round(rr,1)))
print(f"objects SAGE certifies stable (capped) but that FAIL under real physics: {len(masked)}/{len(ids)}")
print(f"{'object':16s} {'capped drift/rot':>18s} {'real drift/rot':>18s}")
for name, dc, rc, dr, rr in masked:
    print(f"{name[:16]:16s}   {dc:5.1f}cm {rc:5.1f}deg      {dr:6.1f}cm {rr:5.1f}deg")
be.close()
