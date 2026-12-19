"""Reproduce the training blocker and show our cull fixes it, in a real SAGE scene (MuJoCo).
Catch-22: to train you must run real physics; raw SAGE placements then explode. Our critic culls
the exploders iteratively until the scene is stable (=trainable)."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path('rl').resolve()))
import numpy as np, mujoco
from scene_mjc import load_scene, auto_cull

SCENE="20251213_033758_layout_cf6c1dfd"

def max_drift(cull):
    m,d,dyn=load_scene(SCENE,"grounded",cull=cull); mujoco.mj_forward(m,d)
    bid=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,n) for n in dyn]
    p0=np.array([d.xpos[b].copy() for b in bid])
    for _ in range(int(1.5/m.opt.timestep)): mujoco.mj_step(m,d)
    drift=np.linalg.norm(np.array([d.xpos[b] for b in bid])-p0,axis=1)*100
    return len(dyn), drift.max(), (drift>15).sum()

n,md,nu = max_drift([])
print(f"RAW scene: {n} dynamic objects, max drift {md:.0f} cm, {nu} explode (>15cm) -> UNTRAINABLE")
cull,hist = auto_cull(SCENE)
print("iterative cull:", [(h['n_dynamic'],h['n_unstable']) for h in hist])
n2,md2,nu2 = max_drift(cull)
print(f"FIXED scene: culled {len(cull)}, {n2} dynamic objects remain, max drift {md2:.1f} cm, "
      f"{nu2} explode -> {'STABLE/trainable' if nu2==0 else 'still unstable'}")
