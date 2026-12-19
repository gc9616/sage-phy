"""Render a SAGE scene settling under real physics: RAW (objects explode) vs FIXED (culled, stable).
Side-by-side GIF -- the training blocker and our fix, visible, in a real scene."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path('rl').resolve()))
import numpy as np, mujoco, imageio.v2 as imageio
from scene_mjc import load_scene, auto_cull

SCENE="20251213_033758_layout_cf6c1dfd"

def frames(cull, steps=90):
    m,d,dyn=load_scene(SCENE,"grounded",cull=cull); mujoco.mj_forward(m,d)
    r=mujoco.Renderer(m,360,480)
    cam=mujoco.MjvCamera(); cam.distance=4.2; cam.elevation=-28; cam.azimuth=55
    cam.lookat[:]=[2.0,2.3,0.6]
    out=[]
    for i in range(steps):
        for _ in range(6): mujoco.mj_step(m,d)
        r.update_scene(d,cam); out.append(r.render().copy())
    return out

cull,_=auto_cull(SCENE)
raw=frames([]); fixed=frames(cull)
pad=np.full((raw[0].shape[0],8,3),25,np.uint8)
comb=[np.hstack([a,pad,b]) for a,b in zip(raw,fixed)]
imageio.mimsave("report/scene_blocker_raw_vs_fixed.gif", comb, duration=0.06, loop=0)
print(f"wrote report/scene_blocker_raw_vs_fixed.gif  (raw left: {len(load_scene(SCENE,'grounded')[2])} objs, "
      f"fixed right: culled {len(cull)})")
