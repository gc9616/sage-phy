import sys; from pathlib import Path
sys.path.insert(0, str(Path('rl').resolve()))
import numpy as np, mujoco, os
from scene_mjc import load_scene
for scene in sorted(os.listdir('data/sage/scenes')):
    try:
        m,d,dyn=load_scene(scene,"grounded"); mujoco.mj_forward(m,d)
    except Exception as e:
        print(f"{scene[:26]}: load fail {str(e)[:40]}"); continue
    if not dyn: 
        print(f"{scene[:26]}: no dynamic objs"); continue
    bid=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,n) for n in dyn]
    p0=np.array([d.xpos[b].copy() for b in bid])
    for _ in range(int(1.5/m.opt.timestep)): mujoco.mj_step(m,d)
    drift=np.linalg.norm(np.array([d.xpos[b] for b in bid])-p0,axis=1)*100
    nu=(drift>15).sum()
    print(f"{scene[:26]}: {len(dyn):3d} objs, {nu:2d} unstable (>15cm), max {drift.max():5.0f}cm, "
          f"{100*nu/len(dyn):.0f}% unstable")
