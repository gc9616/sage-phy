"""Physics-instability distribution across all downloaded scenes: settle each under real physics,
count objects that fail (drift > threshold). The faithful (sim-based) scaled number."""
import sys, os, json; from pathlib import Path
sys.path.insert(0, str(Path('rl').resolve()))
import numpy as np, mujoco
from scene_mjc import load_scene
rows=[]
for s in sorted(os.listdir('data/sage/scenes')):
    try: m,d,dyn=load_scene(s,"grounded"); mujoco.mj_forward(m,d)
    except Exception: continue
    if not dyn: continue
    bid=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,n) for n in dyn]
    p0=np.array([d.xpos[b].copy() for b in bid])
    for _ in range(int(1.5/m.opt.timestep)): mujoco.mj_step(m,d)
    drift=np.linalg.norm(np.array([d.xpos[b] for b in bid])-p0,axis=1)*100
    rows.append(dict(scene=s, n=len(dyn), unstable=int((drift>15).sum()),
                     frac=round(float((drift>15).mean()),3)))
tot=sum(r['n'] for r in rows); unst=sum(r['unstable'] for r in rows)
fracs=[r['frac'] for r in rows]
print(f"PHYSICS INSTABILITY over {len(rows)} scenes, {tot} objects:")
print(f"  objects unstable (>15cm) under real physics: {100*unst/tot:.1f}%")
print(f"  per-scene unstable fraction: median {100*np.median(fracs):.0f}%, "
      f"mean {100*np.mean(fracs):.0f}%, max {100*max(fracs):.0f}%")
print(f"  scenes with >=25% objects unstable: {sum(1 for f in fracs if f>=0.25)}/{len(rows)}")
json.dump(rows, open('results/instability_stats.json','w'), indent=1)
