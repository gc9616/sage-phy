"""Side-by-side clip: identical push on a tall object under SAGE vs grounded physics.
Shows the angular-cap finding visually (SAGE barely tips, grounded topples)."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path('rl').resolve()))
import numpy as np, mujoco, imageio.v2 as imageio
from env import SagePolicyEnv

def rollout_frames(physics, steps=70):
    env = SagePolicyEnv(task="tip", physics=physics, seed=3, max_steps=steps)
    env.reset(seed=3)
    r = mujoco.Renderer(env.model, 300, 380)
    cam = mujoco.MjvCamera(); cam.distance=0.9; cam.elevation=-18; cam.azimuth=90; cam.lookat[:]=[0,0,0.1]
    frames=[]
    for _ in range(steps):
        env.step(np.array([1.0,0.0]))        # push +x to tip
        r.update_scene(env.data, cam); frames.append(r.render().copy())
    return frames

fs = rollout_frames("sage"); fg = rollout_frames("grounded")
import numpy as np
pad = np.full((fs[0].shape[0], 8, 3), 30, np.uint8)
def label(img, txt):
    return img  # keep simple; captions added in the composite externally
comb = [np.hstack([a, pad, b]) for a,b in zip(fs,fg)]
imageio.mimsave("results/web/tip_sage_vs_grounded.gif", comb, duration=0.06, loop=0)
# final tilts
print("final tilt  SAGE:", round(SagePolicyEnv(task='tip',physics='sage').reset()[0][2]*90,1), "(start)")
for p,fr in [("sage",fs),("grounded",fg)]:
    e=SagePolicyEnv(task="tip",physics=p,seed=3,max_steps=70); e.reset(seed=3)
    for _ in range(70): _,_,_,_,info=e.step(np.array([1.0,0.0]))
    print(f"{p:9s} final tilt {info['tilt']:.0f} deg")
print("wrote results/web/tip_sage_vs_grounded.gif")
