"""Scripted-controller smoke test: confirm the 2x2 behaves right before training PPO.
push -> drive force toward goal; tip -> drive force in +x to topple."""
import numpy as np
from env import SagePolicyEnv

def scripted(task):
    def pi(obs):
        if task == "push":
            g = obs[3:5]; n = np.linalg.norm(g)
            return g/n if n>1e-6 else g
        return np.array([1.0, 0.0])   # tip: push +x
    return pi

for task in ["push","tip"]:
    for phys in ["sage","grounded"]:
        env = SagePolicyEnv(task=task, physics=phys, seed=1)
        succ=0; tilts=[]; dists=[]
        for ep in range(20):
            o,_=env.reset(seed=ep); pi=scripted(task); done=False
            while True:
                o,r,term,trunc,info=env.step(pi(o))
                if term or trunc: break
            succ+=info["reached"]; tilts.append(info["tilt"]); dists.append(info["dist"])
        print(f"{task:5s} {phys:9s}: success {succ}/20, mean tilt {np.mean(tilts):5.1f} deg, "
              f"mean dist {np.mean(dists):.3f} m")
