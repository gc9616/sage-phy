"""Scripted waypoint controller for RealSceneStackEnv (rl/real_scene_env.py), to verify the task
is actually solvable under the CORRECTED (weld-constraint) physics before committing a PPO run to
it overnight -- same "verify with a scripted expert first" discipline used throughout this
project. The env starts with the jar already grasped, so this is just: lift clear of the table,
transport above the target, descend, release.

    .venv-rl/Scripts/python rl/script_real_scene_stack.py --phys grounded
    .venv-rl/Scripts/python rl/script_real_scene_stack.py --phys sage
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real_scene_env import RealSceneStackEnv, HAND_V, HAND_W


class Phase:
    LIFT, TRANSPORT, DESCEND, RELEASE, RETREAT, DONE = range(6)


class Expert:
    def __init__(self, lift_h):
        self.phase = Phase.LIFT
        self.lift_h = lift_h
        self.counter = 0

    def act(self, e):
        a = np.zeros(5, np.float32)
        gain = 4.0
        # Horizontal side-grasp grips the jar's CENTER, so the grasp point the controller drives
        # IS the top jar's center. For a clean stack that center must sit at bottom_center +
        # 2*half_h (top base resting on bottom top).
        c0 = e._block_center(e.bid0)
        tgt_place = c0 + np.array([0, 0, 2 * e.obj_half_h])

        if self.phase == Phase.LIFT:
            tgt = np.array([e.htgt[0], e.htgt[1], self.lift_h])
            d = tgt - e.htgt[:3]
            a[:3] = np.clip(d * gain, -1, 1)
            a[4] = 1.0
            if abs(d[2]) < 0.015:
                self.phase = Phase.TRANSPORT
        elif self.phase == Phase.TRANSPORT:
            tgt = np.array([tgt_place[0], tgt_place[1], self.lift_h])
            d = tgt - e.htgt[:3]
            a[:3] = np.clip(d * gain, -1, 1)
            a[4] = 1.0
            if np.linalg.norm(d[:2]) < 0.004:
                self.phase = Phase.DESCEND
        elif self.phase == Phase.DESCEND:
            tgt = tgt_place + np.array([0, 0, 0.003])
            d = tgt - e.htgt[:3]
            a[:3] = np.clip(d * gain, -1, 1)
            a[4] = 1.0
            if abs(d[2]) < 0.01 and np.linalg.norm(d[:2]) < 0.008:
                self.phase = Phase.RELEASE
                self.counter = 0
        elif self.phase == Phase.RELEASE:
            a[4] = -1.0
            self.counter += 1
            if self.counter > 25:
                self.phase = Phase.RETREAT
        elif self.phase == Phase.RETREAT:
            tgt = np.array([e.htgt[0], e.htgt[1], self.lift_h])
            d = tgt - e.htgt[:3]
            a[:3] = np.clip(d * gain, -1, 1)
            a[4] = -1.0
            if abs(d[2]) < 0.02:
                self.phase = Phase.DONE
        return a


def run(physics, n=20, render_gif=None):
    succ = 0
    worst_pen = 0.0
    for i in range(n):
        e = RealSceneStackEnv(physics=physics)
        o, _ = e.reset(seed=i)
        # Confirmed directly (IK residual sweep): this arm/table configuration is reliably
        # reachable only up to ~z=0.70-0.75 absolute; above that solve_ik's residual explodes
        # (0.88-1.0m, a real singularity, not a transient). +0.30 clearance put the old lift
        # target at 0.897 -- deep in the unreachable zone. The teleport-based grasp mechanic
        # masked this completely (the held jar was force-positioned regardless of what the arm's
        # actual joints were doing); the weld constraint exposed it immediately.
        # lift the grip (= jar center) to just above the final stack height so transport clears
        # the bottom jar's top before lowering onto it
        lift_h = min(e._block_center(e.bid0)[2] + 2 * e.obj_half_h + 0.02, 1.0)
        expert = Expert(lift_h)
        for t in range(e.max_steps):
            a = expert.act(e)
            o, r, term, trunc, info = e.step(a)
            for k in range(e.data.ncon):
                c = e.data.contact[k]
                b1 = e.model.geom_bodyid[c.geom1]
                b2 = e.model.geom_bodyid[c.geom2]
                if e.bid1 in (b1, b2) and c.dist < worst_pen:
                    worst_pen = c.dist
            if term or trunc:
                break
        succ += info["placed"][1]
    print(f"{physics}: scripted success {succ}/{n}  worst_penetration={worst_pen:.4f}")
    return succ, worst_pen


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phys", choices=["grounded", "sage"], default="grounded")
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    run(a.phys, a.n)
