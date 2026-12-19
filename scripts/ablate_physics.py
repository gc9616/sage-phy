"""Systematically isolate which of SAGE's physics settings breaks manipulation.

Two manipulation modes, measured on one object:
  SLIDE  -- apply a 2 N horizontal force (a robot push) for 0.5 s; how far does it move?
  ROTATE -- command an 8 rad/s tip; how far does it actually rotate in 0.5 s?

Five physics settings, ablating SAGE's pinning one factor at a time:
  shipped     : damping 10, lin cap 0.5, ang cap 0.5   (SAGE's release)
  -damping    : damping 0,  lin cap 0.5, ang cap 0.5
  -lin_cap    : damping 10, lin cap inf, ang cap 0.5
  -ang_cap    : damping 10, lin cap 0.5, ang cap inf
  grounded    : damping 0,  lin cap inf, ang cap inf

Whichever ablation restores a mode is the factor that was breaking it. (Friction is omitted:
we already showed PhysX clamps SAGE's 1e20 away, so it is not a factor.)

    python scripts/ablate_physics.py
"""
import math

import numpy as np

from sage_phy.backends.isaac import IsaacBackend, _quat_up
from sage_phy.config import load_config

LAYOUT = "data/sage/scenes/20251213_150708_layout_188d1c83/layout_188d1c83.json"
CUP = "/World/room_0ffef53d_cup3ef15c6e_a9bfd2be"

INF = 1e8
SETTINGS = {
    "shipped":  (10.0, 0.5, 0.5),
    "-damping": (0.0, 0.5, 0.5),
    "-lin_cap": (10.0, INF, 0.5),
    "-ang_cap": (10.0, 0.5, INF),
    "grounded": (0.0, INF, INF),
}


def set_physics(be, path, damping, lin_cap, ang_cap):
    from pxr import PhysxSchema
    be.sim.stop()                       # stop restores authored poses
    rb = PhysxSchema.PhysxRigidBodyAPI.Apply(be.stage.GetPrimAtPath(path))
    rb.CreateLinearDampingAttr(damping)
    rb.CreateAngularDampingAttr(damping)
    rb.CreateMaxLinearVelocityAttr(lin_cap)
    rb.CreateMaxAngularVelocityAttr(ang_cap)
    be.sim.play()
    be._views(path)


def measure_slide(be, path):
    c0 = be._centroid(path)
    f = np.array([[2.0, 0.0, 0.0]], np.float32)
    for _ in range(int(0.5 / be.dt)):
        be.obj_view.apply_forces(f, be.idx, is_global=True)
        be.sim.step(render=False)
    return float(np.linalg.norm(be._centroid(path) - c0)) * 100


def measure_rotate(be, path):
    _, q0 = be._pose(); up0 = _quat_up(q0)
    vel = np.zeros((1, 6), np.float32); vel[0, 3] = 8.0
    for _ in range(int(0.5 / be.dt)):
        be.obj_view.set_velocities(vel, be.idx)
        be.sim.step(render=False)
    _, q1 = be._pose()
    return math.degrees(math.acos(float(np.clip(_quat_up(q1) @ up0, -1, 1))))


def main():
    be = IsaacBackend(load_config())
    be.load_scene(LAYOUT)
    print(f"{'setting':10s} {'slide_cm (push)':>16s} {'rotate_deg (tip)':>18s}")
    rows = {}
    for name, (d, lc, ac) in SETTINGS.items():
        set_physics(be, CUP, d, lc, ac)
        slide = measure_slide(be, CUP)
        set_physics(be, CUP, d, lc, ac)          # reset pose for the rotate test
        rot = measure_rotate(be, CUP)
        rows[name] = (slide, rot)
        print(f"{name:10s} {slide:16.1f} {rot:18.1f}")
    import json
    from sage_phy.config import repo_path
    repo_path("results/isaac/ablation.json").write_text(json.dumps(rows, indent=1))
    print("-> results/isaac/ablation.json")
    be.close()


if __name__ == "__main__":
    main()
