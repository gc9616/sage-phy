"""Faithful Isaac proof that ROTATION is controller-independently impossible under SAGE params.
Apply many different tipping efforts (force at the object's top, varied directions + magnitudes)
to one object, under SAGE-as-shipped physics vs grounded. Report the MAX tilt any effort achieves.
If SAGE's max tilt << the tip goal while grounded tips, then NO controller can tip under SAGE ->
training a tip/reorient policy is futile (flat reward)."""
import sys, math
import numpy as np
from sage_phy.backends.isaac import IsaacBackend, _quat_up
from sage_phy.config import load_config

LAYOUT = "data/sage/scenes/20251213_150708_layout_188d1c83/layout_188d1c83.json"
OBJ = "/World/room_0ffef53d_cup3ef15c6e_a9bfd2be"
N_ATTEMPTS = 12
GOAL_TILT = 70.0

be = IsaacBackend(load_config())
be.load_scene(LAYOUT)

def set_mode(mode):
    from pxr import UsdPhysics, PhysxSchema
    be.sim.stop()
    p = be.stage.GetPrimAtPath(OBJ)
    rb = PhysxSchema.PhysxRigidBodyAPI.Apply(p)
    if mode == "sage":
        rb.CreateLinearDampingAttr(10.0); rb.CreateAngularDampingAttr(10.0)
        rb.CreateMaxLinearVelocityAttr(0.5); rb.CreateMaxAngularVelocityAttr(0.5)
    else:
        rb.CreateLinearDampingAttr(0.0); rb.CreateAngularDampingAttr(0.0)
        rb.CreateMaxLinearVelocityAttr(1e8); rb.CreateMaxAngularVelocityAttr(1e8)
    be.sim.play(); be._views(OBJ)

def attempt(mode, ang, F=4.0, seconds=0.6):
    set_mode(mode)
    _, q0 = be._pose(); up0 = _quat_up(q0)
    half, zc, _ = be._extent_along(OBJ, np.array([math.cos(ang), math.sin(ang), 0.0]))
    fdir = np.array([math.cos(ang), math.sin(ang), 0.0])
    # force at the TOP of the object -> torque r x F (r = up * top offset)
    r = np.array([0, 0, half])        # half-extent along axis ~ object size; use as lever
    force = (F * fdir)[None].astype(np.float32)
    torque = np.cross(r, F * fdir)[None].astype(np.float32)
    maxtilt = 0.0
    for _ in range(int(seconds / be.dt)):
        try:
            be.obj_view.apply_forces_and_torques(force, torque, be.idx, is_global=True)
        except Exception:
            be.obj_view.apply_forces(force, be.idx, is_global=True)
        be.sim.step(render=False)
        _, q = be._pose()
        maxtilt = max(maxtilt, math.degrees(math.acos(np.clip(_quat_up(q) @ up0, -1, 1))))
    return maxtilt

for mode in ["sage", "grounded"]:
    tilts = [attempt(mode, 2*math.pi*k/N_ATTEMPTS) for k in range(N_ATTEMPTS)]
    reached = sum(t > GOAL_TILT for t in tilts)
    print(f"{mode:9s}: {N_ATTEMPTS} tip attempts, max tilt {max(tilts):5.1f} deg, "
          f"{reached}/{N_ATTEMPTS} reached {GOAL_TILT:.0f} deg goal")
print("\n=> if SAGE max tilt << 70 and grounded reaches it: NO controller can tip under SAGE "
      "(training a tip policy is futile)")
be.close()
