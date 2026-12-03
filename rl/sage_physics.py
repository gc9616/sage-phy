"""Faithful MuJoCo reproduction of SAGE's shipped rigid-body physics.

SAGE's loader (data/sage/kits/isaacsim_utils.py) sets, on every object:
    MaxAngularVelocity = 0.5     # DEGREES / second  (USD expresses angular vel in degrees)
    MaxLinearVelocity  = 0.5     # metres / second
    AngularDamping     = 10.0

The angular cap is the headline: 0.5 deg/s is a hard kinematic clamp, confirmed in Isaac Sim
(scripts/ablate_physics.py -> results/isaac/ablation.json): commanding an object to spin at
8 rad/s (458 deg/s) yields only 0.18 deg of rotation in 0.5 s under shipped physics; lift ONLY the
angular cap and the same command gives 117 deg. So no torque can rotate a SAGE object faster than
0.5 deg/s -- to turn 90 deg takes ~3 minutes.

Two correctness points this module gets right (earlier demos got both wrong):
  1. The angular cap is 0.5 DEG/s (= 0.00873 rad/s), not 0.5 rad/s.
  2. PhysX clamps velocity BEFORE integrating position. A post-hoc clamp (clamp after mj_step)
     leaks rotation, because the step already advanced position with the unclamped velocity --
     a rigid pusher then mechanically rotates the object, which real PhysX forbids. We clamp the
     velocity used for the position update, so a SAGE object SLIDES under a push and does not turn.

Use `sage_step` for the SAGE side and `mujoco.mj_step` for grounded, so the ONLY difference between
the two is SAGE's clamp. Keep the model timestep small (<=0.002) for the explicit update's stability.
"""
import numpy as np
import mujoco

ANG_CAP = np.radians(0.5)    # 0.5 deg/s in rad/s, SAGE's MaxAngularVelocity
LIN_CAP = 0.5                # 0.5 m/s, SAGE's MaxLinearVelocity
ANG_DAMP = 10.0              # SAGE's AngularDamping


def object_dofs(model, body_names):
    """DOF start address of each named free body (6 dofs each: linear(3), angular(3))."""
    out = []
    for n in body_names:
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
        out.append(model.jnt_dofadr[model.body_jntadr[b]])
    return out


def _clamp(qvel, a, dt):
    v = qvel[a:a+3]; vm = np.linalg.norm(v)
    if vm > LIN_CAP:
        qvel[a:a+3] = v * (LIN_CAP / vm)
    w = qvel[a+3:a+6]; wm = np.linalg.norm(w)
    if wm > ANG_CAP:
        qvel[a+3:a+6] = w * (ANG_CAP / wm)
    qvel[a:a+6] *= max(0.0, 1.0 - ANG_DAMP * dt)


def sage_step(model, data, dofs):
    """One step of SAGE's physics: compute forces, update velocity, CLAMP the free-object dofs to
    SAGE's caps, then integrate position with the clamped velocity (PhysX order). `dofs` are the
    object DOF start addresses from object_dofs(); other dofs (e.g. a robot arm) integrate freely."""
    dt = model.opt.timestep
    mujoco.mj_forward(model, data)
    data.qvel += dt * data.qacc
    for a in dofs:
        _clamp(data.qvel, a, dt)
    mujoco.mj_integratePos(model, data.qpos, data.qvel, dt)
    data.time += dt
