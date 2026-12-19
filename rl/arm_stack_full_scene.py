"""Stacking inside the FULL real SAGE scene -- every object at its true position (not cropped
down to a bare table), just rigidly shifted so the chosen pair lands at the arm's comfortable
reach height/distance. Box geometry by default (matching the already-validated curriculum
blocks' shape), EXCEPT the carried/placed top object gets a cylinder when its footprint is
near-square -- two independently-placed real objects almost never share a yaw, and landing a box
on a box with mismatched yaw is corner contact, not flush (see `build()`). RAW (SAGE-as-shipped)
vs FIXED (our cull) physics, side by side.

    .venv-rl/Scripts/python rl/arm_stack_full_scene.py --scene <dir> --prefer-type <type> \\
        --ids <bottom_id> <top_id>

Current best validated candidate: 4 identical round "jar2" objects in scene
20251213_203451_layout_b431ac98, resting on a real cabinet (not just literal type=="table").
Result as of this pass: the carried object's height converges almost exactly onto the bottom
object (within ~1mm) and stays put through release/retreat in both RAW and FIXED conditions --
but it lands ~5cm laterally off-center, a known, bounded, SAGE-fix-independent miss (not a
regression this project is trying to measure), not a full "stacked=SUCCESS". See inline comments
through `run_config()` for the chain of real bugs found and fixed to get here (wrong hardcoded
pair ids, non-converging IK silently accepted, PD gravity-sag never closing without a corrective
pass, a "booktable"-style substring-matched wrong support surface, round-vs-box corner contact,
and an overshooting correction step) -- each confirmed directly before being called a bug.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import mujoco
import imageio.v2 as imageio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_mjc import is_static, is_furniture, sage_quat, auto_cull
from arm_demo import solve_ik, ARM, hand_ee, GRASP


def hand_pos_for_q(m, d, q):
    """Forward-kinematics-only check of where a candidate joint config actually puts the hand --
    solve_ik returns whatever qpos it has after `iters`, even if it never converged (no residual
    check inside it), so a tough reach (near a singularity/joint-limit) can silently come back as
    a joint target that's nowhere near the requested Cartesian point."""
    d2 = mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    d2.qpos[:ARM] = q
    mujoco.mj_kinematics(m, d2); mujoco.mj_comPos(m, d2)
    hid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")
    return d2.xpos[hid] + d2.xmat[hid].reshape(3, 3) @ GRASP


def solve_ik_checked(m, d, target, q0, label="", tol=0.015, **kw):
    """solve_ik, but verify the result actually reaches `target`; if not (bad local minimum from
    a too-large Cartesian jump), bisect toward an intermediate point first and retry from there --
    cheap and avoids ever commanding the arm to a joint pose that doesn't mean what we think."""
    q = solve_ik(m, target, q0, **kw)
    err = np.linalg.norm(hand_pos_for_q(m, d, q) - target)
    tries = 0
    q_from = q0
    while err > tol and tries < 6:
        p_from = hand_pos_for_q(m, d, q_from)
        mid = p_from + (target - p_from) * 0.5
        q_mid = solve_ik(m, mid, q_from, **kw)
        q = solve_ik(m, target, q_mid, **kw)
        err = np.linalg.norm(hand_pos_for_q(m, d, q) - target)
        q_from = q_mid
        tries += 1
    if err > tol:
        print(f"  !! IK {label} did not converge: target={target.round(3)} "
              f"achieved_err={err:.3f}m after {tries} bisections", flush=True)
    elif tries:
        print(f"  (IK {label} needed {tries} bisection(s), final err={err:.4f}m)", flush=True)
    return q

ROOT = Path(__file__).resolve().parent.parent
FRANKA_DIR = Path(__file__).resolve().parent / "franka"
ARM_REACH_Z = 0.12          # the height other scripts' floor-mounted arm comfortably reaches down to
ARM_STANDOFF = 0.33         # how far in front of the target pair (along the line between them
                             # rotated 90 deg) the arm base sits


def find_pair(objs, prefer_type):
    matches = [o for o in objs if o["type"] == prefer_type]
    best_pair, best_d = None, None
    for i, a in enumerate(matches):
        for b in matches[i + 1:]:
            dx = a["position"]["x"] - b["position"]["x"]
            dy = a["position"]["y"] - b["position"]["y"]
            dist = (dx * dx + dy * dy) ** 0.5
            if best_d is None or dist < best_d:
                best_d, best_pair = dist, (a, b)
    return best_pair


def build(layout, config, cull_ids, bottom, top, shift, centroid, declutter_r, table_id,
          exempt_arm_collision=False, visual_clutter=False, target_rgba=None):
    objs = [o for r in layout["rooms"] for o in r["objects"]]
    cull_ids = set(cull_ids)
    bodies = []
    bottom_id, top_id = bottom["id"], top["id"]
    for o in objs:
        # visual_clutter (render-only): objects the physics drops are instead re-added as
        # collision-FREE geoms (contype/conaffinity 0) so a render shows the real populated scene
        # while the policy's physics stays byte-identical to the decluttered training env.
        vis_only = False
        if config == "fixed" and o["id"] in cull_ids and o["id"] not in (bottom_id, top_id):
            if visual_clutter:
                vis_only = True
            else:
                continue
        is_target = o["id"] in (bottom_id, top_id)
        if not is_target and o["id"] != table_id and not vis_only:
            # declutter: drop every other manipuland AND small movable furniture (chairs etc) near
            # the target table, keeping ONLY the exact table-object our pair sits on -- NOT any
            # object whose TYPE merely contains the substring "table" (confirmed directly: a
            # "booktable" side-table/stand got wrongly protected by a substring check and stayed
            # in the arm's way; only the one real supporting table should survive this filter).
            dx = o["position"]["x"] - centroid[0]
            dy = o["position"]["y"] - centroid[1]
            if (dx * dx + dy * dy) ** 0.5 < declutter_r:
                if visual_clutter:
                    vis_only = True
                else:
                    continue
        d = o["dimensions"]
        # shrink only the horizontal footprint (avoids false "interpenetration" between objects
        # sitting side by side) -- NEVER height: shrinking height too silently drops the box's
        # top surface below where SAGE's own recorded position expects a resting object to land
        # (confirmed directly: a 90%-height table left a ~7cm gap, enough for a candle placed on
        # it to fall straight through and settle on the floor instead).
        hx, hy, hz = d["width"] / 2 * 0.9, d["length"] / 2 * 0.9, d["height"] / 2
        p = o["position"]
        x, y, z = p["x"] + shift[0], p["y"] + shift[1], p["z"] + shift[2]
        q = sage_quat(o)
        is_tgt = o["id"] in (bottom_id, top_id)
        # target_rgba (e.g. "... 0" for alpha 0) lets a caller hide the reference pair in renders
        # without changing physics -- used by the slot env, whose real manipuland is a separate body.
        rgba = (target_rgba if (is_tgt and target_rgba) else
                ("0.3 0.68 0.46 1" if is_tgt else "0.62 0.58 0.52 1"))
        # only the TOP (carried/placed) target object gets a cylinder collision shape, and only
        # when its footprint is near-square (plausibly round in reality). Two independently-placed
        # real objects almost never share the same yaw (confirmed directly: two pill bottles
        # differed by 61 degrees), and landing a BOX on another BOX with mismatched yaw is
        # corner-on-corner contact, not flush -- a cylinder is rotationally symmetric about its own
        # axis, so that mismatch stops mattering for exactly the shapes where "round" is also the
        # physically correct interpretation. The BOTTOM (stationary base) deliberately stays a box
        # even when it's just as round in reality: a box's flat faces self-limit how far a nudge
        # can send it, but a cylinder's near-zero rolling friction lets any small tip turn into an
        # unbounded roll (confirmed directly: making the base a cylinder too sent it rolling clean
        # off the edge of its supporting cabinet onto the floor, far worse than the corner-contact
        # problem it was meant to fix). Elongated/rectangular objects and all non-target furniture/
        # clutter keep the box too -- that mismatch risk is what the box choice was for in the
        # first place (see module docstring).
        is_top_cyl = o["id"] == top_id and 0.85 <= hx / hy <= 1.18
        if is_top_cyl:
            # condim="6" is required for the rolling-friction coefficient (3rd value) to do
            # anything at all -- MuJoCo's default condim=3 contact only has sliding friction;
            # torsional/rolling resistance is silently ignored below condim=4/6 respectively.
            # Confirmed directly: raising rolling friction 20x with condim left at its default
            # produced a byte-identical rollout, proving it was never actually being applied.
            geom = (f'<geom type="cylinder" pos="0 0 {hz}" '
                    f'size="{max((hx+hy)/2,0.01)} {max(hz,0.01)}" rgba="{rgba}" condim="6"')
        else:
            size = f"{max(hx,0.01)} {max(hy,0.01)} {max(hz,0.01)}"
            geom = f'<geom type="box" pos="0 0 {hz}" size="{size}" rgba="{rgba}"'
        if vis_only:
            # render-only context object: no collisions at all, so it cannot perturb the policy
            bodies.append(f'<body pos="{x} {y} {z}" quat="{q}">'
                          f'{geom} contype="0" conaffinity="0"/></body>')
            continue
        if is_static(o):
            bodies.append(f'<body pos="{x} {y} {z}" quat="{q}">'
                          f'{geom} contype="1" conaffinity="3"/></body>')
        else:
            mass = max(o.get("mass", 0.2), 0.05)
            # the stationary bottom target gets extra mass/inertia -- something (most likely the
            # gripper's own body, not the carried object, since slowing the final approach 2.5x
            # had zero effect on the size of the bump) nudges it by a consistent few cm during the
            # close-quarters final placement regardless of how gently that approach is driven.
            # Making it harder to push is the simplest way to absorb that without having to
            # chase down exactly which link is clipping it at this range.
            if o["id"] == bottom_id:
                mass *= 6
            # a cylinder's default rolling friction (0.001, same as everything else) is low
            # enough that even a brief sideways torque -- e.g. the gripper's own fingers sliding
            # off a round surface as they open -- can set it rolling indefinitely, since a round
            # shape (unlike a box) never self-corrects back onto a flat face. Confirmed directly:
            # the held top object was placed within 4mm of dead-center on the bottom object, then
            # drifted over 10cm sideways during the 140-step release-settle window where the arm
            # itself never moved -- the only thing happening was the gripper opening around it.
            # Raising JUST the rolling-friction coefficient (3rd value) stops that specific failure
            # mode without making the cylinder slide-resistant in a way that would fight genuine,
            # deliberate placement motion.
            friction = "1 0.02 0.05" if is_top_cyl else "1 0.02 0.001"
            # a trained RL policy (deploy_policy_real_scene.py) assumes grasping is PURELY
            # kinematic, exactly as it was trained (arm_gripper_env.py gives blocks contype=2/
            # conaffinity=2 specifically so the arm's own default-1/1 collision geoms never touch
            # them -- confirmed there as fatal for RL exploration otherwise). The scripted
            # sequence in this file never needed that exemption since it drives via precomputed
            # waypoints, but deploying a policy into a scene where the arm DOES physically collide
            # with its own target objects -- something the policy never saw in training -- showed
            # up as the stationary "bottom" object drifting significantly despite never being
            # grasped at all, purely from the arm/gripper body colliding with it while the policy
            # (still adapting to the new scene) wandered nearby.
            coll = ' contype="2" conaffinity="2"' if (exempt_arm_collision and is_target) else ""
            bodies.append(f'<body name="{o["id"]}" pos="{x} {y} {z}" quat="{q}"><freejoint/>'
                          f'{geom} mass="{mass}" friction="{friction}"{coll}/></body>')
    xml = f"""
<mujoco model="arm_stack_full_scene">
  <include file="panda.xml"/>
  <visual><global offwidth="640" offheight="520"/><headlight diffuse="0.5 0.5 0.5" ambient="0.4 0.4 0.4"/></visual>
  <worldbody>
    <geom type="plane" size="8 8 0.1" rgba="0.26 0.27 0.32 1" contype="1" conaffinity="3"/>
    <light pos="3 3 4" dir="-1 -1 -1.5" diffuse="0.9 0.9 0.9"/>
    <light pos="-2 1 4" dir="1 -0.5 -1.5" diffuse="0.5 0.5 0.6"/>
    {''.join(bodies)}
  </worldbody>
</mujoco>"""
    return xml


def run_config(layout, config, cam, cull_ids, bottom, top, shift, centroid, declutter_r, table_id):
    xml = build(layout, config, cull_ids, bottom, top, shift, centroid, declutter_r, table_id)
    (FRANKA_DIR / "_arm_full_scene_tmp.xml").write_text(xml)
    m = mujoco.MjModel.from_xml_path(str(FRANKA_DIR / "_arm_full_scene_tmp.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 460, 560); frames = []
    blk0 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bottom["id"])
    blk1 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, top["id"])
    print(f"  [{config}] pre-settle: blk0={d.xpos[blk0].round(3)} blk1={d.xpos[blk1].round(3)} "
          f"dist={np.linalg.norm(d.xpos[blk0]-d.xpos[blk1]):.3f}m", flush=True)

    def snap():
        r.update_scene(d, cam); frames.append(r.render().copy())

    for k in range(70):
        d.ctrl[7] = 255; mujoco.mj_step(m, d)
        if k % 2 == 0:
            snap()

    c0 = d.xpos[blk1].copy()
    print(f"  [{config}] post-settle: blk0={d.xpos[blk0].round(3)} blk1={c0.round(3)} "
          f"dist={np.linalg.norm(d.xpos[blk0]-c0):.3f}m", flush=True)
    thz = top["dimensions"]["height"] / 2
    bhz = bottom["dimensions"]["height"] / 2
    grasp_depth = min(0.06, thz * 0.9)
    p_above0 = np.array([c0[0], c0[1], c0[2] + 0.16])
    p_at0 = np.array([c0[0], c0[1], c0[2] - grasp_depth])
    p_lift0 = np.array([c0[0], c0[1], c0[2] + 0.30])
    q_above0 = solve_ik_checked(m, d, p_above0, d.qpos[:ARM], "above0")
    q_at0 = solve_ik_checked(m, d, p_at0, q_above0, "at0")
    q_lift0 = solve_ik_checked(m, d, p_lift0, q_at0, "lift0")
    c1 = d.xpos[blk0].copy()
    stack_xy = c1[:2]
    stack_z = c1[2] + bhz + thz
    p_above1 = np.array([stack_xy[0], stack_xy[1], stack_z + 0.20])
    # a small POSITIVE gap, never overlap -- while "held" is true the top object's pose is forced
    # every substep regardless of contact, so commanding it to overlap bottom bakes in a
    # penetration that, the instant physics takes back over on release, has to be corrected in a
    # single step -- structurally the same interpenetration-explosion this whole project is about
    # (see the "SAGE push-explosion" finding). Confirmed directly: every candidate pair tested
    # with a deliberate -0.005 overlap landed cleanly while still held, then popped apart
    # violently (tens of cm) in the very first release-settle steps, consistently, regardless of
    # which two real objects were used -- the overlap-at-release moment was the common thread, not
    # any one candidate's geometry. Stopping just above contact means gravity (not a solver
    # correction) closes the gap, and both bodies are free when any contact response happens.
    p_place = np.array([stack_xy[0], stack_xy[1], stack_z + 0.004])
    # retreat sideways BEFORE lifting, back the way the arm came, rather than straight up through
    # the airspace directly over the freshly-placed stack -- a pure vertical lift still has the
    # (wide-open, but not infinitely thin) gripper passing right over the two small objects, and
    # that was enough to knock the top one off during testing. Clear height must be ABOVE the
    # placed top object's own upper surface (stack_z + thz), not just above stack_z itself --
    # confirmed directly: an earlier version of this clearance (stack_z + 0.03) was still BELOW
    # the top object's own top face whenever thz > 0.03, so the "clear" move dragged the gripper
    # straight through the object it was trying to clear.
    away_dir = c0[:2] - stack_xy
    away_dir = away_dir / (np.linalg.norm(away_dir) + 1e-6)
    p_clear = np.array([stack_xy[0] + away_dir[0] * 0.12, stack_xy[1] + away_dir[1] * 0.12,
                         stack_z + thz + 0.05])
    p_retreat = np.array([p_clear[0], p_clear[1], stack_z + 0.30])
    q_above1 = solve_ik_checked(m, d, p_above1, q_lift0, "above1")
    q_place = solve_ik_checked(m, d, p_place, q_above1, "place")
    q_clear = solve_ik_checked(m, d, p_clear, q_place, "clear")
    q_retreat = solve_ik_checked(m, d, p_retreat, q_clear, "retreat")

    # Kinematic pose-copy grasp (same mechanic as arm_gripper_env.py's validated curriculum
    # policies, not real contact friction): once "held" is set, the top object's qpos is
    # overwritten every substep to track the hand's pose exactly (canonical snap: zero relative
    # offset, identity relative orientation), velocity zeroed. Real contact grasping kept
    # dropping the object mid-transport even once it was securely picked up (confirmed directly:
    # friction alone wasn't enough to carry it through the lift+transport waypoints without
    # slipping) -- this is also what the trained RL policy's own environment assumes, so it's the
    # right mechanic to use if we're going to port that policy in next.
    held = [False]
    rel_pos = np.zeros(3)
    rel_quat = np.array([1.0, 0.0, 0.0, 0.0])

    def apply_hold():
        if not held[0]:
            return
        ph, hid = hand_ee(m, d)
        qh = d.xquat[hid].copy()
        newp, newq = np.zeros(3), np.zeros(4)
        mujoco.mju_mulPose(newp, newq, ph, qh, rel_pos, rel_quat)
        adr = m.jnt_qposadr[m.body_jntadr[blk1]]
        dadr = m.jnt_dofadr[m.body_jntadr[blk1]]
        d.qpos[adr:adr + 3] = newp
        d.qpos[adr + 3:adr + 7] = newq
        d.qvel[dadr:dadr + 6] = 0.0

    def drive(qgoal, grip_open, steps):
        q0 = d.ctrl[:ARM].copy()
        for k in range(steps):
            a = (k + 1) / steps
            d.ctrl[:ARM] = (1 - a) * q0 + a * qgoal
            d.ctrl[7] = 255 if grip_open else 0
            apply_hold()
            mujoco.mj_step(m, d)
            if k % 2 == 0:
                snap()

    def drive_cartesian(p_from, p_to, grip_open, steps, waypoints=8, label=""):
        # joint-space interpolation between two IK endpoints doesn't guarantee a straight
        # Cartesian path -- the hand can swing sideways mid-descent and clip the object it's
        # trying to grasp (confirmed directly: the candle settled at the exact right height,
        # then got knocked 19cm sideways right as the gripper closed on it). Re-solve IK at
        # several points along the straight line instead. Each waypoint goes through the
        # convergence-checked solver too -- solve_ik alone can silently return an unconverged
        # joint pose (bad local minimum near a singularity/joint-limit) for a single tough
        # intermediate point, and since a HELD object tracks the hand's true pose, that one bad
        # waypoint is enough to fling it across the room even though start/end targets are fine.
        q_cur = d.ctrl[:ARM].copy()
        per = max(steps // waypoints, 1)
        for wi in range(1, waypoints + 1):
            p = p_from + (p_to - p_from) * (wi / waypoints)
            q_cur = solve_ik_checked(m, d, p, q_cur, f"{label}#{wi}")
            for k in range(per):
                d.ctrl[:ARM] = q_cur
                d.ctrl[7] = 255 if grip_open else 0
                apply_hold()
                mujoco.mj_step(m, d)
                if k % 2 == 0:
                    snap()
        # dwell at the final joint target -- the PD-controlled arm doesn't instantly reach a
        # commanded pose, and a handful of steps per waypoint isn't always enough to catch up
        # (confirmed directly: after a 0.2m descent, the carried object was still 0.07m above the
        # intended placement height even though every waypoint's IK had converged fine -- the arm
        # just hadn't physically gotten there yet). No reason to rush this; give it real time.
        for k in range(40):
            d.ctrl[:ARM] = q_cur
            d.ctrl[7] = 255 if grip_open else 0
            apply_hold()
            mujoco.mj_step(m, d)
            if k % 2 == 0:
                snap()

    d.ctrl[:ARM] = d.qpos[:ARM]
    drive(q_above0, True, 110)
    drive_cartesian(p_above0, p_at0, True, 130, label="descend")
    held[0] = True   # canonical snap: grasp locks in zero relative offset/identity orientation
    for _ in range(60):
        d.ctrl[7] = 0
        apply_hold()
        mujoco.mj_step(m, d)
        if _ % 2 == 0: snap()
    # every remaining segment also needs cartesian interpolation, not just the approach -- a
    # HELD object follows the gripper's real (not commanded) path, so any joint-space swing while
    # holding something flings it across the room (confirmed directly: the target object's y
    # position jumped from 0.15 to 0.81 to 1.39 metres across the plain drive() lift+transport
    # calls, nowhere near a controlled vertical lift).
    drive_cartesian(p_at0, p_lift0, False, 130, label="lift")
    print(f"[{config}] top after lift: {d.xpos[blk1].round(3)}", flush=True)
    drive_cartesian(p_lift0, p_above1, False, 130, waypoints=16, label="transport")
    print(f"  [{config}] p_above1 target={p_above1.round(3)}  top={d.xpos[blk1].round(3)}  "
          f"bottom={d.xpos[blk0].round(3)}  p_place target={p_place.round(3)}  "
          f"stack_z={stack_z:.3f} thz={thz:.3f} bhz={bhz:.3f}", flush=True)
    drive_cartesian(p_above1, p_place, False, 110, label="descend2")
    print(f"  [{config}] right after descend2 (pre-correction): top={d.xpos[blk1].round(3)} "
          f"bottom={d.xpos[blk0].round(3)}", flush=True)
    # the PD-controlled arm has no integral term, so carrying a mass at a stretched-out pose
    # settles at a steady-state GRAVITY SAG below the commanded target, not just a transient lag
    # -- more dwell time alone never closes that gap (confirmed directly: byte-identical final
    # height whether dwelling 40 or 140 extra steps). Closing it instead requires over-commanding
    # the target by the measured shortfall and redriving, the same way a real controller would use
    # integral action -- cheap since we can just measure the held object's actual height directly.
    # NOTE: an earlier version of this loop also re-read bottom's current xy each iteration,
    # intending to track any drift -- it made things worse (bottom ended up sliding ~20cm,
    # occasionally off the edge of its support), most likely because chasing a moving target
    # across iterations adds its own cumulative disturbance rather than converging. A single
    # static xy target (computed once, before any of this ever touches bottom) is calmer.
    # NOTE: the first version of this loop corrected by the FULL measured error each time, which
    # is only valid if the controller's undershoot is the same for the next (much shorter) hop as
    # it was for the long original descent -- it isn't: a 2cm follow-up move has far less lag than
    # the 0.2m descent that produced the error estimate, so applying the full correction reliably
    # overshot by about 2cm, driving the cylinder INTO the box instead of just above it (confirmed
    # directly: commanded z ended up ~0.02 below stack_z, a real overlap, not the intended small
    # gap). The break condition (`err < tol`) also didn't catch that overshoot, since an overshoot
    # shows up as a large NEGATIVE error. Damping each correction and checking abs(err) fixes both.
    p_corrected = p_place.copy()
    for _ in range(4):
        cur_z = d.xpos[blk1][2]
        err = cur_z - p_place[2]
        if abs(err) < 0.004:
            break
        p_corrected = p_corrected - np.array([0.0, 0.0, err * 0.6])
        drive_cartesian(d.xpos[blk1].copy(), p_corrected, False, 100, waypoints=8, label="place-fix")
    print(f"[{config}] top after place: {d.xpos[blk1].round(3)}  bottom at: {d.xpos[blk0].round(3)}",
          flush=True)
    held[0] = False  # release -- the object settles under real physics from here on
    for _ in range(140):
        d.ctrl[7] = 255; mujoco.mj_step(m, d)
        if _ % 2 == 0: snap()
    print(f"  [{config}] after release-settle: top={d.xpos[blk1].round(3)}  "
          f"bottom={d.xpos[blk0].round(3)}", flush=True)
    drive_cartesian(p_place, p_clear, True, 90, label="clear")
    print(f"  [{config}] after sideways clear: top={d.xpos[blk1].round(3)}  "
          f"bottom={d.xpos[blk0].round(3)}", flush=True)
    drive_cartesian(p_clear, p_retreat, True, 110, label="retreat")
    print(f"  [{config}] after retreat: top={d.xpos[blk1].round(3)}  "
          f"bottom={d.xpos[blk0].round(3)}", flush=True)

    p_bottom = d.xpos[blk0].copy()
    p_top = d.xpos[blk1].copy()
    z_err = abs(p_top[2] - (p_bottom[2] + bhz + thz))
    xy_err = np.linalg.norm(p_top[:2] - p_bottom[:2])
    stacked = z_err < 0.02 and xy_err < 0.025
    # distinguish a close, stable, bounded miss (both objects at rest, nowhere near each other's
    # dynamics still unfolding) from the chaotic failures earlier candidates produced (objects
    # flung ~1m, rolled off the support surface entirely) -- those aren't the same kind of
    # "FAILED" and shouldn't be reported identically.
    near_stack = z_err < 0.05 and xy_err < 0.08
    print(f"[{config}] final: z_err={z_err:.3f}m xy_err={xy_err:.3f}m "
          f"({'STACKED' if stacked else 'near-stack' if near_stack else 'FAR MISS'})", flush=True)
    r.close()
    return frames, stacked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="20251213_203451_layout_b431ac98")
    ap.add_argument("--prefer-type", default="jar2")
    ap.add_argument("--ids", nargs=2, default=[
        # 4 identical round jars in this scene; this is the closest pair (0.08m apart), resting on
        # a real cabinet (found via is_furniture() + a furniture-scale size filter, not a literal
        # type=="table" match -- these jars sit on a nightstand/cabinet-class surface, not
        # anything literally named "table"). Best validated candidate as of this pass: height
        # converges almost exactly, stable through release/retreat, lands ~5cm off laterally --
        # see module docstring.
        "room_52c38570_jar2_07b68cab", "room_52c38570_jar2_968771f2"])
    ap.add_argument("--same-shelf", action="store_true", default=False)
    a = ap.parse_args()
    layout = json.loads(next((ROOT / "data/sage/scenes" / a.scene).glob("layout_*.json")).read_text())
    objs = [o for r in layout["rooms"] for o in r["objects"]]
    if a.ids:
        by_id = {o["id"]: o for o in objs}
        bottom, top = by_id[a.ids[0]], by_id[a.ids[1]]
    else:
        bottom, top = find_pair(objs, a.prefer_type)
    print(f"stacking pair: {bottom['type']}  {bottom['id']} <- {top['id']}", flush=True)
    if a.same_shelf and abs(bottom["position"]["z"] - top["position"]["z"]) > 0.1:
        print(f"  real z's differ by {abs(bottom['position']['z']-top['position']['z']):.2f}m "
              f"(different shelves) -- overriding top's z to match bottom's, nothing else changed",
              flush=True)
        top = dict(top)
        top["position"] = dict(top["position"])
        top["position"]["z"] = bottom["position"]["z"]

    real_xy = np.array([(bottom["position"]["x"] + top["position"]["x"]) / 2,
                         (bottom["position"]["y"] + top["position"]["y"]) / 2])
    real_z = (bottom["position"]["z"] + top["position"]["z"]) / 2
    # The panda arm (<include file="panda.xml"/>) is always inserted at world origin, so the
    # target pair's REAL room coordinates (several metres away) would be unreachable -- rigidly
    # shift the ENTIRE scene (every object, by the same x/y/z amount) so the target lands at the
    # arm's usual reach point. Every other object keeps its true relative distance and direction
    # from the target; only the absolute origin moves. This is still the whole room, not a crop.
    target_xy = np.array([0.52, 0.0])
    shift = np.array([target_xy[0] - real_xy[0], target_xy[1] - real_xy[1], ARM_REACH_Z - real_z])
    print(f"scene shift: {shift.round(3)}  (target real xyz=({real_xy[0]:.2f},{real_xy[1]:.2f},"
          f"{real_z:.2f}) -> ({target_xy[0]},{target_xy[1]},{ARM_REACH_Z}))", flush=True)

    cull_ids, _ = auto_cull(a.scene)
    print(f"critic culls {len(cull_ids)} unstable objects from the full scene", flush=True)

    # the ONE real support surface our pair sits on: closest object matching the project's own
    # is_furniture() classifier (table, nightstand, counter, cabinet, desk, ...) to the centroid --
    # never a substring match on the word "table" itself, which previously let an unrelated
    # "booktable" side-stand survive the declutter pass and keep blocking the arm. Many objects in
    # these scenes rest on something that isn't literally type=="table" (a nightstand, a counter),
    # so restricting to that one literal string missed the real surface entirely for those pairs.
    # is_furniture() substring-matches canonical furniture words, which also catches small
    # ACCESSORY objects whose naming convention embeds the furniture they sit on (e.g.
    # "glasses_nightstand1", "pen_nightstand" -- a tray and a pen holder, not nightstands
    # themselves). Confirmed directly: that tray is a 16x11x5cm object, nowhere near
    # furniture-scale, yet being only 0.07m from the target pair (vs the real nightstand's
    # 0.56x0.54x0.74m, 0.24m away) it won the naive closest-match search and got preserved while
    # the real supporting nightstand did not -- both target objects then fell straight through
    # empty air to the floor. Require genuine furniture scale, not just the type-string match.
    tables = [o for o in objs if is_furniture(o) and
              o["dimensions"]["width"] > 0.3 and o["dimensions"]["length"] > 0.3]
    table_id = min(tables, key=lambda o: (o["position"]["x"] - real_xy[0]) ** 2 +
                   (o["position"]["y"] - real_xy[1]) ** 2)["id"] if tables else None
    print(f"preserving table: {table_id}", flush=True)

    declutter_r = 0.8  # clear every other manipuland within this radius of the target table
    cam = mujoco.MjvCamera(); cam.distance = 2.6; cam.azimuth = 138; cam.elevation = -28
    cam.lookat[:] = [target_xy[0], target_xy[1], ARM_REACH_Z + 0.15]
    halves = []
    for config in ["raw", "fixed"]:
        fr, stacked = run_config(layout, config, cam, cull_ids, bottom, top, shift, real_xy,
                                  declutter_r, table_id)
        print(f"{config:5s}: stacked={'SUCCESS' if stacked else 'FAILED'}", flush=True)
        halves.append(fr)
    n = min(len(halves[0]), len(halves[1]))
    bar_l = np.tile([90, 42, 42], (22, halves[0][0].shape[1], 1)).astype(np.uint8)
    bar_r = np.tile([42, 85, 55], (22, halves[1][0].shape[1], 1)).astype(np.uint8)
    pad = np.full((halves[0][0].shape[0] + 22, 8, 3), 20, np.uint8)
    comb = [np.hstack([np.vstack([bar_l, halves[0][i]]), pad, np.vstack([bar_r, halves[1][i]])])
            for i in range(n)]
    duration_ms = max(20, min(500, round(15000 / max(n, 1))))
    out_dir = ROOT / "results" / "web"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "arm_stack_full_scene.gif"
    imageio.mimsave(str(out_path), comb, duration=duration_ms, loop=0)
    print(f"wrote {out_path.relative_to(ROOT)} ({n} frames)", flush=True)


if __name__ == "__main__":
    main()
