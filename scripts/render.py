"""Render SAGE scenes for visual inspection and demo clips (headless, D3D12 backend).

Isaac Sim's renderer is only needed for *looking* at what the experiments do; the
experiments themselves run with rendering off. Two modes:

  scene  -- a lit still + short physics clip of a loaded scene. With --explode it strips
            SAGE's artificial pinning (damping, high friction, the 0.5 m/s velocity cap) so
            you can see which objects were only held in place by non-physical parameters.
  push   -- the real push primitive on one object (from configs/objects.json), to confirm
            the pusher contacts the object at COM height and slides it -- not float near the
            world origin (the frame bug fixed in backends/isaac.py; see docs/isaac_setup.md).

    python scripts/render.py scene --layout data/sage/scenes/<s>/layout_<id>.json \
        --eye 3.2 2.4 1.55 --target 0.3 2.1 1.25 --out myscene [--explode]
    python scripts/render.py push --object <id> --out push_cup

Both write results/isaac/<out>.png (first frame) and <out>.gif. Lights are added because
SAGE scenes ship none (without them every frame renders black). Camera is oriented by a
look-at matrix to dodge quaternion-convention pitfalls. Requires OMNI_KIT_ACCEPT_EULA=YES.
"""
from __future__ import annotations

import argparse

import numpy as np

from sage_phy.backends.isaac import IsaacBackend, PUSHER_SIZE
from sage_phy.config import load_config


def _objects(path: str) -> list[dict]:
    import json
    from sage_phy.config import repo_path
    with open(repo_path(path), encoding="utf-8") as f:
        return json.load(f)["objects"]


def add_lighting_and_camera(stage, eye, target):
    """SAGE scenes have no lights (black renders otherwise); add a dome + a key light at the
    camera, and a camera oriented by a look-at matrix (robust vs quaternion conventions)."""
    from pxr import Gf, UsdGeom, UsdLux
    dome = UsdLux.DomeLight.Define(stage, "/World/_render_dome")
    dome.CreateIntensityAttr(1500.0)
    key = UsdLux.SphereLight.Define(stage, "/World/_render_key")
    key.CreateIntensityAttr(60000.0)
    key.CreateRadiusAttr(0.3)
    UsdGeom.Xformable(key.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(*eye))
    camxf = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
    cam = UsdGeom.Camera.Define(stage, "/World/_render_cam")
    cam.GetFocalLengthAttr().Set(18.0)
    cam.AddTransformOp().Set(camxf)
    return "/World/_render_cam"


class Capturer:
    """Grabs downscaled RGB frames from a camera sensor as physics steps."""

    def __init__(self, be, cam_path):
        from isaacsim.sensors.camera import Camera
        self.be = be
        self.cam = Camera(prim_path=cam_path, resolution=(960, 540))
        self.cam.initialize()
        for _ in range(40):                       # warm up renderer/denoiser
            be.sim.step(render=True)
            self.cam.get_current_frame()
        self.frames = []

    def grab(self):
        self.cam.get_current_frame()
        self.be.app.update()
        r = self.cam.get_rgba()
        if r is not None and getattr(r, "size", 0):
            self.frames.append(np.asarray(r)[..., :3].astype(np.uint8)[::2, ::2].copy())

    def save(self, out):
        import imageio.v2 as imageio
        if not self.frames:
            print("NO FRAMES CAPTURED")
            return
        imageio.imwrite(f"results/isaac/{out}.png", self.frames[0])
        imageio.mimsave(f"results/isaac/{out}.gif", self.frames, duration=0.06, loop=0)
        print(f"WROTE results/isaac/{out}.png and .gif ({len(self.frames)} frames)")


def strip_pinning(stage, prim_path=None):
    """Remove SAGE's non-physical pinning (damping 10, friction 1e20, 0.5 m/s cap) from one
    prim or all rigid bodies, replacing friction with a plausible 0.5."""
    from pxr import UsdPhysics, PhysxSchema
    prims = [stage.GetPrimAtPath(prim_path)] if prim_path else list(stage.Traverse())
    for prim in prims:
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            rb.CreateLinearDampingAttr(0.0)
            rb.CreateAngularDampingAttr(0.0)
            rb.CreateMaxLinearVelocityAttr(1e8)
            rb.CreateMaxAngularVelocityAttr(1e8)
        if prim.HasAPI(UsdPhysics.MaterialAPI):
            m = UsdPhysics.MaterialAPI(prim)
            m.GetStaticFrictionAttr().Set(0.5)
            m.GetDynamicFrictionAttr().Set(0.5)


def highlight_red(stage, prim_paths):
    """Tint the given prims bright red (to mark which objects the critic flags)."""
    from pxr import Gf, Sdf, UsdShade
    mat = UsdShade.Material.Define(stage, "/World/_hl_red")
    sh = UsdShade.Shader.Define(stage, "/World/_hl_red/S")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.9, 0.05, 0.05))
    sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.7, 0.0, 0.0))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    for p in prim_paths:
        prim = stage.GetPrimAtPath(p)
        if prim and prim.IsValid():
            prim.ApplyAPI(UsdShade.MaterialBindingAPI)
            UsdShade.MaterialBindingAPI(prim).Bind(mat)


def highlight_multi(stage, specs):
    """Tint each prim its own colour, optionally with opacity<1 (glass-like, UsdPreviewSurface)
    so one object can be made see-through to reveal what pokes through it.
    specs: list of (prim_path, (r,g,b), opacity) -- e.g. one object solid, one transparent."""
    from pxr import Gf, Sdf, UsdShade
    for i, (path, color, opacity) in enumerate(specs):
        mat = UsdShade.Material.Define(stage, f"/World/_hl_multi_{i}")
        sh = UsdShade.Shader.Define(stage, f"/World/_hl_multi_{i}/S")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*[c * 0.35 for c in color]))
        # fully rough, non-metallic, zero specular -- otherwise RTX's default specular lobe can
        # mirror-reflect the dark surroundings and make the front face look black at close range
        # (edges still glow via the diffuse colour, which looked like a lighting bug but wasn't).
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        sh.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
        sh.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
        if opacity < 1.0:
            sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
            sh.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.0)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        prim = stage.GetPrimAtPath(path)
        if prim and prim.IsValid():
            prim.ApplyAPI(UsdShade.MaterialBindingAPI)
            UsdShade.MaterialBindingAPI(prim).Bind(mat)


def run_scene(be, args):
    be.load_scene(args.layout)
    cam_path = add_lighting_and_camera(be.stage, args.eye, args.target)
    be.sim.stop()
    if args.explode:
        strip_pinning(be.stage)
    if getattr(args, "highlight", None):
        highlight_red(be.stage, [f"/World/{i}" for i in args.highlight])
    be.sim.play()
    cap = Capturer(be, cam_path)
    be.sim.reset()
    for i in range(args.frames * 2):
        be.sim.step(render=True)
        if i % 2 == 0:
            cap.grab()
    cap.save(args.out)


def run_push(be, args):
    obj = next(o for o in _objects(args.objects) if o["id"] == args.object)
    be.load_scene(obj["layout"])
    cam_path = add_lighting_and_camera(be.stage, args.eye, args.target)
    be.sim.stop()
    strip_pinning(be.stage, obj["prim_path"])     # so the slide is visible
    be.sim.play()
    be._views(obj["prim_path"])
    cap = Capturer(be, cam_path)
    be._reset_object({"object_id": obj["id"], "seed": 0})

    s, v = 0.12, 0.4
    axis = np.array([*obj.get("push_axis", (1.0, 0.0)), 0.0]); axis /= np.linalg.norm(axis)
    p0, _ = be._pose()
    half, zc, _ = be._extent_along(obj["prim_path"], axis)
    start = p0 - axis * (half + PUSHER_SIZE[0] / 2 + 0.001); start[2] = zc
    qp = np.array([0, 0, 0, 1], np.float32)
    be.pusher_view.set_transforms(np.concatenate([start, qp])[None].astype(np.float32), be.idx)
    for _ in range(6):
        be.sim.step(render=True); cap.grab()
    a = v * v / (2 * s); T = 2 * s / v; t = 0.0; k = 0
    while t < T:
        t += be.dt; k += 1
        tgt = start + axis * 0.5 * a * min(t, T) ** 2
        be.pusher_view.set_kinematic_targets(np.concatenate([tgt, qp])[None].astype(np.float32), be.idx)
        be.sim.step(render=True)
        if k % 2 == 0:
            cap.grab()
    be.pusher_view.set_kinematic_targets(
        np.concatenate([start + axis * (s - 0.02), qp])[None].astype(np.float32), be.idx)
    for j in range(120):
        be.sim.step(render=True)
        if j % 2 == 0:
            cap.grab()
        if np.linalg.norm(be.obj_view.get_velocities()[0, :3]) < 1e-3:
            break
    be.pusher_view.set_kinematic_targets(np.array([[0, 0, -10, 0, 0, 0, 1]], np.float32), be.idx)
    p1, _ = be._pose()
    print(f"push displacement along axis: {float((p1 - p0) @ axis) * 100:.1f} cm")
    cap.save(args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)

    sc = sub.add_parser("scene", help="lit still + physics clip of a scene")
    sc.add_argument("--layout", required=True)
    sc.add_argument("--explode", action="store_true", help="strip SAGE's pinning first")
    sc.add_argument("--highlight", nargs="*", default=None, help="object ids to tint red")
    sc.add_argument("--frames", type=int, default=70)

    pu = sub.add_parser("push", help="render the real push primitive on an object")
    pu.add_argument("--object", required=True)
    pu.add_argument("--objects", default="configs/objects.json")

    for p in (sc, pu):
        p.add_argument("--eye", nargs=3, type=float, required=True)
        p.add_argument("--target", nargs=3, type=float, required=True)
        p.add_argument("--out", required=True)
    args = ap.parse_args()

    be = IsaacBackend(load_config())
    (run_scene if args.mode == "scene" else run_push)(be, args)
    be.close()


if __name__ == "__main__":
    main()
