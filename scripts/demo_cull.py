"""Headline demo: SAGE's physics critic certifies a scene as stable under its own pinned
physics. Our grounded critic runs real physics, finds the objects that slide/tilt (hazards for
a robot and corruptors of training data), and CULLS just those -- keeping the scene and the
stable objects. Renders before (culled objects highlighted red) vs after (them removed).

    python scripts/demo_cull.py --layout data/sage/scenes/<s>/layout_<id>.json \
        --eye 3.2 2.4 1.55 --target 0.3 2.1 1.25 --out cull_demo
"""
import argparse
import json

import numpy as np

from render import add_lighting_and_camera   # scripts/ is on sys.path when run directly
from sage_phy import critic
from sage_phy.backends.isaac import IsaacBackend
from sage_phy.config import load_config, repo_path


def red_material(stage, prim_paths):
    from pxr import Gf, Sdf, UsdShade
    mat = UsdShade.Material.Define(stage, "/World/_cull_red")
    sh = UsdShade.Shader.Define(stage, "/World/_cull_red/S")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.9, 0.05, 0.05))
    sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.7, 0.0, 0.0))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    for p in prim_paths:
        prim = stage.GetPrimAtPath(p)
        if prim and prim.IsValid():
            prim.ApplyAPI(UsdShade.MaterialBindingAPI)
            UsdShade.MaterialBindingAPI(prim).Bind(mat)


def render_still(be, eye, target, highlight=None, warmup=60):
    """Render one lit still of the current scene. Keeps SAGE's pinned physics (objects stay put),
    plays the sim so the renderer ticks, and grabs a frame."""
    from isaacsim.sensors.camera import Camera
    cam_path = add_lighting_and_camera(be.stage, eye, target)
    if highlight:
        red_material(be.stage, highlight)
    be.sim.reset()
    be.sim.play()
    cam = Camera(prim_path=cam_path, resolution=(960, 540))
    cam.initialize()
    frame = None
    for _ in range(warmup):
        be.sim.step(render=True)
        cam.get_current_frame()
        be.app.update()
        r = cam.get_rgba()
        if r is not None and getattr(r, "size", 0):
            frame = np.asarray(r)[..., :3].astype(np.uint8).copy()
    if frame is None:
        raise RuntimeError("render_still captured no frame")
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True)
    ap.add_argument("--eye", nargs=3, type=float, required=True)
    ap.add_argument("--target", nargs=3, type=float, required=True)
    ap.add_argument("--out", default="cull_demo")
    args = ap.parse_args()

    orig_path = repo_path(args.layout)
    layout = json.loads(orig_path.read_text())

    be = IsaacBackend(load_config())

    # 1. grounded-physics tier -> which objects slide/tilt
    verdicts = critic.scene_verdicts(layout)
    critic.grounded_settle(be, str(orig_path), verdicts, seconds=1.0)
    cull = critic.unstable_ids(verdicts)
    print(f"grounded critic: {len(cull)}/{len(verdicts)} objects unstable -> cull "
          f"{[v.type for v in verdicts if v.id in set(cull)]}")

    # 2. BEFORE: fresh pinned load (authored poses, objects held still), cull objects red
    be.load_scene(str(orig_path), fresh=True)
    before = render_still(be, args.eye, args.target, highlight=[f"/World/{i}" for i in cull])

    # 3. AFTER: cull the unstable objects, reload, render
    culled = critic.cull_unstable(layout, cull)
    culled_path = orig_path.with_name(orig_path.stem + "_culled.json")
    culled_path.write_text(json.dumps(culled))
    be.load_scene(str(culled_path))
    after = render_still(be, args.eye, args.target)

    # 4. composite + save (before be.close(), which os._exit()s)
    from PIL import Image, ImageDraw
    out_dir = repo_path("report")
    out_dir.mkdir(exist_ok=True)
    ims = [Image.fromarray(x) for x in (before, after)]
    w, h = ims[0].size
    canvas = Image.new("RGB", (w * 2 + 24, h + 34), (20, 20, 24))
    canvas.paste(ims[0], (8, 30)); canvas.paste(ims[1], (w + 16, 30))
    d = ImageDraw.Draw(canvas)
    d.text((10, 8), f"BEFORE: SAGE certified all {len(verdicts)} stable "
                    f"(red = {len(cull)} that slide/tilt under real physics)", fill=(235, 235, 235))
    d.text((w + 18, 8), f"AFTER: grounded critic culled {len(cull)} -> "
                        f"{len(verdicts) - len(cull)} verified-stable objects", fill=(235, 235, 235))
    out = out_dir / f"{args.out}.png"
    canvas.save(out)
    json.dump({"scene": orig_path.parent.name, "n_total": len(verdicts), "n_culled": len(cull),
               "culled": [{"type": v.type, "drift_cm": round((v.drift_m or 0) * 100, 1),
                           "tilt_deg": round(v.tilt_deg or 0, 1)}
                          for v in verdicts if v.id in set(cull)]},
              open(repo_path(f"results/isaac/cull_{orig_path.parent.name}.json"), "w"), indent=1)
    print(f"WROTE {out}")
    be.close()


if __name__ == "__main__":
    main()
