"""Export the interactive-viewer .glb files, colour-coded by the critic's ACTUAL decision:
  green = graspable manipuland        grey = furniture / wall & ceiling fixtures
  red   = objects the critic culls (drift > 15 cm once physics is real)

Two venvs are involved: auto_cull needs MuJoCo (.venv-rl, which runs THIS script), export_glb needs
trimesh (.venv). So we compute the cull set here, map object ids -> mesh source_ids, and shell out to
export_glb with the .venv interpreter, passing the culled source_ids as --highlight (red).

    .venv-rl/Scripts/python scripts/build_viewer_glbs.py
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "rl"))
from scene_mjc import auto_cull   # noqa: E402  (needs .venv-rl / mujoco)

VENV_PY = ROOT / ".venv/Scripts/python.exe"      # has trimesh for export_glb

# (dropdown label, scene dir, glb stem)
SCENES = [
    ("Dining table — grounded", "20251213_174101_layout_d106e755", "view_dining"),
    ("Sideboard — grounded", "20251213_151949_layout_afd3c670", "view_sideboard"),
    ("Kitchen — grounded", "20251213_084115_layout_e5955e50", "view_kitchen"),
    ("Cup island — dense clutter", "20251213_051404_layout_234eec7a", "view_cupisland"),
]


def main():
    for label, scene, stem in SCENES:
        layout = json.loads(next((ROOT / "data/sage/scenes" / scene).glob("layout_*.json")).read_text())
        by_id = {o["id"]: o for r in layout["rooms"] for o in r["objects"]}
        cull_ids, _ = auto_cull(scene)                       # the real physics critic
        sids = sorted({by_id[i]["source_id"] for i in cull_ids if i in by_id})
        print(f"{stem}: critic culls {len(cull_ids)} objects -> {len(sids)} meshes highlighted red")
        subprocess.run([str(VENV_PY), str(ROOT / "scripts/export_glb.py"),
                        "--scene", scene, "--out", stem, "--highlight", *sids], check=True)
    print("built:", [s for _, _, s in SCENES])


if __name__ == "__main__":
    main()
