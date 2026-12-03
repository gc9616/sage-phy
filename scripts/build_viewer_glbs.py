"""Export the interactive-viewer .glb files: the usable grounded scenes, real SAGE meshes,
colour-coded green (graspable manipulands) / grey (furniture & fixtures) by export_glb.py.

Runs in the trimesh venv (.venv). The cull/hazard story lives on the instability wall; the viewer
is for exploring the grounded, manipulable scenes in 3D.

    .venv/Scripts/python scripts/build_viewer_glbs.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (dropdown label, scene dir, glb stem)
SCENES = [
    ("Dining table — grounded", "20251213_174101_layout_d106e755", "view_dining"),
    ("Sideboard — grounded", "20251213_151949_layout_afd3c670", "view_sideboard"),
    ("Kitchen — grounded", "20251213_084115_layout_e5955e50", "view_kitchen"),
    ("Cup island — dense clutter", "20251213_051404_layout_234eec7a", "view_cupisland"),
]


def main():
    for label, scene, stem in SCENES:
        subprocess.run([sys.executable, str(ROOT / "scripts/export_glb.py"),
                        "--scene", scene, "--out", stem], check=True)
    print("built:", [s for _, _, s in SCENES])


if __name__ == "__main__":
    main()
