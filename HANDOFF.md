# Handoff: project state as of Nov 29

Read this first in a new session, together with `README.md`, `TESTING.md` and the proposal (`docs/proposal.pdf`).

## Project
CS 6672 final project "Grounding SAGE's Physics". Plan runs Nov 22 to Dec 4. Config freeze is **Nov 30** (`configs/default.toml`).
The question: SAGE-10k ships physics that are not physical (friction 1e20, damping 10, velocity caps of 0.5 m/s and 0.5 deg/s). Does grounding mass and friction from ABO and SceneSmith's materials change whether push and lift controllers succeed and transfer?

## Done
- Full framework in `sage_phy/`, covered by 20 tests. The analytic backend runs every experiment without a GPU.
- Isaac Sim 5.0 backend (`sage_phy/backends/isaac.py`): it loads scenes with SAGE's unmodified loader, then does stop, author USD, play, tensor views, seeded jitter and a kinematic push. **It has never been run.** Lines marked `VERIFY` are the likely failure points.
- `data/abo_densities.json`: density percentiles for 163 ABO categories, committed.
- `scripts/fetch_scenes.py` scanned 400 SAGE scenes using HTTP range reads; 63 are kitchen or dining. The most common small objects are plate, book, glass, candle, bottle, wineglass, cup, spicejar, mug, cutlery and bowl. To rebuild the index: `python scripts/fetch_scenes.py --scan-only --scan 400` (git-ignored, 13 MB).

## Audit findings so far (from reading SAGE's `kits/isaacsim_utils.py`)
- SAGE applies `UsdPhysics.MaterialAPI` directly to the mesh prim with friction 1e20 and **binds no material**. Test F0 checks whether PhysX honours that.
- `MaxAngularVelocity` = 0.5, and the unit is **deg/s**, so objects can barely rotate. This is a new finding.
- PhysX combines frictions by averaging. To reach a low effective friction μe, E1 sets the support surface to the same μ as the object.

## Next, in order (GPU machine: RTX 4060 8 GB, 16 GB RAM, headless)
1. Run `TESTING.md` steps 0 to 3 (G1, kits and scenes, `readback`). Send back `results/isaac/readback.json`.
2. Write `configs/objects.json` for real objects from the downloaded scenes. Copy the format of `configs/objects.example.json`; you need the prim path `/World/<id>` and the support prim. Then run `f0`.
3. Run `calibrate` (gate G3), then the push half of `e1`, overnight in tmux.
4. Build `_lift` in `isaac.py`. It is currently NotImplemented, which blocks the lift episodes in E1 and E2.
5. Hand-built tables (no GPU needed): `data/materials.csv` (from SceneSmith's table, not from memory), `data/material_keywords.json`, `data/type_map.json` (SAGE type to ABO category, e.g. cup to DRINKING_CUP). Then pick the final 20 objects and run `e2`.

## Notes
- Every path resolves against the repo root (`config.repo_path`).
- No AI co-author lines on commits.
- Data that is git-ignored and must be re-downloaded on a new machine: `data/abo/` (only needed to rebuild densities), `data/sage/kits`, `data/sage/scenes`.
