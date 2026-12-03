# Desktop checklist (gates G1 → G4)

Bring up and verify the Isaac side, gate by gate. Each gate exists to catch a specific failure
cheaply **before** it can silently corrupt an experiment. Run from the repo root (all paths are
relative to it). `PY=.venv/Scripts/python` (Windows) or `.venv/bin/python` (Linux). Full
install details and the reasons behind each flag are in [docs/isaac_setup.md](docs/isaac_setup.md).

Headless, over SSH inside `tmux` (or a scheduled task on Windows) so a dropped connection
doesn't kill a run. Set `OMNI_KIT_ACCEPT_EULA=YES` in the environment.

## 0. Pure-Python side — no GPU
*Why:* confirms the analysis code and the closed-form reference are sound independent of Isaac.
```bash
$PY -m pip install -e .[dev]
$PY -m pytest -q                 # expect: all passed
$PY -m sage_phy g4               # expect: three PASS lines (analytic reference)
```

## 1. G1 — Isaac Sim runs headless
*Why:* proves the GPU, driver, renderer backend and Isaac install actually work before anything
depends on them. A dropped 1 kg cube must come to rest on the ground plane.
```bash
OMNI_KIT_ACCEPT_EULA=YES $PY -u scripts/check_isaac.py
```
**Pass:** ends with `G1 PASS`, cube at z ≈ 0.05 m; note the steps/s. The script forces the
D3D12 backend (`--/app/vulkan=false`); on this hybrid-GPU laptop the Vulkan backend segfaults
in `rtx.scenedb.plugin` regardless of driver version (see docs).

## 2. Isaac-side deps, SAGE's loader, and scenes
*Why:* SAGE's loader pulls in extra native libs; the physics-loader unit test confirms USD
read-back/verify logic without a full scene.
```bash
$PY -m pip install -r requirements-isaac.txt     # pins matter — see docs/isaac_setup.md
$PY -m pytest -q tests/test_physics_usd.py        # expect 3 passed (needs usd-core)
$PY scripts/fetch_scenes.py --kits-only           # SAGE loader -> data/sage/kits
$PY scripts/select_scenes.py --scan 120           # rank scenes; pick usable ones
$PY scripts/fetch_scenes.py --rooms kitchen dining --want 3   # or download selected scenes
```
*Why select first:* most "kitchen" scenes cram objects onto cabinet tops, embedded and
overlapping — unusable for a clean push/lift. The selector rejects those.

## 3. G2 — Stage-1 audit: SAGE's loader, unmodified, then read back the applied physics
*Why:* establishes what a SAGE scene *actually* runs with (the baseline the whole project
compares against), using SAGE's own loader so the numbers are SAGE's, not ours.
```bash
OMNI_KIT_ACCEPT_EULA=YES $PY -u data/sage/kits/load_isaacsim_demo.py \
    data/sage/scenes/<scene>/layout_<id>.json --/app/vulkan=false
OMNI_KIT_ACCEPT_EULA=YES $PY -u -m sage_phy --backend isaac readback \
    --layout data/sage/scenes/<scene>/layout_<id>.json
```
**Pass:** SAGE's demo prints a stability ratio; `results/isaac/readback.json` shows every
object with `direct_static`=1e20, `linear_damping`=10, `max_linear_velocity`=0.5,
`max_angular_velocity`=0.5. Commit `readback.json`.

## 4. F0 + G3 — the push primitive on a real object
*Why:* F0 answers whether PhysX honours the 10²⁰ friction; G3 confirms the push/reset/runner
actually work on a real object before committing to overnight sweeps.
```bash
# configs/objects.json must hold the object: prim_path /World/<id> and its support prim.
OMNI_KIT_ACCEPT_EULA=YES $PY -u -m sage_phy --backend isaac f0 --object <id>
```
**Pass:** four displacements and a verdict (`applied` / `ignored` / `indistinguishable`); the
object stays upright (tilt ≈ 0) and the pusher clearly contacts it. If an object explodes or
the pusher misses, it's a selection or frame-handling problem — see `docs/isaac_setup.md`.

Optional visual check:
```bash
OMNI_KIT_ACCEPT_EULA=YES $PY -u scripts/render.py push --object <id> \
    --eye 1.45 1.45 0.98 --target 1.46 2.46 0.72 --out push_check
```

## 5. G4 — closed-form check on Isaac
*Why:* the simulator must reproduce textbook Coulomb sliding before any E1/E2 number is
trusted. If G4 fails, the simulator isn't applying the parameters we set.
```bash
OMNI_KIT_ACCEPT_EULA=YES $PY -u -m sage_phy --backend isaac g4
```

## Notes
- Results append to `results/isaac/*.jsonl`; re-running skips finished episodes. Delete the
  file to force a clean re-run (needed after any backend fix — old rows are stale).
- Don't edit `configs/default.toml` once the experiment runs start (the freeze).
- Tailscale/NoMachine are for watching only; close NoMachine during runs.
