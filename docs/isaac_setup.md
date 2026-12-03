# Isaac Sim 5.0 setup and gotchas (Windows, RTX 4060 laptop)

Everything here was learned the hard way getting the Isaac backend to actually run. Each item
says **why**, so the next person doesn't rediscover it. The guiding principle: keep the whole
environment inside one folder so a borrowed machine can be wiped by deleting it.

## Environment

- **Python 3.11** in a venv (`.venv/`). Isaac Sim 5.0.0.0's wheels are built for cp311; 3.12+
  won't resolve, and the system had only 3.15. We install 3.11 side-by-side and
  `py -3.11 -m venv .venv`.
- **Isaac Sim via pip**, not the Omniverse installer: it stays in the venv (deletable), no
  registry/Program Files writes.
  ```bash
  .venv/Scripts/python -m pip install "isaacsim[all,extscache]==5.0.0.0" \
      --extra-index-url https://pypi.nvidia.com
  ```
  The real wheels live on `pypi.nvidia.com` (the plain-PyPI entries are tiny stubs). ~11 GB.

## Dependency pins (order matters)

`requirements-isaac.txt` pins a few packages because the Isaac metapackage pins old ones and
pip will happily break them:

| Package | Pin | Why |
|---|---|---|
| numpy | 1.26.0 | isaacsim-kernel requires exactly this; numba also needs <1.27 |
| packaging | 23.0 | isaacsim-core requires exactly this |
| plyfile | ==1.0.3 | 1.1+ needs numpy>=2.0, which conflicts with the above |
| pytest | ==8.3.4 | pytest>=9 needs packaging>=24, conflicts with isaacsim-core |
| usd-core | (any) | standalone `pxr` for `tests/test_physics_usd.py` (no Isaac bootstrap) |
| pygltflib | (any) | imported by SAGE's `glb_utils.py` but absent from SAGE's own requirements |

After installing, `pip check` should be clean.

## Launching

- **EULA**: set `OMNI_KIT_ACCEPT_EULA=YES` or the first launch blocks on an `input()` prompt
  (EOFError when run non-interactively).
- **Use D3D12, not Vulkan**: pass `--/app/vulkan=false`. On this hybrid-GPU laptop (RTX 4060
  Laptop + Intel iGPU) the Vulkan backend segfaults in `rtx.scenedb.plugin` during RTX Hydra
  init — reproducible on driver 551.95 **and** 621.40, so it is *not* a driver-version issue
  (matches isaac-sim/IsaacSim#912). `--/rtx/verifyDriverVersion/enabled=false` silences a
  separate false-positive driver-version check. `scripts/check_isaac.py` and
  `backends/isaac.py` set both.
- **Unbuffered stdout** (`python -u`) so our prints aren't swallowed when Kit exits.
- **Import `isaacsim_utils` (hence `xatlas`) BEFORE `SimulationApp`**. `xatlas` is a native
  extension with its own thread pool; importing it *after* Kit has started crashes (MSVC
  condition-variable signal inside the `.pyd`). SAGE's own demo script imports it first;
  `IsaacBackend.__init__` now does too.

## SAGE's geometry-frame convention (the subtle one)

SAGE's loader (`kits/isaacsim_utils.py`, `convert_mesh_to_usd`) builds every object with
**world-space-baked vertices and an identity rigid-body transform** (`points = verts`, no
translate op). Consequences the backend must handle:

- The rigid body's pose (what `omni.physics.tensors` reports) sits at the **world origin**,
  not at the object — the geometry is metres away. Naively using the body pose as the object
  pose put the pusher near the origin (never contacting) and made the reset-jitter rotate the
  object about the distant origin, flinging it ~24 cm.
- SAGE also authors a placeholder USD `extent` of ±100 on each mesh, which `UsdGeom.BBoxCache`
  trusts even with `useExtentsHint=False` — so bbox-based sizing returns ~100 m.

The backend therefore works in the object's **geometry frame**: it computes bounds and the
centroid from the mesh point cloud × the prim's world transform, captures the constant
body→centroid offset at spawn (`_views`), and exposes `_pose()` as *geometry centroid + body
orientation*. `_reset_object` jitters about the object's own centroid; `_push` positions the
pusher from the geometry centroid. See `sage_phy/backends/isaac.py` (methods marked `VERIFY`).

## Scenes are uneven — select before you run

Many SAGE "kitchen" scenes are cluttered display rooms where small objects are crammed onto
cabinet tops, embedded in their supports and overlapping each other. They pass SAGE's
stability critic only because SAGE's pinned physics (friction 1e20 + damping 10) freezes them.
`scripts/select_scenes.py` scores each scene for support-embedding and object-object overlap
and keeps graspable objects on open surfaces (counter/island/table). Run it before picking
experiment objects. Good scenes found so far: `188d1c83`, `d106e755`, `afd3c670`.
