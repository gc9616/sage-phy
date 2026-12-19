# Setup, environment & testing (Isaac Sim 5.0 on Windows)

Everything needed to stand the project up and verify it, gate by gate. This consolidates the former
`docs/isaac_setup.md` (install + gotchas) and `docs/TESTING.md` (the G1→G4 checklist) into one
chronological "bring-up" document. Guiding principle: keep the whole environment inside the repo
folder so a borrowed machine can be wiped by deleting it.

Two isolated venvs:
- **`.venv/`** (Python 3.11) — Isaac Sim + the `sage_phy` package (audit, instability, critic).
- **`.venv-rl/`** — the MuJoCo RL/BC stack (stable-baselines3, gymnasium, mujoco). Kept separate so
  its deps can't break Isaac's strict pins.

---

## 1. Install

### Isaac venv (`.venv`, Python 3.11)
Isaac Sim 5.0.0.0's wheels are built for cp311 (3.12+ won't resolve). Install side-by-side:
```bash
py -3.11 -m venv .venv
.venv/Scripts/python -m pip install "isaacsim[all,extscache]==5.0.0.0" \
    --extra-index-url https://pypi.nvidia.com        # ~11 GB; real wheels live on pypi.nvidia.com
.venv/Scripts/python -m pip install -e .[dev]
.venv/Scripts/python -m pip install -r requirements-isaac.txt   # pins below — order matters
```
Install via **pip, not the Omniverse installer**, so it stays in the deletable venv (no registry /
Program Files writes). After install, `pip check` should be clean.

**Dependency pins** (`requirements-isaac.txt`) — the Isaac metapackage pins old packages and pip will
happily break them:

| Package | Pin | Why |
|---|---|---|
| numpy | 1.26.0 | isaacsim-kernel requires exactly this; numba needs <1.27 |
| packaging | 23.0 | isaacsim-core requires exactly this |
| plyfile | ==1.0.3 | 1.1+ needs numpy>=2.0, conflicts with the above |
| pytest | ==8.3.4 | pytest>=9 needs packaging>=24, conflicts with isaacsim-core |
| usd-core | (any) | standalone `pxr` for `tests/test_physics_usd.py` |
| pygltflib | (any) | imported by SAGE's `glb_utils.py` but absent from SAGE's requirements |

### RL venv (`.venv-rl`)
stable-baselines3 + gymnasium + mujoco (pybullet needs a C++ compiler we don't have — use mujoco).
Franka assets from mujoco_menagerie live in `rl/franka/`.

---

## 2. Launching Isaac (non-obvious flags, each learned the hard way)

- **EULA**: `OMNI_KIT_ACCEPT_EULA=YES`, or first launch blocks on an `input()` prompt (EOFError
  when headless).
- **D3D12, not Vulkan**: pass `--/app/vulkan=false`. On this hybrid-GPU laptop (RTX 4060 Laptop +
  Intel iGPU) Vulkan segfaults in `rtx.scenedb.plugin` during RTX Hydra init — reproducible on
  drivers 551.95 **and** 621.40, so it's not a driver-version issue (matches IsaacSim#912).
  `--/rtx/verifyDriverVersion/enabled=false` silences a separate false-positive check.
- **Unbuffered stdout** (`python -u`) so prints aren't swallowed when Kit exits.
- **Import `isaacsim_utils` (hence `xatlas`) BEFORE `SimulationApp`** — `xatlas` is a native ext with
  its own thread pool; importing it after Kit starts crashes (MSVC condition-variable signal inside
  the `.pyd`). `IsaacBackend.__init__` does this.

### SAGE's geometry-frame convention (the subtle, important one)
SAGE's loader (`data/sage/kits/isaacsim_utils.py`, `convert_mesh_to_usd`) builds every object with
**world-space-baked vertices and an identity rigid-body transform**. Consequences the backend must
handle, or results are invalid:
- The rigid body's reported pose sits at the **world origin**, not at the object. Naively using it
  put the pusher near the origin (never contacting) and made reset-jitter rotate the object about the
  distant origin, flinging it ~24 cm (the false "explosions").
- SAGE authors a placeholder USD `extent` of ±100 that `BBoxCache` trusts → bbox sizing returns ~100 m.

The backend therefore works in the object's **geometry frame** (bounds/centroid from the mesh point
cloud × prim world transform; constant body→centroid offset captured at spawn). See
`sage_phy/backends/isaac.py` (methods marked `VERIFY`). **Any Isaac push/lift result produced before
this fix (committed) is invalid and must be re-run.**

---

## 3. Bring-up checklist (gates G1 → G4)

Run from the repo root. `PY=.venv/Scripts/python`. Headless over SSH inside `tmux` (or a Windows
scheduled task) so a dropped connection doesn't kill a run.

**0 · Pure-Python side (no GPU)** — confirms analysis + closed-form reference are sound:
```bash
$PY -m pytest -q                 # all passed
$PY -m sage_phy g4               # three PASS lines (analytic reference)
```
**1 · G1 — Isaac runs headless** — a dropped 1 kg cube must rest on the ground:
```bash
OMNI_KIT_ACCEPT_EULA=YES $PY -u scripts/check_isaac.py   # ends "G1 PASS", cube z≈0.05 m
```
**2 · deps + SAGE loader + scenes:**
```bash
$PY -m pytest -q tests/test_physics_usd.py        # 3 passed (needs usd-core)
$PY scripts/fetch_scenes.py --kits-only
$PY scripts/select_scenes.py --scan 120           # rank; most "kitchen" scenes are unusable clutter
$PY scripts/fetch_scenes.py --rooms kitchen dining --want 3
```
**3 · G2 — Stage-1 audit (SAGE's own loader, then read back applied physics):**
```bash
OMNI_KIT_ACCEPT_EULA=YES $PY -u data/sage/kits/load_isaacsim_demo.py <layout.json> --/app/vulkan=false
OMNI_KIT_ACCEPT_EULA=YES $PY -u -m sage_phy --backend isaac readback --layout <layout.json>
```
Pass: `results/isaac/readback.json` shows every object `direct_static`=1e20, `linear_damping`=10,
`max_linear_velocity`=0.5, `max_angular_velocity`=0.5.

**4 · F0 + G3 — push primitive on a real object** (`configs/objects.json` holds the object):
```bash
OMNI_KIT_ACCEPT_EULA=YES $PY -u -m sage_phy --backend isaac f0 --object <id>
```
Pass: four displacements + a verdict; object stays upright; pusher clearly contacts it.

**5 · G4 — closed-form check on Isaac** — the sim must reproduce textbook Coulomb sliding before any
number is trusted:
```bash
OMNI_KIT_ACCEPT_EULA=YES $PY -u -m sage_phy --backend isaac g4
```

### The instability sweep (the result that actually shipped)
```bash
OMNI_KIT_ACCEPT_EULA=YES .venv/Scripts/python scripts/isaac_instability_accum.py --count N
```
Resumable; checkpoints after every scene into `results/report_data/isaac_instability_*`; a lockfile
prevents two Isaac processes at once. See `docs/findings_summary.md` §I / §M.6.

---

## 4. Known issues & hardware caveat (current)

- **Isaac needs ~32 GB RAM; this laptop has 15.6 GB.** After the instability sweep reached 189/222
  scenes, Isaac began failing to boot with `MemoryError: bad allocation` inside `kit` startup —
  reproducible across a reboot, a cache clear (`%LOCALAPPDATA%\ov\cache`), and with 7.5 GB RAM /
  7.5 GB VRAM nominally free. Diagnosis: marginal system RAM on an under-spec machine (the overnight
  run only succeeded when more RAM was free). The last 33 scenes were not run; at 189/85 % the result
  is stationary (flat since scene 8), so it is immaterial. A 32 GB machine (the proposal's spec'd
  desktop) would finish them with `isaac_instability_accum.py --count 33`.
- **Serial GPU jobs only.** Never run two Isaac processes at once (the accum script's lockfile
  enforces this). Pace long sweeps with rest between batches on a thermally-limited laptop.
- Results append to `results/isaac/*.jsonl` / `results/report_data/`; re-running skips finished work.
  Tailscale/NoMachine are for watching; close NoMachine during runs.

Git-ignored, re-download on a new machine: `data/abo/`, `data/sage/kits`, `data/sage/scenes`, `.venv*`.
