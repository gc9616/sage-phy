# rl/archive/ — superseded experiment scripts

These are experiments and tooling from earlier phases that the **final report pipeline does not
use**. They are kept (not deleted) for provenance and in case a result ever needs reproducing, but
they are not maintained and some may have stale imports after the Dec 2026 reorg (they expect the old
flat `rl/` layout). See `docs/project_history.md` for how the project evolved.

**Nothing here is part of the current results.** The live manipulation code is the 12 modules in
`rl/`; the audit/instability code is in `sage_phy/`; the numbers are in `docs/findings_summary.md`.

Rough contents:
- **PPO era** (Phase 1, superseded by behaviour cloning): `env.py`, `fair_study.py`, `run_study.py`,
  `pusher_env.py`, `pusher_study.py`, `pusher_render.py`, `finetune_real_*.py`, `pretrain_*.py`,
  `arm_gripper_study.py`, `arm_gripper_sac.py`.
- **Old envs / tasks**: `scene_env.py`, `gripper_env.py`, `real_slot_env.py`, `real_stack_env.py`,
  `arm_in_scene.py`, `arm_stack_in_scene.py`, `arm_flip.py`, `stack_demo.py`, `bc_slot.py`.
- **Demo-site / render tooling**: `build_results_page.py`, `build_gif_wall.py`, `batch_render.py`,
  `render_eval.py`, `render_scene.py`, `record_clip.py`.
- **Diagnostics / one-offs**: `diag_*.py`, `diagnose_blocker.py`, `_smoke.py`, `_rendertest.py`,
  `_generality.py`, `check_scene_stability.py`, `find_stack_pairs.py`, `instability_stats.py`,
  `deploy_policy_real_scene.py`, `_validate_cap.py` (MuJoCo↔Isaac angular-cap cross-check, cited in
  findings §B as provenance).
