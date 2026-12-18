"""Curriculum stage A, generalized across BOTH tasks and BOTH physics conditions: every full-task
attempt at 'stack' converges to the same plateau -- reliable grasp, zero placement -- because the
policy never discovers that continuing to hold and carry a block is worth the short-term reward
cost (confirmed: 4 independent cells, 2 physics conditions, both seeds, all land on the identical
composite score). The isolated-transport diagnostic already proved this sub-skill IS learnable on
its own (0 -> 2/20 -> 4/20 placements over 300-400k steps, StartHeldEnv forcing an immediate
grasp). This script trains that sub-skill properly (same env, same obs/action space as the real
task, no VecNormalize so the weights are directly compatible with arm_gripper_study.py's
un-normalized full-task training) and saves it as a warm-start checkpoint -- so the full task
doesn't have to discover "holding is worth it" AND "how to approach and grasp" simultaneously from
scratch.

For 'slot' (one block, no second stacking stage) this isolated skill IS the entire task, just
starting from an already-held block instead of from scratch -- so the same script, same mechanics,
just a different --task flag, covers both tasks with no special-casing. Run once per
(task, phys) cell so each condition gets its own matched warm-start, never a cross-physics one:

    .venv-rl/Scripts/python rl/pretrain_transport.py --task stack --phys grounded
    .venv-rl/Scripts/python rl/pretrain_transport.py --task stack --phys sage
    .venv-rl/Scripts/python rl/pretrain_transport.py --task slot  --phys grounded
    .venv-rl/Scripts/python rl/pretrain_transport.py --task slot  --phys sage
"""
import argparse
import sys
import time
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_demo import solve_ik
from arm_gripper_env import ArmGripperEnv

ROOT = Path(__file__).resolve().parent.parent

_ap = argparse.ArgumentParser()
_ap.add_argument("--task", choices=["stack", "slot"], default="stack")
_ap.add_argument("--phys", choices=["sage", "grounded"], default="grounded")
_ap.add_argument("--seed", type=int, default=2)
_args = _ap.parse_args()

TASK, PHYS, SEED = _args.task, _args.phys, _args.seed
STEPS = 1_500_000
LOG_EVERY = 50_000
EVAL_EVERY = 150_000
GIF_DIR = ROOT / "results/web/rollouts"
CKPT_PATH = ROOT / f"rl/ckpt/pretrain_place_{TASK}_{PHYS}.zip"
LATEST_PATH = ROOT / f"rl/ckpt/pretrain_place_{TASK}_{PHYS}_latest.zip"


class StartHeldEnv(ArmGripperEnv):
    """Same env, but reset() force-grasps block0 immediately -- isolates the transport sub-skill
    from approach/grasp, which has already been independently confirmed learnable."""

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        p0, _ = self._block_pose(0)
        q = solve_ik(self.model, p0, self.data.qpos[:7].copy(), iters=200)
        self.data.qpos[:7] = q
        mujoco.mj_forward(self.model, self.data)
        self.htgt[:3] = p0
        self._try_grasp(True)
        self.just_grasped = False
        return self._obs(), info

    def step(self, action):
        o, r, term, trunc, info = super().step(action)
        # block1 is deliberately never part of this isolated curriculum, but the underlying
        # 'stack' task's done condition requires BOTH blocks placed -- without this override the
        # episode kept running ~600 more untrained steps after block0's placement succeeded,
        # producing meaningless, unconstrained arm motion that looked like the transport skill
        # itself was broken (confirmed directly: block1 never moved at all during that window,
        # while the hand wandered to physically extreme, far-outside-workspace positions -- it
        # was untrained noise after an already-completed episode, not a flaw in the transport
        # skill, which had already succeeded by that point in every traced case).
        if self.placed[0]:
            term = True
        return o, r, term, trunc, info


def render_rollout(m, step):
    GIF_DIR.mkdir(parents=True, exist_ok=True)
    e = StartHeldEnv(task=TASK, physics=PHYS, seed=SEED)
    r = mujoco.Renderer(e.model, 240, 320)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 1.2, 140, -18
    cam.lookat[:] = [0.45, 0, 0.45]
    o, _ = e.reset(seed=7000)
    frames, d, n = [], False, 0
    while not d and n < 700:
        a, _ = m.predict(o, deterministic=True)
        o, _, term, trunc, info = e.step(a)
        d = term or trunc
        n += 1
        if n % 3 == 0:
            r.update_scene(e.data, cam)
            frames.append(r.render().copy())
    r.close()
    # include task+phys -- running multiple (task, phys) cells concurrently otherwise collide on
    # this filename and silently overwrite each other's visual evidence (confirmed: stack/sage,
    # slot/grounded, and slot/sage all wrote here simultaneously this session).
    path = GIF_DIR / f"pretrain_transport_{TASK}_{PHYS}_{step:07d}.gif"
    # Target ~15s of playback regardless of episode length -- a short successful episode (a few
    # dozen frames) would otherwise flash by in under a second, too fast to actually watch.
    # imageio's `duration` is milliseconds-per-frame (confirmed empirically: the previous
    # duration=0.05 was silently rounding to 0ms and falling back to the viewer's default rate).
    duration_ms = max(20, min(500, round(15000 / max(len(frames), 1))))
    imageio.mimsave(path, frames, duration=duration_ms, loop=0)
    return path


def diag_eval(m, n=20):
    e = StartHeldEnv(task=TASK, physics=PHYS)
    placed0 = 0
    for i in range(n):
        o, _ = e.reset(seed=9000 + i); d = False
        while not d:
            a, _ = m.predict(o, deterministic=True)
            o, r, term, trunc, info = e.step(a); d = term or trunc
        placed0 += e.placed[0]
    return placed0


def render_seed_placed(m):
    """Whether the EXACT seed used for the rendered GIF succeeds -- checked separately because a
    single different-seed spot check can be badly misleading (confirmed directly: the aggregate
    eval scored 4/20, but the GIF's own seed=7000 was one of the 16 failures, not a success)."""
    e = StartHeldEnv(task=TASK, physics=PHYS)
    o, _ = e.reset(seed=7000); d = False
    while not d:
        a, _ = m.predict(o, deterministic=True)
        o, r, term, trunc, info = e.step(a); d = term or trunc
    return e.placed[0]


class Tracker(BaseCallback):
    def __init__(self, init_best=-1):
        super().__init__()
        self.ep_rewards = []
        self.cur = 0.0
        self.last_log = 0
        self.last_eval = 0
        # resetting to -1 on every process restart let a resumed model's first eval overwrite a
        # genuinely better CKPT_PATH with a worse one just because the fresh Tracker didn't know
        # the true historical best -- confirmed directly: slot/grounded's saved best=1/20 got
        # silently replaced by 0/20 purely from a restart, not from any real regression. main()
        # now evaluates the just-loaded checkpoint once on resume and passes that in here.
        self.best = init_best
        self.t0 = time.time()

    def _on_step(self):
        self.cur += self.locals["rewards"][0]
        if self.locals["dones"][0]:
            self.ep_rewards.append(self.cur)
            self.cur = 0.0
        if self.num_timesteps - self.last_log >= LOG_EVERY:
            self.last_log = self.num_timesteps
            recent = self.ep_rewards[-20:] if self.ep_rewards else [float("nan")]
            print(f"[{time.time()-self.t0:5.0f}s step={self.num_timesteps:>8}] "
                  f"ep_rew_mean20={np.mean(recent):7.2f}", flush=True)
        if self.num_timesteps - self.last_eval >= EVAL_EVERY:
            self.last_eval = self.num_timesteps
            placed0 = diag_eval(self.model)
            gif_matches = render_seed_placed(self.model)
            path = render_rollout(self.model, self.num_timesteps)
            # Unconditional safety net, independent of best-tracking -- confirmed directly this
            # session: an unpredictable background-process kill lost ~300k steps on two separate
            # runs because only "new best" was ever saved, and placed0 can plateau at its initial
            # value for a long stretch (e.g. slot staying at 0/20 across several eval cycles)
            # while the live model keeps improving underneath that unmet threshold.
            self.model.save(LATEST_PATH)
            if placed0 > self.best:
                self.best = placed0
                self.model.save(CKPT_PATH)
                print(f"    -> placed0={placed0}/20  (gif's own seed placed={gif_matches})  "
                      f"NEW BEST, saved -> {CKPT_PATH.relative_to(ROOT)}  "
                      f"rollout -> {path.relative_to(ROOT)}", flush=True)
            else:
                print(f"    -> placed0={placed0}/20 (best={self.best}, gif's own seed placed={gif_matches})  "
                      f"rollout -> {path.relative_to(ROOT)}", flush=True)
        return True


def main():
    env = StartHeldEnv(task=TASK, physics=PHYS, seed=SEED)
    # LATEST_PATH is saved every eval unconditionally, so it's always at least as advanced as the
    # best-only CKPT_PATH -- prefer it so an interrupted run resumes from its real progress instead
    # of silently rewinding to a stale "best" snapshot.
    resume_path = LATEST_PATH if LATEST_PATH.exists() else (CKPT_PATH if CKPT_PATH.exists() else None)
    init_best = -1
    if resume_path is not None:
        m = PPO.load(resume_path, env=env)
        print(f"resuming from {resume_path.relative_to(ROOT)} at {m.num_timesteps} steps", flush=True)
        # CKPT_PATH (not necessarily resume_path, which may be the newer-but-unscored LATEST_PATH)
        # holds whatever the true best-so-far score actually was -- evaluate it once so a fresh
        # Tracker on this restart can't overwrite it with something worse.
        if CKPT_PATH.exists():
            init_best = diag_eval(PPO.load(CKPT_PATH))
            print(f"true best-so-far from {CKPT_PATH.name}: placed0={init_best}/20", flush=True)
    else:
        m = PPO("MlpPolicy", env, verbose=0, n_steps=1024, batch_size=256, gamma=0.98,
                gae_lambda=0.95, ent_coef=0.0, learning_rate=3e-4, seed=SEED)
    remaining = max(STEPS - m.num_timesteps, 0)
    m.learn(total_timesteps=remaining, callback=Tracker(init_best=init_best), reset_num_timesteps=False)


if __name__ == "__main__":
    main()
