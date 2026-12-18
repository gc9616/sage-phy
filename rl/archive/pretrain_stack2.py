"""Curriculum stage B: ACTUAL stacking. Block0 is placed at its target from the start, block1 is
already grasped -- this isolates exactly the missing skill (carry a held block to a position ON
TOP OF another block, not an empty table spot) from everything else (approach, grasp, placing the
first block), all of which are separately confirmed learnable. Only applies to 'stack' -- 'slot'
has a single block and no second-block-placement step, so its warm-start comes entirely from
stage A (pretrain_transport.py --task slot).

Run once per physics condition so each gets its own matched warm-start, same as stage A:

    .venv-rl/Scripts/python rl/pretrain_stack2.py --phys grounded
    .venv-rl/Scripts/python rl/pretrain_stack2.py --phys sage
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
from arm_gripper_env import ArmGripperEnv, HALF, TABLE_TOP

ROOT = Path(__file__).resolve().parent.parent

_ap = argparse.ArgumentParser()
_ap.add_argument("--phys", choices=["sage", "grounded"], default="grounded")
_ap.add_argument("--seed", type=int, default=2)
_args = _ap.parse_args()

TASK, PHYS, SEED = "stack", _args.phys, _args.seed
STEPS = 1_500_000
LOG_EVERY = 50_000
EVAL_EVERY = 150_000
GIF_DIR = ROOT / "results/web/rollouts"
CKPT_PATH = ROOT / f"rl/ckpt/pretrain_stack2_{TASK}_{PHYS}.zip"
LATEST_PATH = ROOT / f"rl/ckpt/pretrain_stack2_{TASK}_{PHYS}_latest.zip"


class StartStackingEnv(ArmGripperEnv):
    """block0 is teleported to its target and marked placed; block1 is force-grasped. Episode
    ends the instant block1 is placed (this IS the whole task here)."""

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        tgt0 = np.array([self.target_xy[0], self.target_xy[1], TABLE_TOP + HALF])
        adr0 = self.model.jnt_qposadr[self.model.body_jntadr[self.block_ids[0]]]
        self.data.qpos[adr0:adr0 + 3] = tgt0
        self.data.qpos[adr0 + 3:adr0 + 7] = [1, 0, 0, 0]
        self.placed[0] = True
        self.ever_grasped[0] = True
        p1, _ = self._block_pose(1)
        q = solve_ik(self.model, p1, self.data.qpos[:7].copy(), iters=200)
        self.data.qpos[:7] = q
        mujoco.mj_forward(self.model, self.data)
        self.htgt[:3] = p1
        self._try_grasp(True)
        self.just_grasped = False
        return self._obs(), info


def render_rollout(m, step):
    GIF_DIR.mkdir(parents=True, exist_ok=True)
    e = StartStackingEnv(task=TASK, physics=PHYS, seed=SEED)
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
    # include phys -- running both physics conditions concurrently would otherwise collide on
    # this filename and silently overwrite each other's visual evidence.
    path = GIF_DIR / f"pretrain_stack2_{PHYS}_{step:07d}.gif"
    # Target ~15s of playback regardless of episode length -- a short successful episode (a few
    # dozen frames) would otherwise flash by in under a second, too fast to actually watch.
    # imageio's `duration` is milliseconds-per-frame (confirmed empirically: the previous
    # duration=0.05 was silently rounding to 0ms and falling back to the viewer's default rate).
    duration_ms = max(20, min(500, round(15000 / max(len(frames), 1))))
    imageio.mimsave(path, frames, duration=duration_ms, loop=0)
    return path


def diag_eval(m, n=20):
    e = StartStackingEnv(task=TASK, physics=PHYS)
    placed1 = 0
    errs = []
    for i in range(n):
        o, _ = e.reset(seed=9000 + i); d = False
        while not d:
            a, _ = m.predict(o, deterministic=True)
            o, r, term, trunc, info = e.step(a); d = term or trunc
        placed1 += e.placed[1]
        p1, _ = e._block_pose(1)
        p0, _ = e._block_pose(0)
        errs.append(float(np.linalg.norm(p1 - (p0 + np.array([0, 0, 2 * HALF])))))
    return placed1, np.mean(errs)


class Tracker(BaseCallback):
    def __init__(self, init_best=-1e9):
        super().__init__()
        self.ep_rewards = []
        self.cur = 0.0
        self.last_log = 0
        self.last_eval = 0
        # score = placed1*100 - mean_err*100 stays very negative until the first successful
        # placement (e.g. -9100 at 91cm error), so starting this at -1 meant CKPT_PATH could
        # never update before placed1>0 -- confirmed directly: a run that spent its whole 1.5M-step
        # budget at placed1=0 while mean_err dropped 91cm->13cm never saved a single "best"
        # snapshot, leaving only the unconditional LATEST_PATH safety net to resume from.
        # Still resetting to -1e9 unconditionally on every restart has a milder version of the
        # same problem: the true best-so-far score gets forgotten, so a slightly-worse post-resume
        # eval can overwrite a genuinely better CKPT_PATH. main() now evaluates the loaded
        # checkpoint once on resume and passes the real score in here.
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
            placed1, mean_err = diag_eval(self.model)
            path = render_rollout(self.model, self.num_timesteps)
            # Always save a "latest" checkpoint too, independent of best-tracking -- confirmed
            # directly that only saving on "new best" risks losing real, substantial progress
            # forever the moment the process stops for any reason (killed, crashed, or just ends),
            # since there is no other on-disk record of what the live process actually learned.
            self.model.save(LATEST_PATH)
            # placed1 alone stops distinguishing checkpoints once it maxes at 20/20 -- confirmed
            # directly: the saved "best" file was silently frozen at the first 20/20 checkpoint
            # for the rest of training while mean_err kept quietly improving in the live process,
            # so every spot-check was loading the same stale snapshot. Score on both so ties at
            # max placement are broken by lower error (errors are measured after the settle
            # window completes, so this also rewards a cleaner final rest position).
            score = placed1 * 100 - mean_err * 100
            if score > self.best:
                self.best = score
                self.model.save(CKPT_PATH)
                print(f"    -> placed1={placed1}/20  mean_err={mean_err*100:.2f}cm  NEW BEST, "
                      f"saved -> {CKPT_PATH.relative_to(ROOT)}  rollout -> {path.relative_to(ROOT)}",
                      flush=True)
            else:
                print(f"    -> placed1={placed1}/20  mean_err={mean_err*100:.2f}cm  "
                      f"rollout -> {path.relative_to(ROOT)}", flush=True)
        return True


def main():
    env = StartStackingEnv(task=TASK, physics=PHYS, seed=SEED)
    # LATEST_PATH is saved every eval unconditionally, so it's always at least as advanced as the
    # best-only CKPT_PATH -- prefer it so an interrupted run resumes from its real progress instead
    # of silently rewinding to a stale "best" snapshot.
    resume_path = LATEST_PATH if LATEST_PATH.exists() else (CKPT_PATH if CKPT_PATH.exists() else None)
    init_best = -1e9
    if resume_path is not None:
        m = PPO.load(resume_path, env=env)
        print(f"resuming from {resume_path.relative_to(ROOT)} at {m.num_timesteps} steps", flush=True)
        if CKPT_PATH.exists():
            placed1, mean_err = diag_eval(PPO.load(CKPT_PATH))
            init_best = placed1 * 100 - mean_err * 100
            print(f"true best-so-far from {CKPT_PATH.name}: placed1={placed1}/20 "
                  f"mean_err={mean_err*100:.2f}cm", flush=True)
    else:
        m = PPO("MlpPolicy", env, verbose=0, n_steps=1024, batch_size=256, gamma=0.98,
                gae_lambda=0.95, ent_coef=0.0, learning_rate=3e-4, seed=SEED)
    remaining = max(STEPS - m.num_timesteps, 0)
    m.learn(total_timesteps=remaining, callback=Tracker(init_best=init_best), reset_num_timesteps=False)


if __name__ == "__main__":
    main()
