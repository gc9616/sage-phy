"""2x2 cross-eval for the real-Franka stack and slot tasks: train under SAGE vs grounded physics,
evaluate every trained policy under both, for both tasks. Same structure as pusher_study.py /
fair_study.py, now on the real arm (rl/arm_gripper_env.py) instead of an abstract actuator.

Checkpointed twice over:
  - per cell (task, train_phys, seed) in rl/arm_gripper_raw.json -- a finished cell is never
    redone on resume.
  - mid-cell, every CHUNK steps, to rl/ckpt/{task}_{phys}_{seed}.zip -- so a killed/restarted
    process re-does at most one chunk's worth of training (a few minutes), not a whole cell
    (which at this step budget takes close to an hour).
Re-run the same command to resume either way.

PPO optimizes the *stochastic* policy's expected return; the *deterministic* (mean-action) policy
used for success eval can drift in and out of a narrow success basin even while the stochastic
reward keeps climbing steadily (confirmed empirically: ep_rew_mean rose from -200 to +440 over
1.2M steps on stack/grounded, while deterministic placed_block0 bounced 0 -> 4/20 -> 0/20 -- not
a sign the training is broken, just that the final checkpoint alone is a noisy thing to report).
So every chunk we also run a quick deterministic eval and keep the BEST-seen checkpoint
(rl/ckpt/{...}_best.zip) separately from the training-in-progress one; that's what gets reported.

    .venv-rl/Scripts/python rl/arm_gripper_study.py
"""
import json
import sys
import time
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_gripper_env import ArmGripperEnv

ROOT = Path(__file__).resolve().parent.parent
TASKS = ["stack", "slot"]
PHYS = ["sage", "grounded"]
SEEDS = [0, 1]
STEPS = 2_000_000  # scaled back from 4M after 3 independent cells all plateaued at the exact
                    # same composite score (0.30 = reliable grasp, 0% placement) well before 2M
                    # and never moved past it through the full 4M budget -- diminishing value in
                    # maxing out every remaining cell; breadth across sage/grounded now matters
                    # more than depth on a pattern we've already confirmed repeatedly.
CHUNK = 100_000
RENDER_EVERY = 200_000  # main checkpoints only, not every chunk -- keep the GIF count sane
RAW_PATH = ROOT / "rl/arm_gripper_raw.json"
OUT_PATH = ROOT / "rl/arm_gripper_results.json"
CKPT_DIR = ROOT / "rl/ckpt"
BEST_SCORES_PATH = CKPT_DIR / "best_scores.json"
GIF_DIR = ROOT / "results/web/rollouts"


def render_rollout(m, task, phys, seed, step, max_frames=700, frame_every=3):
    """One deterministic rollout rendered to a GIF -- visual ground truth for what the policy is
    actually doing at this checkpoint (e.g. grasp-release cycling shows up immediately on watch,
    where it took 500k+ steps of reward-curve forensics to catch numerically)."""
    GIF_DIR.mkdir(parents=True, exist_ok=True)
    e = ArmGripperEnv(task=task, physics=phys, seed=seed)
    r = mujoco.Renderer(e.model, 240, 320)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 1.2, 140, -18
    cam.lookat[:] = [0.45, 0, 0.45]
    o, _ = e.reset(seed=7000)
    frames, d, n = [], False, 0
    while not d and n < max_frames:
        a, _ = m.predict(o, deterministic=True)
        o, _, term, trunc, info = e.step(a)
        d = term or trunc
        n += 1
        if n % frame_every == 0:
            r.update_scene(e.data, cam)
            frames.append(r.render().copy())
    r.close()
    path = GIF_DIR / f"{task}_{phys}_{seed}_{step:07d}.gif"
    # Target ~15s of playback regardless of episode length -- a short episode would otherwise
    # flash by in under a second, too fast to actually watch. imageio's `duration` is
    # milliseconds-per-frame (confirmed empirically: the previous duration=0.05 was silently
    # rounding to 0ms and falling back to the viewer's default rate).
    duration_ms = max(20, min(500, round(15000 / max(len(frames), 1))))
    imageio.mimsave(path, frames, duration=duration_ms, loop=0)
    return path


def success(m, task, phys, n=20, seed0=9000):
    e = ArmGripperEnv(task=task, physics=phys)
    s = 0
    for i in range(n):
        o, _ = e.reset(seed=seed0 + i); d = False
        while not d:
            a, _ = m.predict(o, deterministic=True)
            o, r, term, trunc, info = e.step(a); d = term or trunc
        s += all(info["placed"])
    return s / n


def composite_score(m, task, phys, n=10, seed0=5000):
    """Used ONLY to pick which checkpoint to keep as 'best' during training -- success() alone
    only rewards full placement, so a checkpoint that grasps cleanly but hasn't placed yet never
    registers as an improvement and can get silently overwritten by a worse later checkpoint (the
    deterministic eval policy visibly oscillates in and out of a grasp capability even while
    training is healthy -- confirmed by direct observation, e.g. clean grasp at one checkpoint,
    gone two checkpoints later). Grasp rate is a real, valuable partial-progress signal worth
    preserving on its own. The *reported* study results still use success() alone, unweighted."""
    e = ArmGripperEnv(task=task, physics=phys)
    grasped = placed = 0
    for i in range(n):
        o, _ = e.reset(seed=seed0 + i); d = False
        g = False
        while not d:
            a, _ = m.predict(o, deterministic=True)
            o, r, term, trunc, info = e.step(a); d = term or trunc
            if e.held is not None:
                g = True
        grasped += g
        placed += all(info["placed"])
    return (placed / n) + 0.3 * (grasped / n)


def load_best_scores():
    return json.loads(BEST_SCORES_PATH.read_text()) if BEST_SCORES_PATH.exists() else {}


def save_best_scores(d):
    BEST_SCORES_PATH.write_text(json.dumps(d, indent=1))


USE_WARM_START = False  # disabled: confirmed directly that loading a highly-converged curriculum
                        # policy into the full task's very different reset distribution (nothing
                        # held, arm at home, approach needed) collapses to a fixed, wrong,
                        # near-zero-entropy behavior (a[4] and a[1] pinned at their training-time
                        # values regardless of input, hand moving steadily AWAY from the block) --
                        # ent_coef=0.0 gives it no exploration pressure to escape that, so it just
                        # stays stuck (confirmed: 0/10 grasped across 700k further steps). A quick
                        # from-scratch sanity check under the current fixed mechanics (canonical
                        # snap + potential-based shaping + settle phase) didn't show a dramatically
                        # faster path either, but at least it explores normally -- safer default
                        # than a confirmed-broken warm start this close to the deadline.


def warm_start_path(task, phys):
    """Curriculum checkpoint to initialize a fresh cell from, matched to (task, phys) so every
    cell gets a warm-start trained under its OWN physics condition -- never cross-physics, so the
    comparison between sage- and grounded-trained cells stays fair. 'stack' uses stage B
    (pretrain_stack2.py), which already includes the full held-block-carry-and-place skill that
    stage A's single-block isolation only partially covers; 'slot' has no second block, so stage
    A (pretrain_transport.py --task slot) already IS its whole warm-start skill."""
    if not USE_WARM_START:
        return None
    if task == "stack":
        p = CKPT_DIR / f"pretrain_stack2_stack_{phys}.zip"
    else:
        p = CKPT_DIR / f"pretrain_place_slot_{phys}.zip"
    return p if p.exists() else None


def train(task, phys, seed):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    key = f"{task}_{phys}_{seed}"
    ckpt = CKPT_DIR / f"{key}.zip"
    best_ckpt = CKPT_DIR / f"{key}_best.zip"
    env = ArmGripperEnv(task=task, physics=phys, seed=seed)
    best_scores = load_best_scores()
    best = best_scores.get(key, -1.0)
    if ckpt.exists():
        m = PPO.load(ckpt, env=env)
        done = m.num_timesteps
        print(f"    resuming {task}/{phys}/seed{seed} from {done} steps (best so far {best:.2f})",
              flush=True)
    else:
        warm = warm_start_path(task, phys)
        if warm is not None:
            # Load the curriculum policy's weights but train as a brand-new run (fresh
            # num_timesteps, fresh optimizer state) on the real task's own reset() distribution --
            # the curriculum env's obs/action space is identical in shape, so the network weights
            # transfer directly; only the *initialization* changes, not the training budget.
            m = PPO.load(warm, env=env)
            m.num_timesteps = 0
            print(f"    warm-starting {task}/{phys}/seed{seed} from {warm.relative_to(ROOT)}",
                  flush=True)
        else:
            # ent_coef=0.01 was tried to fix a freeze-after-grasp issue, but caused flailing/unstable
            # grasping instead (confirmed directly by visual inspection) -- the freeze is handled by
            # MIN_HOLD_STEPS + potential-based progress shaping in the env now, not by entropy.
            m = PPO("MlpPolicy", env, verbose=0, n_steps=1024, batch_size=256, gamma=0.98,
                    gae_lambda=0.95, ent_coef=0.0, learning_rate=3e-4, seed=seed)
        done = 0
    while done < STEPS:
        chunk = min(CHUNK, STEPS - done)
        m.learn(total_timesteps=chunk, reset_num_timesteps=False)
        done += chunk
        m.save(ckpt)
        # PPO optimizes the stochastic policy; the deterministic eval used for reporting can
        # drift in and out of a narrow success basin even while training is healthy (see module
        # docstring) -- so track and keep the best-seen deterministic checkpoint, not just latest.
        score = composite_score(m, task, phys)
        # unconditional heartbeat every chunk -- without this, a long run of unimproved quick_eval
        # scores produces zero log output for many chunks in a row, which is indistinguishable
        # from a hang (confirmed: looked dead for 40 real minutes while actually healthy at
        # ~750 steps/s, because neither "new best" nor a 500k-render fired in that window).
        print(f"    [{done}/{STEPS}] {task}/{phys}/seed{seed} quick_eval={score:.2f} best={best:.2f}",
              flush=True)
        if done % RENDER_EVERY == 0 or done >= STEPS:
            gif_path = render_rollout(m, task, phys, seed, done)
            print(f"      rollout -> {gif_path.relative_to(ROOT)}", flush=True)
        if score > best:
            best = score
            m.save(best_ckpt)
            best_scores[key] = best
            save_best_scores(best_scores)
            print(f"      [{done} steps] new best {task}/{phys}/seed{seed}: {best:.2f}", flush=True)
    if best_ckpt.exists():
        m = PPO.load(best_ckpt, env=env)
    return m


def load_raw():
    return json.loads(RAW_PATH.read_text()) if RAW_PATH.exists() else {}


def save_raw(raw):
    RAW_PATH.write_text(json.dumps(raw, indent=1))


def aggregate(raw):
    out = {}
    for task in TASKS:
        out[task] = {}
        for tr in PHYS:
            cells = {ev: [] for ev in PHYS}
            for seed in SEEDS:
                key = f"{task}|{tr}|{seed}"
                if key not in raw:
                    continue
                for ev in PHYS:
                    cells[ev].append(raw[key][ev])
            if any(cells[ev] for ev in PHYS):
                out[task][tr] = {ev: {"mean": round(float(np.mean(v)), 3),
                                      "std": round(float(np.std(v)), 3)} if v else None
                                 for ev, v in cells.items()}
    return out


def main():
    t0 = time.time()
    raw = load_raw()
    done = len(raw)
    total = len(TASKS) * len(PHYS) * len(SEEDS)
    if done:
        print(f"resuming: {done}/{total} cells already done", flush=True)
    for task in TASKS:
        for tr in PHYS:
            for seed in SEEDS:
                key = f"{task}|{tr}|{seed}"
                if key in raw:
                    continue
                m = train(task, tr, seed)
                raw[key] = {ev: success(m, task, ev) for ev in PHYS}
                save_raw(raw)
                OUT_PATH.write_text(json.dumps(aggregate(raw), indent=1))
                done += 1
                print(f"[{time.time()-t0:5.0f}s] ({done}/{total}) {task} train={tr} seed={seed} "
                      f"-> sage {raw[key]['sage']:.2f} grounded {raw[key]['grounded']:.2f}",
                      flush=True)

    out = aggregate(raw)
    print("\n=== real-arm stack/slot 2x2 (success rate) ===")
    for task in TASKS:
        print(f"\n{task.upper()}            eval:sage  eval:grounded")
        for tr in PHYS:
            c = out[task].get(tr)
            if not c:
                continue
            print(f"  train {tr:9s}  {c['sage']['mean']*100:5.0f}%     {c['grounded']['mean']*100:5.0f}%")
    print(f"\nwrote {OUT_PATH.relative_to(ROOT)}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
