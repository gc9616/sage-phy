"""Behavior-clone the real-scene stacking task (rl/real_scene_env.py) from the scripted
side-grasp expert (rl/script_real_scene_stack.py), instead of PPO.

Why BC, not PPO: a from-scratch PPO run on this env failed to learn at all -- 0/20 placed after
750k steps, mean error stuck at ~30cm (the full start-to-target distance), i.e. the policy
converged to barely moving (a textbook exploration-failure local optimum). The scripted expert,
by contrast, solves it 20/20 under both physics. BC from that expert is the same approach that
worked for the book-slot rotation task -- it sidesteps exploration entirely by regressing the
expert's state->action mapping.

Reuses one env across episodes (reset, not reconstruct) because each construction re-runs the
80-restart side-grasp IK search; the jar start is identical every episode so one env is fine.

    .venv-rl/Scripts/python rl/bc_stack.py --phys grounded
    .venv-rl/Scripts/python rl/bc_stack.py --phys sage
"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn as nn
import imageio.v2 as imageio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real_scene_env import RealSceneStackEnv
from script_real_scene_stack import Expert

ROOT = Path(__file__).resolve().parent.parent


def collect_demos(env, n_episodes=60, max_steps=700, noise_std=0.15):
    """Collect (obs, expert_action) pairs with DART-style noise injection: the EXECUTED action is
    the expert's action plus Gaussian noise, but the RECORDED label is the clean expert action for
    the (noise-perturbed) state actually visited. Essential here -- this env is deterministic (same
    jar start every reset), so without noise every demo is the identical trajectory and the BC
    policy gets zero coverage of off-trajectory states; confirmed directly that a noise-free BC
    matched the expert to <0.05 along its own path yet failed 0/20 when driving itself, drifting off
    the single demonstrated trajectory with no learned recovery. Noise makes the demos span a tube
    around the expert path and teaches the policy to correct back toward it."""
    obs_list, act_list = [], []
    successes = 0
    for ep in range(n_episodes):
        o, _ = env.reset(seed=ep)
        lift_h = min(env._block_center(env.bid0)[2] + 2 * env.obj_half_h + 0.02, 1.0)
        expert = Expert(lift_h)
        rng = np.random.default_rng(1000 + ep)
        for _ in range(max_steps):
            a = expert.act(env)
            obs_list.append(o.copy())
            act_list.append(a.copy())            # label = CLEAN expert action for this state
            a_exec = a.copy()
            a_exec[:4] = np.clip(a_exec[:4] + rng.normal(0, noise_std, 4), -1, 1)  # perturb motion only, not grip
            o, r, term, trunc, info = env.step(a_exec)
            if term or trunc:
                break
        successes += info["placed"][1]
    print(f"collected {len(obs_list)} (obs,action) pairs from {n_episodes} episodes "
          f"({successes}/{n_episodes} expert successes, noise_std={noise_std})", flush=True)
    return np.array(obs_list, np.float32), np.array(act_list, np.float32)


class BCPolicy(nn.Module):
    def __init__(self, obs_dim, act_dim, obs_mean=None, obs_std=None):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, act_dim), nn.Tanh(),
        )
        self.register_buffer("obs_mean", torch.zeros(obs_dim) if obs_mean is None
                              else torch.as_tensor(obs_mean, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(obs_dim) if obs_std is None
                              else torch.as_tensor(obs_std, dtype=torch.float32))

    def forward(self, x):
        return self.net((x - self.obs_mean) / self.obs_std)

    def predict(self, obs, deterministic=True):
        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            a = self.forward(o).squeeze(0).numpy()
        return a, None


def train_bc(obs, act, epochs=300, batch_size=256, lr=1e-3):
    obs_mean = obs.mean(axis=0)
    obs_std = obs.std(axis=0) + 1e-6
    obs_t = torch.as_tensor(obs); act_t = torch.as_tensor(act)
    n = len(obs_t)
    policy = BCPolicy(obs.shape[1], act.shape[1], obs_mean, obs_std)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    for ep in range(epochs):
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            loss = ((policy(obs_t[idx]) - act_t[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(idx)
        if ep % 20 == 0 or ep == epochs - 1:
            print(f"  epoch {ep:4d}  mse={total/n:.5f}", flush=True)
    return policy


def eval_policy(env, policy, n=20, max_steps=700):
    placed = 0
    for i in range(n):
        o, _ = env.reset(seed=9000 + i)
        d, k = False, 0
        while not d and k < max_steps:
            a, _ = policy.predict(o)
            o, r, term, trunc, info = env.step(a)
            d = term or trunc; k += 1
        placed += info["placed"][1]
    return placed


def render_rollout(env, policy, path, seed=7000, max_steps=700):
    r = mujoco.Renderer(env.model, 440, 580)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 1.5, 160, -12
    cam.lookat[:] = [0.52, 0.0, 0.8]
    o, _ = env.reset(seed=seed)
    frames, d, k = [], False, 0
    while not d and k < max_steps:
        a, _ = policy.predict(o)
        o, _, term, trunc, info = env.step(a)
        d = term or trunc; k += 1
        if k % 4 == 0:
            r.update_scene(env.data, cam); frames.append(r.render().copy())
    for _ in range(40):
        mujoco.mj_step(env.model, env.data)
    r.update_scene(env.data, cam); frames += [r.render().copy()] * 8
    r.close()
    imageio.mimsave(path, frames, duration=60, loop=0)
    return info["placed"][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phys", choices=["grounded", "sage"], default="grounded")
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=300)
    a = ap.parse_args()

    env = RealSceneStackEnv(physics=a.phys)
    print(f"=== collecting expert demonstrations ({a.phys}) ===", flush=True)
    obs, act = collect_demos(env, n_episodes=a.episodes)
    print("=== training BC policy ===", flush=True)
    policy = train_bc(obs, act, epochs=a.epochs)

    ckpt = ROOT / f"rl/ckpt/bc_stack_{a.phys}.pt"
    torch.save(policy.state_dict(), ckpt)
    print(f"saved -> {ckpt.relative_to(ROOT)}", flush=True)

    placed = eval_policy(env, policy)
    print(f"eval: placed={placed}/20", flush=True)
    gif = ROOT / f"results/web/bc_stack_{a.phys}.gif"
    ok = render_rollout(env, policy, gif)
    print(f"rollout -> {gif.relative_to(ROOT)} (placed={ok})", flush=True)


if __name__ == "__main__":
    main()
