"""Behavior-clone the rotation/slot task (rl/real_slot_env.py) from a scripted expert, instead of
full RL -- much faster, and the expert itself is just the same closed-loop "go-to-waypoint"
controller pattern used throughout this project's scripted demos (proportional control toward a
sequence of explicit phases: approach, grasp, lift, rotate+transport, insert, release, retreat).

    .venv-rl/Scripts/python rl/bc_slot.py --phys grounded
    .venv-rl/Scripts/python rl/bc_slot.py --phys sage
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
from real_slot_env import RealSlotEnv, BASE_XY, TABLE_TOP, OBJ_HZ

ROOT = Path(__file__).resolve().parent.parent


class Phase:
    APPROACH, DESCEND, GRASP, LIFT, TRANSPORT, INSERT, RELEASE, RETREAT, DONE = range(9)


class Expert:
    """Stateful scripted controller -- same phase/waypoint structure as the project's other
    scripted demos (arm_demo.py, arm_stack_full_scene.py), just driving incremental actions
    through env.step() instead of teleporting, since BC needs real (obs, action) pairs."""

    def __init__(self):
        self.phase = Phase.APPROACH
        self.counter = 0
        self.yaw_target = None

    def act(self, e):
        ph, _ = e._hand_pose()
        p, yaw = e._block_pose()
        a = np.zeros(5, np.float32)
        gain = 4.0

        if self.phase == Phase.APPROACH:
            tgt = np.array([p[0], p[1], p[2] + 0.12])
            d = tgt - e.htgt[:3]
            a[:3] = np.clip(d * gain, -1, 1)
            a[3] = np.clip((yaw - e.htgt[3]) * 2.0, -1, 1)  # align approach yaw with block's own
            a[4] = -1.0
            if np.linalg.norm(d) < 0.02:
                self.phase = Phase.DESCEND
        elif self.phase == Phase.DESCEND:
            tgt = np.array([p[0], p[1], p[2] + 0.005])
            d = tgt - e.htgt[:3]
            a[:3] = np.clip(d * gain, -1, 1)
            a[3] = np.clip((yaw - e.htgt[3]) * 2.0, -1, 1)
            a[4] = -1.0
            if np.linalg.norm(d) < 0.012:
                self.phase = Phase.GRASP
                self.counter = 0
        elif self.phase == Phase.GRASP:
            a[4] = 1.0
            self.counter += 1
            if self.counter > 25:
                self.phase = Phase.LIFT
        elif self.phase == Phase.LIFT:
            tgt = np.array([p[0], p[1], TABLE_TOP + 0.22])
            d = tgt - e.htgt[:3]
            a[:3] = np.clip(d * gain, -1, 1)
            a[4] = 1.0
            if abs(d[2]) < 0.015:
                # decide the rotation target ONCE, from the block's orientation at this moment --
                # recomputing it every step from the CURRENT (still-moving) yaw made the target
                # chase itself and oscillate forever right at the 90deg boundary (confirmed
                # directly: every rollout got stuck exactly at ~90deg, never progressing). Target
                # the NEAREST multiple of pi to htgt[3]'s own current (unwrapped) value, not a
                # fixed absolute 0/pi -- htgt[3] accumulates without wraparound, so an absolute
                # target can demand a near-360deg trip when a <180deg trip the other way would
                # reach an equally-valid (symmetric box) orientation (confirmed directly: one
                # rollout needed to travel 4.4 radians when 1.9 the other way would have done).
                self.yaw_target = round(e.htgt[3] / np.pi) * np.pi
                self.phase = Phase.TRANSPORT
        elif self.phase == Phase.TRANSPORT:
            tgt = np.array([BASE_XY[0], BASE_XY[1], TABLE_TOP + 0.22])
            d = tgt - e.htgt[:3]
            a[:3] = np.clip(d * gain, -1, 1)
            a[3] = np.clip((self.yaw_target - e.htgt[3]) * 2.0, -1, 1)
            a[4] = 1.0
            if np.linalg.norm(d[:2]) < 0.015 and abs(e.htgt[3] - self.yaw_target) < 0.08:
                self.phase = Phase.INSERT
        elif self.phase == Phase.INSERT:
            tgt = np.array([BASE_XY[0], BASE_XY[1], TABLE_TOP + OBJ_HZ + 0.002])
            d = tgt - e.htgt[:3]
            a[:3] = np.clip(d * gain, -1, 1)
            a[4] = 1.0
            if abs(d[2]) < 0.012:
                self.phase = Phase.RELEASE
                self.counter = 0
        elif self.phase == Phase.RELEASE:
            a[4] = -1.0
            self.counter += 1
            if self.counter > 25:
                self.phase = Phase.RETREAT
        elif self.phase == Phase.RETREAT:
            tgt = np.array([BASE_XY[0], BASE_XY[1], TABLE_TOP + 0.25])
            d = tgt - e.htgt[:3]
            a[:3] = np.clip(d * gain, -1, 1)
            a[4] = -1.0
            if abs(d[2]) < 0.02:
                self.phase = Phase.DONE
        return a


def collect_demos(physics, n_episodes=60, max_steps=650):
    obs_list, act_list = [], []
    successes = 0
    for ep in range(n_episodes):
        e = RealSlotEnv(physics=physics, seed=ep)
        o, _ = e.reset(seed=ep)
        expert = Expert()
        for _ in range(max_steps):
            a = expert.act(e)
            obs_list.append(o.copy())
            act_list.append(a.copy())
            o, r, term, trunc, info = e.step(a)
            if term or trunc:
                break
        if e.placed:
            successes += 1
    print(f"collected {len(obs_list)} (obs,action) pairs from {n_episodes} episodes "
          f"({successes}/{n_episodes} expert successes)", flush=True)
    return np.array(obs_list, np.float32), np.array(act_list, np.float32)


class BCPolicy(nn.Module):
    """Normalizes observations internally (z-score, stats fixed from the training set) -- plain
    MLP BC on raw, unnormalized features (positions ~0.3-0.6 range mixed with sin/cos features
    already in [-1,1]) trained badly here: expert data collection was a clean 60/60 success, but
    the resulting policy never even completed the first approach phase, drifting to htgt values
    far outside anything the expert ever visited. Normalizing puts every feature on a comparable
    scale for the network's first layer, which matters a lot more for a small plain-MLP BC policy
    than it would for an RL policy with its own advantage normalization doing similar work."""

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


def train_bc(obs, act, epochs=200, batch_size=256, lr=1e-3):
    obs_mean = obs.mean(axis=0)
    obs_std = obs.std(axis=0) + 1e-6
    obs_t = torch.as_tensor(obs)
    act_t = torch.as_tensor(act)
    n = len(obs_t)
    policy = BCPolicy(obs.shape[1], act.shape[1], obs_mean, obs_std)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    for ep in range(epochs):
        perm = torch.randperm(n)
        total_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            pred = policy(obs_t[idx])
            loss = ((pred - act_t[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss += loss.item() * len(idx)
        if ep % 20 == 0 or ep == epochs - 1:
            print(f"  epoch {ep:4d}  mse={total_loss/n:.5f}", flush=True)
    return policy


def eval_policy(policy, physics, n=20):
    placed = 0
    yaw_errs = []
    for i in range(n):
        e = RealSlotEnv(physics=physics)
        o, _ = e.reset(seed=9000 + i)
        done, n_steps = False, 0
        while not done and n_steps < 650:
            a, _ = policy.predict(o, deterministic=True)
            o, r, term, trunc, info = e.step(a)
            done = term or trunc
            n_steps += 1
        placed += e.placed
        _, yaw = e._block_pose()
        yaw_errs.append(min(abs(yaw % np.pi), np.pi - abs(yaw % np.pi)))
    return placed, np.mean(yaw_errs)


def render_rollout(policy, physics, path, seed=7000):
    e = RealSlotEnv(physics=physics)
    r = mujoco.Renderer(e.model, 300, 380)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 1.2, 140, -18
    cam.lookat[:] = [0.45, 0, 0.45]
    o, _ = e.reset(seed=seed)
    frames, d, n = [], False, 0
    while not d and n < 650:
        a, _ = policy.predict(o, deterministic=True)
        o, _, term, trunc, info = e.step(a)
        d = term or trunc
        n += 1
        if n % 3 == 0:
            r.update_scene(e.data, cam)
            frames.append(r.render().copy())
    r.close()
    imageio.mimsave(path, frames, duration=60, loop=0)
    return e.placed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phys", choices=["grounded", "sage"], default="grounded")
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=200)
    a = ap.parse_args()

    print(f"=== collecting expert demonstrations ({a.phys}) ===", flush=True)
    obs, act = collect_demos(a.phys, n_episodes=a.episodes)

    print(f"=== training BC policy ===", flush=True)
    policy = train_bc(obs, act, epochs=a.epochs)

    ckpt_path = ROOT / f"rl/ckpt/bc_slot_{a.phys}.pt"
    torch.save(policy.state_dict(), ckpt_path)
    print(f"saved -> {ckpt_path.relative_to(ROOT)}", flush=True)

    placed, mean_yaw_err = eval_policy(policy, a.phys)
    print(f"eval: placed={placed}/20 mean_yaw_err={np.degrees(mean_yaw_err):.1f}deg", flush=True)

    gif_path = ROOT / f"results/web/rollouts/bc_slot_{a.phys}.gif"
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    ok = render_rollout(policy, a.phys, gif_path)
    print(f"rollout -> {gif_path.relative_to(ROOT)} (placed={ok})", flush=True)


if __name__ == "__main__":
    main()
