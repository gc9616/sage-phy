"""Behavior-clone the IN-SCENE slotting task (rl/real_slot_scene_env.py) from a scripted expert --
same pipeline as rl/bc_book_slot.py, but on the full reconstructed real scene (real table +
decluttered furniture, arm mounted on the table) instead of the bare table.

    .venv-rl/Scripts/python rl/bc_slot_scene.py --phys grounded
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
from real_slot_scene_env import (RealSlotSceneEnv, BASE_XY, TABLE_TOP, OBJ_HZ,
                                  TRANSPORT_H, HAND_SEAT_Z)

ROOT = Path(__file__).resolve().parent.parent


class Phase:
    APPROACH, DESCEND, GRASP, LIFT, TRANSPORT, INSERT, RELEASE, RETREAT, DONE = range(9)


class Expert:
    """Same phase/waypoint controller as bc_book_slot.Expert, using the in-scene heights."""

    def __init__(self):
        self.phase = Phase.APPROACH
        self.counter = 0
        self.yaw_target = None

    def act(self, e):
        p, yaw = e._block_pose()
        gp = e._grasp_point()       # near-the-top grip target (hand rides above the tall anchors)
        a = np.zeros(5, np.float32)
        gain = 4.0
        if self.phase == Phase.APPROACH:
            tgt = np.array([gp[0], gp[1], gp[2] + 0.12]); d = tgt - e.htgt[:3]
            a[:3] = np.clip(d * gain, -1, 1); a[3] = np.clip((yaw - e.htgt[3]) * 2, -1, 1); a[4] = -1
            if np.linalg.norm(d) < 0.02:
                self.phase = Phase.DESCEND
        elif self.phase == Phase.DESCEND:
            tgt = np.array([gp[0], gp[1], gp[2] + 0.005]); d = tgt - e.htgt[:3]
            a[:3] = np.clip(d * gain, -1, 1); a[3] = np.clip((yaw - e.htgt[3]) * 2, -1, 1); a[4] = -1
            if np.linalg.norm(d) < 0.012:
                self.phase = Phase.GRASP; self.counter = 0
        elif self.phase == Phase.GRASP:
            a[4] = 1.0; self.counter += 1
            if self.counter > 25:
                self.phase = Phase.LIFT
        elif self.phase == Phase.LIFT:
            tgt = np.array([gp[0], gp[1], TRANSPORT_H]); d = tgt - e.htgt[:3]
            a[:3] = np.clip(d * gain, -1, 1); a[4] = 1
            if abs(d[2]) < 0.015:
                self.yaw_target = round(e.htgt[3] / np.pi) * np.pi; self.phase = Phase.TRANSPORT
        elif self.phase == Phase.TRANSPORT:
            tgt = np.array([BASE_XY[0], BASE_XY[1], TRANSPORT_H]); d = tgt - e.htgt[:3]
            a[:3] = np.clip(d * gain, -1, 1)
            # align the BOOK's yaw (not the hand's) to the nearest slot-aligned angle. The weld can
            # lock a fixed hand->book yaw offset, so driving hand yaw to a target leaves the book
            # crooked -- it then jams on the tight gap and the tall walls eject it (the 30-46deg
            # yaw-error failures). Control the hand yaw by the BOOK's own error instead (rigid weld
            # => they move together) and only descend once the book itself is square to the slot.
            ba = yaw - round(yaw / np.pi) * np.pi
            a[3] = np.clip(-ba * 3, -1, 1); a[4] = 1
            if np.linalg.norm(d[:2]) < 0.015 and abs(ba) < 0.05:
                self.phase = Phase.INSERT
        elif self.phase == Phase.INSERT:
            tgt = np.array([BASE_XY[0], BASE_XY[1], HAND_SEAT_Z + 0.002]); d = tgt - e.htgt[:3]
            a[:3] = np.clip(d * gain, -1, 1)
            ba = yaw - round(yaw / np.pi) * np.pi
            a[3] = np.clip(-ba * 3, -1, 1); a[4] = 1   # keep the book square all the way down
            if abs(d[2]) < 0.012:
                self.phase = Phase.RELEASE; self.counter = 0
        elif self.phase == Phase.RELEASE:
            a[4] = -1; self.counter += 1
            if self.counter > 25:
                self.phase = Phase.RETREAT
        elif self.phase == Phase.RETREAT:
            tgt = np.array([BASE_XY[0], BASE_XY[1], TRANSPORT_H]); d = tgt - e.htgt[:3]
            a[:3] = np.clip(d * gain, -1, 1); a[4] = -1
            if abs(d[2]) < 0.02:
                self.phase = Phase.DONE
        return a


def collect_demos(physics, env, n_episodes=80, max_steps=650, noise_std=0.15):
    """DART-style noise injection (same as bc_stack): execute expert_action + Gaussian noise but
    record the CLEAN expert action for the perturbed state actually visited. Without it a noise-free
    BC matched the expert to mse<0.005 along its own path yet scored 0/20 driving itself -- it drifts
    off the single demonstrated trajectory and the tight-gap slot is unforgiving. Noise spans a tube
    around the expert path and teaches the policy to correct back toward the slot."""
    obs_list, act_list, succ = [], [], 0
    for ep in range(n_episodes):
        o, _ = env.reset(seed=ep); ex = Expert()
        rng = np.random.default_rng(1000 + ep)
        for _ in range(max_steps):
            a = ex.act(env); obs_list.append(o.copy()); act_list.append(a.copy())  # label = clean
            a_exec = a.copy()
            a_exec[:4] = np.clip(a_exec[:4] + rng.normal(0, noise_std, 4), -1, 1)  # perturb motion, not grip
            o, r, term, tr, info = env.step(a_exec)
            if term or tr:
                break
        succ += env.placed
    print(f"collected {len(obs_list)} pairs from {n_episodes} eps ({succ}/{n_episodes} expert succ, "
          f"noise_std={noise_std})", flush=True)
    return np.array(obs_list, np.float32), np.array(act_list, np.float32)


class BCPolicy(nn.Module):
    def __init__(self, obs_dim, act_dim, obs_mean=None, obs_std=None):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, 128), nn.Tanh(),
                                 nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, act_dim), nn.Tanh())
        self.register_buffer("obs_mean", torch.zeros(obs_dim) if obs_mean is None else torch.as_tensor(obs_mean, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(obs_dim) if obs_std is None else torch.as_tensor(obs_std, dtype=torch.float32))

    def forward(self, x):
        return self.net((x - self.obs_mean) / self.obs_std)

    def predict(self, obs, deterministic=True):
        with torch.no_grad():
            return self.forward(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy(), None


def train_bc(obs, act, epochs=400):
    om, os_ = obs.mean(0), obs.std(0) + 1e-6
    ot, at = torch.as_tensor(obs), torch.as_tensor(act)
    pol = BCPolicy(obs.shape[1], act.shape[1], om, os_)
    opt = torch.optim.Adam(pol.parameters(), lr=1e-3)
    for ep in range(epochs):
        perm = torch.randperm(len(ot)); tot = 0
        for i in range(0, len(ot), 256):
            idx = perm[i:i + 256]; loss = ((pol(ot[idx]) - at[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
        if ep % 40 == 0 or ep == epochs - 1:
            print(f"  epoch {ep:4d} mse={tot/len(ot):.5f}", flush=True)
    return pol


def eval_policy(env, pol, n=20):
    placed, yerrs = 0, []
    for i in range(n):
        o, _ = env.reset(seed=9000 + i); d, k = False, 0
        while not d and k < 650:
            a, _ = pol.predict(o); o, r, term, tr, info = env.step(a); d = term or tr; k += 1
        placed += env.placed
        _, yaw = env._block_pose(); yerrs.append(np.degrees(min(abs(yaw % np.pi), np.pi - abs(yaw % np.pi))))
    return placed, float(np.mean(yerrs))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--phys", choices=["grounded", "sage"], default="grounded")
    ap.add_argument("--episodes", type=int, default=80); ap.add_argument("--epochs", type=int, default=400)
    a = ap.parse_args()
    env = RealSlotSceneEnv(physics=a.phys)
    print(f"=== collect ({a.phys}) ===", flush=True)
    obs, act = collect_demos(a.phys, env, n_episodes=a.episodes)
    print("=== train ===", flush=True)
    pol = train_bc(obs, act, epochs=a.epochs)
    ckpt = ROOT / f"rl/ckpt/bc_slot_scene_{a.phys}.pt"; torch.save(pol.state_dict(), ckpt)
    print(f"saved -> {ckpt.relative_to(ROOT)}", flush=True)
    placed, ye = eval_policy(env, pol)
    print(f"eval: placed={placed}/20 mean_yaw_err={ye:.1f}deg", flush=True)


if __name__ == "__main__":
    main()
