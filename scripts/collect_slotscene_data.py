"""Persist the IN-SCENE slotting result (rl/real_slot_scene_env.py: real reconstructed SAGE scene,
tall stacked-book neighbours) as citable data. For each physics x agent, evaluate 20 fixed seeds
and record per-seed placed / upright-tilt / yaw-error, then a summary. This is the stronger,
fully-matched companion to the bare-table slotting in manipulation_summary.json: identical arm,
scene, BC pipeline and training budget for both physics -- only the backend differs.

    .venv-rl/Scripts/python scripts/collect_slotscene_data.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "rl"))
OUT = ROOT / "results" / "report_data"
OUT.mkdir(parents=True, exist_ok=True)

from real_slot_scene_env import RealSlotSceneEnv  # noqa: E402
from bc_slot_scene import Expert, BCPolicy  # noqa: E402

SEEDS = list(range(9000, 9020))


def eval_run(env, agent, pol=None):
    rows = []
    for s in SEEDS:
        o, _ = env.reset(seed=s)
        ex = Expert() if agent == "expert" else None
        d, k = False, 0
        while not d and k < 650:
            a = ex.act(env) if agent == "expert" else pol.predict(o)[0]
            o, r, term, tr, info = env.step(a)
            d = term or tr
            k += 1
        p, yaw = env._block_pose()
        ym = yaw % np.pi
        rows.append(dict(seed=s, placed=int(env.placed), tilt_deg=round(float(env._tilt()), 1),
                         yaw_err_deg=round(float(np.degrees(min(ym, np.pi - ym))), 1)))
    return rows


def load_pol(env, phys):
    ck = ROOT / f"rl/ckpt/bc_slot_scene_{phys}.pt"
    sd = torch.load(ck, map_location="cpu")
    pol = BCPolicy(env.observation_space.shape[0], env.action_space.shape[0],
                   sd["obs_mean"], sd["obs_std"])
    pol.load_state_dict(sd)
    pol.eval()
    return pol


def main():
    all_rows, summary = [], {}
    for phys in ["grounded", "sage"]:
        env = RealSlotSceneEnv(physics=phys)
        pol = load_pol(env, phys)
        for agent in ["expert", "bc"]:
            rows = eval_run(env, agent, pol if agent == "bc" else None)
            placed = sum(r["placed"] for r in rows)
            yerr = float(np.mean([r["yaw_err_deg"] for r in rows]))
            key = f"slotscene_{phys}_{agent}"
            summary[key] = {"placed": placed, "n": len(rows), "success_rate": f"{placed}/{len(rows)}",
                            "mean_yaw_err_deg": round(yerr, 1)}
            for r in rows:
                all_rows.append(dict(physics=phys, agent=agent, **r))
            print(f"{key}: {placed}/{len(rows)}  mean_yaw_err={yerr:.1f}deg", flush=True)

    with open(OUT / "slotscene_per_seed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["physics", "agent", "seed", "placed", "tilt_deg", "yaw_err_deg"])
        w.writeheader()
        w.writerows(all_rows)
    (OUT / "slotscene_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\nwrote {OUT/'slotscene_per_seed.csv'} ({len(all_rows)} rows) + slotscene_summary.json",
          flush=True)


if __name__ == "__main__":
    main()
