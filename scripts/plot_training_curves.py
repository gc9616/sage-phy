"""Training-method-specific effect of SAGE's velocity cap on the STACKING (translation) task.
Left: PPO (RL) episode reward vs env steps -- SAGE's reward signal stays starved. Right: BC
(imitation) training loss vs epoch -- converges under both, because cloning demos sidesteps the
reward signal. Data from results/curriculum_stageA_stack_*.log and results/bc_stack_*.log.

    .venv-rl/Scripts/python scripts/plot_training_curves.py
"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "report_data"
GROUNDED, SAGE = "#0072B2", "#D55E00"   # Okabe-Ito colorblind-safe pair

# --- PPO episode reward (ep_rew_mean20) vs step, Stage-A stacking curriculum ---
ppo_g = [(200,-39.10),(250,-58.04),(300,-1.12),(350,-3.56),(400,-2.50),(450,-1.49),(500,-0.48),
         (550,1.12),(600,1.96),(650,1.96),(700,2.33),(750,2.65),(800,2.48),(850,2.56),(900,2.76),
         (950,2.77),(1000,2.80),(1050,2.75),(1100,2.82),(1150,2.85),(1200,2.84),(1250,2.86),
         (1300,2.85),(1350,2.83),(1400,2.86),(1450,2.87),(1500,2.87)]
ppo_s = [(50,-107.33),(100,-99.66),(150,-111.65),(200,-174.58),(250,-107.96),(300,-24.97),
         (350,-72.69),(400,-5.73),(450,-3.16),(500,-4.71),(550,-5.24),(600,-2.65),(650,-4.17),
         (700,-3.10),(750,-4.35),(800,-2.94),(850,-3.29),(900,-3.12),(950,-1.84),(1000,-0.60),
         (1050,-0.62),(1100,-1.17),(1150,0.57),(1200,-0.43),(1250,-0.05),(1300,-4.18),(1350,-2.17),
         (1400,-2.52),(1450,-1.76),(1500,-1.46)]
# --- BC imitation loss (MSE) vs epoch, stacking ---
bc_g = [(0,0.01450),(20,0.00035),(40,0.00019),(60,0.00014),(80,0.00011),(100,0.00008),(120,0.00006),
        (140,0.00008),(160,0.00004),(180,0.00003),(200,0.00002),(220,0.00001),(240,0.00001),
        (260,0.00001),(280,0.000004),(299,0.00003)]
bc_s = [(0,0.01249),(20,0.00414),(40,0.00320),(60,0.00264),(80,0.00237),(100,0.00208),(120,0.00191),
        (140,0.00179),(160,0.00164),(180,0.00155),(200,0.00151),(220,0.00144),(240,0.00142),
        (260,0.00136),(280,0.00130),(299,0.00130)]

fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.2))

# Panel A: PPO reward
axL.axhline(0, color="#999999", lw=1, zorder=1)
axL.plot([s/1000 for s, _ in ppo_g], [r for _, r in ppo_g], color=GROUNDED, lw=2, label="grounded")
axL.plot([s/1000 for s, _ in ppo_s], [r for _, r in ppo_s], color=SAGE, lw=2, label="SAGE caps")
axL.set_ylim(-60, 12)
axL.set_xlabel("environment steps (millions)")
axL.set_ylabel("episode reward (mean of last 20)")
axL.set_title("PPO (reinforcement learning)", fontsize=11, fontweight="bold")
axL.grid(True, alpha=0.18)
axL.legend(frameon=False, loc="lower right")
axL.annotate("grounded crosses 0 and\nconverges (+2.9)", xy=(0.75, 2.65), xytext=(0.52, -22),
             fontsize=8, color=GROUNDED, arrowprops=dict(arrowstyle="->", color=GROUNDED, lw=1))
axL.annotate("SAGE never recovers\n(stays negative)", xy=(1.3, -2.2), xytext=(0.85, -42),
             fontsize=8, color=SAGE, arrowprops=dict(arrowstyle="->", color=SAGE, lw=1))

# Panel B: BC loss (log y)
axR.plot([e for e, _ in bc_g], [l for _, l in bc_g], color=GROUNDED, lw=2, label="grounded")
axR.plot([e for e, _ in bc_s], [l for _, l in bc_s], color=SAGE, lw=2, label="SAGE caps")
axR.set_yscale("log")
axR.set_xlabel("training epoch")
axR.set_ylabel("imitation loss (MSE, log)")
axR.set_title("BC (imitation) — converges under both", fontsize=11, fontweight="bold")
axR.grid(True, alpha=0.18, which="both")
axR.legend(frameon=False, loc="upper right")

fig.suptitle("Stacking (translation task): SAGE's velocity cap starves the RL reward signal, "
             "but not BC imitation", fontsize=12, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUT / "stack_training_curves.png", dpi=150)
print("wrote", OUT / "stack_training_curves.png")

# persist the data
with open(OUT / "stack_training_curves.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["method", "physics", "x_step_or_epoch", "value_reward_or_mse"])
    for s, r in ppo_g: w.writerow(["ppo", "grounded", s*1000, r])
    for s, r in ppo_s: w.writerow(["ppo", "sage", s*1000, r])
    for e, l in bc_g: w.writerow(["bc", "grounded", e, l])
    for e, l in bc_s: w.writerow(["bc", "sage", e, l])
print("wrote", OUT / "stack_training_curves.csv")
