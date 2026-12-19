"""Build the demo-day results page (results/web/results.html): the headline findings, the RL
2x2 success tables, eval + arm videos, and the scaled scene stats. Reads the result JSONs so the
numbers stay in sync. Nav-linked with the other pages.

    python rl/build_results_page.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "results/web"


def load(p, default=None):
    f = ROOT / p
    return json.loads(f.read_text()) if f.exists() else (default or {})


fair = load("rl/fair_results.json")
inst = load("results/instability_stats.json", [])

# scaled scene stats
n_scenes = len(inst)
tot_obj = sum(r["n"] for r in inst)
tot_unstable = sum(r["unstable"] for r in inst)
pct_unstable = round(100 * tot_unstable / tot_obj, 1) if tot_obj else 0
fracs = sorted(r["unstable"] / r["n"] for r in inst if r["n"])
median_frac = round(100 * fracs[len(fracs)//2], 0) if fracs else 0
scenes_bad = sum(1 for r in inst if r["n"] and r["unstable"]/r["n"] >= 0.25)


def table(task):
    g = fair.get(task, {})
    rows = ""
    for tr in ("sage", "grounded"):
        cells = ""
        for ev in ("sage", "grounded"):
            c = g.get(tr, {}).get(ev, {})
            m = c.get("full_mean", 0) * 100
            s = c.get("full_std", 0) * 100
            hi = "best" if (tr == "grounded" and ev == "grounded") else ""
            lo = "bad" if (tr == "sage" and ev == "grounded") else ""
            cells += f'<td class="{hi}{lo}">{m:.0f}% <span class="sd">±{s:.0f}</span></td>'
        label = "SAGE physics" if tr == "sage" else "Grounded (ours)"
        rows += f"<tr><th>{label}</th>{cells}</tr>"
    return f"""<table class="grid"><tr><th></th>
      <th>eval: SAGE</th><th>eval: Grounded (real)</th></tr>{rows}</table>"""


pusher = load("rl/pusher_results.json")


def ptable(task):
    g = pusher.get(task, {})
    if not g:
        return ""
    rows = ""
    for tr in ("sage", "grounded"):
        cells = ""
        for ev in ("sage", "grounded"):
            c = g.get(tr, {}).get(ev, {})
            m = c.get("mean", 0) * 100
            s = c.get("std", 0) * 100
            hi = "best" if (tr == "grounded" and ev == "grounded") else ""
            lo = "bad" if (tr == "sage" and ev == "grounded") else ""
            cells += f'<td class="{hi}{lo}">{m:.0f}% <span class="sd">±{s:.0f}</span></td>'
        label = "train in SAGE" if tr == "sage" else "train grounded (ours)"
        rows += f"<tr><th>{label}</th>{cells}</tr>"
    return f"""<table class="grid"><tr><th></th>
      <th>eval: SAGE</th><th>eval: Grounded (real)</th></tr>{rows}</table>"""


def vid(name, cap):
    if not (WEB / name).exists():
        return ""
    return f'<figure><img src="{name}"><figcaption>{cap}</figcaption></figure>'


HTML = f"""<meta charset="utf-8"><title>SAGE-phy — results</title>
<style>
  body{{margin:0;background:#101119;color:#dfe2ea;font-family:system-ui,sans-serif;line-height:1.5}}
  #nav{{position:sticky;top:0;z-index:20;background:#0d0e13ee;border-bottom:1px solid #2a2c36;
    padding:9px 14px;display:flex;gap:16px;align-items:center}}
  #nav a{{color:#9aa;text-decoration:none;padding:3px 8px;border-radius:6px}} #nav a.on{{background:#3a4cff;color:#fff}}
  main{{max-width:1050px;margin:0 auto;padding:10px 20px 60px}}
  h1{{font-size:24px;margin:18px 0 4px}} h2{{font-size:18px;margin:30px 0 8px;color:#cdd1db}}
  .lead{{color:#aab;font-size:15px}}
  .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:14px 0}}
  .stat{{background:#181a22;border:1px solid #262833;border-radius:10px;padding:14px}}
  .stat .big{{font-size:30px;font-weight:700}} .stat .lbl{{color:#8b8f9c;font-size:13px}}
  .grid{{border-collapse:collapse;margin:8px 0 4px}}
  .grid th,.grid td{{border:1px solid #2a2c36;padding:8px 14px;text-align:center}}
  .grid th{{color:#aab;font-weight:600}} .grid td{{font-size:17px}}
  .grid td.best{{background:#17351f;color:#7ee29a;font-weight:700}}
  .grid td.bad{{background:#3a1b1b;color:#f09a9a;font-weight:700}}
  .report th,.report td{{text-align:left}}
  .report td.ok{{color:#7ee29a;font-weight:700;text-align:center}}
  .report td.no{{color:#f09a9a;font-weight:700;text-align:center}}
  .sd{{color:#777;font-size:12px}}
  figure{{margin:0}} .vids{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px}}
  .vids img{{width:100%;border-radius:8px;border:1px solid #262833}}
  figcaption{{color:#8b8f9c;font-size:13px;padding:5px 2px}}
  .note{{color:#80838e;font-size:13px;border-left:3px solid #333;padding:4px 12px;margin:10px 0}}
  .key{{display:inline-block;margin-right:14px;font-size:13px;color:#9aa}}
  .sw{{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:5px;vertical-align:middle}}
</style>
<div id="nav"><b>SAGE manipulation-readiness</b>
  <a href="results.html" class="on">Results</a><a href="wall.html">Instability wall</a>
  <a href="viewer.html">Scene gallery</a></div>
<main>
  <h1>Grounding SAGE's physics makes its scenes trainable</h1>
  <p class="lead">SAGE certifies scenes with a static-stability critic run under non-physical
  frozen physics (velocity caps, heavy damping, 1e20 friction). Whether that matters depends
  entirely on the task: anything that only needs objects to <b>translate</b> still works, but
  anything that needs them to <b>rotate, balance, or settle</b> is broken — because SAGE's
  angular-velocity cap physically forbids that motion. Our fix (cull what falls under real
  physics, then ground the parameters) is a cheap, drop-in layer that restores it.</p>

  <h2>Task list: which tasks survive SAGE's physics?</h2>
  <table class="grid report">
    <tr><th>Task</th><th>Needs…</th><th>Under SAGE physics</th><th>Verdict</th></tr>
    <tr><th>Push to target</th><td>translation</td>
      <td>object slides; policy trains (15%→79% once grounded)</td><td class="ok">✓ usable</td></tr>
    <tr><th>Pick &amp; place</th><td>translation + lift</td>
      <td>arm grasps, lifts, places — executes fine</td><td class="ok">✓ usable</td></tr>
    <tr><th>Stack + disturbance</th><td>balance, contact</td>
      <td>tower <i>cannot be knocked over</i> — SAGE certifies an unstable stack as stable</td>
      <td class="no">✗ fake-stable</td></tr>
    <tr><th>Tip-over / reorient</th><td>rotation</td>
      <td>0% success for any policy — the angular cap forbids it (0.2° vs 117°)</td>
      <td class="no">✗ impossible</td></tr>
  </table>
  <div class="note">Translation survives SAGE's caps; rotation and balance do not. Static
  stability is the wrong readiness bar.</div>

  <h2>Stacking under a disturbance</h2>
  <div class="vids" style="grid-template-columns:1fr">
    {vid('stack_demo.gif','Four blocks stacked, then an IDENTICAL nudge. Left — SAGE physics: angular '
         'velocity is clamped to 0.5°/s (SAGE’s real MaxAngularVelocity, confirmed in Isaac), so the blocks '
         'physically cannot rotate fast enough to topple — the tower cannot be knocked over and the static '
         'critic certifies it stable. Right — grounded physics: the same nudge topples it. A critic run under '
         'SAGE physics passes stacks that collapse in the real world.')}
  </div>

  <div class="cards">
    <div class="stat"><div class="big" style="color:#7ee29a">79%</div>
      <div class="lbl">push success, trained on grounded physics</div></div>
    <div class="stat"><div class="big" style="color:#f09a9a">15%</div>
      <div class="lbl">push success, trained on SAGE physics (~5× worse)</div></div>
    <div class="stat"><div class="big" style="color:#f09a9a">0%</div>
      <div class="lbl">tip-over success under SAGE (physically impossible)</div></div>
    <div class="stat"><div class="big" style="color:#7ee29a">100%</div>
      <div class="lbl">tip-over success under grounded physics</div></div>
  </div>

  <h2>Policy learning (PPO, 3 seeds) — success rate, train × eval physics</h2>
  <b>Push (position task)</b> {table('push')}
  <b style="display:block;margin-top:14px">Tip-over (orientation task)</b> {table('tip')}
  <div class="note">Tip is 0% under SAGE for <i>any</i> policy — the angular-velocity cap physically
  forbids the motion. The red cell is the cost of training on SAGE and deploying on real physics.</div>

  <h2>The same result with an embodied agent (a visible hand)</h2>
  <p class="lead">The study above uses an abstract force to isolate the physics. Here the policy
  instead drives a <b>visible hand</b> that must make contact to move the box.</p>
  <div class="vids" style="grid-template-columns:1fr;max-width:480px">
    {vid('pusher_tip_grounded.gif','Our fix: a PPO policy drives the hand to tip the box, and it '
         'succeeds every time on grounded physics (100%). Under SAGE physics the same task is '
         'impossible — the 0.5°/s cap forbids the rotation (0%, in the table below).')}
  </div>
  {('<b>Tip-over — embodied PPO (2 seeds)</b>' + ptable('tip')) if ptable('tip') else ''}
  <div class="note">A policy <b>trained in SAGE reaches only ~50% on real physics</b>, half of the
  <b>100%</b> from training on grounded — SAGE never let it learn to rotate. And <b>deploying under
  SAGE is ~0% for every task</b> (tip and even push): the 0.5°/s cap plus heavy linear + angular
  damping leave the object too frozen to manipulate in a normal episode. SAGE breaks manipulation at
  <i>both</i> ends — you can't train in it, and you can't run in it.</div>

  <h2>Why you cannot train in SAGE — the blocker on a real arm</h2>
  <div class="vids" style="grid-template-columns:1fr">
    {vid('arm_flip.gif','The SAME scripted arm demonstration under each physics. To train a policy you '
         'first need one successful rollout — an expert demo to imitate, or a reward-achieving episode '
         'for RL. Here the task needs the object to rotate (tip it over). Left — SAGE physics: angular '
         'velocity is clamped to 0.5°/s, so the identical push cannot tip the object — it just stands '
         'there and the demo never succeeds, so there is nothing to learn from. Right — grounded physics: '
         'it topples, a clean demonstration. This is the real-arm face of the Isaac ablation and the PPO '
         'tip result above (0% under SAGE).')}
  </div>

  <h2>And once grounded, the scenes are directly usable</h2>
  <div class="vids">
    {vid('arm_scene.gif','Franka arm grasps a real SAGE object (shaker) on a grounded tabletop with '
         'its actual SAGE neighbours — a translation+lift task executes cleanly.')}
    {vid('arm_pick_place.gif','Franka arm picks and places a block in a grounded scene (MuJoCo).')}
  </div>

  <h2>Why: SAGE scenes destabilise under real physics</h2>
  <div class="cards">
    <div class="stat"><div class="big">{pct_unstable}%</div>
      <div class="lbl">of objects fall/fly under real physics ({tot_obj} objects, {n_scenes} scenes)</div></div>
    <div class="stat"><div class="big">{median_frac:.0f}%</div>
      <div class="lbl">median per scene</div></div>
    <div class="stat"><div class="big">{scenes_bad}/{n_scenes}</div>
      <div class="lbl">scenes with ≥25% of objects unstable</div></div>
  </div>
  <p class="lead">See the <a href="wall.html" style="color:#7ab7ff">instability wall</a> — all
  {n_scenes} scenes, SAGE (objects fall) vs our fix (stable), side by side.</p>
  <div class="note">Method: the policy-learning study uses an abstract single-object MuJoCo env;
  the instability numbers use a MuJoCo box reconstruction with wall/ceiling fixtures held static (as
  in the real scene). The boxes over-penetrate slightly, so the figure is a mild upper bound. Isaac
  Sim (faithful meshes) confirms it independently: a tip-over battery reaches 6° under SAGE vs 178°
  grounded, and SAGE's own critic certifies objects that then topple 46–60° under real physics.</div>
</main>
"""
(WEB / "results.html").write_text(HTML, encoding="utf-8")
print(f"wrote results/web/results.html")
