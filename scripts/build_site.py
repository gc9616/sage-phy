"""Build index.html — self-contained GitHub Pages site (served from repo root; Pages can't serve
LFS, so every asset is base64-embedded). Every number is drawn from results/report_data/ and mirrors
docs/findings_summary.md; each section links the backing data files on GitHub.

    .venv-rl/Scripts/python scripts/build_site.py
"""
import base64, io, json
from pathlib import Path
import imageio.v2 as imageio
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RD = ROOT / "results" / "report_data"
FIG = ROOT / "results" / "report_figures_isaac"
REB = ROOT / "results" / "slotscene_rebuild"
WEB = ROOT / "results" / "web"
OUT = ROOT / "index.html"
GH = "https://github.com/gc9616/sage-phy/blob/main"
DD = f"{GH}/results/report_data"


def png(p):
    return "data:image/png;base64," + base64.b64encode(Path(p).read_bytes()).decode()


def gif(p, width=320, stride=2, max_frames=200):
    fr = imageio.mimread(p, memtest=False)
    out = []
    for f in fr[::stride][:max_frames]:
        im = Image.fromarray(f)
        if im.mode == "P":
            im = im.convert("RGB")
        w, h = im.size
        out.append(im.resize((width, int(h * width / w)), Image.LANCZOS))
    buf = io.BytesIO()
    out[0].save(buf, format="GIF", save_all=True, append_images=out[1:], loop=0, duration=85, optimize=True)
    return "data:image/gif;base64," + base64.b64encode(buf.getvalue()).decode()


def data(*files):
    links = " · ".join(f'<a href="{DD}/{f}">{f}</a>' for f in files)
    return f'<p class="data">Data: {links}</p>'


au = json.loads((RD / "audit_summary.json").read_text())
ab = json.loads((RD / "ablation.json").read_text())
sl = json.loads((RD / "slotscene_summary.json").read_text())
mn = json.loads((RD / "manipulation_summary.json").read_text())
ins = json.loads((RD / "isaac_instability_summary.json").read_text())
pm = json.loads((RD / "physics_micro_summary.json").read_text())
pl = json.loads((RD / "plausibility_summary.json").read_text())["summary"]
fl, cl = ins["flagged"], ins["clean"]
rg, rs = pm["rotation_achieved_deg_mean"]["grounded"], pm["rotation_achieved_deg_mean"]["sage"]
sg = sl["slotscene_grounded_bc"]["success_rate"]; ss = sl["slotscene_sage_bc"]["success_rate"]
kg = mn["stack_grounded_bc"]["success_rate"]; ks = mn["stack_sage_bc"]["success_rate"]

print("embedding media…", flush=True)
I = {
    "hero": gif(REB / "inscene_slot_grounded.gif", 440, stride=3, max_frames=120),
    "scene": png(FIG / "isaac_realscene_establishing.png"),
    "train": png(RD / "stack_training_curves.png"),
    "slot_g": png(REB / "inscene_slot_grounded_strip.png"),
    "slot_s": png(REB / "inscene_slot_sage_strip.png"),
    "topple_g": png(WEB / "topple_grounded_strip.png"),
    "topple_s": png(WEB / "topple_sage_strip.png"),
    "g_slot_g": gif(REB / "inscene_slot_grounded.gif", 300, stride=2, max_frames=160),
    "g_slot_s": gif(REB / "inscene_slot_sage.gif", 300, stride=2, max_frames=160),
    "g_stack": gif(REB / "inscene_stack_grounded.gif", 300, stride=2, max_frames=160),
    "g_settle": gif(FIG / "isaac_realscene_settle.gif", 360, stride=3),
    "g_tower": gif(WEB / "stack_demo.gif", 300, stride=3),
    "g_arm": gif(WEB / "arm_scene.gif", 300, stride=3),
    "g_flip": gif(WEB / "arm_flip.gif", 300, stride=3),
    "g_push": gif(WEB / "pusher_tip_grounded.gif", 300, stride=2),
}

html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Grounding SAGE's Physics</title>
<style>
 :root{{--ink:#15181d;--mut:#5b6472;--bg:#fff;--card:#f5f6f8;--line:#e3e6ea;--accent:#0072B2;--bad:#D55E00;--good:#1b7f3b}}
 @media(prefers-color-scheme:dark){{:root{{--ink:#e8ebf0;--mut:#9aa3b2;--bg:#0f1216;--card:#171b21;--line:#272c34;--accent:#4aa3e0;--bad:#ff8a4c;--good:#58c07a}}}}
 *{{box-sizing:border-box}} body{{margin:0;font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;color:var(--ink);background:var(--bg);line-height:1.62}}
 .wrap{{max-width:1040px;margin:0 auto;padding:0 22px}}
 .bar{{position:sticky;top:0;z-index:10;background:var(--bg);border-bottom:1px solid var(--line)}}
 .bar .wrap{{display:flex;align-items:center;gap:22px;flex-wrap:wrap;padding:11px 22px}}
 .bar .brand{{font-weight:700;margin-right:auto}}
 .bar a{{color:var(--mut);text-decoration:none;font-size:14px;padding:4px 2px}}
 .bar a:hover{{color:var(--accent)}}
 header{{padding:54px 0 34px}}
 h1{{font-size:34px;margin:0 0 10px;letter-spacing:-.5px}}
 .sub{{font-size:18px;color:var(--mut);max-width:770px;margin:0 0 26px}}
 .hero{{display:flex;gap:26px;align-items:center;flex-wrap:wrap}}
 .hero .stats{{flex:1;min-width:260px;display:grid;grid-template-columns:1fr 1fr;gap:14px}}
 .hero img{{flex:1;min-width:300px;max-width:470px;border-radius:12px;border:1px solid var(--line)}}
 .stat .big{{font-size:32px;font-weight:800;line-height:1.05}} .stat .lbl{{font-size:12.5px;color:var(--mut);margin-top:3px}}
 .good{{color:var(--good)}} .bad{{color:var(--bad)}}
 h2{{font-size:24px;margin:56px 0 4px}} h2 .n{{color:var(--mut);font-weight:600;margin-right:10px}}
 p{{max-width:830px}} p.cap{{font-size:13px;color:var(--mut);margin:5px 0 0;max-width:none}}
 p.data{{font-size:12.5px;color:var(--mut);margin:12px 0 0}} p.data a{{color:var(--mut)}}
 table{{border-collapse:collapse;width:100%;max-width:720px;margin:14px 0;font-size:14px}}
 .scroll{{overflow-x:auto}}
 th,td{{border:1px solid var(--line);padding:7px 11px;text-align:center}} th{{background:var(--card)}}
 td.l,th.l{{text-align:left}} td.g{{color:var(--good);font-weight:700}} td.b{{color:var(--bad);font-weight:700}}
 img{{max-width:100%;border-radius:8px;border:1px solid var(--line);display:block;margin:10px 0}}
 .row{{display:flex;gap:16px;flex-wrap:wrap}} .col{{flex:1;min-width:280px}}
 .tag{{font-weight:700}} .tag.g{{color:var(--good)}} .tag.b{{color:var(--bad)}}
 a{{color:var(--accent)}} code{{background:var(--card);padding:1px 5px;border-radius:4px;font-size:13px}}
 footer{{margin:58px 0 40px;padding-top:22px;border-top:1px solid var(--line);color:var(--mut);font-size:13px}}
</style></head><body>

<div class="bar"><div class="wrap">
 <span class="brand">Grounding SAGE's Physics</span>
 <a href="#audit">Audit</a>
 <a href="#cap">The cap</a>
 <a href="#manip">Manipulation</a>
 <a href="#train">Training</a>
 <a href="#instab">Instability</a>
 <a href="#mass">Mass &amp; friction</a>
 <a href="#arm">The arm</a>
 <a href="wall.html">53-scene wall</a>
</div></div>

<div class="wrap">
<header>
 <h1>Grounding SAGE's Physics</h1>
 <p class="sub">SAGE generates indoor scenes and certifies them stable — but under its own frozen physics (friction 10²⁰, a <b>0.5&nbsp;°/s</b> angular-velocity cap). That cap makes rotation-dependent manipulation physically impossible, and the "stable" scenes come apart under real physics. Every number below is measured and links to its data file.</p>
 <div class="hero">
  <div class="stats">
   <div class="stat"><div class="big">0.18°<span style="font-size:17px;color:var(--mut)"> vs </span>117°</div><div class="lbl">rotation in 0.5&nbsp;s — SAGE cap vs cap lifted (Isaac)</div></div>
   <div class="stat"><div class="big"><span class="good">{sg}</span> → <span class="bad">{ss}</span></div><div class="lbl">in-scene slotting (rotation): grounded → SAGE</div></div>
   <div class="stat"><div class="big good">{kg} = {ks}</div><div class="lbl">in-scene stacking (translation): unaffected</div></div>
   <div class="stat"><div class="big">{au['pct_overlapping']}%</div><div class="lbl">of {au['total_manipulands']:,} objects overlap a neighbour</div></div>
  </div>
  <img src="{I['hero']}" alt="in-scene slotting rollout">
 </div>
</header>

<h2 id="audit"><span class="n">01</span>Dataset audit</h2>
<p>A manipulation-readiness check over <b>all {au['n_scenes']} local SAGE scenes</b> — pure geometry, no physics, so it is engine-agnostic. Objects are authored interpenetrating (overlap / embedded in their support) and almost none are cleanly graspable on a clear surface.</p>
<table>
 <tr><th class="l">metric</th><th>value</th></tr>
 <tr><td class="l">manipulands analyzed</td><td>{au['total_manipulands']:,} across 63 room types</td></tr>
 <tr><td class="l">overlap another object</td><td class="b">{au['pct_overlapping']}%</td></tr>
 <tr><td class="l">embedded in support</td><td class="b">{au['pct_embedded']}%</td></tr>
 <tr><td class="l">usable targets (graspable, clear, open surface)</td><td class="b">{au['pct_usable_targets']}%</td></tr>
 <tr><td class="l">scenes with <b>zero</b> usable targets</td><td class="b">{au['scenes_with_zero_usable']} / {au['n_scenes']} (47%)</td></tr>
</table>
<p>The deficit is corpus-wide, with a sensible but second-order room spread (no room type is manipulation-ready):</p>
<table>
 <tr><th class="l">room grouping</th><th>usable targets</th><th>scenes</th></tr>
 <tr><td class="l">best type — laundromat</td><td>14.3%</td><td>1</td></tr>
 <tr><td class="l">bedrooms (teen + master)</td><td>3.7%</td><td>18</td></tr>
 <tr><td class="l">kitchens (all types)</td><td class="b">1.3%</td><td>29</td></tr>
 <tr><td class="l">worst type — bar / pub</td><td class="b">0.0%</td><td>—</td></tr>
</table>
<p>Measured mesh interpenetration reaches <b>2.9 cm</b> across the 10 mesh-audited scenes (individual cases 1.2 → 10.0 cm; worst = a candle-holder embedded in a shelf).</p>
<img src="{I['scene']}" alt="SAGE scene in Isaac" style="max-width:560px"><p class="cap">A representative SAGE scene in its native Isaac backend, real meshes.</p>
{data("audit_summary.json", "audit_per_scene.csv", "audit_by_room_type.csv", "interpenetration.json")}

<h2 id="cap"><span class="n">02</span>The angular-velocity cap</h2>
<p>SAGE's loader pins every manipuland's angular velocity at <b>0.5&nbsp;°/s</b>. Commanding a hard 8&nbsp;rad/s (458&nbsp;°/s) spin in Isaac turns the object only <b>0.18° in 0.5&nbsp;s</b>; lift <i>only</i> that cap → <b>117°</b> (grounded 120°). Removing damping or the linear cap alone leaves it frozen — the angular cap is the sole cause. A 90° reorientation would take ~3 minutes.</p>
<table>
 <tr><th class="l">Isaac config (command 8 rad/s, 0.5 s)</th><th>rotated</th></tr>
 <tr><td class="l">shipped SAGE</td><td class="b">{ab['shipped'][1]:.2f}°</td></tr>
 <tr><td class="l">− damping only</td><td class="b">{ab['-damping'][1]:.2f}°</td></tr>
 <tr><td class="l">− linear cap only</td><td class="b">{ab['-lin_cap'][1]:.2f}°</td></tr>
 <tr><td class="l">− angular cap only</td><td class="g">{ab['-ang_cap'][1]:.1f}°</td></tr>
 <tr><td class="l">fully grounded</td><td class="g">{ab['grounded'][1]:.1f}°</td></tr>
</table>
<p>SAGE's exact per-object parameters (loader <code>data/sage/kits/isaacsim_utils.py</code>, L198–226):</p>
<div class="scroll"><table>
 <tr><th class="l">parameter</th><th>SAGE value</th><th>modeled?</th></tr>
 <tr><td class="l">MaxAngularVelocity</td><td class="b">0.5 °/s</td><td>yes — the headline mechanism</td></tr>
 <tr><td class="l">MaxLinearVelocity</td><td>0.5 m/s</td><td>yes</td></tr>
 <tr><td class="l">Linear / Angular damping</td><td>10 / 10</td><td>yes</td></tr>
 <tr><td class="l">MaxDepenetrationVelocity</td><td>50</td><td>no (see caveat)</td></tr>
 <tr><td class="l">Static / dynamic friction</td><td>10²⁰</td><td>no (realistic ~1.0)</td></tr>
</table></div>
<p><b>Controlled topple test</b> — one tall jar, identical sideways shove, grounded vs the faithful <code>sage_step</code> cap. SAGE cannot tip an object at <i>any</i> magnitude:</p>
<table>
 <tr><th class="l">shove (m/s)</th><th>grounded max tilt</th><th>SAGE max tilt</th></tr>
 <tr><td class="l">0.4</td><td>5.7°</td><td class="b">0.0°</td></tr>
 <tr><td class="l">0.6</td><td class="g">76.7° (topples)</td><td class="b">0.0°</td></tr>
 <tr><td class="l">0.8</td><td class="g">92.9° (falls flat)</td><td class="b">0.0°</td></tr>
 <tr><td class="l">1.0</td><td class="g">93.1°</td><td class="b">0.0°</td></tr>
 <tr><td class="l">1.2</td><td class="g">93.2°</td><td class="b">0.0°</td></tr>
 <tr><td class="l">1.5</td><td class="g">93.7°</td><td class="b">0.0°</td></tr>
 <tr><td class="l">2.0</td><td class="g">92.7°</td><td class="b">0.0°</td></tr>
</table>
<div class="row">
 <div class="col"><img src="{I['topple_g']}" alt="grounded topple"><p class="cap"><span class="tag g">grounded</span> the shove topples it.</p></div>
 <div class="col"><img src="{I['topple_s']}" alt="sage topple"><p class="cap"><span class="tag b">SAGE</span> 0.0° at every magnitude.</p></div>
</div>
<img src="{I['g_tower']}" alt="tower topple" style="max-width:340px"><p class="cap">A pre-built tower + identical nudge: SAGE holds it (certified "stable"); grounded, it falls.</p>
{data("ablation.json", "topple_vs_shove.csv")}

<h2 id="manip"><span class="n">03</span>Manipulation</h2>
<p>Behaviour cloning from a scripted expert — same arm, grasp, pipeline and training budget; only the physics backend differs. Translation (stacking) survives the cap; rotation (slotting a book ~90° into a tight gap) collapses. Commanding the same ~90° turn, the book actually rotates <b>{rg}° grounded vs {rs}° under SAGE (~40×)</b>.</p>
<p><b>In-scene — the fully-matched headline</b> (real reconstructed SAGE scene, 200 demo episodes w/ DART noise, 600 epochs for both physics):</p>
<table>
 <tr><th class="l">in-scene task</th><th>scripted expert</th><th>BC (learned)</th></tr>
 <tr><td class="l">Stacking — translation, grounded</td><td class="g">20/20</td><td class="g">{kg}</td></tr>
 <tr><td class="l">Stacking — translation, SAGE</td><td class="g">20/20</td><td class="g">{ks}</td></tr>
 <tr><td class="l">Slotting — ~90° rotation, grounded</td><td class="g">19/20 (3.9°)</td><td class="g">{sg} (4.2°)</td></tr>
 <tr><td class="l">Slotting — ~90° rotation, SAGE</td><td class="b">2/20 (29.7°)</td><td class="b">{ss} (30.3°)</td></tr>
</table>
<p><b>Bare-table controls</b> (isolates the task from the scene):</p>
<table>
 <tr><th class="l">bare task</th><th>BC grounded</th><th>BC SAGE</th><th>expert g / s</th></tr>
 <tr><td class="l">Stacking (translation)</td><td class="g">20/20</td><td class="g">20/20</td><td>20/20 · 20/20</td></tr>
 <tr><td class="l">Slotting (rotation ~90°)</td><td class="g">12/20 (6.5°)</td><td class="b">1/20 (29.9°)</td><td>17/20 (1.7°) · 1/20 (38.6°)</td></tr>
</table>
<p style="margin-top:14px"><b>Policy rollouts (full forward passes):</b></p>
<div class="row">
 <div class="col"><img src="{I['g_stack']}" alt="stacking"><p class="cap"><span class="tag g">stacking ✓</span> stacks under both physics.</p></div>
 <div class="col"><img src="{I['g_slot_g']}" alt="slot grounded"><p class="cap"><span class="tag g">slotting, grounded ✓</span> rotates and slots in.</p></div>
 <div class="col"><img src="{I['g_slot_s']}" alt="slot sage"><p class="cap"><span class="tag b">slotting, SAGE ✗</span> can't rotate — never seats.</p></div>
</div>
<img src="{I['slot_g']}" alt="grounded filmstrip"><p class="cap">Grounded slotting filmstrip: pick → rotate → slot.</p>
<img src="{I['slot_s']}" alt="sage filmstrip"><p class="cap">SAGE slotting filmstrip: same commands, no rotation.</p>
{data("slotscene_summary.json", "slotscene_per_seed.csv", "manipulation_summary.json", "manipulation_per_seed.csv", "rotation_achieved_per_seed.csv", "physics_micro_summary.json")}

<h2 id="train"><span class="n">04</span>Training signal</h2>
<p>The cap hurts training through <b>different channels for different methods</b> — shown on stacking, a pure-translation task, so any damage is the linear cap, not the angular one.</p>
<div class="scroll"><table>
 <tr><th class="l">method</th><th class="l">channel attacked</th><th class="l">stacking outcome under SAGE</th></tr>
 <tr><td class="l">PPO (RL)</td><td class="l">the reward signal — damped objects barely respond</td><td class="l">degraded: reward never crosses 0 (≈ −2 vs grounded +2.9); success peaks 18/20 at 1.2 M steps, noisy; grounded 20/20 by 750 k</td></tr>
 <tr><td class="l">BC (imitation)</td><td class="l">demo availability — cloning needs no reward</td><td class="l">unaffected for translation: loss converges under both; 20/20 both</td></tr>
</table></div>
<p>For rotation (slotting) <b>both</b> methods fail: the scripted expert itself clears only 2/20 under the cap, so there are no successful demos to clone (in-scene BC 0/20). The angular cap makes rotation impossible for any method; the linear cap additionally starves the RL reward even on translation.</p>
<img src="{I['train']}" alt="training curves"><p class="cap">PPO reward (left): SAGE never recovers. BC loss (right): converges under both. Single-run curriculum; stacking task.</p>
{data("stack_training_curves.png", "stack_training_curves.csv")}

<h2 id="instab"><span class="n">05</span>Instability under real physics</h2>
<p>Isaac Sim, real meshes, <b>{ins['n_scenes']} / {au['n_scenes']} scenes, {fl['n']+cl['n']:,} objects</b> (85% of the corpus) settled with SAGE's pinning removed. Report the median (a few objects get solver-ejected to metre scale and wreck the mean). Interpenetrating objects destabilize <b>2.4–2.9×</b> more, and the cheap metadata flag predicts it.</p>
<table>
 <tr><th class="l"></th><th>interpenetrating (n={fl['n']:,})</th><th>clean (n={cl['n']:,})</th><th>ratio</th></tr>
 <tr><td class="l">median drift</td><td class="b">{fl['median_drift_cm']} cm</td><td>{cl['median_drift_cm']} cm</td><td>~23×</td></tr>
 <tr><td class="l">frac drift &gt; 1 cm</td><td class="b">{round(fl['frac_drift_over_1cm']*100,1)}%</td><td>{round(cl['frac_drift_over_1cm']*100,1)}%</td><td>~2.9×</td></tr>
 <tr><td class="l">frac tilt &gt; 20°</td><td class="b">{round(fl['frac_tilt_over_20deg']*100,1)}%</td><td>{round(cl['frac_tilt_over_20deg']*100,1)}%</td><td>~2.4×</td></tr>
 <tr><td class="l">frac "flier" &gt; 1 m</td><td class="b">{round(fl['frac_flier_over_1m']*100,1)}%</td><td>{round(cl['frac_flier_over_1m']*100,1)}%</td><td>~2.3×</td></tr>
</table>
<p>Not a wholesale explosion — the typical object holds (median ~0); a meaningful interpenetrating minority destabilizes, exactly as the flag predicts.</p>
<img src="{I['g_settle']}" alt="scene settling" style="max-width:460px"><p class="cap">A scene settling once the pinning is removed — objects held only by frozen physics shift and fall.</p>
<p>See it across the corpus: <b><a href="wall.html">the 53-scene instability wall</a></b> — each scene settled under real physics, SAGE's full set vs the critic-culled set, side by side.</p>
{data("isaac_instability_summary.json", "isaac_instability_per_object.csv", "isaac_instability_per_scene.csv")}

<h2 id="mass"><span class="n">06</span>Mass &amp; friction</h2>
<p>The audit's two original hypotheses came back <b>null</b> — which is why the project pivoted to the velocity caps.</p>
<p><b>Mass plausibility</b> (20 SAGE objects vs Amazon Berkeley Objects density ranges): shipped mass is within the ABO 5th–95th plausible range for <b>{pl['within']}/{pl['n']} ({100-pl['pct_out_of_range']:.0f}%)</b>; only <b>{pl['out_of_range']}/{pl['n']} ({pl['pct_out_of_range']:.0f}%)</b> out of range — vs the proposal's predicted &gt;25%. Median error ALDE {pl['median_ALDE_shipped']}, APE {round(pl['median_APE_shipped']*100)}%; SAGE's VLM mass beats a uniform-density baseline (ALDE {pl['median_ALDE_shipped']} vs {pl['median_ALDE_default']}).</p>
<p><b>Friction (F0)</b> — one object, sliding push under 4 settings. All three friction conditions land within ~0.8 cm; only removing damping changes the slide. At the 0.5 m/s cap, <b>damping dominates and friction is moot for sliding</b>:</p>
<table>
 <tr><th class="l">condition</th><th>slide</th></tr>
 <tr><td class="l">shipped</td><td>11.18 cm</td></tr>
 <tr><td class="l">bound μ = 0.5</td><td>10.66 cm</td></tr>
 <tr><td class="l">bound μ = 10²⁰</td><td>11.44 cm</td></tr>
 <tr><td class="l">no damping</td><td class="b">16.25 cm</td></tr>
</table>
{data("plausibility_summary.json", "f0.jsonl")}

<h2 id="arm"><span class="n">07</span>The arm</h2>
<p>The pipeline is real: a Franka grasps and manipulates actual SAGE objects once the scene is grounded.</p>
<div class="row">
 <div class="col"><img src="{I['g_arm']}" alt="grasp"><p class="cap">Grasping a real SAGE object.</p></div>
 <div class="col"><img src="{I['g_flip']}" alt="flip"><p class="cap">Grounded topples it; SAGE won't rotate it.</p></div>
 <div class="col"><img src="{I['g_push']}" alt="push"><p class="cap">An embodied pusher tipping an object (grounded).</p></div>
</div>

<footer>
 Full numbers, methods &amp; the complete data manifest:
 <a href="{GH}/docs/findings_summary.md">findings_summary.md</a> &middot;
 <a href="{GH}/docs/project_history.md">project history</a> &middot;
 <a href="https://github.com/gc9616/sage-phy">repository</a><br>
 Scene-geometry and rotation-cap findings are measured in / cross-validated against SAGE's native Isaac Sim backend; the manipulation-policy experiments run in MuJoCo under a faithful reproduction of SAGE's velocity caps.
</footer>
</div></body></html>"""

OUT.write_text(html, encoding="utf-8")
print(f"wrote {OUT} ({OUT.stat().st_size/1e6:.2f} MB)")
