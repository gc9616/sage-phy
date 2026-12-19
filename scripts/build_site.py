"""Build index.html — self-contained GitHub Pages site (served from repo root; Pages can't serve
LFS, so every asset is base64-embedded). Numbers read from results/report_data/.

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


au = json.loads((RD / "audit_summary.json").read_text())
ab = json.loads((RD / "ablation.json").read_text())
sl = json.loads((RD / "slotscene_summary.json").read_text())
mn = json.loads((RD / "manipulation_summary.json").read_text())
ins = json.loads((RD / "isaac_instability_summary.json").read_text())
pm = json.loads((RD / "physics_micro_summary.json").read_text())
shp, unc = round(ab["shipped"][1], 2), round(ab["-ang_cap"][1], 1)
fl, cl = ins["flagged"], ins["clean"]
rg, rs = pm["rotation_achieved_deg_mean"]["grounded"], pm["rotation_achieved_deg_mean"]["sage"]
sg = sl["slotscene_grounded_bc"]["success_rate"]; ss = sl["slotscene_sage_bc"]["success_rate"]
kg = mn["stack_grounded_bc"]["success_rate"]; ks = mn["stack_sage_bc"]["success_rate"]

print("embedding…", flush=True)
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
 *{{box-sizing:border-box}} body{{margin:0;font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;color:var(--ink);background:var(--bg);line-height:1.6}}
 .wrap{{max-width:1040px;margin:0 auto;padding:0 22px}}
 .bar{{position:sticky;top:0;z-index:10;background:var(--bg);border-bottom:1px solid var(--line)}}
 .bar .wrap{{display:flex;align-items:center;gap:20px;flex-wrap:wrap;padding:11px 22px}}
 .bar .brand{{font-weight:700;margin-right:auto}}
 .bar a{{color:var(--mut);text-decoration:none;font-size:14px;padding:4px 0}}
 .bar a:hover{{color:var(--accent)}}
 header{{padding:54px 0 34px}}
 h1{{font-size:34px;margin:0 0 10px;letter-spacing:-.5px}}
 .sub{{font-size:18px;color:var(--mut);max-width:760px;margin:0 0 26px}}
 .hero{{display:flex;gap:26px;align-items:center;flex-wrap:wrap}}
 .hero .stats{{flex:1;min-width:260px;display:grid;grid-template-columns:1fr 1fr;gap:14px}}
 .hero img{{flex:1;min-width:300px;max-width:470px;border-radius:12px;border:1px solid var(--line)}}
 .stat .big{{font-size:33px;font-weight:800;line-height:1.05}} .stat .lbl{{font-size:12.5px;color:var(--mut);margin-top:3px}}
 .good{{color:var(--good)}} .bad{{color:var(--bad)}}
 h2{{font-size:24px;margin:52px 0 6px}} h2 .n{{color:var(--mut);font-weight:600;margin-right:10px}}
 p{{max-width:820px}} p.cap{{font-size:13px;color:var(--mut);margin:5px 0 0;max-width:none}}
 table{{border-collapse:collapse;width:100%;max-width:640px;margin:14px 0;font-size:14px}}
 th,td{{border:1px solid var(--line);padding:8px 11px;text-align:center}} th{{background:var(--card)}}
 td.g{{color:var(--good);font-weight:700}} td.b{{color:var(--bad);font-weight:700}}
 img{{max-width:100%;border-radius:8px;border:1px solid var(--line);display:block;margin:10px 0}}
 .row{{display:flex;gap:16px;flex-wrap:wrap}} .col{{flex:1;min-width:280px}}
 .tag{{font-weight:700}} .tag.g{{color:var(--good)}} .tag.b{{color:var(--bad)}}
 a{{color:var(--accent)}}
 footer{{margin:56px 0 40px;padding-top:22px;border-top:1px solid var(--line);color:var(--mut);font-size:13px}}
</style></head><body>

<div class="bar"><div class="wrap">
 <span class="brand">Grounding SAGE's Physics</span>
 <a href="#cap">The cap</a>
 <a href="#scenes">Scenes</a>
 <a href="#manip">Manipulation</a>
 <a href="#train">Training</a>
 <a href="#instab">Instability</a>
 <a href="#arm">The arm</a>
</div></div>

<div class="wrap">
<header>
 <h1>Grounding SAGE's Physics</h1>
 <p class="sub">SAGE generates indoor scenes and certifies them stable — but under its own frozen physics (friction 10²⁰, a <b>0.5&nbsp;°/s</b> angular-velocity cap). That cap makes whole manipulation tasks physically impossible, and the "stable" scenes fall apart under real physics.</p>
 <div class="hero">
  <div class="stats">
   <div class="stat"><div class="big">{shp}°<span style="font-size:17px;color:var(--mut)"> vs </span>{unc}°</div><div class="lbl">rotation in 0.5&nbsp;s — SAGE cap vs uncapped</div></div>
   <div class="stat"><div class="big"><span class="good">{sg}</span> → <span class="bad">{ss}</span></div><div class="lbl">learned slotting (rotation): grounded → SAGE</div></div>
   <div class="stat"><div class="big good">{kg} = {ks}</div><div class="lbl">learned stacking (translation): unaffected</div></div>
   <div class="stat"><div class="big">{round(fl['median_drift_cm']/max(cl['median_drift_cm'],0.01))}×</div><div class="lbl">interpenetrating objects drift more under real physics</div></div>
  </div>
  <img src="{I['hero']}" alt="in-scene slotting">
 </div>
</header>

<h2 id="cap"><span class="n">01</span>The cap</h2>
<p>SAGE's loader caps every object's angular velocity at 0.5&nbsp;°/s. In Isaac Sim a hard spin command turns an object only <b>{shp}° in 0.5&nbsp;s</b>; lift <i>only</i> that cap and the same command gives <b>{unc}°</b> (lifting damping or the linear cap alone does nothing). A 90° turn would take ~3 minutes — objects cannot tip, reorient, roll, or settle into a grasp.</p>
<div class="row">
 <div class="col"><img src="{I['topple_g']}" alt="grounded"><p class="cap"><span class="tag g">grounded</span> an identical shove topples a tall object.</p></div>
 <div class="col"><img src="{I['topple_s']}" alt="sage"><p class="cap"><span class="tag b">SAGE</span> same shove — 0.0° at every magnitude.</p></div>
</div>
<img src="{I['g_tower']}" alt="tower" style="max-width:340px"><p class="cap">A pre-built tower + an identical nudge: SAGE can't topple it (certified "stable"); grounded, it falls.</p>

<h2 id="scenes"><span class="n">02</span>Broken scenes</h2>
<p>Pure-geometry audit over all {au['n_scenes']} scenes ({au['total_manipulands']:,} objects): <b>{au['pct_overlapping']}%</b> overlap a neighbour, <b>{au['pct_embedded']}%</b> are embedded in their support. They pass SAGE's critic only because its pinned physics freezes them in place.</p>
<img src="{I['scene']}" alt="scene" style="max-width:560px"><p class="cap">A representative SAGE scene in its native Isaac backend (real meshes).</p>

<h2 id="manip"><span class="n">03</span>Manipulation</h2>
<p>Behaviour cloning in a real reconstructed scene — same arm, pipeline, and budget; only the physics backend differs. Translation survives the cap; rotation does not. Commanding the same ~90° turn, the book actually rotates <b>{rg}°</b> grounded vs <b>{rs}°</b> under SAGE.</p>
<table>
 <tr><th>in-scene task</th><th>grounded</th><th>SAGE</th></tr>
 <tr><td><b>Stacking</b> — translation</td><td class="g">{kg}</td><td class="g">{ks}</td></tr>
 <tr><td><b>Slotting</b> — ~90° rotation</td><td class="g">{sg}</td><td class="b">{ss}</td></tr>
</table>
<p style="margin-top:14px"><b>Policy rollouts (full forward passes):</b></p>
<div class="row">
 <div class="col"><img src="{I['g_stack']}" alt="stacking"><p class="cap"><span class="tag g">stacking ✓</span> stacks under both physics.</p></div>
 <div class="col"><img src="{I['g_slot_g']}" alt="slot grounded"><p class="cap"><span class="tag g">slotting, grounded ✓</span> rotates and slots in.</p></div>
 <div class="col"><img src="{I['g_slot_s']}" alt="slot sage"><p class="cap"><span class="tag b">slotting, SAGE ✗</span> can't rotate — never seats.</p></div>
</div>
<img src="{I['slot_g']}" alt="grounded filmstrip"><p class="cap">Grounded slotting: pick → rotate → slot.</p>
<img src="{I['slot_s']}" alt="sage filmstrip"><p class="cap">SAGE slotting: same commands, no rotation.</p>

<h2 id="train"><span class="n">04</span>Training signal</h2>
<p>Even on the pure-translation stacking task, SAGE's caps starve the <b>RL reward signal</b> — reward never crosses zero, success peaks at 18/20 and stays noisy, vs grounded 20/20 by 750k steps. <b>Behaviour cloning</b> sidesteps it (it clones demos), so it converges under both — but only for translation. Rotation is learnable by no method, because the expert itself can't demonstrate it under the cap.</p>
<img src="{I['train']}" alt="training curves"><p class="cap">PPO reward (left): SAGE never recovers. BC loss (right): converges under both. Stacking task; single-run curriculum.</p>

<h2 id="instab"><span class="n">05</span>Instability</h2>
<p>Isaac Sim, real meshes, {ins['n_scenes']} scenes, {fl['n']+cl['n']:,} objects settled under realistic physics (SAGE's pinning removed). Interpenetrating objects destabilize <b>2.4–2.9×</b> more than clean ones, and the cheap metadata flag predicts it.</p>
<table>
 <tr><th></th><th>interpenetrating</th><th>clean</th></tr>
 <tr><td>median drift</td><td class="b">{fl['median_drift_cm']} cm</td><td>{cl['median_drift_cm']} cm</td></tr>
 <tr><td>tilt &gt;20°</td><td class="b">{round(fl['frac_tilt_over_20deg']*100)}%</td><td>{round(cl['frac_tilt_over_20deg']*100)}%</td></tr>
 <tr><td>drift &gt;1 cm</td><td class="b">{round(fl['frac_drift_over_1cm']*100)}%</td><td>{round(cl['frac_drift_over_1cm']*100)}%</td></tr>
</table>
<img src="{I['g_settle']}" alt="settle" style="max-width:460px"><p class="cap">A scene settling once the pinning is removed — objects held only by the frozen physics shift and fall.</p>

<h2 id="arm"><span class="n">06</span>The arm</h2>
<p>The pipeline is real: a Franka grasps and manipulates actual SAGE objects once the scene is grounded.</p>
<div class="row">
 <div class="col"><img src="{I['g_arm']}" alt="grasp"><p class="cap">Grasping a real SAGE object.</p></div>
 <div class="col"><img src="{I['g_flip']}" alt="flip"><p class="cap">Training blocker: grounded topples it; SAGE won't rotate it.</p></div>
 <div class="col"><img src="{I['g_push']}" alt="push"><p class="cap">An embodied pusher tipping an object (grounded).</p></div>
</div>

<footer>
 Full numbers, methods &amp; data: <a href="https://github.com/gc9616/sage-phy/blob/main/docs/findings_summary.md">findings_summary.md</a> &middot;
 <a href="https://github.com/gc9616/sage-phy/blob/main/docs/project_history.md">project history</a> &middot;
 <a href="https://github.com/gc9616/sage-phy">repository</a>
</footer>
</div></body></html>"""

OUT.write_text(html, encoding="utf-8")
print(f"wrote {OUT} ({OUT.stat().st_size/1e6:.2f} MB)")
